/*******************************************************************************
* Copyright 2026 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <utility>

#include "common/bfloat16.hpp"
#include "common/dnnl_thread.hpp"
#include "common/float16.hpp"
#include "common/memory_desc.hpp"
#include "common/opdesc.hpp"
#include "common/primitive_attr.hpp"
#include "common/primitive_desc.hpp"
#include "common/primitive_desc_iterator.hpp"
#include "common/type_helpers.hpp"
#include "common/utils.hpp"
#include "common/verbose.hpp"

#include "cpu/platform.hpp"

#include "cpu/x64/sdpa/sdpa_full_softmax.hpp"

#include "cpu/x64/amx_tile_configure.hpp"
#include "cpu/x64/brgemm/brgemm.hpp"
#include "cpu/x64/cpu_isa_traits.hpp"
#include "cpu/x64/jit_uni_softmax.hpp"
#include "cpu/x64/matmul/brgemm_matmul_utils.hpp"
#include "cpu/x64/sdpa/sdpa_brgemm_copy.hpp"
#include "cpu/x64/sdpa/sdpa_full_softmax_select_ir.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {

namespace {

using mm2_output_t = sdpa_mm2_output_t;
using schedule_t = sdpa_full_softmax_schedule_t;
using kv_packing_t = sdpa_full_softmax_kv_packing_t;
using b_packer_t = sdpa_brgemm_copy::b_packer_t;

// Data type of the mm1/mm2 BRGEMM inputs (f32/f16/bf16): Q, K, V and P. The
// scores and pv tiles are always accumulated in f32 (BRGEMM C is f32); the
// packed K/V buffers and P (mm2's A operand) are materialised in this type,
// and the softmax runs on the f32 scores. The pd requires Q, K, V and dst to
// share one data type, so it is read from Q.
inline data_type_t mm_data_type(const sdpa_pd_t &pd) {
    return pd.desc()->qry_md()->data_type;
}

// P reuses the score buffer for f32 compute; otherwise it needs a separate buffer.
bool has_separate_prob_buffer(data_type_t mm_dt) {
    return mm_dt != data_type::f32;
}

// Align paddable rows to a cache line. For long rows, add a line if the
// aligned stride would map successive row starts to the same L1 set.
dim_t scratch_row_ld(dim_t width, size_t dt_sz, bool allow_padding = true) {
    if (!allow_padding) return width;

    constexpr size_t line_size = platform::get_cache_line_size();
    size_t row_bytes
            = utils::rnd_up(static_cast<size_t>(width) * dt_sz, line_size);
    const size_t l1_way_bytes = platform::get_num_sets_in_cache(1) * line_size;
    if (l1_way_bytes != 0 && row_bytes >= 2 * l1_way_bytes
            && row_bytes % l1_way_bytes == 0)
        row_bytes += line_size;
    return static_cast<dim_t>(row_bytes / dt_sz);
}

// Returns the peak load of an f32 tile on the L2 cache: the largest number of
// tile lines mapped to one L2 set, as a fraction of the L2 associativity
// (1.0 means the tile alone fills a whole set). Returns 0 if unknown.
float f32_tile_l2_set_load(
        dim_t tile_rows, dim_t tile_columns, dim_t row_stride) {
    const size_t sets = platform::get_num_sets_in_cache(2);
    const size_t ways = platform::get_num_ways_in_cache(2);
    constexpr size_t line_size = platform::get_cache_line_size();
    if (!sets || !ways || tile_rows <= 0 || tile_columns <= 0) return 0.f;

    const size_t period = sets * line_size;
    const size_t stride = (row_stride * sizeof(float)) % period;
    const size_t tile_width = tile_columns * sizeof(float);
    std::vector<size_t> occupancy(sets);
    size_t max_occupancy = 0;
    size_t offset = 0;
    for (dim_t row = 0; row < tile_rows; ++row) {
        const size_t first_line = offset / line_size;
        const size_t last_line = (offset + tile_width - 1) / line_size;
        for (size_t line = first_line; line <= last_line; ++line)
            max_occupancy = nstl::max(max_occupancy, ++occupancy[line % sets]);
        offset = (offset + stride) % period;
    }
    return static_cast<float>(max_occupancy) / ways;
}

// A B operand (K or V) of the mm1/mm2 BRGEMM: the user buffer with its memory
// descriptor and, when the tensor is packed ahead, its copy descriptor and
// scratch pointer.
struct b_tensor_desc_t {
    b_tensor_desc_t(const char *buffer, const memory_desc_t *md,
            const utils::optional_t<tensor_copy_desc_t> &copy_desc,
            char *scratch_ptr, size_t shared_area_offset)
        : buffer(buffer)
        , md(md)
        , copy_desc(copy_desc ? &*copy_desc : nullptr)
        , scratch_ptr(copy_desc ? scratch_ptr + shared_area_offset
                                  + copy_desc->scratch_offset
                                : nullptr) {}

    const char *buffer;
    memory_desc_wrapper md;
    const tensor_copy_desc_t *copy_desc;
    char *scratch_ptr;
};

// Get the pointer into a user buffer laid out as mdw for the given batch,
// head and row indices.
template <typename T>
T *get_arg_ptr(T *buffer, const memory_desc_wrapper &mdw, dim_t batch_idx,
        dim_t head_idx, dim_t row_idx = 0) {
    dim_t offset = 0;
    if (mdw.dims()[0] != 1) offset += batch_idx * mdw.strides()[0];
    if (mdw.dims()[1] != 1) offset += head_idx * mdw.strides()[1];
    if (mdw.dims()[2] != 1) offset += row_idx * mdw.strides()[2];
    return buffer + offset * types::data_type_size(mdw.data_type());
}

// Get the pointer to the copy buffer for the given batch and head indices.
char *get_copy_ptr(const b_tensor_desc_t &td, dim_t batch_idx, dim_t head_idx) {
    const auto *copy_desc = td.copy_desc;
    assert(copy_desc);
    return td.scratch_ptr + batch_idx * copy_desc->batch_stride
            + head_idx * copy_desc->head_stride;
}

// Get the pointer to the tile buffer for the given batch and head indices
// depending on whether a copy buffer is used.
const char *get_tile_ptr(
        const b_tensor_desc_t &td, dim_t batch_idx, dim_t head_idx) {
    if (td.copy_desc) return get_copy_ptr(td, batch_idx, head_idx);
    return get_arg_ptr(td.buffer, td.md, batch_idx, head_idx);
}

// Return the B-matrix offset in elements for logical coordinates [k0, n0].
size_t get_tile_offset_in_elements(
        const b_tensor_desc_t &td, dim_t k0, dim_t n0) {
    if (!td.copy_desc) {
        constexpr int row_dim = sdpa_pd_t::ndims - 2;
        constexpr int col_dim = sdpa_pd_t::ndims - 1;
        return static_cast<size_t>(k0) * td.md.strides()[row_dim]
                + static_cast<size_t>(n0) * td.md.strides()[col_dim];
    }

    return b_packer_t::panel_offset(
            k0, n0, td.copy_desc->padded_k, td.copy_desc->vnni_factor);
}

// B operand (K for mm1, V for mm2) of one KV head, addressed by logical
// [k, n]. It is read in place or from the tensor packed ahead. When packing
// per tile, load_tile() packs one tile into the thread's buffer, and at() may
// address only that tile.
class b_operand_t {
public:
    b_operand_t(const b_tensor_desc_t &td, dim_t batch_idx, dim_t kv_head_idx,
            const std::unique_ptr<b_packer_t> (&packers)[2],
            const utils::optional_t<tensor_copy_desc_t> &tile_desc,
            char *thread_scratch, size_t dt_sz)
        : td_(td)
        , head_(get_tile_ptr(td, batch_idx, kv_head_idx))
        , packers_(packers)
        , tile_desc_(tile_desc ? &*tile_desc : nullptr)
        , tile_(tile_desc ? thread_scratch + tile_desc->scratch_offset
                          : nullptr)
        , dt_sz_(dt_sz) {}

    // Packs the tile starting at [k0, n0], a full block or the tail block, when
    // packing per tile; no-op otherwise.
    void load_tile(dim_t k0, dim_t n0, bool is_tail) {
        if (!tile_desc_) return;
        const b_packer_t &packer = *packers_[is_tail];
        packer.execute(
                head_ + get_tile_offset_in_elements(td_, k0, n0) * dt_sz_,
                tile_);
        tile_k0_ = k0;
        tile_n0_ = n0;
        tile_padded_k_ = packer.padded_k();
    }

    const char *at(dim_t k, dim_t n) const {
        if (!tile_desc_)
            return head_ + get_tile_offset_in_elements(td_, k, n) * dt_sz_;
        assert(k >= tile_k0_ && n >= tile_n0_);
        return tile_
                + b_packer_t::panel_offset(k - tile_k0_, n - tile_n0_,
                          tile_padded_k_, tile_desc_->vnni_factor)
                * dt_sz_;
    }

private:
    const b_tensor_desc_t &td_;
    const char *head_;
    const std::unique_ptr<b_packer_t> (&packers_)[2];
    const tensor_copy_desc_t *tile_desc_;
    char *tile_;
    size_t dt_sz_;
    dim_t tile_k0_ = 0, tile_n0_ = 0, tile_padded_k_ = 0;
};

// Calls f(start, is_tail) for each block of [begin, end); only the last block
// can be shorter (a tail).
template <typename F>
void for_each_block(dim_t begin, dim_t end, dim_t block, const F &f) {
    for (dim_t start = begin; start < end; start += block)
        f(start, end - start < block);
}

// Writes an f32 [m x n] tile to the user output, converting to out_dt.
// Unit-stride rows use the bulk converters; a strided output column falls
// back to scalar stores.
// TODO: Implement optimized handling for strided output columns or skip
// support of non-dense columns.
void store_pv_tile(const float *pv, dim_t ld_pv, char *out,
        dim_t out_row_stride, dim_t out_col_stride, data_type_t out_dt, dim_t m,
        dim_t n) {
    const size_t o_dt_sz = types::data_type_size(out_dt);
    const bool dense_col = out_col_stride == 1;
    for (dim_t i = 0; i < m; ++i) {
        const float *prow = pv + i * ld_pv;
        char *out_row = out + i * out_row_stride * o_dt_sz;
        if (out_dt == data_type::f32) {
            float *dst = reinterpret_cast<float *>(out_row);
            if (dense_col)
                std::memcpy(dst, prow, static_cast<size_t>(n) * sizeof(float));
            else
                for (dim_t d = 0; d < n; ++d)
                    dst[d * out_col_stride] = prow[d];
        } else if (out_dt == data_type::f16) {
            float16_t *dst = reinterpret_cast<float16_t *>(out_row);
            if (dense_col)
                cvt_float_to_float16(dst, prow, static_cast<size_t>(n));
            else
                for (dim_t d = 0; d < n; ++d)
                    dst[d * out_col_stride] = float16_t(prow[d]);
        } else if (out_dt == data_type::bf16) {
            bfloat16_t *dst = reinterpret_cast<bfloat16_t *>(out_row);
            if (dense_col)
                cvt_float_to_bfloat16(dst, prow, static_cast<size_t>(n));
            else
                for (dim_t d = 0; d < n; ++d)
                    dst[d * out_col_stride] = bfloat16_t(prow[d]);
        }
    }
}

// acc[m x n] += src[m x n]; both have row stride ld. Padding columns between
// rows are not read.
void add_f32_tile(cpu_accumulator_1d_t<data_type::f32> &acc_ker, float *acc,
        const float *src, dim_t m, dim_t n, dim_t ld) {
    if (ld == n) {
        acc_ker.accumulate(acc, src, static_cast<size_t>(m) * n);
        return;
    }
    for (dim_t i = 0; i < m; ++i)
        acc_ker.accumulate(acc + i * ld, src + i * ld, static_cast<size_t>(n));
}

// Adds a partial while converting to a dense bf16/f16 output.
void add_tile_and_cvt_to_xf16(const float *acc, const float *src, dim_t ld,
        char *dst, dim_t dst_row_stride, data_type_t dst_dt, dim_t m, dim_t n) {
    const size_t dst_dt_sz = types::data_type_size(dst_dt);
    for (dim_t i = 0; i < m; ++i) {
        const float *acc_row = acc + i * ld;
        const float *src_row = src + i * ld;
        char *dst_row = dst + i * dst_row_stride * dst_dt_sz;
        if (dst_dt == data_type::bf16)
            add_floats_and_cvt_to_bfloat16(
                    reinterpret_cast<bfloat16_t *>(dst_row), acc_row, src_row,
                    n);
        else
            add_floats_and_cvt_to_float16(
                    reinterpret_cast<float16_t *>(dst_row), acc_row, src_row,
                    n);
    }
}

status_t set_mm1_post_ops(brgemm_desc_t &brg, dim_t output_rows,
        dim_t full_output_width, dim_t output_row_stride,
        const std::vector<sdpa_mm1_post_op_t> *post_ops, bool select_as_postop,
        bool stack_heads) {
    const bool has_post_ops = post_ops && !post_ops->empty();
    if (!has_post_ops && !select_as_postop) return status::success;

    post_ops_t po;
    if (has_post_ops) {
        for (const auto &pop : *post_ops) {
            if (!pop.is_binary) {
                CHECK(po.append_eltwise(
                        /*scale=*/1.0f, pop.alg, pop.alpha, pop.beta));
                continue;
            }

            memory_desc_t rhs_md;
            if (pop.rhs_is_scalar) {
                dims_t rhs_dims = {1, 1};
                CHECK(memory_desc_init_by_tag(
                        rhs_md, 2, rhs_dims, pop.rhs_dt, format_tag::ab));
            } else {
                const int row_axis = stack_heads ? sdpa_pd_t::mask_h_index
                                                 : sdpa_pd_t::mask_q_index;
                const dim_t rows
                        = pop.rhs_dims[row_axis] == 1 ? 1 : output_rows;

                constexpr int key_axis = sdpa_pd_t::mask_k_index;
                const dim_t cols
                        = pop.rhs_dims[key_axis] == 1 ? 1 : full_output_width;

                dims_t rhs_dims = {rows, cols};
                dims_t rhs_str = {
                        pop.rhs_strides[row_axis], pop.rhs_strides[key_axis]};

                CHECK(memory_desc_init_by_strides(
                        rhs_md, 2, rhs_dims, pop.rhs_dt, rhs_str));
            }
            CHECK(po.append_binary(pop.alg, &rhs_md));
        }
    }

    if (select_as_postop) {
        memory_desc_t fill_md;
        dims_t fl_dims = {1, 1};
        CHECK(memory_desc_init_by_tag(
                fill_md, 2, fl_dims, data_type::f32, format_tag::ab));

        memory_desc_t cond_md;
        dims_t cd_dims = {output_rows, full_output_width};
        CHECK(memory_desc_init_by_tag(
                cond_md, 2, cd_dims, data_type::s8, format_tag::ab));

        CHECK(po.append_binary(alg_kind::binary_select, &fill_md, &cond_md));
    }

    primitive_attr_t attr;
    CHECK(attr.set_post_ops(po));

    memory_desc_t dst_md;
    dims_t d_dims = {output_rows, full_output_width};
    dims_t d_strides = {output_row_stride, 1};
    CHECK(memory_desc_init_by_strides(
            dst_md, 2, d_dims, data_type::f32, d_strides));
    return brgemm_desc_set_postops(&brg, &attr, &dst_md, output_row_stride);
}

status_t init_brgemm_desc(brgemm_desc_t &brg, data_type_t dt, float beta,
        dim_t M, dim_t N, dim_t K, dim_t lda, dim_t ldb, dim_t ldc) {
    return brgemm_desc_init(&brg, isa_undef, brgemm_addr, dt, dt,
            /*transA=*/false, /*transB=*/false, brgemm_row_major,
            /*alpha=*/1.0f, beta, lda, ldb, ldc, M, N, K, /*strides=*/nullptr);
}

status_t finalize_brgemm_desc(
        brgemm_desc_t &brg, bool b_is_vnni, bool b_has_amx_padding = false) {
    const auto k = brg.reduce_dim;
    const auto tile_k = brg.max_rd_block();
    const bool amx_extend_k = (brg.is_bf16_tmm || brg.is_f16_tmm)
            && (k % data_type_vnni_granularity(brg.dt_a) != 0
                    || (b_has_amx_padding && k > tile_k && k % tile_k != 0));
    // AMX follows the BRGEMM matmul kernel policy: SDPA always executes a
    // single batch element, which lets it use the AMX microkernel with
    // interleaved tile stores instead of the generic tile kernel.
    const bool use_amx_uker = brg.is_tmm;
    if (amx_extend_k || b_is_vnni || use_amx_uker) {
        brgemm_attr_t brgattr;
        brgattr.b_is_vnni = b_is_vnni;
        brgattr.extendable_k = amx_extend_k;
        brgattr.wary_A_k_tail_read = amx_extend_k;
        if (use_amx_uker) {
            brgattr.max_bs = 1;
            brgattr.use_uker = true;
            brgattr.use_interleave_stores = true;
        }
        CHECK(brgemm_desc_set_attr(&brg, brgattr));
    }

    return brgemm_desc_finalize(&brg);
}

status_t build_mm1_brgemm_desc(brgemm_desc_t &brg, const sdpa_pd_t &pd,
        const sdpa_full_softmax_conf_t &conf, dim_t M, dim_t N) {
    const sdpa_desc_t &desc = *pd.desc();
    CHECK(init_brgemm_desc(brg, mm_data_type(pd), /*beta=*/0.0f, M, N,
            desc.head_size(), conf.mm1_lda, conf.ldk, conf.ld_scores));

    // N is the kv-block width, but post-op descriptors cover the full
    // [M, seq_kv] score tile. At execution, data_C_ptr_ anchors that full tile
    // while ptr_D points at the current N-block; the binary injector uses
    // their difference to recover each element's row and global column.
    // This handles per-element and broadcast masks.
    CHECK(set_mm1_post_ops(brg, M, desc.keys(), conf.ld_scores,
            &conf.mm1_post_ops, conf.mm1_select_postop, conf.stack_heads));

    return finalize_brgemm_desc(brg, conf.mm1_needs_vnni_b);
}

status_t build_mm2_brgemm_desc(brgemm_desc_t &brg, const sdpa_pd_t &pd,
        const sdpa_full_softmax_conf_t &conf, float beta, dim_t M, dim_t N,
        dim_t K) {
    CHECK(init_brgemm_desc(brg, mm_data_type(pd), beta, M, N, K, conf.ld_prob,
            conf.ldv, conf.mm2_ldc));

    if (conf.mm2_output == mm2_output_t::convert_on_last_k_block) {
        memory_desc_t dst_md;
        dims_t dst_dims = {M, N};
        dims_t dst_strides = {conf.out_ld, 1};
        CHECK(memory_desc_init_by_strides(
                dst_md, 2, dst_dims, pd.dst_md()->data_type, dst_strides));
        // Configure destination conversion through the post-ops API.
        CHECK(brgemm_desc_set_postops(&brg, nullptr, &dst_md, conf.out_ld));
    }

    // Both V packing modes zero-pad K to a tile boundary. P still has a
    // logical tail, so BRGEMM must use its guarded A-tail load.
    return finalize_brgemm_desc(
            brg, conf.mm2_needs_vnni_b, conf.pack_v && conf.mm2_needs_vnni_b);
}

status_t insert_brgemm_desc(brgemm_containers::brgemm_desc_container_t &descs,
        brgemm_desc_t &brg, bool needs_vnni, int &idx, size_t &max_wsp) {
    // AMX ukernels require VNNI-packed B.
    if (brg.is_tmm && !needs_vnni) return status::unimplemented;
    if (brg.is_tmm) {
        // The palette container's insert() cannot distinguish a duplicate
        // palette from an initialization failure, so validate it here.
        char palette[AMX_PALETTE_SIZE];
        CHECK(brgemm_init_tiles(brg, palette));
    }
    max_wsp = nstl::max(
            max_wsp, static_cast<size_t>(brg.get_wsp_buffer_size()));
    idx = descs.insert(brg);
    return status::success;
}

status_t build_brgemm_descs(const sdpa_pd_t &pd,
        const sdpa_full_softmax_conf_t &conf,
        sdpa_full_softmax_brgemm_t &brg_conf, size_t &max_wsp) {
    brg_conf = {};
    // The descriptor container is shared across pd clones.
    brg_conf.descs
            = std::make_shared<brgemm_containers::brgemm_desc_container_t>();
    auto &descs = *brg_conf.descs;

    const dim_t ms[2] = {conf.m_block, conf.q_tail};
    const dim_t ns[2] = {conf.mm1_n_block, conf.mm1_n_tail};
    for (int qi = 0; qi < 2; ++qi) {
        if (!ms[qi]) continue;
        for (int ni = 0; ni < 2; ++ni) {
            if (!ns[ni]) continue;
            brgemm_desc_t brg;
            CHECK(build_mm1_brgemm_desc(brg, pd, conf, ms[qi], ns[ni]));
            CHECK(insert_brgemm_desc(descs, brg, conf.mm1_needs_vnni_b,
                    brg_conf.mm1[qi][ni], max_wsp));
        }
    }

    // Build the configured mm2 variants and, for a tiled reduction, beta-zero
    // variants for the first K block.
    const dim_t ks[2] = {conf.mm2_k_block, conf.mm2_k_tail};
    for (int qi = 0; qi < 2; ++qi) {
        if (!ms[qi]) continue;
        for (int ki = 0; ki < 2; ++ki) {
            if (!ks[ki]) continue;
            for (int vi = 0; vi < 2; ++vi) {
                const dim_t width = vi ? conf.v_tail : conf.v_block;
                if (!width) continue;
                brgemm_desc_t brg;
                CHECK(build_mm2_brgemm_desc(
                        brg, pd, conf, conf.mm2_beta, ms[qi], width, ks[ki]));
                CHECK(insert_brgemm_desc(descs, brg, conf.mm2_needs_vnni_b,
                        brg_conf.mm2[qi][ki][vi], max_wsp));
            }
        }
        if (conf.mm2_beta != 0.0f) {
            for (int vi = 0; vi < 2; ++vi) {
                const dim_t width = vi ? conf.v_tail : conf.v_block;
                if (!width) continue;
                brgemm_desc_t brg;
                CHECK(build_mm2_brgemm_desc(brg, pd, conf, /*beta=*/0.0f,
                        ms[qi], width, conf.mm2_k_block));
                CHECK(insert_brgemm_desc(descs, brg, conf.mm2_needs_vnni_b,
                        brg_conf.mm2_beta0[qi][vi], max_wsp));
            }
        }
    }
    return status::success;
}

struct brgemm_props_t {
    bool is_amx;
    bool k_needs_vnni;
    bool v_needs_vnni;
};

status_t query_brgemm_props(data_type_t dt, bool transpose_k, bool transpose_v,
        brgemm_props_t &props) {
    constexpr dim_t probe = 16;
    brgemm_desc_t brg;
    CHECK(brgemm_desc_init(&brg, isa_undef, brgemm_addr, dt, dt,
            /*transA=*/false, /*transB=*/false, brgemm_row_major,
            /*alpha=*/1.0f, /*beta=*/0.0f, probe, probe, probe, probe, probe,
            probe, /*strides=*/nullptr));
    if (brg.isa_impl == isa_undef) return status::unimplemented;

    props.is_amx = brg.is_tmm;
    props.k_needs_vnni = brgemm_desc_t::is_b_data_layout_vnni(
            dt, dt, transpose_k, brg.isa_impl);
    props.v_needs_vnni = brgemm_desc_t::is_b_data_layout_vnni(
            dt, dt, transpose_v, brg.isa_impl);
    return status::success;
}

void init_mm1_post_ops(
        const sdpa_pd_t &pd, std::vector<sdpa_mm1_post_op_t> &post_ops) {
    // Chain order: the f32 scale, then the additive mask. Select is separate.
    if (pd.with_attn_scale()) {
        sdpa_mm1_post_op_t sc;
        sc.alg = alg_kind::binary_mul;
        sc.is_binary = true;
        sc.rhs_is_scalar = true;
        sc.rhs_dt = data_type::f32;
        post_ops.push_back(sc);
    }
    if (pd.with_buffer_mask()) {
        constexpr int ndims = sdpa_pd_t::ndims;
        const memory_desc_wrapper mask_mdw(pd.desc()->attn_mask_md());
        sdpa_mm1_post_op_t mk;
        mk.alg = alg_kind::binary_add;
        mk.is_binary = true;
        mk.rhs_is_scalar = false;
        mk.rhs_dt = mask_mdw.data_type();
        mk.rhs_dims.assign(mask_mdw.dims(), mask_mdw.dims() + ndims);
        mk.rhs_strides.assign(mask_mdw.strides(), mask_mdw.strides() + ndims);
        post_ops.push_back(mk);
    }
}

bool can_fold_select(
        const sdpa_pd_t &pd, const sdpa_full_softmax_knobs_t &knobs) {
    if (!knobs.fold_select || !pd.with_select_mask()) return false;
    const auto &desc = *pd.desc();
    const memory_desc_wrapper cond(desc.attn_mask_md());
    // The select post-op accepts only an s8 condition.
    if (cond.data_type() != data_type::s8) return false;
    // The PD guarantees a contiguous key axis. For multiple query rows,
    // folding requires one dense condition row per query (no broadcast).
    const bool dense_query_axis = desc.queries() == 1
            || (cond.dims()[sdpa_pd_t::mask_q_index] != 1
                    && cond.strides()[sdpa_pd_t::mask_q_index] == desc.keys());
    return !desc.invert_select && dense_query_axis;
}

void init_score_and_prob_layout(const sdpa_pd_t &pd,
        const sdpa_full_softmax_knobs_t &knobs,
        sdpa_full_softmax_conf_t &conf) {
    conf.mm1_select_postop = can_fold_select(pd, knobs);
    // Keep score rows dense for tensor RHS and folded select: the injector
    // uses score-tile offsets to address these operands.
    bool dense_scores_required = conf.mm1_select_postop;
    for (const auto &pop : conf.mm1_post_ops)
        if (pop.is_binary && !pop.rhs_is_scalar) dense_scores_required = true;
    const dim_t seq_kv = pd.desc()->keys();
    conf.ld_scores
            = scratch_row_ld(seq_kv, sizeof(float), !dense_scores_required);
    const data_type_t mm_dt = mm_data_type(pd);
    conf.ld_prob = has_separate_prob_buffer(mm_dt)
            ? scratch_row_ld(seq_kv, types::data_type_size(mm_dt))
            : conf.ld_scores;
}

bool can_use_dst_as_pv_accumulator(const memory_desc_wrapper &out) {
    return out.data_type() == data_type::f32
            && out.strides()[sdpa_pd_t::ndims - 1] == 1;
}

struct blocking_hw_t {
    static constexpr dim_t amx_tile_rows = 16;

    int nthr;
    unsigned l2_bytes;
    bool is_amx;

    dim_t brgemm_l2_budget() const { return 3 * dim_t {l2_bytes} / 4; }

    dim_t brgemm_workspace_bound() const {
        return is_amx ? brgemm_desc_t::AMX_TILES_NUM * brgemm_desc_t::tilesize
                      : 0;
    }

    dim_t q_block_step() const { return is_amx ? amx_tile_rows : 8; }
};

dim_t max_q_block(const sdpa_desc_t &desc, const blocking_hw_t &hw,
        dim_t heads_per_item) {
    // Keep the search bounded by the existing per-item row caps.
    const dim_t max_rows = hw.is_amx ? 96 : 192;
    const dim_t step = hw.q_block_step();
    const dim_t rows_per_head = max_rows / heads_per_item;
    if (desc.queries() <= rows_per_head) return desc.queries();
    return nstl::min(desc.queries(),
            nstl::max(step, utils::rnd_dn(rows_per_head, step)));
}

struct kv_blocking_t {
    dim_t mm1_n_block;
    dim_t mm2_k_block;
    bool pack_k_for_aliasing;
    bool pack_k;
};

kv_blocking_t choose_kv_blocking(const sdpa_desc_t &desc,
        const blocking_hw_t &hw, data_type_t mm_dt, bool transpose_k,
        bool k_needs_vnni) {
    constexpr dim_t b_panel_n = b_packer_t::panel_n;
    constexpr dim_t kv_granule_medium = 32;
    constexpr dim_t kv_granule_min = 16;
    const dim_t hs_qk = desc.head_size();
    const dim_t mm_dt_sz = static_cast<dim_t>(types::data_type_size(mm_dt));
    const dim_t b_panel_budget_bytes = hw.brgemm_l2_budget() / 8;
    dim_t kv_block = b_panel_budget_bytes / (hs_qk * mm_dt_sz);
    const dim_t granule = kv_block >= b_panel_n
            ? b_panel_n
            : (kv_block >= kv_granule_medium ? kv_granule_medium
                                             : kv_granule_min);
    kv_block = nstl::max<dim_t>(
            utils::rnd_dn(kv_block, granule), kv_granule_min);
    kv_block = nstl::min<dim_t>(kv_block, desc.keys());

    // A directly usable f32 K panel may still suffer L2 set conflicts.
    // Estimate the fullest set's occupancy as a fraction of its ways and
    // query-row reuse as seq_q * (query heads per KV head). Require at least
    // 128 reuse rows at or above full occupancy, or 256 when occupancy is
    // above half but below full. These thresholds estimate when fewer panel
    // re-reads outweigh the copy cost.
    const auto &k_strides = memory_desc_wrapper(desc.key_md()).strides();
    const dim_t k_reuse_rows
            = desc.queries() * (desc.num_q_heads() / desc.num_kv_heads());
    const float k_l2_set_load = f32_tile_l2_set_load(
            hs_qk, kv_block, k_strides[sdpa_pd_t::ndims - 2]);
    const bool pack_k_for_aliasing = mm_dt == data_type::f32 && !transpose_k
            && ((k_reuse_rows >= 256 && k_l2_set_load > 0.5f)
                    || (k_reuse_rows >= 128 && k_l2_set_load >= 1.0f));
    const bool pack_k = transpose_k || k_needs_vnni || pack_k_for_aliasing;
    const dim_t mm1_n_block
            = pack_k ? nstl::min<dim_t>(kv_block, b_panel_n) : kv_block;
    // A deeper reduction block reduces partial-output traffic. GNR sweeps
    // favored 256 keys for AMX and 512-1024 for f32. Use 512 as the common
    // non-AMX default; this is not a separately established optimum for every
    // non-AMX data type. Use the nominal depth for split-KV eligibility and
    // chunk sizing; the execution block is capped at seq_kv later.
    constexpr dim_t amx_mm2_k_block = 256;
    const dim_t mm2_k_block = hw.is_amx ? amx_mm2_k_block : 512;
    return {mm1_n_block, mm2_k_block, pack_k_for_aliasing, pack_k};
}

// Split-KV creates parallel tasks along the key axis: mm1 splits the
// columns of QK^T and mm2 splits the reduction in PV. Each phase has
// a separate BRGEMM block size.
namespace split_kv_partition {

dim_t chunk_count(dim_t requested, dim_t block, dim_t seq_kv) {
    // Limit the count so every chunk starts with a full BRGEMM block,
    // except when the entire sequence fits in a single tail.
    return nstl::max<dim_t>(1, nstl::min(requested, seq_kv / block));
}

// Start key of chunk c. Align interior boundaries so that only the last
// chunk can need a BRGEMM tail. Its end (c == n_chunks) includes all keys.
dim_t boundary(dim_t c, dim_t n_chunks, dim_t block, dim_t seq_kv) {
    return c == n_chunks ? seq_kv : utils::rnd_dn(c * seq_kv / n_chunks, block);
}

std::pair<dim_t, dim_t> key_range(
        dim_t c, dim_t n_chunks, dim_t block, dim_t seq_kv) {
    return {boundary(c, n_chunks, block, seq_kv),
            boundary(c + 1, n_chunks, block, seq_kv)};
}

} // namespace split_kv_partition

struct peak_query_work_t {
    dim_t items;
    dim_t rows;
};

// The maximum item count and maximum row count need not be on the same
// worker.
peak_query_work_t peak_query_work(
        dim_t groups, dim_t seq_q, dim_t qb, bool is_amx, int max_threads) {
    const dim_t q_blocks = utils::div_up(seq_q, qb);
    const dim_t work_amount = groups * q_blocks;

    const int nthr
            = static_cast<int>(nstl::min<dim_t>(max_threads, work_amount));
    // Estimate AMX work in full tiles; count exact rows otherwise.
    const dim_t row_padding_multiple
            = is_amx ? blocking_hw_t::amx_tile_rows : 1;
    const dim_t full_block_rows = utils::rnd_up(qb, row_padding_multiple);
    const dim_t last_block_rows
            = utils::rnd_up(seq_q - (q_blocks - 1) * qb, row_padding_multiple);

    // Count padded rows per head in [0, end_item). Each batch/head group
    // has one consecutive item per query block. Count all blocks as full,
    // then adjust the last block of each completed group.
    const auto prefix_rows = [&](dim_t end_item) {
        return end_item * full_block_rows
                - (end_item / q_blocks) * (full_block_rows - last_block_rows);
    };
    dim_t peak_rows = 0;
    for (int tid = 0; tid < nthr; ++tid) {
        dim_t start_item = 0, end_item = 0;
        balance211(work_amount, nthr, tid, start_item, end_item);
        // Subtract the rows before the worker's first item to isolate its
        // assigned range [start_item, end_item).
        const dim_t worker_rows
                = prefix_rows(end_item) - prefix_rows(start_item);
        peak_rows = nstl::max(peak_rows, worker_rows);
    }
    const dim_t peak_items
            = utils::div_up(work_amount, static_cast<dim_t>(nthr));
    return {peak_items, peak_rows};
}

dim_t choose_q_block(const sdpa_desc_t &desc, const blocking_hw_t &hw,
        size_t score_bytes_per_row, dim_t heads_per_item) {
    const dim_t seq_q = desc.queries();
    const dim_t step = hw.q_block_step();
    const dim_t qb_max = max_q_block(desc, hw, heads_per_item);

    if (hw.nthr == 1 || qb_max <= step) return qb_max;
    const dim_t min_rows = hw.is_amx ? 3 * step : step;
    const dim_t min_rows_per_head = utils::div_up(min_rows, heads_per_item);
    const dim_t groups = desc.batch() * desc.num_q_heads() / heads_per_item;
    const auto work_for = [&](dim_t qb) {
        return peak_query_work(groups, seq_q, qb, hw.is_amx, hw.nthr);
    };
    const auto scores_fit = [&](dim_t qb) {
        return qb * heads_per_item * score_bytes_per_row <= hw.l2_bytes;
    };

    dim_t best_qb = qb_max;
    auto best = work_for(qb_max);
    for (dim_t qb = utils::rnd_dn(qb_max - 1, step); qb >= step; qb -= step) {
        const dim_t blocks = utils::div_up(seq_q, qb);
        const dim_t best_blocks = utils::div_up(seq_q, best_qb);
        // Use small AMX tiles only to fill idle workers without a second wave.
        if (qb < min_rows_per_head
                && (groups * best_blocks >= hw.nthr
                        || groups * blocks > hw.nthr))
            break;

        const auto work = work_for(qb);
        const dim_t saved_rows = best.rows - work.rows;
        const dim_t extra_items = work.items - best.items;
        // Save at least one step of row work for each extra K/V pass.
        const bool better_balance
                = saved_rows > 0 && saved_rows >= extra_items * step;
        // Prefer keeping the scores in L2 at the softmax handoff if it
        // costs neither another K/V pass nor more work on the busiest core.
        const bool better_locality = blocks == best_blocks && saved_rows >= 0
                && !scores_fit(best_qb) && scores_fit(qb);
        if (better_balance || better_locality) {
            best = work;
            best_qb = qb;
        }
    }
    return best_qb;
}

dim_t prefill_split_chunks(const sdpa_desc_t &desc, data_type_t mm_dt,
        const blocking_hw_t &hw, dim_t grouped_q_block, dim_t full_key_blocks) {
    const dim_t seq_kv = desc.keys();

    // Use per-core L2 as the combined K/V size floor per KV head. This
    // heuristic does not test whether the working set fits in cache.
    const dim_t kv_bytes_per_key = (desc.head_size() + desc.values())
            * static_cast<dim_t>(types::data_type_size(mm_dt));
    if (seq_kv < utils::div_up<dim_t>(hw.l2_bytes, kv_bytes_per_key)) return 0;

    const dim_t grouped_tiles = desc.batch() * desc.num_kv_heads()
            * utils::div_up(desc.queries(), grouped_q_block);
    const dim_t ld_pv = scratch_row_ld(desc.values(), sizeof(float));
    // At most one task per thread, at least two full blocks per chunk in
    // both matmuls, and PV partials no larger than the shared f32 scores.
    constexpr dim_t min_blocks_per_chunk = 2;
    const dim_t chunks = nstl::min(hw.nthr / grouped_tiles,
            nstl::min(full_key_blocks / min_blocks_per_chunk, seq_kv / ld_pv));

    // Each chunk processes every query head in the group. Require at
    // least 50% more chunks than heads to leave room for uneven chunks
    // and the extra parallel phases.
    const dim_t heads_per_group = desc.num_q_heads() / desc.num_kv_heads();
    const dim_t min_chunks
            = heads_per_group + utils::div_up(heads_per_group, 2);
    return chunks >= min_chunks ? chunks : 0;
}

struct schedule_plan_t {
    schedule_t schedule;
    dim_t heads_per_item;
    dim_t q_block;
    kv_blocking_t kv_blocking;
    bool pack_v;
    kv_packing_t kv_packing;
    dim_t mm1_chunks;
    dim_t mm2_chunks;
};

struct split_kv_chunks_t {
    dim_t mm1;
    dim_t mm2;
};

split_kv_chunks_t choose_split_kv_chunks(const sdpa_desc_t &desc, int nthr,
        const kv_blocking_t &blocks, dim_t q_block, dim_t requested_chunks,
        dim_t full_key_blocks) {
    const dim_t seq_kv = desc.keys();
    if (requested_chunks <= 0) {
        const dim_t grouped_tiles = desc.batch() * desc.num_kv_heads()
                * utils::div_up(desc.queries(), q_block);
        const dim_t chunks_to_fill_threads
                = utils::div_up<dim_t>(nthr, grouped_tiles);
        requested_chunks = split_kv_partition::chunk_count(
                chunks_to_fill_threads, blocks.mm2_k_block, seq_kv);
        const dim_t tasks = grouped_tiles * requested_chunks;
        // Add a chunk only if it fits in both matmuls and lets every
        // thread process the same number of tasks.
        if (requested_chunks > 1 && requested_chunks < full_key_blocks
                && tasks % nthr != 0 && (tasks + grouped_tiles) % nthr == 0)
            ++requested_chunks;
    }

    return {split_kv_partition::chunk_count(
                    requested_chunks, blocks.mm1_n_block, seq_kv),
            split_kv_partition::chunk_count(
                    requested_chunks, blocks.mm2_k_block, seq_kv)};
}

kv_packing_t choose_kv_packing(const sdpa_desc_t &desc, int nthr,
        schedule_t schedule, dim_t q_block, bool needs_kv_copy) {
    const dim_t q_blocks = utils::div_up(desc.queries(), q_block);

    // For a fixed batch index and KV head, count the work items processed by
    // execute_fused:
    // - per_head: one per query block for each query head sharing the KV head.
    // - kv_head_group: one per query block for those heads together.
    const dim_t work_items_per_kv_head = schedule == schedule_t::per_head
            ? q_blocks * (desc.num_q_heads() / desc.num_kv_heads())
            : q_blocks;

    // One work item per batch index and KV head packs that K/V only once.
    if (work_items_per_kv_head == 1) return kv_packing_t::per_tile;

    // With one thread, pack ahead to avoid repacking the same KV head.
    // If neither K nor V needs packing, the ahead path makes no copies.
    if (nthr == 1 || !needs_kv_copy) return kv_packing_t::ahead;

    // Allow up to three packing passes over the same KV head per thread.
    constexpr dim_t max_packs_per_head_per_thread = 3;
    if (work_items_per_kv_head <= max_packs_per_head_per_thread)
        return kv_packing_t::per_tile;

    // Even when a KV head has more work items, one thread may see only a few.
    const dim_t work_items
            = desc.batch() * desc.num_kv_heads() * work_items_per_kv_head;
    const dim_t work_items_per_thread = utils::div_up(work_items, nthr);
    return work_items_per_thread <= max_packs_per_head_per_thread
            ? kv_packing_t::per_tile
            : kv_packing_t::ahead;
}

bool can_stack_heads(const sdpa_desc_t &desc, bool allow_stack_heads,
        dim_t query_heads_per_item, const sdpa_full_softmax_conf_t &conf) {
    if (!allow_stack_heads || desc.queries() != 1 || query_heads_per_item == 1)
        return false;
    constexpr int head_dim = sdpa_pd_t::mask_h_index;
    const memory_desc_wrapper q_mdw(desc.qry_md());
    // Stacked Q rows are consecutive heads and must not overlap.
    if (q_mdw.strides()[head_dim] < desc.head_size()) return false;
    // A tensor RHS can broadcast over heads or match the score row stride.
    // Folded select requires one condition row per stacked head.
    for (const auto &pop : conf.mm1_post_ops) {
        if (!pop.is_binary || pop.rhs_is_scalar) continue;
        if (pop.rhs_dims[head_dim] != 1
                && pop.rhs_strides[head_dim] != conf.ld_scores)
            return false;
    }
    if (conf.mm1_select_postop) {
        const memory_desc_wrapper cond(desc.attn_mask_md());
        if (cond.dims()[head_dim] == 1
                || cond.strides()[head_dim] != conf.ld_scores)
            return false;
    }
    return true;
}

template <typename Fits>
dim_t cap_key_block(dim_t block, dim_t step, const Fits &fits) {
    if (block > step && !fits(block)) {
        for (dim_t b = utils::rnd_dn(block - 1, step); b >= step; b -= step)
            if (fits(b)) return b;
    }
    // Keep the original block if reducing it cannot make the call fit.
    return block;
}

size_t packed_b_bytes(dim_t k, dim_t n, data_type_t dt) {
    return static_cast<size_t>(b_packer_t::packed_k(k, dt))
            * b_packer_t::packed_ld(n) * types::data_type_size(dt);
}

void fit_brgemm_blocks_to_l2(const sdpa_desc_t &desc, const blocking_hw_t &hw,
        data_type_t mm_dt, dim_t m, bool pack_v, kv_blocking_t &blocks) {
    const size_t budget = hw.brgemm_l2_budget();
    const size_t workspace = hw.brgemm_workspace_bound();
    const size_t dt_size = types::data_type_size(mm_dt);

    const auto fits = [&](dim_t n, dim_t k, bool pack_b) {
        // Reserve one f32 C tile and the BRGEMM workspace before A and B.
        // Count only the active panel, including padding for packed B.
        const size_t c = static_cast<size_t>(m) * n * sizeof(float);
        const size_t a = static_cast<size_t>(m) * k * dt_size;
        const size_t b = pack_b ? packed_b_bytes(k, n, mm_dt)
                                : static_cast<size_t>(k) * n * dt_size;
        return c + workspace + a + b <= budget;
    };

    constexpr dim_t panel_n = b_packer_t::panel_n;
    constexpr dim_t key_step = 16;

    blocks.mm1_n_block
            = cap_key_block(blocks.mm1_n_block, key_step, [&](dim_t n) {
        // With pack-ahead, a QK block must not cross a packed panel boundary.
        return (!blocks.pack_k || n == desc.keys() || panel_n % n == 0)
                && fits(n, desc.head_size(), blocks.pack_k);
    });

    const dim_t v_block
            = pack_v ? nstl::min(desc.values(), panel_n) : desc.values();
    const dim_t pv_step = pack_v ? b_packer_t::k_block(mm_dt) : key_step;

    blocks.mm2_k_block = cap_key_block(blocks.mm2_k_block, pv_step,
            [&](dim_t k) { return fits(v_block, k, pack_v); });
}

dim_t fit_fused_q_block_to_l2(const sdpa_desc_t &desc, const blocking_hw_t &hw,
        dim_t q_block_step, size_t score_row_bytes, data_type_t mm_dt,
        const memory_desc_wrapper &out, const schedule_plan_t &plan) {
    const dim_t qb = plan.q_block;
    const dim_t seq_q = desc.queries();
    if (seq_q <= q_block_step || hw.l2_bytes == 0) return qb;

    const dim_t n_blocks = utils::div_up(seq_q, qb);

    const size_t dt_size = types::data_type_size(mm_dt);
    const auto b_bytes = [&](dim_t k, dim_t n, bool pack) {
        // Count the original size unless this operand is packed ahead.
        return pack && plan.kv_packing == kv_packing_t::ahead
                ? packed_b_bytes(k, n, mm_dt)
                : static_cast<size_t>(k) * n * dt_size;
    };
    const dim_t seq_kv = desc.keys();
    const dim_t d_qk = desc.head_size();
    const dim_t d_v = desc.values();
    const size_t fixed_bytes = b_bytes(d_qk, seq_kv, plan.kv_blocking.pack_k)
            + b_bytes(seq_kv, d_v, plan.pack_v) + hw.brgemm_workspace_bound();
    const size_t budget = hw.brgemm_l2_budget();
    if (fixed_bytes >= budget) return qb;

    const size_t pv_row_bytes = can_use_dst_as_pv_accumulator(out)
            ? 0
            : scratch_row_ld(d_v, sizeof(float)) * sizeof(float);
    const size_t bytes_per_q
            = (score_row_bytes + d_qk * dt_size + d_v * out.data_type_size()
                      + pv_row_bytes)
            * plan.heads_per_item;
    const dim_t rows_that_fit = (budget - fixed_bytes) / bytes_per_q;
    const dim_t cap = rows_that_fit >= seq_q
            ? seq_q
            : utils::rnd_dn(rows_that_fit, q_block_step);
    const dim_t groups
            = desc.batch() * desc.num_q_heads() / plan.heads_per_item;
    const auto peak_rows = [&](dim_t q_block) {
        return peak_query_work(groups, seq_q, q_block, hw.is_amx, hw.nthr).rows;
    };
    // If the current block fits the L2 budget, try a larger block that
    // also fits to reduce K/V packing passes. Keep the current block if
    // the larger one would use fewer workers or increase the busiest
    // worker's estimated compute rows.
    if (rows_that_fit >= qb) {
        // Keep the current block if neither K nor V is packed per tile:
        // growing it would not save any packing work.
        if (plan.kv_packing != kv_packing_t::per_tile
                || !(plan.kv_blocking.pack_k || plan.pack_v))
            return qb;
        if (cap <= qb) return qb;
        const dim_t blocks = utils::div_up(seq_q, cap);
        if (blocks >= n_blocks) return qb;

        // Use the fewest traversals that fit; balance their query rows.
        const dim_t candidate = blocks == 1
                ? seq_q
                : utils::rnd_up(utils::div_up(seq_q, blocks), q_block_step);
        if (groups * blocks < nstl::min<dim_t>(hw.nthr, groups * n_blocks))
            return qb;
        return peak_rows(candidate) <= peak_rows(qb) ? candidate : qb;
    }
    // Shrinking must not add another K/V pass or increase peak worker rows.
    if (cap < utils::div_up(seq_q, n_blocks)) return qb;
    return peak_rows(cap) <= peak_rows(qb) ? cap : qb;
}

class schedule_plan_builder_t {
public:
    schedule_plan_builder_t(const sdpa_pd_t &pd,
            const sdpa_full_softmax_conf_t &conf, const blocking_hw_t &hw,
            data_type_t mm_dt, bool transpose_k, bool transpose_v,
            const sdpa_full_softmax_knobs_t &knobs)
        : pd_(pd)
        , conf_(conf)
        , hw_(hw)
        , mm_dt_(mm_dt)
        , knobs_(knobs)
        , score_row_bytes_(score_and_prob_row_bytes(conf, mm_dt))
        , nominal_kv_blocks_(choose_kv_blocking(
                  *pd.desc(), hw, mm_dt, transpose_k, conf.mm1_needs_vnni_b))
        , pack_v_(transpose_v || conf.mm2_needs_vnni_b) {}

    dim_t initial_q_block(dim_t heads_per_item) const {
        return choose_q_block(*pd_.desc(), hw_,
                static_cast<size_t>(conf_.ld_scores) * sizeof(float),
                heads_per_item);
    }

    dim_t q_block_step() const { return hw_.q_block_step(); }

    dim_t full_key_blocks() const {
        return pd_.desc()->keys()
                / nstl::max(nominal_kv_blocks_.mm1_n_block,
                        nominal_kv_blocks_.mm2_k_block);
    }

    dim_t heads_per_group() const {
        return pd_.desc()->num_q_heads() / pd_.desc()->num_kv_heads();
    }

    schedule_plan_t make_fused_plan(schedule_t schedule, dim_t heads_per_item,
            dim_t initial_q_block) const {
        const auto &desc = *pd_.desc();
        const dim_t seq_q = desc.queries();
        const int nthr = hw_.nthr;
        const auto packing = knobs_.kv_packing == kv_packing_t::any
                ? choose_kv_packing(desc, nthr, schedule, initial_q_block,
                          nominal_kv_blocks_.pack_k || pack_v_)
                : knobs_.kv_packing;

        schedule_plan_t plan {schedule, heads_per_item, initial_q_block,
                nominal_kv_blocks_, pack_v_, packing, 0, 0};
        plan.q_block = fit_fused_q_block_to_l2(desc, hw_, q_block_step(),
                score_row_bytes_, mm_dt_, memory_desc_wrapper(pd_.dst_md()),
                plan);
        plan = fit_execution_blocks(plan);

        const dim_t groups = desc.batch() * desc.num_q_heads() / heads_per_item;
        if (hw_.is_amx && schedule == schedule_t::per_head) {
            const dim_t q_blocks = utils::div_up(seq_q, plan.q_block);
            const dim_t max_q_blocks = nthr / groups;
            // Try a smaller query block to give idle workers a tile.
            if (groups * q_blocks > 1 && q_blocks < max_q_blocks) {
                const dim_t candidate
                        = utils::rnd_dn((seq_q - 1) / q_blocks, q_block_step());
                // Reject the smaller block if it creates more work items than threads.
                if (candidate >= utils::div_up(seq_q, max_q_blocks))
                    plan.q_block = candidate;
            }
        }

        // Balance the chosen tiles without adding another K/V pass.
        const dim_t q_blocks = utils::div_up(seq_q, plan.q_block);
        if (q_blocks > 1) {
            const dim_t candidate = utils::rnd_up(
                    utils::div_up(seq_q, q_blocks), q_block_step());
            if (candidate < plan.q_block
                    && utils::div_up(seq_q, candidate) == q_blocks) {
                const auto work = [&](dim_t qb) {
                    return peak_query_work(groups, seq_q, qb, hw_.is_amx, nthr)
                            .rows;
                };
                const dim_t candidate_rows = work(candidate);
                const dim_t current_rows = work(plan.q_block);
                if (candidate_rows < current_rows
                        || (candidate_rows == current_rows
                                && mask_fits_after_shrink(plan, candidate)))
                    plan.q_block = candidate;
            }
        }
        return plan;
    }

    schedule_plan_t make_split_kv_plan(dim_t q_block, dim_t requested) const {
        // Count chunks with the nominal blocks, before capping execution blocks.
        const auto chunks = choose_split_kv_chunks(*pd_.desc(), hw_.nthr,
                nominal_kv_blocks_, q_block, requested, full_key_blocks());
        const auto packing = knobs_.kv_packing == kv_packing_t::any
                ? kv_packing_t::per_tile
                : knobs_.kv_packing;
        return fit_execution_blocks({schedule_t::split_kv, heads_per_group(),
                q_block, nominal_kv_blocks_, pack_v_, packing, chunks.mm1,
                chunks.mm2});
    }

private:
    static size_t score_and_prob_row_bytes(
            const sdpa_full_softmax_conf_t &conf, data_type_t mm_dt) {
        const size_t prob_row_bytes = has_separate_prob_buffer(mm_dt)
                ? static_cast<size_t>(conf.ld_prob)
                        * types::data_type_size(mm_dt)
                : 0;
        return static_cast<size_t>(conf.ld_scores) * sizeof(float)
                + prob_row_bytes;
    }

    bool mask_fits_after_shrink(
            const schedule_plan_t &plan, dim_t candidate) const {
        const bool mask_in_mm1
                = pd_.with_buffer_mask() || conf_.mm1_select_postop;
        if (!mask_in_mm1 && !pd_.with_select_mask()) return false;

        const auto &desc = *pd_.desc();
        const memory_desc_wrapper mask(desc.attn_mask_md());
        const size_t dt_size = types::data_type_size(mm_dt_);
        // Standalone Select visits one head at a time, after QK.
        const dim_t heads = mask_in_mm1 ? plan.heads_per_item : 1;
        const size_t scores_per_row = conf_.ld_scores * sizeof(float);
        size_t fixed_bytes = 0;
        size_t bytes_per_row = heads * scores_per_row;
        if (mask_in_mm1) {
            const bool packed_ahead = plan.kv_blocking.pack_k
                    && plan.kv_packing == kv_packing_t::ahead;
            fixed_bytes = packed_ahead
                    ? packed_b_bytes(desc.head_size(), desc.keys(), mm_dt_)
                    : static_cast<size_t>(desc.head_size()) * desc.keys()
                            * dt_size;
            fixed_bytes += hw_.brgemm_workspace_bound();
            bytes_per_row += heads * desc.head_size() * dt_size;
        }
        const size_t mask_bytes_per_row
                = static_cast<size_t>(nstl::min(
                          heads, mask.dims()[sdpa_pd_t::mask_h_index]))
                * mask.dims()[sdpa_pd_t::mask_k_index] * mask.data_type_size();
        const auto phase_bytes = [&](dim_t rows) {
            return fixed_bytes + rows * bytes_per_row
                    + nstl::min(rows, mask.dims()[sdpa_pd_t::mask_q_index])
                    * mask_bytes_per_row;
        };
        const size_t budget = hw_.brgemm_l2_budget();
        // Only shrink for mask pressure when the original tile fits without it.
        return fixed_bytes + plan.q_block * bytes_per_row <= budget
                && phase_bytes(plan.q_block) > budget
                && phase_bytes(candidate) <= budget;
    }

    schedule_plan_t fit_execution_blocks(schedule_plan_t plan) const {
        const auto &desc = *pd_.desc();
        auto &blocks = plan.kv_blocking;
        blocks.mm2_k_block = nstl::min(desc.keys(), blocks.mm2_k_block);

        const dim_t m = can_stack_heads(desc, knobs_.allow_stack_heads,
                                plan.heads_per_item, conf_)
                ? plan.heads_per_item
                : plan.q_block;
        fit_brgemm_blocks_to_l2(desc, hw_, mm_dt_, m, plan.pack_v, blocks);
        return plan;
    }

    const sdpa_pd_t &pd_;
    const sdpa_full_softmax_conf_t &conf_;
    const blocking_hw_t &hw_;
    const data_type_t mm_dt_;
    const sdpa_full_softmax_knobs_t &knobs_;
    const size_t score_row_bytes_;
    const kv_blocking_t nominal_kv_blocks_;
    const bool pack_v_;
};

schedule_plan_t choose_schedule(const sdpa_pd_t &pd,
        const sdpa_full_softmax_conf_t &conf, const blocking_hw_t &hw,
        data_type_t mm_dt, bool transpose_k, bool transpose_v,
        const sdpa_full_softmax_knobs_t &knobs) {
    const schedule_plan_builder_t builder(
            pd, conf, hw, mm_dt, transpose_k, transpose_v, knobs);
    const auto &desc = *pd.desc();
    const dim_t seq_q = desc.queries();
    const int nthr = hw.nthr;
    const dim_t full_key_blocks = builder.full_key_blocks();
    const dim_t requested_chunks = knobs.split_kv_chunks;
    const dim_t heads_per_group = builder.heads_per_group();

    // An explicit schedule bypasses the automatic decode and prefill rules.
    if (knobs.schedule != schedule_t::any) {
        const dim_t heads_per_item
                = knobs.schedule == schedule_t::per_head ? 1 : heads_per_group;
        const dim_t q_block = builder.initial_q_block(heads_per_item);
        if (knobs.schedule == schedule_t::split_kv)
            return builder.make_split_kv_plan(q_block, requested_chunks);
        return builder.make_fused_plan(knobs.schedule, heads_per_item, q_block);
    }

    if (seq_q == 1) {
        // Decode has one work item per (batch, KV head) before splitting.
        // Split along keys if those items leave threads idle.
        const dim_t kv_heads_total = desc.batch() * desc.num_kv_heads();
        if (kv_heads_total < nthr && full_key_blocks > 1
                && requested_chunks != 1)
            return builder.make_split_kv_plan(1, requested_chunks);
        // Otherwise reuse K/V across query heads where they share a KV head.
        if (heads_per_group > 1)
            return builder.make_fused_plan(
                    schedule_t::kv_head_group, heads_per_group, 1);
        return builder.make_fused_plan(schedule_t::per_head, 1, 1);
    }

    // Prefill defaults to per-head scheduling. Consider splitting keys only
    // if the final fused Q blocks leave threads idle.
    const auto per_head = builder.make_fused_plan(
            schedule_t::per_head, 1, builder.initial_q_block(1));
    const dim_t per_head_tiles = desc.batch() * desc.num_q_heads()
            * utils::div_up(seq_q, per_head.q_block);
    if (per_head_tiles >= nthr || full_key_blocks <= 1 || requested_chunks == 1)
        return per_head;

    // Key splitting does not parallelize softmax. Keep at least as many
    // Q blocks per head as the fused plan.
    dim_t grouped_q_block = nstl::min(
            per_head.q_block, max_q_block(desc, hw, heads_per_group));

    dim_t auto_chunks = prefill_split_chunks(
            desc, mm_dt, hw, grouped_q_block, full_key_blocks);

    // Merge a short Q tail to enable split-KV or avoid a second K/V pass.
    // If both Q blocks already split along keys, use at least twice as
    // many key chunks after merging to avoid losing parallel tasks.
    const dim_t query_tail = seq_q - grouped_q_block;
    const bool merge_amx_tail = hw.is_amx && requested_chunks == 0
            && query_tail <= builder.q_block_step() / 2;
    if ((auto_chunks == 0 || merge_amx_tail) && seq_q == per_head.q_block
            && query_tail > 0 && query_tail < builder.q_block_step()) {
        const dim_t merged_chunks
                = prefill_split_chunks(desc, mm_dt, hw, seq_q, full_key_blocks);
        if (merged_chunks >= 2 * auto_chunks) {
            grouped_q_block = seq_q;
            auto_chunks = merged_chunks;
        }
    }
    // If neither grouped tiling supports a useful key split, stay per-head.
    if (auto_chunks == 0) return per_head;
    // The chunk override changes the count, not automatic eligibility.
    return builder.make_split_kv_plan(grouped_q_block,
            requested_chunks == 0 ? auto_chunks : requested_chunks);
}

void resolve_brgemm_layout(const sdpa_pd_t &pd, bool allow_stack_heads,
        sdpa_full_softmax_conf_t &conf) {
    constexpr int ndims = sdpa_pd_t::ndims;
    constexpr int row_dim = ndims - 2;
    constexpr int head_dim = sdpa_pd_t::mask_h_index;
    constexpr dim_t b_panel_n = b_packer_t::panel_n;
    const auto &desc = *pd.desc();
    const memory_desc_wrapper out_mdw(pd.dst_md());
    const auto &out_strides = out_mdw.strides();
    const bool mm2_needs_merge = conf.schedule == schedule_t::split_kv
            && conf.split_kv.mm2_chunks > 1;
    const auto out_dt = out_mdw.data_type();
    // Direct f32 stores and final-block conversion require unit stride along
    // the value axis and no partial-result merge.
    if (mm2_needs_merge) {
        conf.mm2_output = mm2_output_t::merge_partials;
    } else if (can_use_dst_as_pv_accumulator(out_mdw)) {
        conf.mm2_output = mm2_output_t::direct_f32;
    } else if (out_strides[ndims - 1] == 1
            && utils::one_of(out_dt, data_type::bf16, data_type::f16)) {
        conf.mm2_output = mm2_output_t::convert_on_last_k_block;
    } else {
        conf.mm2_output = mm2_output_t::scratch_then_store;
    }
    const dim_t hs_v = desc.values();
    conf.ld_pv = scratch_row_ld(hs_v, sizeof(float));

    conf.stack_heads = can_stack_heads(
            desc, allow_stack_heads, conf.query_heads_per_item, conf);
    const int m_axis = conf.stack_heads ? head_dim : row_dim;
    conf.m_block = conf.stack_heads ? conf.query_heads_per_item : conf.q_block;
    conf.mm1_lda = memory_desc_wrapper(desc.qry_md()).strides()[m_axis];
    conf.out_ld = out_strides[m_axis];
    conf.mm2_ldc = conf.mm2_output == mm2_output_t::direct_f32 ? conf.out_ld
                                                               : conf.ld_pv;

    // Packed B operands use a panel's leading dimension. In-place operands
    // use the physical row stride from the tensor descriptor.
    conf.ldk = conf.pack_k
            ? b_panel_n
            : memory_desc_wrapper(desc.key_md()).strides()[row_dim];
    conf.ldv = conf.pack_v
            ? b_panel_n
            : memory_desc_wrapper(desc.val_md()).strides()[row_dim];
    // BRGEMM requires ldb >= hs_v. With one key, V's row stride is unused.
    if (!conf.pack_v && desc.keys() == 1) conf.ldv = nstl::max(conf.ldv, hs_v);
    conf.v_block = conf.pack_v ? nstl::min<dim_t>(hs_v, b_panel_n) : hs_v;
    conf.v_tail = hs_v % conf.v_block;
}

tensor_copy_desc_t make_b_copy_desc(size_t scratch_offset, dim_t rows,
        dim_t cols, data_type_t mm_dt, dim_t num_head_kv, bool needs_vnni) {
    tensor_copy_desc_t copy_desc;
    copy_desc.scratch_offset = scratch_offset;
    copy_desc.padded_k = b_packer_t::packed_k(rows, mm_dt);
    copy_desc.vnni_factor = needs_vnni ? data_type_vnni_granularity(mm_dt) : 1;
    copy_desc.head_stride = packed_b_bytes(rows, cols, mm_dt);
    copy_desc.batch_stride
            = static_cast<size_t>(num_head_kv) * copy_desc.head_stride;
    return copy_desc;
}

inline size_t align64(size_t n) {
    return (n + 63) & ~static_cast<size_t>(63);
}

size_t add_shared_buffer(size_t bytes, size_t &shared_offset) {
    const size_t offset = align64(shared_offset);
    shared_offset = offset + bytes;
    return offset;
}

void layout_scratch(const sdpa_desc_t &desc, data_type_t mm_dt,
        size_t max_brg_wsp, sdpa_full_softmax_conf_t &conf) {
    const bool split_kv = conf.schedule == schedule_t::split_kv;
    const size_t mm_dt_size = types::data_type_size(mm_dt);
    sdpa_full_softmax_thread_scratch_t ts;
    ts.has_prob = has_separate_prob_buffer(mm_dt);
    // Fused schedules keep score, P and pv tiles for each head of the work
    // item in its thread's scratch. split_kv keeps these tiles in shared
    // buffers instead.
    const size_t item_q_rows = split_kv
            ? 0
            : static_cast<size_t>(conf.query_heads_per_item) * conf.q_block;
    conf.brg_wsp_bytes = align64(max_brg_wsp);
    const size_t scores_bytes
            = align64(item_q_rows * conf.ld_scores * sizeof(float));
    const size_t pv_bytes = conf.mm2_output == mm2_output_t::direct_f32
            ? 0
            : align64(item_q_rows * conf.ld_pv * sizeof(float));
    const size_t prob_bytes = ts.has_prob
            ? align64(item_q_rows * conf.ld_prob * mm_dt_size)
            : 0;
    ts.pv = scores_bytes;
    ts.prob = ts.pv + pv_bytes;
    ts.brg_wsp = ts.prob + prob_bytes;
    ts.size = ts.brg_wsp + conf.brg_wsp_bytes;

    const dim_t batch = desc.batch();
    const dim_t num_head_kv = desc.num_kv_heads();
    const dim_t seq_kv = desc.keys();
    const dim_t hs_qk = desc.head_size();
    const dim_t hs_v = desc.values();
    size_t shared_offset = 0;
    if (conf.kv_packing == kv_packing_t::per_tile) {
        // A K tile is one mm1 N block (at most one panel); a V tile is one mm2
        // K block across all of hs_v.
        if (conf.pack_k) {
            conf.k_tile_desc
                    = make_b_copy_desc(ts.size, hs_qk, conf.mm1_n_block, mm_dt,
                            num_head_kv, conf.mm1_needs_vnni_b);
            ts.size += align64(conf.k_tile_desc->head_stride);
        }
        if (conf.pack_v) {
            conf.v_tile_desc = make_b_copy_desc(ts.size, conf.mm2_k_block, hs_v,
                    mm_dt, num_head_kv, conf.mm2_needs_vnni_b);
            ts.size += align64(conf.v_tile_desc->head_stride);
        }
    } else {
        // Whole packed tensors are placed consecutively in shared scratch.
        if (conf.pack_k) {
            conf.k_copy_desc = make_b_copy_desc(shared_offset, hs_qk, seq_kv,
                    mm_dt, num_head_kv, conf.mm1_needs_vnni_b);
            shared_offset += static_cast<size_t>(batch)
                    * conf.k_copy_desc->batch_stride;
        }
        if (conf.pack_v) {
            conf.v_copy_desc = make_b_copy_desc(shared_offset, seq_kv, hs_v,
                    mm_dt, num_head_kv, conf.mm2_needs_vnni_b);
            shared_offset += static_cast<size_t>(batch)
                    * conf.v_copy_desc->batch_stride;
        }
    }
    if (split_kv) {
        auto &sk = conf.split_kv;
        const size_t rows = static_cast<size_t>(batch) * desc.num_q_heads()
                * desc.queries();
        sk.scores = add_shared_buffer(
                rows * conf.ld_scores * sizeof(float), shared_offset);
        sk.prob = ts.has_prob
                ? add_shared_buffer(
                          rows * conf.ld_prob * mm_dt_size, shared_offset)
                : sk.scores;
        if (conf.mm2_output != mm2_output_t::direct_f32)
            sk.partials = add_shared_buffer(
                    sk.mm2_chunks * rows * conf.ld_pv * sizeof(float),
                    shared_offset);
    }
    conf.thread_scratch = ts;
    conf.scratch_per_thread = ts.size;
    conf.shared_scratch_bytes = shared_offset;
}

struct mask_footprint_t {
    size_t bytes;
    size_t cache_bytes_bound;
};

mask_footprint_t mask_region_footprint(const memory_desc_wrapper &mask,
        dim_t heads, dim_t queries, dim_t keys) {
    const auto dim = [&](int axis, dim_t extent) {
        return std::make_pair(mask.strides()[axis] * mask.data_type_size(),
                nstl::min(extent, mask.dims()[axis]));
    };
    // One batch entry. Count broadcast dimensions once, and work from the
    // innermost physical axis outwards to bound the cache lines.
    std::array<std::pair<size_t, dim_t>, 3> axes {{
            dim(sdpa_pd_t::mask_h_index, heads),
            dim(sdpa_pd_t::mask_q_index, queries),
            dim(sdpa_pd_t::mask_k_index, keys),
    }};
    std::sort(axes.begin(), axes.end());
    constexpr size_t line = platform::get_cache_line_size();
    const auto max_lines = [=](size_t span) {
        // The data handle and the tile start need not be cache-line aligned.
        return utils::div_up(span + line - 1, line);
    };
    size_t bytes = mask.data_type_size();
    size_t span = bytes;
    size_t lines = max_lines(span);
    for (const auto &axis : axes) {
        const size_t extent = static_cast<size_t>(axis.second);
        bytes *= extent;
        span += (extent - 1) * axis.first;
        // Bound by either the full span or the sum over separate slices,
        // whichever counts fewer lines. A stride gap need not be read.
        lines = nstl::min(max_lines(span), lines * extent);
    }
    return {bytes, lines * line};
}

void print_mask_footprint(
        const sdpa_pd_t &pd, const sdpa_full_softmax_conf_t &conf) {
    const auto &desc = *pd.desc();
    const memory_desc_wrapper mask(desc.attn_mask_md());
    mask_footprint_t mm1_call {}, mm1_item {}, select_pass {};
    if (pd.with_buffer_mask() || conf.mm1_select_postop) {
        mm1_call = mask_region_footprint(mask,
                conf.stack_heads ? conf.query_heads_per_item : 1, conf.q_block,
                conf.mm1_n_block);

        dim_t chunk_keys = desc.keys();
        if (conf.schedule == schedule_t::split_kv) {
            chunk_keys = 0;
            for (dim_t c = 0; c < conf.split_kv.mm1_chunks; ++c) {
                const auto range = split_kv_partition::key_range(c,
                        conf.split_kv.mm1_chunks, conf.mm1_n_block,
                        desc.keys());
                chunk_keys = nstl::max(chunk_keys, range.second - range.first);
            }
        }
        mm1_item = mask_region_footprint(
                mask, conf.query_heads_per_item, conf.q_block, chunk_keys);
    } else if (pd.with_select_mask()) {
        select_pass = mask_region_footprint(mask, 1, conf.q_block, desc.keys());
    }

    verbose_printf(verbose_t::debuginfo,
            "sdpa_mask_footprint: mm1_call_bytes=%zu mm1_call_cache_bound=%zu "
            "mm1_item_bytes=%zu mm1_item_cache_bound=%zu "
            "select_pass_bytes=%zu select_pass_cache_bound=%zu\n",
            mm1_call.bytes, mm1_call.cache_bytes_bound, mm1_item.bytes,
            mm1_item.cache_bytes_bound, select_pass.bytes,
            select_pass.cache_bytes_bound);
}

} // namespace

sdpa_full_softmax_kernels_t::sdpa_full_softmax_kernels_t() = default;
sdpa_full_softmax_kernels_t::~sdpa_full_softmax_kernels_t() = default;

namespace sdpa_full_softmax {

status_t configure(const sdpa_pd_t &pd, const sdpa_full_softmax_knobs_t &knobs,
        sdpa_full_softmax_conf_t &conf) {
    conf = sdpa_full_softmax_conf_t();

    constexpr int ndims = sdpa_pd_t::ndims;
    const sdpa_desc_t &desc = *pd.desc();
    const dim_t seq_q = desc.queries();
    const dim_t seq_kv = desc.keys();
    const data_type_t mm_dt = mm_data_type(pd);
    const data_type_t out_dt = pd.dst_md()->data_type;

    if (!utils::one_of(mm_dt, data_type::f32, data_type::f16, data_type::bf16))
        return status::unimplemented;

    if (!utils::one_of(out_dt, data_type::f32, data_type::f16, data_type::bf16))
        return status::unimplemented;

    init_mm1_post_ops(pd, conf.mm1_post_ops);

    const bool mm1_transpose_k
            = memory_desc_wrapper(desc.key_md()).strides()[ndims - 1] != 1;
    const bool transpose_v
            = memory_desc_wrapper(desc.val_md()).strides()[ndims - 1] != 1;
    brgemm_props_t brgemm_props;
    CHECK(query_brgemm_props(
            mm_dt, mm1_transpose_k, transpose_v, brgemm_props));
    conf.mm1_needs_vnni_b = brgemm_props.k_needs_vnni;
    conf.mm2_needs_vnni_b = brgemm_props.v_needs_vnni;

    const unsigned l2_bytes = platform::get_per_core_cache_size(2);
    conf.nthr = dnnl_get_max_threads();
    const blocking_hw_t hw {conf.nthr, l2_bytes, brgemm_props.is_amx};

    init_score_and_prob_layout(pd, knobs, conf);
    const auto plan = choose_schedule(
            pd, conf, hw, mm_dt, mm1_transpose_k, transpose_v, knobs);

    conf.schedule = plan.schedule;
    conf.query_heads_per_item = plan.heads_per_item;
    conf.q_block = plan.q_block;
    conf.q_tail = seq_q % conf.q_block;
    conf.split_kv.mm1_chunks = plan.mm1_chunks;
    conf.split_kv.mm2_chunks = plan.mm2_chunks;

    const auto &kv_blocking = plan.kv_blocking;
    conf.pack_k_for_aliasing = kv_blocking.pack_k_for_aliasing;
    conf.pack_k = kv_blocking.pack_k;
    conf.pack_v = plan.pack_v;
    conf.kv_packing = plan.kv_packing;

    conf.mm1_n_block = kv_blocking.mm1_n_block;
    conf.mm1_n_tail = seq_kv % conf.mm1_n_block;
    conf.mm2_k_block = kv_blocking.mm2_k_block;
    conf.mm2_k_tail = seq_kv % conf.mm2_k_block;
    // >1 block -> mm2 accumulates across blocks: the first block uses a beta = 0
    // kernel (fresh C) and the rest beta = 1, so no destination pre-zeroing is
    // needed. A single block keeps the original fresh-C (beta = 0) path.
    conf.mm2_beta = conf.mm2_k_block < seq_kv ? 1.0f : 0.0f;

    resolve_brgemm_layout(pd, knobs.allow_stack_heads, conf);

    size_t max_wsp = 0;
    CHECK(build_brgemm_descs(pd, conf, conf.brgemm, max_wsp));
    assert(max_wsp <= static_cast<size_t>(hw.brgemm_workspace_bound()));

    layout_scratch(desc, mm_dt, max_wsp, conf);

    if (get_verbose(verbose_t::debuginfo) > 0) {
        verbose_printf(verbose_t::debuginfo,
                "sdpa_config: seq_q=%lld seq_kv=%lld hq=%lld hkv=%lld "
                "d_qk=%lld d_v=%lld dt_bytes=%lld q_block=%lld "
                "mm1_block=%lld mm2_block=%lld nthr=%d schedule=%d "
                "mm1_chunks=%lld mm2_chunks=%lld l2_per_core=%u "
                "fold_select=%d "
                "batch=%lld heads_per_item=%lld stack_heads=%d "
                "m_block=%lld q_tail=%lld mm1_tail=%lld mm2_tail=%lld "
                "requested_chunks=%lld kv_packing=%d pack_k=%d pack_v=%d "
                "mm2_output=%d scratch_per_thread=%zu shared_scratch=%zu\n",
                static_cast<long long>(seq_q), static_cast<long long>(seq_kv),
                static_cast<long long>(desc.num_q_heads()),
                static_cast<long long>(desc.num_kv_heads()),
                static_cast<long long>(desc.head_size()),
                static_cast<long long>(desc.values()),
                static_cast<long long>(types::data_type_size(mm_dt)),
                static_cast<long long>(conf.q_block),
                static_cast<long long>(conf.mm1_n_block),
                static_cast<long long>(conf.mm2_k_block), conf.nthr,
                static_cast<int>(conf.schedule),
                static_cast<long long>(conf.split_kv.mm1_chunks),
                static_cast<long long>(conf.split_kv.mm2_chunks), hw.l2_bytes,
                static_cast<int>(conf.mm1_select_postop),
                static_cast<long long>(desc.batch()),
                static_cast<long long>(conf.query_heads_per_item),
                static_cast<int>(conf.stack_heads),
                static_cast<long long>(conf.m_block),
                static_cast<long long>(conf.q_tail),
                static_cast<long long>(conf.mm1_n_tail),
                static_cast<long long>(conf.mm2_k_tail),
                static_cast<long long>(knobs.split_kv_chunks),
                static_cast<int>(conf.kv_packing),
                static_cast<int>(conf.pack_k), static_cast<int>(conf.pack_v),
                static_cast<int>(conf.mm2_output), conf.scratch_per_thread,
                conf.shared_scratch_bytes);
        print_mask_footprint(pd, conf);
    }

    return status::success;
}

status_t create_kernels(cpu_isa_t isa_for_ir, const sdpa_pd_t &pd,
        const sdpa_full_softmax_conf_t &conf, engine_t *engine,
        sdpa_full_softmax_kernels_t &kernels) {
    constexpr int ndims = sdpa_pd_t::ndims;
    constexpr int row_dim = ndims - 2;

    const sdpa_desc_t &desc = *pd.desc();
    const dim_t seq_kv = desc.keys();
    const dim_t hs_qk = desc.head_size();
    const dim_t hs_v = desc.values();
    const data_type_t mm_dt = mm_data_type(pd);
    const dims_t &k_strides = memory_desc_wrapper(desc.key_md()).strides();
    const dims_t &v_strides = memory_desc_wrapper(desc.val_md()).strides();

    // Packers for B = [rows x cols] with the given source strides. Packing ahead
    // packs the whole tensor; packing per tile packs one full block of the
    // tiled axis ([0]) or its tail ([1]).
    auto init_packers
            = [&](std::unique_ptr<b_packer_t>(&packers)[2],
                      const dim_t(&rows)[2], const dim_t(&cols)[2],
                      dim_t row_stride, dim_t col_stride) -> status_t {
        for (int i = 0; i < 2; ++i) {
            if (!rows[i] || !cols[i]) continue;
            packers[i].reset(new b_packer_t());
            CHECK(packers[i]->init(
                    rows[i], cols[i], row_stride, col_stride, mm_dt));
        }
        return status::success;
    };
    const bool per_tile = conf.kv_packing == kv_packing_t::per_tile;
    if (conf.pack_k) {
        const dim_t rows[2] = {hs_qk, hs_qk};
        const dim_t cols[2] = {per_tile ? conf.mm1_n_block : seq_kv,
                per_tile ? conf.mm1_n_tail : 0};
        CHECK(init_packers(kernels.k_packers, rows, cols, k_strides[row_dim],
                k_strides[ndims - 1]));
    }
    if (conf.pack_v) {
        const dim_t rows[2] = {per_tile ? conf.mm2_k_block : seq_kv,
                per_tile ? conf.mm2_k_tail : 0};
        const dim_t cols[2] = {hs_v, hs_v};
        CHECK(init_packers(kernels.v_packers, rows, cols, v_strides[row_dim],
                v_strides[ndims - 1]));
    }
    if (conf.mm2_output == mm2_output_t::merge_partials) {
        kernels.split_kv_acc.reset(new cpu_accumulator_1d_t<data_type::f32>());
        CHECK(kernels.split_kv_acc->create_kernel());
    }

    const auto &descs = conf.brgemm.descs;
    const int num_descs = static_cast<int>(descs->refs_size());
    kernels.brgemm_kernels.resize(num_descs);
    kernels.brgemm_palettes.resize(num_descs);
    for (int idx = 0; idx < num_descs; ++idx) {
        // The descriptor container may have unused entries after growing.
        const auto *brg = (*descs)[idx];
        if (!brg) continue;
        CHECK(kernels.brgemm_kernels.insert(idx, brg));
        if (brg->is_tmm) kernels.brgemm_palettes.insert(idx, brg);
    }

    // Reuse the vectorized jit softmax kernel for the max/exp/normalize over
    // the seq_kv axis. For xf16 mm2, keep the src f32 and write the normalized
    // result directly in mm_dt, avoiding a separate conversion pass. The
    // kernel is per-row, so the same instance serves the query-tail block too.
    {
        memory_desc_t sm_src_md, sm_dst_md;
        dims_t sm_dims = {conf.q_block, seq_kv};
        CHECK(memory_desc_init_by_tag(
                sm_src_md, 2, sm_dims, data_type::f32, format_tag::ab));
        CHECK(memory_desc_init_by_tag(
                sm_dst_md, 2, sm_dims, mm_dt, format_tag::ab));
        softmax_desc_t sd {};
        sd.primitive_kind = primitive_kind::softmax;
        sd.prop_kind = prop_kind::forward_inference;
        // inf_as_zero: a fully-masked row (all -inf) must produce an
        // all-zero row instead of NaN. The jit softmax kernel implements
        // this natively for the softmax_accurate_inf_as_zero alg.
        sd.alg_kind = desc.softmax_alg == alg_kind::softmax_accurate_inf_as_zero
                ? alg_kind::softmax_accurate_inf_as_zero
                : alg_kind::softmax_accurate;
        sd.src_desc = sm_src_md;
        sd.dst_desc = sm_dst_md;
        sd.softmax_axis = 1;

        primitive_attr_t attr;
        primitive_desc_iterator_t it(engine,
                reinterpret_cast<const op_desc_t *>(&sd), &attr, nullptr);
        VCONDCHECK(primitive, create, dispatch, sdpa, it.is_initialized(),
                status::unimplemented, VERBOSE_PRIMITIVE_CREATION_FAIL,
                "softmax");
        // Walk the dispatched impls (order-independent) for the jit softmax pd;
        // its kernel is extracted below and called directly per row.
        jit_uni_softmax_fwd_t::pd_t *jit_pd = nullptr;
        while (++it != it.end()) {
            if (auto *p = dynamic_cast<jit_uni_softmax_fwd_t::pd_t *>(
                        (*it).get())) {
                kernels.softmax_pd = *it;
                jit_pd = p;
                break;
            }
        }
        VCONDCHECK(primitive, create, dispatch, sdpa, jit_pd != nullptr,
                status::unimplemented, VERBOSE_PRIMITIVE_CREATION_FAIL,
                "softmax");
        softmax_impl::jit_softmax_kernel_base_t *k
                = softmax_impl::jit_softmax_kernel_base_t::create(jit_pd,
                        jit_pd->isa_, jit_pd->axis_is_plain_and_strided_);
        if (!k) return status::unimplemented;
        status_t st = k->create_kernel();
        if (st != status::success) {
            delete k;
            return st;
        }
        kernels.softmax_kernel.reset(k);
    }

    // Build the standalone select-mask pre-pass kernel when a select mask is
    // present and is not already folded into mm1. Polarity, the seq_kv width,
    // and the score/condition row strides are baked in; the row count is a
    // runtime argument, so one instance serves both the full and query-tail
    // tiles. The condition is dense along seq_kv (cond_col == 1) because the
    // pd requires the key axis to be full and plain.
    if (pd.with_select_mask() && !conf.mm1_select_postop) {
        const memory_desc_wrapper cond_mdw(desc.attn_mask_md());
        const dim_t cond_row = cond_mdw.dims()[sdpa_pd_t::mask_q_index] == 1
                ? 0
                : cond_mdw.strides()[sdpa_pd_t::mask_q_index];
        std::shared_ptr<jit_generator_t> k(
                sdpa_full_softmax_select_ir::create_select_ir_kernel(isa_for_ir,
                        /*wseq_kv=*/seq_kv,
                        /*invert_select=*/desc.invert_select,
                        /*scores_row_stride=*/conf.ld_scores,
                        /*cond_row_stride=*/cond_row));
        CHECK(k->create_kernel());
        kernels.select_kernel = std::move(k);
    }

    return status::success;
}

namespace {

// Inputs of one execute() call, shared by all of its tasks.
struct exec_state_t {
    exec_state_t(const sdpa_pd_t &pd, const sdpa_full_softmax_conf_t &conf,
            const sdpa_full_softmax_kernels_t &kernels,
            const sdpa_full_softmax_run_args_t &args)
        : pd(pd)
        , desc(*pd.desc())
        , conf(conf)
        , kernels(kernels)
        , args(args)
        , out_d(pd.dst_md())
        , mm_dt(mm_data_type(pd))
        , mm_dt_sz(types::data_type_size(mm_dt))
        , scratch(static_cast<char *>(args.scratch))
        , shared_area_offset(conf.scratch_per_thread * conf.nthr)
        , k_td(args.k, desc.key_md(), conf.k_copy_desc, scratch,
                  shared_area_offset)
        , v_td(args.v, desc.val_md(), conf.v_copy_desc, scratch,
                  shared_area_offset) {}

    char *thread_scratch(int tid) const {
        return scratch + tid * conf.scratch_per_thread;
    }
    char *shared_area() const { return scratch + shared_area_offset; }

    // GQA group size: query heads per KV head (>= 1).
    dim_t group_head() const {
        return desc.num_q_heads() / desc.num_kv_heads();
    }

    // Query rows of a query head from query q0.
    const char *q(dim_t batch_idx, dim_t head, dim_t q0) const {
        return get_arg_ptr(args.q, desc.qry_md(), batch_idx, head, q0);
    }
    // Output rows of a query head from query q0.
    char *out(dim_t batch_idx, dim_t head, dim_t q0) const {
        return get_arg_ptr(args.out, out_d, batch_idx, head, q0);
    }
    const char *mask(dim_t batch_idx, dim_t head, dim_t q0) const {
        return get_arg_ptr(
                args.mask_data, desc.attn_mask_md(), batch_idx, head, q0);
    }
    // Select condition rows of a query head from query q0, or null without a
    // select.
    const uint8_t *cond(dim_t batch_idx, dim_t head, dim_t q0) const {
        if (!pd.with_select_mask()) return nullptr;
        return reinterpret_cast<const uint8_t *>(mask(batch_idx, head, q0));
    }

    void append_mm1_rhs(std::vector<const void *> &rhs, dim_t batch_idx,
            dim_t head, dim_t q0, const uint8_t *cond) const {
        // Match the BRGEMM post-op order. The injector supplies the key
        // column offset relative to the full score tile.
        if (pd.with_attn_scale()) rhs.push_back(&args.scale);
        if (pd.with_buffer_mask()) rhs.push_back(mask(batch_idx, head, q0));
        if (conf.mm1_select_postop) {
            rhs.push_back(&args.fill);
            rhs.push_back(cond);
        }
    }

    const sdpa_pd_t &pd;
    const sdpa_desc_t &desc;
    const sdpa_full_softmax_conf_t &conf;
    const sdpa_full_softmax_kernels_t &kernels;
    const sdpa_full_softmax_run_args_t &args;
    const memory_desc_wrapper out_d;
    const data_type_t mm_dt;
    const size_t mm_dt_sz;
    char *const scratch;
    const size_t shared_area_offset;
    const b_tensor_desc_t k_td, v_td;
};

// When packing ahead, materialise mm1's B (K as a dense [hs_qk, seq_kv]
// matrix; the brgemm ukernel has no transposed-B mode) and mm2's B (V) once
// per (batch, kv_head) into the shared area.
void pack_kv_ahead(const exec_state_t &st) {
    const dim_t num_head_kv = st.desc.num_kv_heads();
    const bool pack_k = st.k_td.copy_desc;
    const bool pack_v = st.v_td.copy_desc;
    if (!pack_k && !pack_v) return;

    auto chunk_rows_of = [&](const b_packer_t &p) {
        // Rows per fine-grained task: about 128 (an untuned target), rounded up to
        // the packer's K step.
        constexpr dim_t target_chunk_rows = 128;
        return utils::rnd_up(target_chunk_rows, p.k_step());
    };
    const dim_t k_chunk_rows
            = pack_k ? chunk_rows_of(*st.kernels.k_packers[0]) : 0;
    const dim_t v_chunk_rows
            = pack_v ? chunk_rows_of(*st.kernels.v_packers[0]) : 0;

    const dim_t batch_head_count = st.desc.batch() * num_head_kv;
    const dim_t coarse_work = batch_head_count * (pack_k + pack_v);
    const bool fine_grained = coarse_work < st.conf.nthr;

    constexpr dim_t packer_panel_n = b_packer_t::panel_n;
    const dim_t k_n_panels
            = fine_grained ? utils::div_up(st.desc.keys(), packer_panel_n) : 1;
    const dim_t k_k_chunks = fine_grained && pack_k
            ? utils::div_up(st.desc.head_size(), k_chunk_rows)
            : 1;
    const dim_t v_n_panels = fine_grained
            ? utils::div_up(st.desc.values(), packer_panel_n)
            : 1;
    const dim_t v_k_chunks = fine_grained && pack_v
            ? utils::div_up(st.desc.keys(), v_chunk_rows)
            : 1;
    const dim_t k_work
            = pack_k ? batch_head_count * k_n_panels * k_k_chunks : 0;
    const dim_t v_work
            = pack_v ? batch_head_count * v_n_panels * v_k_chunks : 0;
    const dim_t work = k_work + v_work;

    // Keep whole-head tasks unless they cannot fill the team.
    parallel_nd_ext(st.conf.nthr, work, [&](int, int, dim_t task) {
        const bool is_k = task < k_work;
        const dim_t operand_task = is_k ? task : task - k_work;
        const dim_t n_panels = is_k ? k_n_panels : v_n_panels;
        const dim_t k_chunks = is_k ? k_k_chunks : v_k_chunks;
        const dim_t head_idx = operand_task / (k_chunks * n_panels);

        const auto &td = is_k ? st.k_td : st.v_td;
        const auto &packer
                = is_k ? *st.kernels.k_packers[0] : *st.kernels.v_packers[0];

        const dim_t batch_idx = head_idx / num_head_kv;
        const dim_t kv_head_idx = head_idx % num_head_kv;
        const char *src = get_arg_ptr(td.buffer, td.md, batch_idx, kv_head_idx);
        char *dst = get_copy_ptr(td, batch_idx, kv_head_idx);

        if (!fine_grained) {
            packer.execute(src, dst);
            return;
        }

        const dim_t n_panel_idx = operand_task / k_chunks % n_panels;
        const dim_t k_chunk_idx = operand_task % k_chunks;

        const dim_t n0 = n_panel_idx * packer_panel_n;
        const dim_t chunk_rows = is_k ? k_chunk_rows : v_chunk_rows;
        const dim_t k0 = k_chunk_idx * chunk_rows;

        const dim_t k_dim_size = is_k ? st.desc.head_size() : st.desc.keys();
        const dim_t k1 = nstl::min(k0 + chunk_rows, k_dim_size);
        packer.execute_panel_range(src, dst, n0, k0, k1);
    });
}

// Score, P or f32 mm2-result tiles of the query heads of a work item: query
// head h of the item uses the tile at base + h * head_stride bytes.
struct item_tiles_t {
    char *base;
    size_t head_stride;

    char *of(dim_t h) const { return base + h * head_stride; }
    float *f32(dim_t h) const { return reinterpret_cast<float *>(of(h)); }
};

// Full-axis softmax: scores[n_rows, seq_kv] -> P[n_rows, seq_kv], normalized
// over all keys independently for each query row. The jit softmax kernel does
// the max/exp/normalize; for xf16 it writes the normalized result directly to
// P while using scores for its f32 interim. A select not folded into mm1 is
// applied in an IR pre-pass first; its condition is dense along seq_kv, and
// both polarities and the broadcast-over-rows case are baked in at build time.
void softmax_rows(const exec_state_t &st, float *scores, char *prob,
        const uint8_t *cond, dim_t n_rows) {
    const auto &conf = st.conf;
    if (cond && !conf.mm1_select_postop) {
        sdpa_full_softmax_select_ir::select_row_args_t sa;
        sa.scores = scores;
        sa.cond = cond;
        sa.fill = &st.args.fill;
        sa.n_rows = n_rows;
        (*st.kernels.select_kernel)(&sa);
    }
    const bool is_f32 = st.mm_dt == data_type::f32;
    for (dim_t i = 0; i < n_rows; ++i) {
        float *srow = scores + i * conf.ld_scores;
        void *prob_row = prob + i * conf.ld_prob * st.mm_dt_sz;
        softmax_impl::jit_softmax_kernel_base_t::call_params_t sp;
        sp.src = srow;
        sp.dst = prob_row;
        sp.diff_dst = nullptr;
        sp.interim = is_f32 ? nullptr : srow;
        sp.src_scales = nullptr;
        sp.dst_scales = nullptr;
        sp.process_n_elems = static_cast<size_t>(st.desc.keys());
        sp.dst_orig = prob_row;
        sp.post_ops_binary_rhs_arg_vec = nullptr;
        (*st.kernels.softmax_kernel)(&sp);
    }
}

// State of one thread of a parallel region, shared by all of the thread's
// work items: its scratch, the pointer vectors (allocated once), and the AMX
// palette currently loaded. Configured AMX tiles are released on destruction,
// i.e. once per thread at the end of the region.
class thread_state_t {
public:
    thread_state_t(const exec_state_t &st, int tid)
        : scratch(st.thread_scratch(tid))
        , brg_wsp(st.conf.brg_wsp_bytes > 0
                          ? scratch + st.conf.thread_scratch.brg_wsp
                          : nullptr) {
        heads.reserve(st.conf.query_heads_per_item);
        // Upper bound: one rhs per mm1 post-op, plus fill and condition.
        rhs.reserve(st.conf.query_heads_per_item
                * (st.conf.mm1_post_ops.size() + 2));
    }

    ~thread_state_t() {
        if (used_amx) amx_tile_release();
    }

    DNNL_DISALLOW_COPY_AND_ASSIGN(thread_state_t);

    struct head_ptrs_t {
        const char *q;
        char *out;
        const uint8_t *cond;
    };

    char *const scratch;
    void *const brg_wsp;
    std::vector<head_ptrs_t> heads;
    std::vector<const void *> rhs;
    int prev_brg_idx = -1;
    bool used_amx = false;
};

// One work item: query block q_block_idx of the query_heads_per_item
// consecutive query heads starting at item_head_idx * query_heads_per_item,
// which share one KV head. Its operations take a key range and the tiles to
// use, so a work item serves both a whole fused computation in per-thread
// tiles and one split_kv chunk in shared tiles. It uses the thread's
// thread_state_t for its pointers and the AMX tile configuration.
class work_item_t {
public:
    work_item_t(const exec_state_t &st, thread_state_t &thread_state,
            dim_t batch_idx, dim_t item_head_idx, dim_t q_block_idx)
        : st_(st)
        , conf_(st.conf)
        , thread_state_(thread_state)
        , batch_idx_(batch_idx)
        , kv_head_idx_(
                  item_head_idx * conf_.query_heads_per_item / st.group_head())
        , m_(nstl::min(conf_.q_block,
                  st.desc.queries() - q_block_idx * conf_.q_block))
        , qi_(m_ != conf_.q_block)
        , call_m_(qi_ ? conf_.q_tail : conf_.m_block)
        // Stacked heads: one BRGEMM call covers all heads of the work item,
        // with head 0's pointers and the head stride as the row stride.
        , brgemm_calls_(conf_.stack_heads ? 1 : conf_.query_heads_per_item)
        , has_mm1_postops_(
                  !st.conf.mm1_post_ops.empty() || conf_.mm1_select_postop) {
        const dim_t head0 = item_head_idx * conf_.query_heads_per_item;
        const dim_t q0 = q_block_idx * conf_.q_block;
        auto &heads = thread_state_.heads;
        auto &rhs = thread_state_.rhs;
        heads.resize(conf_.query_heads_per_item);
        rhs.clear();
        for (dim_t h = 0; h < conf_.query_heads_per_item; ++h) {
            const dim_t head = head0 + h;
            auto &hp = heads[h];
            hp.q = st.q(batch_idx, head, q0);
            hp.out = st.out(batch_idx, head, q0);
            hp.cond = st.cond(batch_idx, head, q0);
            if (has_mm1_postops_)
                st.append_mm1_rhs(rhs, batch_idx, head, q0, hp.cond);
        }
        rhs_per_head_ = rhs.size() / conf_.query_heads_per_item;
    }

    DNNL_DISALLOW_COPY_AND_ASSIGN(work_item_t);

    // The user output of the item's query heads, for mm2 writing to it
    // directly.
    item_tiles_t output_tiles() const {
        const size_t head_stride
                = st_.out_d.strides()[1] * st_.out_d.data_type_size();
        return {thread_state_.heads[0].out, head_stride};
    }

    // mm1: scores[m, kv_begin:kv_end) = Q[m, hs_qk] * K[hs_qk, kv_begin:kv_end)
    // in mm1_n_block-wide column blocks (+ tail). Each call writes its columns
    // of the full score tile (LDC = ld_scores). The post-op injector addresses
    // the mask or select condition at the global column: data_C_ptr_ is the
    // full-tile base, while c_blk is offset by the column.
    void mm1(dim_t kv_begin, dim_t kv_end, const item_tiles_t &scores) {
        const auto &brg = conf_.brgemm;
        b_operand_t k_op(st_.k_td, batch_idx_, kv_head_idx_,
                st_.kernels.k_packers, conf_.k_tile_desc, thread_state_.scratch,
                st_.mm_dt_sz);
        for_each_block(kv_begin, kv_end, conf_.mm1_n_block,
                [&](dim_t kv0, bool n_tail) {
            k_op.load_tile(0, kv0, n_tail);
            const brgemm_kernel_t *kernel = this->kernel(brg.mm1[qi_][n_tail]);
            for (dim_t h = 0; h < brgemm_calls_; ++h) {
                brgemm_batch_element_t be;
                be.ptr.A = thread_state_.heads[h].q;
                be.ptr.B = k_op.at(0, kv0);
                float *c_blk = scores.f32(h) + kv0;
                if (has_mm1_postops_) {
                    brgemm_post_ops_data_t pod(/*bias=*/nullptr,
                            /*binary_post_ops_rhs=*/thread_state_.rhs.data()
                                    + h * rhs_per_head_,
                            /*oc_logical_off=*/0,
                            /*dst_row_logical_off=*/0,
                            /*data_C_ptr_=*/scores.of(h),
                            /*first_mb_matrix_addr_off=*/0);
                    brgemm_kernel_execute_postops(kernel, 1, &be, c_blk, c_blk,
                            pod, thread_state_.brg_wsp);
                } else {
                    brgemm_kernel_execute(
                            kernel, 1, &be, c_blk, thread_state_.brg_wsp);
                }
            }
        });
    }

    // Softmax of the item's score rows; see softmax_rows().
    void softmax(const item_tiles_t &scores, const item_tiles_t &prob) const {
        for (dim_t h = 0; h < conf_.query_heads_per_item; ++h)
            softmax_rows(st_, scores.f32(h), prob.of(h),
                    thread_state_.heads[h].cond, m_);
    }

    // mm2: c[m, hs_v] = P[m, kv_begin:kv_end) * V[kv_begin:kv_end, hs_v], tiled
    // over the reduction to limit each BRGEMM call's working set.
    // kv_begin must start a full block. With more than one
    // reduction block in seq_kv, the first block of the range uses a beta = 0
    // kernel (fresh C) and the rest beta = 1, so no destination pre-zeroing is
    // needed.
    void mm2(dim_t kv_begin, dim_t kv_end, const item_tiles_t &prob,
            const item_tiles_t &c) {
        const auto &brg = conf_.brgemm;
        b_operand_t v_op(st_.v_td, batch_idx_, kv_head_idx_,
                st_.kernels.v_packers, conf_.v_tile_desc, thread_state_.scratch,
                st_.mm_dt_sz);
        for_each_block(kv_begin, kv_end, conf_.mm2_k_block,
                [&](dim_t kv0, bool k_tail) {
            v_op.load_tile(kv0, 0, k_tail);
            const bool use_beta0_kernel
                    = conf_.mm2_beta != 0.0f && kv0 == kv_begin;
            const bool last_k_block = kv0 + conf_.mm2_k_block >= kv_end;
            const bool apply_postops
                    = conf_.mm2_output == mm2_output_t::convert_on_last_k_block
                    && last_k_block;
            assert(!(use_beta0_kernel && k_tail));
            for_each_block(0, st_.desc.values(), conf_.v_block,
                    [&](dim_t v0, bool v_tail) {
                const brgemm_kernel_t *kernel = this->kernel(use_beta0_kernel
                                ? brg.mm2_beta0[qi_][v_tail]
                                : brg.mm2[qi_][k_tail][v_tail]);
                for (dim_t h = 0; h < brgemm_calls_; ++h) {
                    brgemm_batch_element_t be;
                    be.ptr.A = prob.of(h) + kv0 * st_.mm_dt_sz;
                    be.ptr.B = v_op.at(kv0, v0);
                    float *c_blk = c.f32(h) + v0;
                    if (apply_postops) {
                        char *dst = thread_state_.heads[h].out
                                + v0 * st_.out_d.data_type_size();
                        const brgemm_post_ops_data_t pod;
                        brgemm_kernel_execute_postops(kernel, 1, &be, c_blk,
                                dst, pod, thread_state_.brg_wsp);
                    } else {
                        brgemm_kernel_execute(
                                kernel, 1, &be, c_blk, thread_state_.brg_wsp);
                    }
                }
            });
        });
    }

    // Writes the item's f32 mm2 result tiles to the user output.
    void store(const item_tiles_t &pv) const {
        const sdpa_desc_t &desc = st_.desc;
        const dim_t out_col_stride = st_.out_d.strides()[sdpa_pd_t::ndims - 1];
        for (dim_t h = 0; h < brgemm_calls_; ++h)
            store_pv_tile(pv.f32(h), conf_.ld_pv, thread_state_.heads[h].out,
                    conf_.out_ld, out_col_stride, st_.out_d.data_type(),
                    call_m_, desc.values());
    }

private:
    // Returns the kernel of descriptor brg_idx, configuring AMX tiles if it
    // needs a different palette than the previous call.
    const brgemm_kernel_t *kernel(int brg_idx) {
        assert(brg_idx >= 0);
        const bool is_amx = (*conf_.brgemm.descs)[brg_idx]->is_tmm;
        st_.kernels.brgemm_palettes.maybe_tile_configure(
                is_amx, thread_state_.prev_brg_idx, brg_idx);
        thread_state_.used_amx = thread_state_.used_amx || is_amx;
        const brgemm_kernel_t *kernel = st_.kernels.brgemm_kernels[brg_idx];
        assert(kernel);
        return kernel;
    }

    const exec_state_t &st_;
    const sdpa_full_softmax_conf_t &conf_;
    thread_state_t &thread_state_;
    const dim_t batch_idx_, kv_head_idx_;
    // Query rows of each head, and whether they form the query tail block.
    const dim_t m_;
    const int qi_;
    // Rows of each BRGEMM call, and calls per mm1/mm2 block.
    const dim_t call_m_, brgemm_calls_;
    const bool has_mm1_postops_;
    size_t rhs_per_head_ = 0;
};

// per_head and kv_head_group: each work item computes all keys of its query
// block in the thread's score, P and pv tiles.
void execute_fused(const exec_state_t &st) {
    const auto &conf = st.conf;
    assert(conf.mm2_output != mm2_output_t::merge_partials);
    const sdpa_desc_t &desc = st.desc;
    const auto &scratch_layout = conf.thread_scratch;
    const size_t q_block = static_cast<size_t>(conf.q_block);
    const dim_t n_qblk = utils::div_up(desc.queries(), conf.q_block);
    const dim_t n_items = desc.num_q_heads() / conf.query_heads_per_item;
    auto body = [&](thread_state_t &thread_state, dim_t batch_idx,
                        dim_t item_head_idx, dim_t q_block_idx) {
        const item_tiles_t scores = {
                thread_state.scratch, q_block * conf.ld_scores * sizeof(float)};
        const item_tiles_t prob = scratch_layout.has_prob
                ? item_tiles_t {thread_state.scratch + scratch_layout.prob,
                          q_block * conf.ld_prob * st.mm_dt_sz}
                : scores;

        work_item_t item(
                st, thread_state, batch_idx, item_head_idx, q_block_idx);
        item.mm1(0, desc.keys(), scores);
        item.softmax(scores, prob);
        if (conf.mm2_output == mm2_output_t::direct_f32) {
            item.mm2(0, desc.keys(), prob, item.output_tiles());
        } else {
            const item_tiles_t pv = {thread_state.scratch + scratch_layout.pv,
                    q_block * conf.ld_pv * sizeof(float)};
            item.mm2(0, desc.keys(), prob, pv);
            if (conf.mm2_output == mm2_output_t::scratch_then_store)
                item.store(pv);
        }
    };
    const dim_t work = desc.batch() * n_items * n_qblk;
    parallel(adjust_num_threads(conf.nthr, work), [&](int ithr, int nthr) {
        thread_state_t thread_state(st, ithr);
        for_nd(ithr, nthr, desc.batch(), n_items, n_qblk,
                [&](dim_t batch_idx, dim_t item_head_idx, dim_t q_block_idx) {
            body(thread_state, batch_idx, item_head_idx, q_block_idx);
        });
    });
}

// split_kv: mm1, softmax and mm2 run as separate parallel phases on shared
// buffers with one row per (batch, query head, query):
//  1. mm1 tasks (work item, mm1 key chunk) write their score columns.
//  2. Softmax tasks (batch, query head, query block) turn complete score rows
//     into P rows.
//  3. mm2 tasks (work item, mm2 key chunk) write the f32 result of their chunk.
//  4. Output tasks (batch, query head, query block) sum the chunk results and
//     write the output. With a single mm2 chunk, the mm2 tasks write the
//     output instead.
// P is normalized over all keys, so the chunk results are summed as is.
void execute_split_kv(const exec_state_t &st) {
    const auto &conf = st.conf;
    const sdpa_desc_t &desc = st.desc;
    const auto &sk = conf.split_kv;
    const dim_t n_items = desc.num_q_heads() / conf.query_heads_per_item;
    const dim_t n_qblk = utils::div_up(desc.queries(), conf.q_block);
    const dim_t item_work = desc.batch() * n_items * n_qblk;

    const size_t score_row_bytes = conf.ld_scores * sizeof(float);
    const size_t prob_row_bytes = conf.thread_scratch.has_prob
            ? conf.ld_prob * st.mm_dt_sz
            : score_row_bytes;
    const size_t pv_row_bytes = conf.ld_pv * sizeof(float);
    const size_t rows = static_cast<size_t>(desc.batch()) * desc.num_q_heads()
            * desc.queries();
    const size_t partial_bytes = rows * pv_row_bytes;

    auto row_index = [&](dim_t batch_idx, dim_t head, dim_t q0) {
        return static_cast<size_t>(
                (batch_idx * desc.num_q_heads() + head) * desc.queries() + q0);
    };
    // Rows of query head `head` from query q0 in a shared buffer.
    auto shared_rows = [&](size_t buffer, size_t row_bytes, dim_t batch_idx,
                               dim_t head, dim_t q0) {
        return st.shared_area() + buffer
                + row_index(batch_idx, head, q0) * row_bytes;
    };
    // Tiles of a work item in a shared buffer.
    auto item_tiles = [&](size_t buffer, size_t row_bytes, dim_t batch_idx,
                              dim_t item_head_idx, dim_t q_block_idx) {
        return item_tiles_t {shared_rows(buffer, row_bytes, batch_idx,
                                     item_head_idx * conf.query_heads_per_item,
                                     q_block_idx * conf.q_block),
                desc.queries() * row_bytes};
    };
    const dim_t mm1_work = item_work * sk.mm1_chunks;
    parallel(adjust_num_threads(conf.nthr, mm1_work), [&](int ithr, int nthr) {
        thread_state_t thread_state(st, ithr);
        for_nd(ithr, nthr, desc.batch(), n_items, n_qblk, sk.mm1_chunks,
                [&](dim_t batch_idx, dim_t item_head_idx, dim_t q_block_idx,
                        dim_t c) {
            work_item_t item(
                    st, thread_state, batch_idx, item_head_idx, q_block_idx);
            const auto kv = split_kv_partition::key_range(
                    c, sk.mm1_chunks, conf.mm1_n_block, desc.keys());
            item.mm1(kv.first, kv.second,
                    item_tiles(sk.scores, score_row_bytes, batch_idx,
                            item_head_idx, q_block_idx));
        });
    });

    parallel_nd_ext(conf.nthr, desc.batch(), desc.num_q_heads(), n_qblk,
            [&](int, int, dim_t batch_idx, dim_t head, dim_t q_block_idx) {
        const dim_t q0 = q_block_idx * conf.q_block;
        softmax_rows(st,
                reinterpret_cast<float *>(shared_rows(
                        sk.scores, score_row_bytes, batch_idx, head, q0)),
                shared_rows(sk.prob, prob_row_bytes, batch_idx, head, q0),
                st.cond(batch_idx, head, q0),
                nstl::min(conf.q_block, desc.queries() - q0));
    });

    const dim_t mm2_work = item_work * sk.mm2_chunks;
    parallel(adjust_num_threads(conf.nthr, mm2_work), [&](int ithr, int nthr) {
        thread_state_t thread_state(st, ithr);
        for_nd(ithr, nthr, desc.batch(), n_items, n_qblk, sk.mm2_chunks,
                [&](dim_t batch_idx, dim_t item_head_idx, dim_t q_block_idx,
                        dim_t c) {
            work_item_t item(
                    st, thread_state, batch_idx, item_head_idx, q_block_idx);
            const auto kv = split_kv_partition::key_range(
                    c, sk.mm2_chunks, conf.mm2_k_block, desc.keys());
            const auto c_tile = conf.mm2_output == mm2_output_t::direct_f32
                    ? item.output_tiles()
                    : item_tiles(sk.partials + c * partial_bytes, pv_row_bytes,
                              batch_idx, item_head_idx, q_block_idx);
            item.mm2(kv.first, kv.second,
                    item_tiles(sk.prob, prob_row_bytes, batch_idx,
                            item_head_idx, q_block_idx),
                    c_tile);
            if (conf.mm2_output == mm2_output_t::scratch_then_store)
                item.store(c_tile);
        });
    });
    if (conf.mm2_output != mm2_output_t::merge_partials) return;

    const dim_t out_row_stride = st.out_d.strides()[sdpa_pd_t::ndims - 2];
    const dim_t out_col_stride = st.out_d.strides()[sdpa_pd_t::ndims - 1];
    const size_t partial_floats = partial_bytes / sizeof(float);
    const bool fuse_add_and_convert_to_xf16 = out_col_stride == 1
            && utils::one_of(
                    st.out_d.data_type(), data_type::bf16, data_type::f16);
    auto &acc_ker = *st.kernels.split_kv_acc;
    parallel_nd_ext(conf.nthr, desc.batch(), desc.num_q_heads(), n_qblk,
            [&](int, int, dim_t batch_idx, dim_t head, dim_t q_block_idx) {
        const dim_t q0 = q_block_idx * conf.q_block;
        const dim_t m = nstl::min(conf.q_block, desc.queries() - q0);
        float *acc = reinterpret_cast<float *>(
                shared_rows(sk.partials, pv_row_bytes, batch_idx, head, q0));

        const dim_t last_chunk = sk.mm2_chunks - 1;
        for (dim_t c = 1; c < last_chunk; ++c) {
            const float *src = acc + c * partial_floats;
            add_f32_tile(acc_ker, acc, src, m, desc.values(), conf.ld_pv);
        }

        char *out = st.out(batch_idx, head, q0);
        if (fuse_add_and_convert_to_xf16) {
            add_tile_and_cvt_to_xf16(acc, acc + last_chunk * partial_floats,
                    conf.ld_pv, out, out_row_stride, st.out_d.data_type(), m,
                    desc.values());
        } else {
            const float *src = acc + last_chunk * partial_floats;
            add_f32_tile(acc_ker, acc, src, m, desc.values(), conf.ld_pv);

            store_pv_tile(acc, conf.ld_pv, out, out_row_stride, out_col_stride,
                    st.out_d.data_type(), m, desc.values());
        }
    });
}

} // namespace

status_t execute(const sdpa_pd_t &pd, const sdpa_full_softmax_conf_t &conf,
        const sdpa_full_softmax_kernels_t &kernels,
        const sdpa_full_softmax_run_args_t &args) {
    const exec_state_t st(pd, conf, kernels, args);
    if (conf.kv_packing == kv_packing_t::ahead) pack_kv_ahead(st);
    if (conf.schedule == schedule_t::split_kv)
        execute_split_kv(st);
    else
        execute_fused(st);
    return status::success;
}

} // namespace sdpa_full_softmax

} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl
