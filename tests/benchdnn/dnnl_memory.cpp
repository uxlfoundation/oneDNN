/*******************************************************************************
* Copyright 2019 Intel Corporation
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
#include <atomic>
#include <cctype>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "oneapi/dnnl/dnnl.h"

#ifdef DNNL_WITH_SYCL
#include "oneapi/dnnl/dnnl_sycl.hpp"
#if DNNL_GPU_VENDOR == DNNL_VENDOR_INTEL
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define BENCHDNN_SYCL_ZE
#endif
#endif

#if defined(BENCHDNN_SYCL_ZE) || DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
#include "level_zero/ze_api.h"
#include "utils/ze_loader.hpp"
#endif

#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL
#include "oneapi/dnnl/dnnl_ocl.hpp"
#endif

#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
#include "oneapi/dnnl/dnnl_ze.hpp"
#endif

#include "dnn_types.hpp"
#include "dnnl_common.hpp"
#include "dnnl_memory.hpp"
#include "utils/cold_cache.hpp"
#include "utils/dnnl_query.hpp"
#include "utils/fill.hpp"
#include "utils/memory.hpp"
#include "utils/parallel.hpp"
#include "utils/stream_kind.hpp"

extern "C" dnnl_status_t dnnl_memory_desc_create_with_string_tag(
        dnnl_memory_desc_t *, int, const dnnl_dims_t, dnnl_data_type_t,
        const char *);

extern "C" dnnl_status_t dnnl_memory_desc_set_data_type(
        dnnl_memory_desc_t memory_desc, dnnl_data_type_t data_type);

#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL
extern "C" void *dnnl_impl_xpu_ocl_usm_malloc_device(
        dnnl_engine_t engine, size_t size);
extern "C" void *dnnl_impl_xpu_ocl_usm_malloc_shared(
        dnnl_engine_t engine, size_t size);
extern "C" void dnnl_impl_xpu_ocl_usm_free(dnnl_engine_t engine, void *ptr);
extern "C" dnnl_status_t dnnl_impl_xpu_ocl_usm_memset(
        dnnl_stream_t stream, void *ptr, int value, size_t size);
#endif

#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
extern "C" void *dnnl_impl_xpu_ze_usm_malloc_device(
        dnnl_engine_t engine, size_t size);
extern "C" void *dnnl_impl_xpu_ze_usm_malloc_shared(
        dnnl_engine_t engine, size_t size);
extern "C" void dnnl_impl_xpu_ze_usm_free(dnnl_engine_t engine, void *ptr);
extern "C" dnnl_status_t dnnl_impl_xpu_ze_usm_memset(
        dnnl_stream_t stream, void *ptr, int value, size_t size);
#endif

dnn_mem_t::dnn_mem_t(const_dnnl_memory_desc_t md, const engine_t &engine,
        bool prefill, const handle_info_t &handle_info)
    : engine_(engine), is_mapped_(false) {
    if (query_md_ndims(md) > 0) {
        auto status = dnnl_memory_desc_clone(&md_, md);
        (void)status;
        assert(status == dnnl_success);
        active_ = (initialize(prefill, handle_info) == OK);
    }
}

dnn_mem_t::dnn_mem_t(const_dnnl_memory_desc_t md, dnnl_data_type_t dt,
        const std::string &tag, const engine_t &engine, bool prefill)
    : engine_(engine), is_mapped_(false) {
    const int ndims = query_md_ndims(md);
    if (ndims > 0) {
        // A dense copy of grouped memory holds its values as a flat buffer
        benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> md_wrapper;
        if (has_grouped_encoding(md)) {
            const dnnl_dims_t vals_dims = {query_md_nnz(md)};
            DNN_SAFE_V(
                    dnn_mem_t::init_md(md_wrapper, 1, vals_dims, dt, tag::abx));
        } else {
            DNN_SAFE_V(dnn_mem_t::init_md(
                    md_wrapper, ndims, query_md_dims(md), dt, tag));
        }
        md_ = md_wrapper.release();
        active_ = (initialize(prefill) == OK);
    }
}

dnn_mem_t::dnn_mem_t(const_dnnl_memory_desc_t md, dnnl_data_type_t dt,
        const dnnl_dims_t strides, const engine_t &engine, bool prefill)
    : engine_(engine), is_mapped_(false) {
    const int ndims = query_md_ndims(md);
    if (ndims > 0) {
        auto status = dnnl_memory_desc_create_with_strides(
                &md_, ndims, query_md_dims(md), dt, strides);
        (void)status;
        assert(status == dnnl_success);
        active_ = (initialize(prefill) == OK);
    }
}

dnn_mem_t::dnn_mem_t(int ndims, const dnnl_dims_t dims, dnnl_data_type_t dt,
        const std::string &tag, const engine_t &engine, bool prefill)
    : engine_(engine), is_mapped_(false) {
    if (ndims > 0) {
        benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> md_wrapper;
        DNN_SAFE_V(dnn_mem_t::init_md(md_wrapper, ndims, dims, dt, tag));
        md_ = md_wrapper.release();
        active_ = (initialize(prefill) == OK);
    }
}

dnn_mem_t::dnn_mem_t(int ndims, const dnnl_dims_t dims, dnnl_data_type_t dt,
        const dnnl_dims_t strides, const engine_t &engine, bool prefill)
    : engine_(engine), is_mapped_(false) {
    if (ndims > 0) {
        auto status = dnnl_memory_desc_create_with_strides(
                &md_, ndims, dims, dt, strides);
        (void)status;
        assert(status == dnnl_success);
        active_ = (initialize(prefill) == OK);
    }
}

dnn_mem_t::dnn_mem_t(const dnn_mem_t &rhs, dnnl_data_type_t dt,
        const std::string &tag, const engine_t &engine)
    : dnn_mem_t(rhs.md_, dt, tag, engine, /* prefill = */ true) {
    // Prefill is `true` unconditionally because of reorder involved.
    if (active_) {
        int status = reorder(rhs, nullptr);
        if (status != OK) {
            BENCHDNN_PRINT(
                    0, "%s\n", "Error: reorder in memory constructor failed.");
        }
    }
}

int execute_reorder(const dnn_mem_t &src, dnn_mem_t &dst, res_t *res,
        const_dnnl_primitive_attr_t attr) {
    std::shared_ptr<const dnn_mem_t> r_src(&src, [](const dnn_mem_t *) {});
    std::shared_ptr<dnn_mem_t> r_dst(&dst, [](dnn_mem_t *) {});

    dnnl_status_t status = dnnl_success;
    dnnl_primitive_desc_t r_pd_ {};
    dnnl_primitive_t prim_ {};

    // Optimization to reduce testing time for GPU.
    //
    // For CPU <-> GPU reorders, the library creates GPU-side kernels.
    // Benchdnn heavily relies on reorders and this greatly increases execution
    // time because of big overhead on building OpenCL kernels.
    //
    // First, try to create CPU reorder for the requested GPU reorder. If
    // succeeded, then create CPU memory object wrapping mapped pointers of
    // source and destination and execute CPU reorder. If CPU reorder can't be
    // create, then just execute a regular GPU reorder.
#if ((DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL) \
        || (DNNL_GPU_RUNTIME == DNNL_RUNTIME_SYCL) \
        || (DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE)) \
        && DNNL_CPU_RUNTIME != DNNL_RUNTIME_NONE
    const auto &cpu_engine = get_cpu_engine();
    if (src.engine().is_gpu() || dst.engine().is_gpu()) {

        status = dnnl_reorder_primitive_desc_create(
                &r_pd_, src.md_, cpu_engine, dst.md_, cpu_engine, attr);
        if (status == dnnl_success) {
            // Create CPU memory objects wrapping mapped pointers of source and
            // destination
            r_src = std::make_shared<dnn_mem_t>(dnn_mem_t::create_from_host_ptr(
                    src.md_, cpu_engine, (void *)src));
            r_dst = std::make_shared<dnn_mem_t>(dnn_mem_t::create_from_host_ptr(
                    dst.md_, cpu_engine, (void *)dst));
        }
    }
#endif

    while (!r_pd_) {
        // Fallback to GPU reorder.
        status = dnnl_reorder_primitive_desc_create(
                &r_pd_, src.md_, src.engine(), dst.md_, dst.engine(), attr);
        if (status == dnnl_success) break;
        // If fail to create reorder pd, use plain data copy for identical
        // mds.
        //
        // Notes:
        // - For unknown reason using memcpy with sub-byte data types leads to
        //   the double corruption error. Stick for per element copy for now.
        // - For grouped to plain and plain to grouped,
        //   values reside in buffer 0 only.
        const bool can_plain_copy = dnnl_memory_desc_equal(src.md_, dst.md_)
                || dst.format_kind() == dnnl_format_kind_host_scalar
                || (has_grouped_encoding(src.md_)
                        && query_md_num_handles(dst.md_) == 1)
                || (has_grouped_encoding(dst.md_)
                        && query_md_num_handles(src.md_) == 1);
        if (can_plain_copy) {
            BENCHDNN_PRINT(2, "%s\n", "[REORDER] Fallback to plain copy.");
            const int64_t chunk_size = 64;
            const int64_t n_chunks = div_up(src.nelems(), chunk_size);
            benchdnn_parallel_nd(n_chunks, [&](int64_t idx_chunk) {
                int64_t idx_start = idx_chunk * chunk_size;
                int64_t idx_end = MIN2(idx_start + chunk_size, src.nelems());
                for (int64_t idx = idx_start; idx < idx_end; ++idx) {
                    float e = src.get_elem(idx);
                    dst.set_elem(idx, e);
                }
            });
            return OK;
        }
        if (res) res->state = FAILED;
        if (res) res->reason = reason_t::failed_service_reorder;
        DNN_SAFE(status, WARN);
    }

    auto r_pd = make_benchdnn_dnnl_wrapper(r_pd_);
    const auto &scratchpad_md = query_md(r_pd, DNNL_ARG_SCRATCHPAD);
    const auto &scratchpad_engine
            = dst.engine().is_gpu() ? dst.engine() : src.engine();

    // Scratchpad memory will be mapped at the call below (if `attr` utilizes
    // user-mode scratchpad) or inside `execute_and_wait` (for the library-mode)
    // in the scenario when cpu2gpu or pure gpu reorder will be called (e.g.,
    // for f64). This might trigger an OOM issue if the amount of previously
    // allocated memory has already been close to the upper limit, and the large
    // amount for scratchpad is requested on top of that amount.
    //
    // It might be worked around but it will require extra external management
    // to prevent it. It's decided to increase the amount of "safety pillow"
    // memory in `check_total_size` instead to save on engineering efforts.
    dnn_mem_t scratchpad(
            scratchpad_md, scratchpad_engine, /* prefill = */ true);

    status = dnnl_primitive_create(&prim_, r_pd);
    if (status != dnnl_success) {
        if (res) res->state = FAILED;
        if (res) res->reason = reason_t::failed_service_reorder;
        DNN_SAFE(status, WARN);
    }

    auto prim = make_benchdnn_dnnl_wrapper(prim_);

    args_t args;
    args.set(DNNL_ARG_FROM, *r_src);
    args.set(DNNL_ARG_TO, *r_dst);
    args.set(DNNL_ARG_SCRATCHPAD, scratchpad);

    // The code below copy-pastes `execute_and_wait` with some inline insertions
    // to avoid expanding on some function declarations.
    // The reason to have it copy-pasted is to avoid graph-recording for data
    // preparation reorders. The issue comes around cross engine reorders which
    // are prohibited by graph recording design. The feature intends to record
    // device kernels and operations and shouldn't capture data movements
    // per se.
    //
    // TODO: move `execute_and_wait` with its own args_t class to pass
    // arguments. Right now the signature don't look good to expand it with a
    // custom flag for a narrow use case.
    stream_t stream(query_engine(query_pd(prim)));
    std::vector<dnnl_exec_arg_t> dnnl_args;

    // Copy-paste to avoid exposing symbol.
    // execute_unmap_args(args, dnnl_args);
    dnnl_args.resize(args.size());
    for (int i = 0; i < args.size(); ++i) {
        if (args.dnn_mem(i).is_mapped()) args.dnn_mem(i).unmap();

        dnnl_args[i].arg = args.arg(i);
        dnnl_args[i].memory = args.dnn_mem(i).m_;
    }

    stream_staller_t staller(stream);
    status = dnnl_primitive_execute(
            prim, stream, static_cast<int>(dnnl_args.size()), dnnl_args.data());
    staller.release();
    DNN_SAFE(dnnl_stream_wait(stream), CRIT);

    // Copy-paste to avoid exposing symbol.
    // execute_map_args(args);
    for (int i = 0; i < args.size(); ++i)
        if (!args.dnn_mem(i).is_mapped()) args.dnn_mem(i).map();

    if (status != dnnl_success) {
        if (res) res->state = FAILED;
        if (res) res->reason = reason_t::failed_service_reorder;
        DNN_SAFE(status, WARN);
    }

    return OK;
}

// `swap_dt` changes `this` data type which may be needed for
// different sum data type or fpmath mode specified.
int dnn_mem_t::reorder(const dnn_mem_t &rhs, res_t *res,
        const_dnnl_primitive_attr_t attr, dnnl_data_type_t swap_dt) {
    if (this == &rhs) return OK;

    // When `rhs` object is empty, it's illigal to execute a reorder over it.
    // Do nothing, return a good status. Keep here to avoid guarding externally.
    if (query_md_ndims(rhs.md_) == 0) return OK;

    // Assumption is `no_ref_memory` assigned values at construction, and no
    // actual reorder needed. This check is to avoid extra code outside of
    // reorder interface.
    // Note: pass sparse reorder due to the same reason as described under
    // `FILL_SPARSE_METADATA`.
    const bool mem_has_indirect_access = is_sparse_md();
    if (has_bench_mode_modifier(mode_modifier_t::no_ref_memory)
            && !mem_has_indirect_access)
        return OK;

    const bool do_swap_dt = swap_dt != dnnl_data_type_undef;
    dnnl_data_type_t orig_dt = this->dt();
    if (do_swap_dt) this->set_dt(swap_dt);
    auto status = execute_reorder(rhs, *this, res, attr);
    if (do_swap_dt) this->set_dt(orig_dt);
    return status;
}

size_t dnn_mem_t::size(int index) const {
    return dnnl_memory_desc_get_size_v2(md_, index);
}

int64_t dnn_mem_t::nelems(bool with_padded_dims) const {
    const auto &_dims = with_padded_dims ? padded_dims() : dims();
    if (ndims() == 0) return 0;
    // Grouped values are `total` long along the variable dim
    if (has_grouped_encoding(md_)) return query_md_nnz(md_);

    int64_t n = 1;
    for (int i = 0; i < ndims(); ++i)
        n *= _dims[i];
    return n;
}

bool dnn_mem_t::is_dense() const {
    int64_t largest_stride = 1;
    int largest_stride_idx = 0;
    int64_t dims_product = 1;
    bool has_unit_stride = false;
    for (int i = 0; i < ndims(); ++i) {
        if (dims()[i] == 0) continue;

        if (strides()[i] >= largest_stride && dims()[i] != 1) {
            largest_stride = strides()[i];
            largest_stride_idx = i;
        }
        if (strides()[i] == 1) has_unit_stride = true;
        dims_product *= dims()[i];
    }
    return has_unit_stride
            && (dims_product / dims()[largest_stride_idx] == largest_stride);
}

bool dnn_mem_t::is_sparse_md() const {
    return query_md_sparse_encoding(md_) != dnnl_sparse_encoding_undef;
}

size_t dnn_mem_t::sizeof_dt() const {
    return dnnl_data_type_size(dt());
}

float dnn_mem_t::get_elem(int64_t idx, int buffer_index) const {
    void *data = get_mapped_pointer<void>(buffer_index);
    return get_element(dt(buffer_index), idx, data);
}

void dnn_mem_t::set_elem(int64_t idx, float value, int buffer_index) const {
    void *data = get_mapped_pointer<void>(buffer_index);
    set_element(dt(buffer_index), idx, data, value);
}

// Returns an updated logical index based on input `logical_index` and
// `dims_mask`.
// `logical_idx` is a generally composed index where dims[ndims - 1] is most
// dense and dims[0] is least dense dimensions, as tensor in `abx` format.
// `dims_mask` represents dimensions to keep or remove. A value is composed of
// number of bits equal to `ndims` and value of `1` indicates the dimension to
// present in final calculation. E.g., mask=0 means a single value, and mask=2,
// or 1 << 1, means to keep dims[1] only.
// `ndims` allows to reduce the number of dimensions from innermost direction.
// It is used to find an index in batched dimensions. E.g., if ndims() returns
// `4`, but `ndims` argument is passed as `2`, it will count only first two
// dimensions instead of all 4.
// `groups` is an extension of scales when their dimensions are different.
// In this case, it's required to adjust dimensions values according to group
// values to properly compute stride in a smaller tensor. The definition is
// aligned with the API and expects groups of size 2 or empty.
// When `ndims()/ndims` are bigger than 2, groups are applied only to two most
// dense dimensions, which is aligned with 2D matmul definition. E.g., dims=2x6,
// mask=3, ndims=2 and groups=1x3; in this case indices 0,1,2 will return 0 as
// those indices represent the first group. 3,4,5 will return 1. Changing the
// example like dims=6x2, mask=3, ndims=2 and groups=3x1 will change ouput as
// well due to groups are dense not over the last dimension. The match will look
// like this: 0->0, 1->1, 2->0, 3->1, ..., 6->2, ..., 11->4.
//
// Helps to find an index of smaller tensor in bigger one, e.g., scales. Scales
// are usually represented by a 1D array and have a mask indicating dims to be
// applied for. It coincides with `dims_mask`.
// Another usage is to identify an index for operations that support broadcast
// over different dimensions, e.g., matmul batch dimensions, or binary
// primitive.
//
// Example: there's a tensor 3x4 and scales with mask=2, which means to apply
// scales over the dimension of 4. Passing indices from 0 to 3 will return
// values from 0 to 3 correspondently. However, passing `logical_idx` of 4 will
// return 0, as 4 is a logical representation of point 1x0.
int64_t dnn_mem_t::get_idx(int64_t logical_idx, int dims_mask, const int ndims,
        const dims_t &groups) const {
    if (dims_mask == 0) return 0;

    dnnl_dims_t dims;
    get_logical_dims(md_, dims, dims_mask);
    int64_t stride = 1;
    int64_t offset = 0;

    assert(groups.empty() || groups.size() == 2);
    assert(groups.size() <= static_cast<size_t>(ndims));
    dims_t groups_ext(ndims, 1);
    if (!groups.empty()) {
        groups_ext[ndims - 2] = groups[0];
        groups_ext[ndims - 1] = groups[1];
    }

    for (int i = 0; i < ndims; ++i) {
        int d = ndims - 1 - i;
        auto pos = logical_idx % dims[d];
        logical_idx /= dims[d];
        if (dims_mask & (1 << d)) {
            offset += (pos / groups_ext[d]) * stride;
            stride *= (dims[d] / groups_ext[d]);
        }
    }

    return offset;
}

// Creates a memory object from the underlying buffer of an existing memory
// object `mem`. The size of `mem` must not be less than the size of `md`.
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL || defined(DNNL_WITH_SYCL) \
        || DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
int dnn_mem_t::init_memory(
        dnnl_memory_t *ret, const dnnl_memory_desc_t &md, dnnl_memory_t mem) {
    // `mem` is constructed with `engine_`, so `engine_` is used directly here
    // instead of querying the engine from `mem`. The engine kinds must match.
    assert(query_engine_kind(engine_) == query_engine_kind(query_engine(mem)));

    if (ret == nullptr) return FAIL;
    *ret = nullptr;

    const int nhandles = query_md_num_handles(md);
    std::vector<void *> handles(nhandles);
    for (int i = 0; i < nhandles; i++)
        DNN_SAFE(dnnl_memory_get_data_handle_v2(mem, &handles[i], i), CRIT);

    if (is_opencl_engine(engine_)) {
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL
        dnnl_ocl_interop_memory_kind_t mem_kind;
        DNN_SAFE(dnnl_ocl_interop_memory_get_memory_kind(mem, &mem_kind), CRIT);
        DNN_SAFE(dnnl_ocl_interop_memory_create_v2(ret, md, engine_, mem_kind,
                         (int)handles.size(), handles.data()),
                CRIT);
#endif
    } else if (is_sycl_engine(engine_)) {
#ifdef DNNL_WITH_SYCL
        dnnl_sycl_interop_memory_kind_t mem_kind;
        DNN_SAFE(
                dnnl_sycl_interop_memory_get_memory_kind(mem, &mem_kind), CRIT);
        DNN_SAFE(dnnl_sycl_interop_memory_create_v2(ret, md, engine_, mem_kind,
                         (int)handles.size(), handles.data()),
                CRIT);
#endif
    } else if (is_ze_engine(engine_)) {
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
        DNN_SAFE(dnnl_ze_interop_memory_create(
                         ret, md, engine_, (int)handles.size(), handles.data()),
                CRIT);
#endif
    } else {
        assert(!"unsupported GPU runtime");
    }

    // Memory must be initialized at this point in some of the branches above.
    if (!*ret) { assert(!"not expected"); }

    // Register device memory
    for (int i = 0; i < nhandles; i++) {
        size_t sz = dnnl_memory_desc_get_size_v2(md, i);
        if (*ret) {
            DNN_SAFE(
                    dnnl_memory_get_data_handle_v2(*ret, &handles[i], i), CRIT);
        }
        memory_registry_t::get_instance().add_device(handles[i], sz);
    }

    return OK;
}
#endif

void dnn_mem_t::map() const {
    assert(!is_mapped_ && "memory is already mapped");
    is_mapped_ = true;

    if (!m_) return;
    auto mem = m_padded_ ? m_padded_ : m_;
    const int nhandles = query_md_num_handles(md_);
    mapped_ptrs_.resize(nhandles);
    for (int i = 0; i < nhandles; i++) {
        auto st = dnnl_memory_map_data_v2(mem, &mapped_ptrs_[i], i);
        if (st != dnnl_success) {
            for (int j = 0; j < i; j++)
                DNN_SAFE_V(dnnl_memory_unmap_data_v2(mem, mapped_ptrs_[i], i));
            DNN_SAFE_V(st);
        }
        // Register a mapped memory entry if a different pointer from `data_`
        // was returned.
        if (IMPLICATION(!data_.empty(), data_[i] != mapped_ptrs_[i]))
            memory_registry_t::get_instance().add_mapped(
                    mapped_ptrs_[i], size(i));
    }
}

void dnn_mem_t::unmap() const {
    assert(is_mapped_ && "memory is not mapped");
    is_mapped_ = false;

    if (!m_) return;
    auto mem = m_padded_ ? m_padded_ : m_;
    const int nhandles = query_md_num_handles(md_);
    for (int i = 0; i < nhandles; i++) {
        // Unregister a mapped memory entry if a different pointer from `data_`
        // was returned when mapped.
        if (IMPLICATION(!data_.empty(), data_[i] != mapped_ptrs_[i]))
            memory_registry_t::get_instance().remove_mapped(
                    mapped_ptrs_[i], size(i));

        DNN_SAFE_V(dnnl_memory_unmap_data_v2(mem, mapped_ptrs_[i], i));
        mapped_ptrs_[i] = nullptr;
    }
}

void dnn_mem_t::memset(int value, size_t size, int buffer_index) const {
    bool is_opencl = is_opencl_engine(engine_);
    bool is_sycl = is_sycl_engine(engine_);
    bool is_ze = is_ze_engine(engine_);
    auto mem = m_padded_ ? m_padded_ : m_;
    void *mem_handle;
    DNN_SAFE_V(dnnl_memory_get_data_handle_v2(mem, &mem_handle, buffer_index));

    if (is_opencl) {
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL
        stream_t stream(engine_);
        switch (memory_kind) {
            case memory_kind_ext_t::buffer: {
                auto buf = static_cast<cl_mem>(mem_handle);
                cl_command_queue queue;
                DNN_SAFE_V(dnnl_ocl_interop_stream_get_command_queue(
                        stream, &queue));
                cl_int err = clEnqueueFillBuffer(queue, buf, &value,
                        sizeof(uint8_t), 0, size, 0, nullptr, nullptr);
                if (err != CL_SUCCESS) SAFE_V(FAIL);
                DNN_SAFE_V(dnnl_stream_wait(stream));
                return;
            }
            case memory_kind_ext_t::usm:
            case memory_kind_ext_t::usm_device:
            case memory_kind_ext_t::usm_shared: {
                DNN_SAFE_V(dnnl_impl_xpu_ocl_usm_memset(
                        stream, mem_handle, value, size));
                DNN_SAFE_V(dnnl_stream_wait(stream));
                return;
            }
        }
#endif
    } else if (is_sycl) {
#ifdef DNNL_WITH_SYCL
        stream_t stream(engine_);
        void *queue_ptr;
        DNN_SAFE_V(dnnl_sycl_interop_stream_get_queue(stream, &queue_ptr));
        auto &queue = *static_cast<::sycl::queue *>(queue_ptr);
        switch (memory_kind) {
            case memory_kind_ext_t::buffer: {
                auto &buf = *static_cast<::sycl::buffer<uint8_t, 1> *>(
                        mem_handle);
                queue.submit([&](::sycl::handler &cgh) {
                    constexpr auto target_device = ::sycl::target::device;
                    ::sycl::accessor<uint8_t, 1, ::sycl::access::mode::write,
                            target_device>
                            acc(buf, cgh);
                    cgh.fill(acc, static_cast<uint8_t>(value));
                });
                DNN_SAFE_V(dnnl_stream_wait(stream));
                return;
            }
            case memory_kind_ext_t::usm:
            case memory_kind_ext_t::usm_device:
            case memory_kind_ext_t::usm_shared: {
                queue.submit([&](::sycl::handler &cgh) {
                    cgh.memset(mem_handle, value, size);
                });
                DNN_SAFE_V(dnnl_stream_wait(stream));
                return;
            }
        }
#endif
    } else if (is_ze) {
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
        stream_t stream(engine_);
        switch (memory_kind) {
            case memory_kind_ext_t::usm:
            case memory_kind_ext_t::usm_device:
            case memory_kind_ext_t::usm_shared: {
                DNN_SAFE_V(dnnl_impl_xpu_ze_usm_memset(
                        stream, mem_handle, value, size));
                DNN_SAFE_V(dnnl_stream_wait(stream));
                return;
            }
            case memory_kind_ext_t::buffer:
                assert(!"unsupported memory kind");
                break;
        }
#endif
    }
    if (is_cpu(engine_)) {
        ::memset(mem_handle, value, size);
        return;
    }
    SAFE_V(FAIL);
}

#if (DNNL_GPU_RUNTIME != DNNL_RUNTIME_NONE \
        && DNNL_GPU_VENDOR == DNNL_VENDOR_INTEL)
extern "C" dnnl_status_t dnnl_impl_gpu_fill_random(dnnl_stream_t stream,
        size_t size, dnnl_memory_t memory, int buffer_index, uint32_t seed);

// Fills buffer with pseudo-random data generated directly on the device.
// This mitigates GPU driver data compression, which could otherwise yield
// unrealistically high bandwidth measurements in mode=F (e.g., via memset).
int dnn_mem_t::gpu_fill_random(size_t size, int buffer_index) const {
    static constexpr uint32_t seed = 123456789;
    auto mem = m_padded_ ? m_padded_ : m_;
    stream_t stream(engine_);
    DNN_SAFE(dnnl_impl_gpu_fill_random(stream, size, mem, buffer_index, seed),
            WARN);
    DNN_SAFE(dnnl_stream_wait(stream), WARN);
    return OK;
}
#endif

dnn_mem_t dnn_mem_t::create_from_host_ptr(
        const dnnl_memory_desc_t &md, const engine_t &engine, void *host_ptr) {
    // Pre-allocated handle_info won't use prefill no matter what.
    return dnn_mem_t(md, engine, /* prefill = */ false, {true, host_ptr});
}

size_t dnn_mem_t::pad_memory_size(size_t sz, bool *was_padded) const {
    if (was_padded) *was_padded = false;
    if (sz == 0 || !has_bench_mode_bit(mode_bit_t::corr) || engine().is_cpu())
        return sz;

    const size_t page_size = 4096;
    auto padded_sz = rnd_up(sz, page_size);
    if (was_padded) *was_padded = padded_sz != sz;
    return padded_sz;
}

dnnl_memory_desc_t dnn_mem_t::pad_memory_desc(
        const_dnnl_memory_desc_t md, bool *was_padded) const {
    if (was_padded) *was_padded = false;
    // TODO: add padded memory descriptor support for sparse memory.
    if (query_md_format_kind(md) == dnnl_format_kind_sparse) return nullptr;
    size_t old_sz = dnnl_memory_desc_get_size(md);
    if (old_sz == 0 || !has_bench_mode_bit(mode_bit_t::corr)
            || engine().is_cpu())
        return nullptr;

    size_t sz = pad_memory_size(old_sz, was_padded);
    if (sz == old_sz) return nullptr;

    dnnl_memory_desc_t ret;
    dnnl_dims_t dims = {(dnnl_dim_t)sz};
    DNN_SAFE_V(
            dnnl_memory_desc_create_with_tag(&ret, 1, dims, dnnl_u8, dnnl_x));
    return ret;
}

dnnl_status_t dnn_mem_t::init_md(
        benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> &md_out) {
    dnnl_memory_desc_t zero_md {};
    DNN_SAFE_STATUS(dnnl_memory_desc_create_with_tag(
            &zero_md, 0, nullptr, dnnl_data_type_undef, dnnl_format_tag_undef));
    md_out.reset(zero_md);
    return dnnl_success;
}

dnnl_status_t dnn_mem_t::init_md(
        benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> &md_out, int ndims,
        const dnnl_dims_t dims, dnnl_data_type_t data_type,
        const std::string &tag_, const dims_t &strides_) {
    dnnl_memory_desc_t md {};
    const bool use_strides = !strides_.empty();
    // Ignore tag_ in case strides_ are explicitly provided
    if (use_strides) {
        const std::vector<dnnl_dim_t> &strides(strides_);
        DNN_SAFE_STATUS(dnnl_memory_desc_create_with_strides(
                &md, ndims, dims, data_type, strides.data()));
        md_out.reset(md);
        return dnnl_success;
    }

    auto tag = normalize_tag(tag_, ndims);
    if (tag == tag::undef || tag == tag::any || ndims == 0
            || is_enum_tag(tag)) {
        dnnl_format_tag_t enum_tag = (tag == tag::undef || ndims == 0)
                ? dnnl_format_tag_undef
                : tag == tag::any ? dnnl_format_tag_any
                                  : str2fmt_tag(tag.c_str());
        DNN_SAFE_STATUS(dnnl_memory_desc_create_with_tag(
                &md, ndims, dims, data_type, enum_tag));
        md_out.reset(md);
        return dnnl_success;
    }

    DNN_SAFE_STATUS(dnnl_memory_desc_create_with_string_tag(
            &md, ndims, dims, data_type, tag.data()));
    md_out.reset(md);
    return dnnl_success;
}

dnnl_status_t dnn_mem_t::init_csr_md(
        benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> &md_out, int ndims,
        const dnnl_dims_t dims, dnnl_data_type_t data_type, dnnl_dim_t nnz,
        dnnl_data_type_t indices_dt, dnnl_data_type_t pointers_dt) {
    dnnl_memory_desc_t md {};
    DNN_SAFE_STATUS(dnnl_memory_desc_create_with_csr_encoding(
            &md, ndims, dims, data_type, nnz, indices_dt, pointers_dt));
    md_out.reset(md);
    return dnnl_success;
}

dnnl_status_t dnn_mem_t::init_coo_md(
        benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> &md_out, int ndims,
        const dnnl_dims_t dims, dnnl_data_type_t data_type, dnnl_dim_t nnz,
        dnnl_data_type_t indices_dt) {
    dnnl_memory_desc_t md {};
    DNN_SAFE_STATUS(dnnl_memory_desc_create_with_coo_encoding(
            &md, ndims, dims, data_type, nnz, indices_dt));
    md_out.reset(md);
    return dnnl_success;
}

dnnl_status_t dnn_mem_t::init_sparse_packed_md(
        benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> &md_out, int ndims,
        const dnnl_dims_t dims, dnnl_data_type_t data_type, dnnl_dim_t nnz) {
    dnnl_memory_desc_t md {};
    DNN_SAFE_STATUS(dnnl_memory_desc_create_with_packed_encoding(
            &md, ndims, dims, data_type, nnz));
    md_out.reset(md);
    return dnnl_success;
}

benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> dnn_mem_t::init_host_scalar_md(
        dnnl_data_type_t data_type) {
    dnnl_memory_desc_t md {};
    DNN_SAFE_V(dnnl_memory_desc_create_host_scalar(&md, data_type));
    return md;
}

dnnl_status_t dnn_mem_t::init_grouped_md(
        benchdnn_dnnl_wrapper_t<dnnl_memory_desc_t> &md_out, int ndims,
        const dnnl_dims_t dims, dnnl_data_type_t data_type, dnnl_dim_t total,
        const dims_t &strides, dnnl_data_type_t offsets_dt) {
    dnnl_memory_desc_t md {};
#if DNNL_EXPERIMENTAL_GROUPED_MEMORY
    DNN_SAFE_STATUS(dnnl_memory_desc_create_with_grouped_encoding(&md, ndims,
            dims, data_type, total, strides.empty() ? nullptr : strides.data(),
            offsets_dt));
#endif
    md_out.reset(md);
    return dnnl_success;
}

#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL
// From the Intel OpenCL driver private header.
#define BENCHDNN_CL_MEM_FLAGS_INTEL 0x10001
#define BENCHDNN_CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL (1u << 23)
#define BENCHDNN_CL_MEM_COMPRESSED_HINT_INTEL (1u << 21)
#define BENCHDNN_CL_MEM_UNCOMPRESSED_HINT_INTEL (1u << 22)

static void *ocl_malloc_device_compression(const engine_t &engine, size_t sz) {
    using alloc_t = void *(*)(cl_context, cl_device_id, const cl_ulong *,
            size_t, cl_uint, cl_int *);
    cl_context ctx = nullptr;
    cl_device_id dev = nullptr;
    cl_platform_id platform = nullptr;
    cl_ulong max_alloc = 0;
    if (dnnl_ocl_interop_engine_get_context(engine, &ctx) != dnnl_success
            || dnnl_ocl_interop_get_device(engine, &dev) != dnnl_success
            || clGetDeviceInfo(dev, CL_DEVICE_PLATFORM, sizeof(platform),
                       &platform, nullptr)
                    != CL_SUCCESS
            || clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                       sizeof(max_alloc), &max_alloc, nullptr)
                    != CL_SUCCESS)
        return nullptr;
    auto alloc = reinterpret_cast<alloc_t>(
            clGetExtensionFunctionAddressForPlatform(
                    platform, "clDeviceMemAllocINTEL"));
    if (!alloc) return nullptr;
    cl_ulong flags = memory_compression == memory_compression_t::on
            ? BENCHDNN_CL_MEM_COMPRESSED_HINT_INTEL
            : BENCHDNN_CL_MEM_UNCOMPRESSED_HINT_INTEL;
    if (sz > max_alloc) flags |= BENCHDNN_CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL;
    const cl_ulong props[] = {BENCHDNN_CL_MEM_FLAGS_INTEL, flags, 0};
    cl_int err = CL_SUCCESS;
    void *ptr = alloc(ctx, dev, props, sz, 0, &err);
    return err == CL_SUCCESS ? ptr : nullptr;
}
#endif

#if defined(BENCHDNN_SYCL_ZE) || DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
static void *ze_malloc_device_compression(
        ze_context_handle_t ctx, ze_device_handle_t dev, size_t sz) {
    static auto alloc
            = load_ze_fn<decltype(&zeMemAllocDevice)>("zeMemAllocDevice");
    if (!alloc) return nullptr;
    const ze_memory_compression_hints_ext_flags_t flags
            = memory_compression == memory_compression_t::on
            ? ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_COMPRESSED
            : ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED;
    ze_memory_compression_hints_ext_desc_t hint
            = {ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC, nullptr,
                    flags};
    ze_device_mem_alloc_desc_t desc
            = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, &hint, 0, 0};
    void *ptr = nullptr;
    if (alloc(ctx, &desc, sz, 64, dev, &ptr) != ZE_RESULT_SUCCESS)
        return nullptr;
    return ptr;
}

static bool ze_has_compression_hints(ze_driver_handle_t drv) {
    static auto get_exts
            = load_ze_fn<decltype(&zeDriverGetExtensionProperties)>(
                    "zeDriverGetExtensionProperties");
    uint32_t n = 0;
    if (!get_exts || get_exts(drv, &n, nullptr) != ZE_RESULT_SUCCESS)
        return false;
    std::vector<ze_driver_extension_properties_t> exts(n);
    if (get_exts(drv, &n, exts.data()) != ZE_RESULT_SUCCESS) return false;
    return std::any_of(exts.begin(), exts.end(),
            [](const ze_driver_extension_properties_t &e) {
        return !strcmp(e.name, ZE_MEMORY_COMPRESSION_HINTS_EXT_NAME);
    });
}
#endif

#if defined(DNNL_WITH_SYCL) || DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL \
        || DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
static bool use_compression_hint(const engine_t &engine) {
    return !is_cpu(engine) && memory_compression != memory_compression_t::def;
}

// Allocates device USM with the `--memory-compression` hint.
static void *malloc_device_compression(const engine_t &engine, size_t sz) {
#ifdef BENCHDNN_SYCL_ZE
    constexpr auto ze = ::sycl::backend::ext_oneapi_level_zero;
    if (is_sycl_engine(engine)) {
        auto ctx = dnnl::sycl_interop::get_context(engine);
        if (ctx.get_backend() == ze)
            return ze_malloc_device_compression(::sycl::get_native<ze>(ctx),
                    ::sycl::get_native<ze>(
                            dnnl::sycl_interop::get_device(engine)),
                    sz);
    }
#endif
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL
    if (is_opencl_engine(engine))
        return ocl_malloc_device_compression(engine, sz);
#endif
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
    ze_context_handle_t ctx = nullptr;
    ze_device_handle_t dev = nullptr;
    if (is_ze_engine(engine)
            && dnnl_ze_interop_engine_get_context(engine, &ctx) == dnnl_success
            && dnnl_ze_interop_engine_get_device(engine, &dev) == dnnl_success)
        return ze_malloc_device_compression(ctx, dev, sz);
#endif
    return nullptr;
}
#endif

bool is_memory_compression_supported(const engine_t &engine) {
#ifdef BENCHDNN_SYCL_ZE
    constexpr auto ze = ::sycl::backend::ext_oneapi_level_zero;
    if (is_sycl_engine(engine)) {
        auto dev = dnnl::sycl_interop::get_device(engine);
        return dev.get_backend() == ze
                && ze_has_compression_hints(
                        ::sycl::get_native<ze>(dev.get_platform()));
    }
#endif
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL
    // No extension string for the hints: probe an allocation.
    if (is_opencl_engine(engine)) {
        void *ptr = ocl_malloc_device_compression(engine, 64);
        if (ptr) dnnl_impl_xpu_ocl_usm_free(engine, ptr);
        return ptr != nullptr;
    }
#endif
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
    ze_driver_handle_t drv = nullptr;
    if (is_ze_engine(engine)
            && dnnl_ze_interop_engine_get_driver(engine, &drv) == dnnl_success)
        return ze_has_compression_hints(drv);
#endif
    return false;
}

#ifdef DNNL_WITH_SYCL
static void sycl_free(const engine_t &engine, void *ptr, bool is_hint_alloc) {
    auto ctx = dnnl::sycl_interop::get_context(engine);
#ifdef BENCHDNN_SYCL_ZE
    // Allocated by Level Zero, not known to the SYCL runtime.
    if (is_hint_alloc) {
        constexpr auto ze = ::sycl::backend::ext_oneapi_level_zero;
        static auto mem_free = load_ze_fn<decltype(&zeMemFree)>("zeMemFree");
        if (ptr && mem_free) mem_free(::sycl::get_native<ze>(ctx), ptr);
        return;
    }
#endif
    ::sycl::free(ptr, ctx);
}
#endif

int dnn_mem_t::initialize_memory_create_sycl(const handle_info_t &handle_info) {
#ifdef DNNL_WITH_SYCL
    if (handle_info.is_host_ptr) {
        // Ignore memory_kind with host pointers and force USM.
        const int nhandles = query_md_num_handles(md_);
        std::vector<void *> handles(nhandles, handle_info.ptr);
        DNN_SAFE(dnnl_sycl_interop_memory_create_v2(&m_, md_, engine_,
                         dnnl_sycl_interop_usm, (int)handles.size(),
                         handles.data()),
                CRIT);

        // Register device memory, happens on CPU SYCL path.
        for (int i = 0; i < nhandles; i++) {
            size_t sz = dnnl_memory_desc_get_size_v2(md_, i);
            DNN_SAFE(dnnl_memory_get_data_handle_v2(m_, &handles[i], i), CRIT);
            memory_registry_t::get_instance().add_device(handles[i], sz);
        }

        return OK;
    }

    auto md_padded = pad_memory_desc(md_, &is_canary_protected_);
    if (!md_padded) md_padded = md_;

    is_hint_alloc_ = use_compression_hint(engine_);
    const auto kind
            = is_hint_alloc_ ? memory_kind_ext_t::usm_device : memory_kind;
    switch (kind) {
        case memory_kind_ext_t::usm:
        case memory_kind_ext_t::buffer: {
            dnnl_sycl_interop_memory_kind_t mem_kind
                    = (memory_kind == memory_kind_ext_t::usm
                                    ? dnnl_sycl_interop_usm
                                    : dnnl_sycl_interop_buffer);
            const int nhandles = query_md_num_handles(md_);
            std::vector<void *> handles(nhandles, handle_info.ptr);
            DNN_SAFE(dnnl_sycl_interop_memory_create_v2(&m_padded_, md_padded,
                             engine_, mem_kind, (int)handles.size(),
                             handles.data()),
                    CRIT);
            SAFE(init_memory(&m_, md_, m_padded_), CRIT);
            break;
        }
        case memory_kind_ext_t::usm_device:
        case memory_kind_ext_t::usm_shared: {
            SAFE(handle_info.is_allocate() ? OK : FAIL, CRIT);
            is_data_owner_ = true;

            auto dev = dnnl::sycl_interop::get_device(engine_);
            auto ctx = dnnl::sycl_interop::get_context(engine_);

            const int nhandles = query_md_num_handles(md_);
            for (int i = 0; i < nhandles; i++) {
                size_t sz = dnnl_memory_desc_get_size_v2(md_padded, i);
                if (is_hint_alloc_) {
                    data_.push_back(malloc_device_compression(engine_, sz));
                } else if (kind == memory_kind_ext_t::usm_device) {
                    data_.push_back(::sycl::malloc_device(sz, dev, ctx));
                } else {
                    data_.push_back(::sycl::malloc_shared(sz, dev, ctx));
                }
                if (sz > 0 && !data_[i]) {
                    for (void *p : data_)
                        sycl_free(engine_, p, is_hint_alloc_);
                    DNN_SAFE(dnnl_out_of_memory, CRIT);
                }
            }
            DNN_SAFE(dnnl_sycl_interop_memory_create_v2(&m_padded_, md_padded,
                             engine_, dnnl_sycl_interop_usm, (int)data_.size(),
                             data_.data()),
                    CRIT);
            SAFE(init_memory(&m_, md_, m_padded_), CRIT);
            break;
        }
        default: assert(!"not expected");
    }
    if (md_padded != md_) DNN_SAFE(dnnl_memory_desc_destroy(md_padded), CRIT);

#else
    (void)handle_info;
#endif
    return OK;
}

int dnn_mem_t::initialize_memory_create_opencl(
        const handle_info_t &handle_info) {
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL
    if (handle_info.is_host_ptr) {
        // Ignore memory_kind with host pointers and force USM.
        const int nhandles = query_md_num_handles(md_);
        std::vector<void *> handles(nhandles, handle_info.ptr);
        DNN_SAFE(dnnl_ocl_interop_memory_create_v2(&m_, md_, engine_,
                         dnnl_ocl_interop_usm, (int)handles.size(),
                         handles.data()),
                CRIT);
        return OK;
    }

    SAFE(handle_info.is_allocate() ? OK : FAIL, CRIT);

    auto md_padded = pad_memory_desc(md_, &is_canary_protected_);
    if (!md_padded) md_padded = md_;

    is_hint_alloc_ = use_compression_hint(engine_);
    const auto kind
            = is_hint_alloc_ ? memory_kind_ext_t::usm_device : memory_kind;
    switch (kind) {
        case memory_kind_ext_t::usm:
        case memory_kind_ext_t::buffer: {
            dnnl_ocl_interop_memory_kind_t mem_kind
                    = (memory_kind == memory_kind_ext_t::usm
                                    ? dnnl_ocl_interop_usm
                                    : dnnl_ocl_interop_buffer);
            const int nhandles = query_md_num_handles(md_);
            std::vector<void *> handles(nhandles, handle_info.ptr);
            DNN_SAFE(dnnl_ocl_interop_memory_create_v2(&m_padded_, md_padded,
                             engine_, mem_kind, (int)handles.size(),
                             handles.data()),
                    CRIT);
            SAFE(init_memory(&m_, md_, m_padded_), CRIT);
            break;
        }
        case memory_kind_ext_t::usm_device:
        case memory_kind_ext_t::usm_shared: {
            is_data_owner_ = true;

            const int nhandles = query_md_num_handles(md_);
            for (int i = 0; i < nhandles; i++) {
                size_t sz = dnnl_memory_desc_get_size_v2(md_padded, i);
                if (is_hint_alloc_) {
                    data_.push_back(malloc_device_compression(engine_, sz));
                } else if (kind == memory_kind_ext_t::usm_device) {
                    data_.push_back(
                            dnnl_impl_xpu_ocl_usm_malloc_device(engine_, sz));
                } else {
                    data_.push_back(
                            dnnl_impl_xpu_ocl_usm_malloc_shared(engine_, sz));
                }

                if (sz > 0 && !data_[i]) {
                    for (void *p : data_)
                        dnnl_impl_xpu_ocl_usm_free(engine_, p);
                    DNN_SAFE(dnnl_out_of_memory, CRIT);
                }
            }
            DNN_SAFE(dnnl_ocl_interop_memory_create_v2(&m_padded_, md_padded,
                             engine_, dnnl_ocl_interop_usm, (int)data_.size(),
                             data_.data()),
                    CRIT);
            SAFE(init_memory(&m_, md_, m_padded_), CRIT);
            break;
        }
        default: assert(!"not expected");
    }
    if (md_padded != md_) DNN_SAFE(dnnl_memory_desc_destroy(md_padded), CRIT);
#else
    (void)handle_info;
#endif
    return OK;
}

int dnn_mem_t::initialize_memory_create_ze(const handle_info_t &handle_info) {
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
    if (handle_info.is_host_ptr) {
        const int nhandles = query_md_num_handles(md_);
        std::vector<void *> handles(nhandles, handle_info.ptr);
        DNN_SAFE(dnnl_ze_interop_memory_create(&m_, md_, engine_,
                         (int)handles.size(), handles.data()),
                CRIT);
        return OK;
    }

    SAFE(handle_info.is_allocate() ? OK : FAIL, CRIT);

    auto md_padded = pad_memory_desc(md_, &is_canary_protected_);
    if (!md_padded) md_padded = md_;

    is_hint_alloc_ = use_compression_hint(engine_);
    const auto kind
            = is_hint_alloc_ ? memory_kind_ext_t::usm_device : memory_kind;
    switch (kind) {
        case memory_kind_ext_t::usm: {
            const int nhandles = query_md_num_handles(md_);
            std::vector<void *> handles(nhandles, handle_info.ptr);
            DNN_SAFE(dnnl_ze_interop_memory_create(&m_padded_, md_padded,
                             engine_, (int)handles.size(), handles.data()),
                    CRIT);
            SAFE(init_memory(&m_, md_, m_padded_), CRIT);
            break;
        }
        case memory_kind_ext_t::usm_device:
        case memory_kind_ext_t::usm_shared: {
            is_data_owner_ = true;

            const int nhandles = query_md_num_handles(md_);
            for (int i = 0; i < nhandles; i++) {
                size_t sz = dnnl_memory_desc_get_size_v2(md_padded, i);
                if (is_hint_alloc_) {
                    data_.push_back(malloc_device_compression(engine_, sz));
                } else if (kind == memory_kind_ext_t::usm_device) {
                    data_.push_back(
                            dnnl_impl_xpu_ze_usm_malloc_device(engine_, sz));
                } else {
                    data_.push_back(
                            dnnl_impl_xpu_ze_usm_malloc_shared(engine_, sz));
                }

                if (sz > 0 && !data_[i]) {
                    for (void *p : data_)
                        dnnl_impl_xpu_ze_usm_free(engine_, p);
                    DNN_SAFE(dnnl_out_of_memory, CRIT);
                }
            }
            DNN_SAFE(dnnl_ze_interop_memory_create(&m_padded_, md_padded,
                             engine_, (int)data_.size(), data_.data()),
                    CRIT);
            SAFE(init_memory(&m_, md_, m_padded_), CRIT);
            break;
        }
        case memory_kind_ext_t::buffer:
            assert(!"unsupported memory kind");
            break;
        default: assert(!"not expected");
    }
    if (md_padded != md_) DNN_SAFE(dnnl_memory_desc_destroy(md_padded), CRIT);
#else
    (void)handle_info;
#endif
    return OK;
}

int dnn_mem_t::initialize_memory_create(const handle_info_t &handle_info) {
    bool is_sycl = is_sycl_engine(engine_);
    bool is_opencl = is_opencl_engine(engine_);
    bool is_ze = is_ze_engine(engine_);

    if (handle_info.is_host_ptr) {
        // Host pointer can be used with CPU memory only.
        // XXX: assumption is that SYCL can work with native host pointers.
        SAFE(is_cpu(engine_) ? OK : FAIL, CRIT);
    }

    const int nhandles = query_md_num_handles(md_);

    if (is_cpu(engine_) && handle_info.is_allocate() && !is_sycl) {
        // Allocate memory for native runtime directly.
        is_data_owner_ = true;

        assert(handle_info.alignment != 0);
        for (int i = 0; i < nhandles; i++) {
            size_t sz = dnnl_memory_desc_get_size_v2(md_, i);
            data_.push_back(zmalloc(sz, handle_info.alignment));
        }
        if (std::any_of(
                    data_.cbegin(), data_.cend(), [](void *p) { return !p; })) {
            for (void *p : data_)
                zfree(p);
            DNN_SAFE(dnnl_out_of_memory, CRIT);
        }
        DNN_SAFE(dnnl_memory_create_v2(
                         &m_, md_, engine_, (int)data_.size(), data_.data()),
                CRIT);

    } else if (is_sycl) {
        SAFE(initialize_memory_create_sycl(handle_info), CRIT);
    } else if (is_opencl) {
        SAFE(initialize_memory_create_opencl(handle_info), CRIT);
    } else if (is_ze) {
        SAFE(initialize_memory_create_ze(handle_info), CRIT);
    } else {
        is_data_owner_ = false;
        std::vector<void *> handles(nhandles, handle_info.ptr);
        DNN_SAFE(dnnl_memory_create_v2(&m_, md_, engine_, (int)handles.size(),
                         handles.data()),
                CRIT);
    }
    return OK;
}

int dnn_mem_t::initialize(bool prefill, const handle_info_t &handle_info) {
    SAFE(initialize_memory_create(handle_info), CRIT);

    // In single-run/simulation mode, data values are not important since no
    // correctness check is performed, so input data fill-in (and the associated
    // map/unmap) is skipped to reduce overhead. The `no_ref_memory` modifier is
    // set alongside `--mode=S` so the cleanup path skips unmapping. Sparse memory
    // objects rely on metadata buffers that must always be filled to avoid
    // out-of-bounds access, so they fall through to the regular handling.
    if (has_bench_mode_bit(mode_bit_t::sim) && !is_sparse_md()) return OK;

    // If the memory object doesn't own its buffers, nothing to do.
    if (!handle_info.is_allocate()) return OK;

    // Memory objects consisting of several buffers can rely on indirect
    // data access through metadata (e.g., sparse memory objects).
    // Filling metadata buffers with random values can lead to accessing an
    // address location not controlled by the process. Thus, such metadata
    // buffers must be always properly filled according to the driver rules.
    // Filling buffers requires them to be mapped.
    // To save code on updating every case separately, update the logic in
    // this common place.
    // ANCHOR: FILL_SPARSE_METADATA.
    const bool mem_has_indirect_access = is_sparse_md();
    const bool no_ref_memory
            = has_bench_mode_modifier(mode_modifier_t::no_ref_memory);
    const bool need_map = !no_ref_memory || mem_has_indirect_access;
    // TODO: consider enabling broadly for perf mode.
    const bool skip_magic_fill = no_ref_memory
            || cold_cache_input.cold_cache_mode_
                    != default_cold_cache_input().cold_cache_mode_;
    if (!skip_magic_fill) map();

    const int nhandles = query_md_num_handles(md_);
    for (int i = 0; i < nhandles; i++) {
        size_t sz = dnnl_memory_desc_get_size_v2(md_, i);
        if (is_canary_protected_) sz = pad_memory_size(sz);

        // Do not fill a memory if its size is zero. Moreover, memset
        // expects defined pointer, nullptr is not allowed.
        if (sz == 0 || !prefill) continue;

        // Avoid costy data reorders for cold cache mode when
        // initializing cold cache buffers.
        if (skip_magic_fill) {
            // Skips sparse metadata (i > 0).
            const bool use_fill = no_ref_memory && i == 0;
            SAFE(memset_by_input(*this,
                         use_fill ? fill_input : fill_input_t::random, sz, i),
                    WARN);
        } else {
            // Fill memory with a magic number (NAN for fp data types)
            // to catch possible uninitialized access.
            ::memset(mapped_ptrs_[i], dnnl_mem_default_value, sz);
        }
    }
    if (skip_magic_fill && need_map) map();

    return OK;
}

dnn_mem_t::dnn_mem_t(const_dnnl_memory_desc_t md) {
    uint64_t dummy = 0x3F3F3F3F3F3F3F3F;
    active_ = (initialize_by_host_scalar(md, &dummy) == OK);
}

int dnn_mem_t::initialize_by_host_scalar(
        const_dnnl_memory_desc_t md, void *value) {
    dnnl_format_kind_t format_kind = query_md_format_kind(md);
    if (format_kind != dnnl_format_kind_host_scalar) return FAIL;

    auto status = dnnl_memory_desc_clone(&md_, md);
    (void)status;
    assert(status == dnnl_success);

    status = dnnl_memory_create_host_scalar(&m_, md_, value);
    assert(status == dnnl_success);

    // Map the memory for compatibility,
    // allowing data to be accessed just like a regular memory object
    map();

    return (status == dnnl_success) ? OK : FAIL;
}

static int cleanup_sycl(const engine_t &engine, const std::vector<void *> &data,
        bool is_hint_alloc) {
#ifdef DNNL_WITH_SYCL
    for (void *p : data)
        sycl_free(engine, p, is_hint_alloc);
#endif
    return OK;
}

static int cleanup_opencl(
        const engine_t &engine, const std::vector<void *> &data) {
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL
    for (void *p : data)
        dnnl_impl_xpu_ocl_usm_free(engine, p);
#endif
    return OK;
}

static int cleanup_ze(const engine_t &engine, const std::vector<void *> &data) {
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_ZE
    for (void *p : data)
        dnnl_impl_xpu_ze_usm_free(engine, p);
#endif
    return OK;
}

int dnn_mem_t::cleanup() {
    if (!active_) return OK;
    if (!has_bench_mode_modifier(mode_modifier_t::no_ref_memory)) unmap();

    // Unregister device memory.
    // Done it here to account memory allocated inside the library for
    // correspondent memory objects.
    if (is_sycl_engine(engine_) || is_opencl_engine(engine_)
            || is_ze_engine(engine_)) {
        const int nhandles = query_md_num_handles(md_);
        std::vector<void *> handles(nhandles);
        for (int i = 0; i < nhandles; i++) {
            size_t sz = dnnl_memory_desc_get_size_v2(md_, i);
            DNN_SAFE(dnnl_memory_get_data_handle_v2(m_, &handles[i], i), CRIT);
            memory_registry_t::get_instance().remove_device(handles[i], sz);
        }
    }

    DNN_SAFE(dnnl_memory_desc_destroy(md_), CRIT);
    DNN_SAFE(dnnl_memory_destroy(m_), CRIT);
    if (is_data_owner_) {
        if (is_sycl_engine(engine_)) {
            SAFE(cleanup_sycl(engine_, data_, is_hint_alloc_), CRIT);
        } else if (is_opencl_engine(engine_)) {
            SAFE(cleanup_opencl(engine_, data_), CRIT);
        } else if (is_ze_engine(engine_)) {
            SAFE(cleanup_ze(engine_, data_), CRIT);
        } else {
            for (void *p : data_)
                zfree(p);
        }
    }
    DNN_SAFE(dnnl_memory_destroy(m_padded_), CRIT);
    return OK;
}

void dnn_mem_t::set_dt(dnnl_data_type_t dt) const {
    // NOLINTNEXTLINE(readability-make-member-function-const)
    dnnl_memory_desc_set_data_type(md_, dt);
}

// Queries from memory descriptor.
int dnn_mem_t::ndims() const {
    return query_md_ndims(md_);
}

// Can't merge two below because compiler doesn't like conversion from
// pointer to reference type.
const dnnl_dims_t &dnn_mem_t::dims() const {
    return query_md_dims(md_);
}

const dnnl_dims_t &dnn_mem_t::padded_dims() const {
    return query_md_padded_dims(md_);
}

dnnl_data_type_t dnn_mem_t::dt(int buffer_index) const {
    return query_md_data_type(md_, buffer_index);
}

const dnnl_dims_t &dnn_mem_t::padded_offsets() const {
    return query_md_padded_offsets(md_);
}

dnnl_dim_t dnn_mem_t::offset0() const {
    return query_md_submemory_offset(md_);
}

dnnl_format_kind_t dnn_mem_t::format_kind() const {
    return query_md_format_kind(md_);
}

const dnnl_dims_t &dnn_mem_t::strides() const {
    return query_md_strides(md_);
}

int dnn_mem_t::inner_nblks() const {
    return query_md_inner_nblks(md_);
}

const dnnl_dims_t &dnn_mem_t::inner_blks() const {
    return query_md_inner_blks(md_);
}

const dnnl_dims_t &dnn_mem_t::inner_idxs() const {
    return query_md_inner_idxs(md_);
}

namespace {
// A loop of the traversal of a blocked memory in the physical order.
struct phys_loop_t {
    int dim; // Logical dimension the loop belongs to.
    dnnl_dim_t size;
    dnnl_dim_t stride;
    dnnl_dim_t pos_stride; // Contribution to the logical position of `dim`.
};

// Returns the loops of a blocked memory from the outermost to the innermost.
// Unit loops are dropped as they don't change positions or offsets.
std::vector<phys_loop_t> get_phys_loops(const dnn_mem_t &mem) {
    const int ndims = mem.ndims();
    const int nblks = mem.inner_nblks();
    const auto &pdims = mem.padded_dims();
    const auto &blks = mem.inner_blks();
    const auto &idxs = mem.inner_idxs();

    dnnl_dims_t blk_size;
    std::fill(blk_size, blk_size + ndims, 1);
    for (int iblk = 0; iblk < nblks; ++iblk)
        blk_size[idxs[iblk]] *= blks[iblk];

    std::vector<phys_loop_t> outer;
    for (int d = 0; d < ndims; ++d) {
        const auto size = pdims[d] / blk_size[d];
        if (size > 1) outer.push_back({d, size, mem.strides()[d], blk_size[d]});
    }
    std::stable_sort(outer.begin(), outer.end(),
            [](const phys_loop_t &a, const phys_loop_t &b) {
        return a.stride > b.stride;
    });

    std::vector<phys_loop_t> inner;
    dnnl_dims_t pos_stride;
    std::fill(pos_stride, pos_stride + ndims, 1);
    dnnl_dim_t stride = 1;
    for (int iblk = nblks - 1; iblk >= 0; --iblk) {
        const int d = static_cast<int>(idxs[iblk]);
        if (blks[iblk] > 1)
            inner.push_back({d, blks[iblk], stride, pos_stride[d]});
        stride *= blks[iblk];
        pos_stride[d] *= blks[iblk];
    }

    outer.insert(outer.end(), inner.rbegin(), inner.rend());
    if (outer.empty()) outer.push_back({0, 1, 1, 1});
    return outer;
}

// Returns whether all bits of `v` are zero, except the most significant one
// when `ignore_sign` is set.
template <typename T>
bool is_zero_bits(T v, bool ignore_sign) {
    return static_cast<T>(v << static_cast<int>(ignore_sign)) == 0;
}

// Returns whether all bits of `n` elements of type `T` located at `p` with
// `stride` (in elements) are zero, except the most significant ones when
// `ignore_sign` is set.
template <typename T>
bool is_strided_zero(
        const uint8_t *p, dnnl_dim_t stride, dnnl_dim_t n, bool ignore_sign) {
    T acc = 0;
    for (dnnl_dim_t i = 0; i < n; ++i) {
        T v;
        std::memcpy(&v, p + i * stride * sizeof(T), sizeof(T));
        acc |= v;
    }
    return is_zero_bits(acc, ignore_sign);
}

// Calls `f(offset, i_beg, pos)` for every run in `[run_beg, run_end)` of the
// innermost loop that has padded elements. Those are the run elements
// `i_beg <= i < last.size` located at `offset + i * last.stride`, where `last`
// is the innermost loop; `pos` is the position of the run element 0. Handing
// over whole runs lets the caller hoist per-element dispatch out of its loop.
// Walking in the physical order keeps memory accesses sequential, and an
// odometer over the outer loops keeps the index math away from the per-element
// path.
template <typename F>
void for_each_padded_run(const std::vector<phys_loop_t> &loops,
        const dnnl_dim_t *dims, dnnl_dim_t offset0, dnnl_dim_t run_beg,
        dnnl_dim_t run_end, const F &f) {
    const int nouter = static_cast<int>(loops.size()) - 1;
    const auto &last = loops.back();

    // Runs are as short as the innermost block (often 4 elements), so the
    // position, offset, and the number of padded dims besides `last.dim` are
    // updated incrementally rather than rebuilt from all loops for every run.
    std::vector<dnnl_dim_t> idx(nouter);
    dnnl_dims_t pos = {};
    dnnl_dim_t off = offset0;
    int n_padded_dims = 0;
    const auto move = [&](const phys_loop_t &loop, dnnl_dim_t n) {
        const int d = loop.dim;
        const bool was_padded = d != last.dim && pos[d] >= dims[d];
        pos[d] += n * loop.pos_stride;
        off += n * loop.stride;
        const bool is_padded = d != last.dim && pos[d] >= dims[d];
        n_padded_dims += static_cast<int>(is_padded) - was_padded;
    };

    dnnl_dim_t rem = run_beg;
    for (int j = nouter - 1; j >= 0; --j) {
        idx[j] = rem % loops[j].size;
        rem /= loops[j].size;
        move(loops[j], idx[j]);
    }

    // A run is fully real when no other dim is padded and its last element
    // along `last.dim` is real.
    const dnnl_dim_t run_span = (last.size - 1) * last.pos_stride;
    for (dnnl_dim_t run = run_beg; run < run_end; ++run) {
        const dnnl_dim_t base = pos[last.dim];
        const dnnl_dim_t n_real = dims[last.dim] - base;
        if (n_padded_dims > 0 || n_real <= run_span) {
            // Only the tail of a run may be padded when other dims are real.
            const dnnl_dim_t i_beg = (n_padded_dims > 0 || n_real <= 0)
                    ? 0
                    : div_up(n_real, last.pos_stride);
            f(off, i_beg, static_cast<const dnnl_dim_t *>(pos));
        }

        for (int j = nouter - 1; j >= 0; --j) {
            if (++idx[j] < loops[j].size) {
                move(loops[j], 1);
                break;
            }
            move(loops[j], -(loops[j].size - 1));
            idx[j] = 0;
        }
    }
}
} // namespace

int check_zero_padding(
        const dnn_mem_t &mem, int arg, res_t *res, int *error_count) {
    const int ndims = mem.ndims();
    const auto &dims = mem.dims();
    const auto &pdims = mem.padded_dims();

    if (error_count != nullptr) *error_count = 0;
    if (ndims == 0) return OK;
    if (mem.format_kind() != dnnl_blocked) return OK;
    if (std::equal(dims, dims + ndims, pdims)) return OK;
    if (mem.nelems(/* with_padded_dims = */ true) == 0) return OK;

    BENCHDNN_PRINT(8, "[CHECK_ZERO_PAD]: Arg:%d\n", exec_arg2data_kind(arg));

    const auto loops = get_phys_loops(mem);
    const auto offset0 = mem.offset0();
    const auto nruns
            = mem.nelems(/* with_padded_dims = */ true) / loops.back().size;
    const auto dt = mem.dt();
    void *data = mem.get_mapped_pointer<void>();

    // Comparing bits is cheaper than converting every element to f32. Sub-byte
    // elements don't own whole bytes and keep the conversion.
    const bool is_sub_byte = is_subbyte_type(dt);
    const size_t dt_size = is_sub_byte ? 0 : dnnl_data_type_size(dt);
    // A negative zero doesn't change the result of any computation over the
    // padded area, so it is a valid padding value. The most significant bit of
    // `e8m0` and `boolean` is a value bit, not a sign.
    const bool ignore_sign = dt == dnnl_f64 || dt == dnnl_f32 || dt == dnnl_bf16
            || dt == dnnl_f16 || dt == dnnl_f8_e5m2 || dt == dnnl_f8_e4m3;
    auto is_zero = [&](dnnl_dim_t off) -> bool {
        if (is_sub_byte) return get_element(dt, off, data) == 0;
        const auto *p = static_cast<const uint8_t *>(data) + off * dt_size;
        switch (dt_size) {
            case 1: return is_zero_bits(*p, ignore_sign);
            case 2: {
                uint16_t v;
                std::memcpy(&v, p, sizeof(v));
                return is_zero_bits(v, ignore_sign);
            }
            case 4: {
                uint32_t v;
                std::memcpy(&v, p, sizeof(v));
                return is_zero_bits(v, ignore_sign);
            }
            case 8: {
                uint64_t v;
                std::memcpy(&v, p, sizeof(v));
                return is_zero_bits(v, ignore_sign);
            }
            default: assert(!"unexpected data type size"); return false;
        }
    };

    const auto &last = loops.back();
    // A single check of the bits OR-ed over the run keeps the size dispatch out
    // of the per-element loop.
    auto is_run_zero = [&](dnnl_dim_t off, dnnl_dim_t i_beg) -> bool {
        const auto *p = static_cast<const uint8_t *>(data) + off * dt_size;
        const dnnl_dim_t n = last.size - i_beg;
        p += i_beg * last.stride * dt_size;
        switch (dt_size) {
            case 1:
                return is_strided_zero<uint8_t>(p, last.stride, n, ignore_sign);
            case 2:
                return is_strided_zero<uint16_t>(
                        p, last.stride, n, ignore_sign);
            case 4:
                return is_strided_zero<uint32_t>(
                        p, last.stride, n, ignore_sign);
            case 8:
                return is_strided_zero<uint64_t>(
                        p, last.stride, n, ignore_sign);
            default:
                for (dnnl_dim_t i = i_beg; i < last.size; ++i)
                    if (!is_zero(off + i * last.stride)) return false;
                return true;
        }
    };

    int errors = 0;
    std::atomic<int> ok(true);

    const int64_t nchunks = benchdnn_get_max_threads();
    benchdnn_parallel_nd(nchunks, [&](int64_t ichunk) {
        const auto run_beg = nruns * ichunk / nchunks;
        const auto run_end = nruns * (ichunk + 1) / nchunks;
        for_each_padded_run(loops, dims, offset0, run_beg, run_end,
                [&](dnnl_dim_t off, dnnl_dim_t i_beg, const dnnl_dim_t *) {
            if (!is_run_zero(off, i_beg)) ok = false;
        });
    });

    // Run the check one more time to report incorrect elements. This check
    // is sequential.
    if (!ok) {
        for_each_padded_run(loops, dims, offset0, 0, nruns,
                [&](dnnl_dim_t off, dnnl_dim_t i_beg,
                        const dnnl_dim_t *run_pos) {
            dnnl_dims_t pos;
            std::copy(run_pos, run_pos + DNNL_MAX_NDIMS, pos);
            for (dnnl_dim_t i = i_beg; i < last.size; ++i) {
                const dnnl_dim_t idx = off + i * last.stride;
                pos[last.dim] = run_pos[last.dim] + i * last.pos_stride;
                bool idx_ok = is_zero(idx);
                if (!idx_ok) errors++;

                const bool dump = (!idx_ok && (errors < 10 || verbose >= 10))
                        || (verbose >= 99);
                if (dump) {
                    BENCHDNN_PRINT(0,
                            "[%4ld][arg:%d]"
                            "[" IFMT "," IFMT "," IFMT "," IFMT "," IFMT
                            "," IFMT "] fp:  0.f dt:% 9.6g \n",
                            (long)idx, arg, pos[0], pos[1], pos[2], pos[3],
                            pos[4], pos[5], mem.get_elem(idx));
                }
            }
        });
    }

    if (!ok) {
        BENCHDNN_PRINT(0, "@@@ [arg:%d] check_zero_padding failed\n", arg);
        if (res) res->state = FAILED;
    }

    if (error_count != nullptr) *error_count = errors;

    return ok ? OK : FAIL;
}

int check_buffer_overwrite(const dnn_mem_t &mem, int arg, res_t *res) {
    if (!mem.is_canary_protected()) return OK;

    size_t sz = mem.size();
    size_t sz_padded = mem.pad_memory_size(sz);

    auto *mem_ptr = (const uint8_t *)mem;
    for (size_t i = sz; i < sz_padded; i++) {
        if (mem_ptr[i] == dnnl_mem_default_value) continue;

        BENCHDNN_PRINT(0,
                "@@@ [arg:%d] check_buffer_overwrite failed. Expected: %d at "
                "byte: %lld but found: %d\n",
                arg, dnnl_mem_default_value, (long long)i, mem_ptr[i]);
        if (res) res->state = FAILED;
        return FAIL;
    }
    return OK;
}

// Returns physical offset by logical one. Logical offset is represented by an
// array pos. If is_pos_padded is true pos represents the position in already
// padded area.
dnnl_dim_t md_off_v(
        const dnn_mem_t &mem, const dnnl_dims_t pos, bool is_pos_padded) {
    assert(mem.format_kind() == dnnl_blocked);

    dnnl_dims_t pos_copy = {0};
    for (int d = 0; d < mem.ndims(); ++d)
        pos_copy[d] = pos[d] + (is_pos_padded ? 0 : mem.padded_offsets()[d]);

    dnnl_dim_t phys_offset = mem.offset0();

    const int nblks = mem.inner_nblks();
    if (nblks > 0) {
        const auto &inner_idxs = mem.inner_idxs();
        const auto &inner_blks = mem.inner_blks();
        dnnl_dim_t blk_stride = 1;
        for (int iblk = nblks - 1; iblk >= 0; --iblk) {
            const int d = inner_idxs[iblk];

            dnnl_dim_t p = pos_copy[d] % inner_blks[iblk];
            pos_copy[d] /= inner_blks[iblk];

            phys_offset += p * blk_stride;
            blk_stride *= inner_blks[iblk];
        }
    }

    for (int d = 0; d < mem.ndims(); ++d) {
        const dnnl_dim_t p = pos_copy[d];
        phys_offset += p * mem.strides()[d];
    }

    return phys_offset;
}

bool has_sparse_md(const dnn_mem_map_t &dnn_mem_map) {
    for (const auto &e : dnn_mem_map) {
        const auto &m = e.second;
        if (m.is_sparse_md()) return true;
    }
    return false;
}

bool has_grouped_encoding(const_dnnl_memory_desc_t md) {
#if DNNL_EXPERIMENTAL_GROUPED_MEMORY
    return query_md_sparse_encoding(md) == dnnl_grouped;
#else
    return false;
#endif
}

void get_logical_dims(const_dnnl_memory_desc_t md, dnnl_dims_t dims, int mask) {
    const auto &md_dims = query_md_dims(md);
    std::copy(md_dims, md_dims + DNNL_MAX_NDIMS, dims);
#if DNNL_EXPERIMENTAL_GROUPED_MEMORY
    // Only grouped mds have the placeholder, so the encoding isn't queried
    const int ndims = query_md_ndims(md);
    if (ndims != 3) return;
    const bool var_m = md_dims[ndims - 2] == DNNL_VARIABLE_DIM_VAL;
    if (!var_m && md_dims[ndims - 1] != DNNL_VARIABLE_DIM_VAL) return;
    const int var_dim = var_m ? ndims - 2 : ndims - 1;
    dims[var_dim] = query_md_nnz(md) / md_dims[3 - var_dim];
    if (mask & (1 << var_dim)) dims[0] = 1;
#endif
}

dnnl_memory_desc_t clone_md(const_dnnl_memory_desc_t md) {
    dnnl_memory_desc_t cloned_md;
    auto status = dnnl_memory_desc_clone(&cloned_md, md);
    if (status != dnnl_success) return nullptr;
    return cloned_md;
}

// A md with runtime dimensions has no size. Memories for such mds can be
// created from `base_prb_t::get_md()`, so callers with a `base_prb_t` pass
// that md to get the size of what is actually allocated.
size_t get_logical_size(const_dnnl_memory_desc_t md) {
    const auto ndims = query_md_ndims(md);
    if (ndims == 0) return 0;

    const auto dims = query_md_dims(md);
    int64_t nelems = 1;
    if (has_grouped_encoding(md)) {
        // Grouped values are `total` long along the variable dim
        nelems = query_md_nnz(md);
    } else {
        for (int i = 0; i < ndims; ++i) {
            if (dims[i] == DNNL_RUNTIME_DIM_VAL) return 0;
            nelems *= dims[i];
        }
    }

    const auto dt = query_md_data_type(md);
    const size_t dt_size = dnnl_data_type_size(dt);
    const size_t dt_bits = bits_dt(dt);
    const size_t elems_in_byte = div_up(size_t(8), dt_bits);
    return div_up(static_cast<size_t>(nelems) * dt_size, elems_in_byte);
}
