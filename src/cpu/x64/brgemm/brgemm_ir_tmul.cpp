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

// The TMUL compute path of the IR-based BRGEMM kernel.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "common/c_types_map.hpp"
#include "common/type_helpers.hpp"
#include "common/utils.hpp"

#include "cpu/platform.hpp"
#include "cpu/x64/brgemm/brgemm_ir_compute_path.hpp"
#include "cpu/x64/ir/ir.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
namespace brgemm_ir {

namespace {

struct tmul_compute_path_t : public compute_path_t {
    tmul_compute_path_t(ir::ir_t &ir, const conf_t &cfg)
        : a_stride_(ir.new_gpr())
        , b_stride_(ir.new_gpr())
        , c_stride_(ir.new_gpr()) {
        ir.mov_imm(a_stride_, cfg.a_off(1, 0));
        ir.mov_imm(b_stride_, cfg.b_off(cfg.compute_path.vnni_granularity, 0));
        ir.mov_imm(c_stride_, cfg.c_off(1, 0));

        // Only the post-ops nest passes its accumulators to the output path.
        if (cfg.are_post_ops_applicable()) {
            buf_ptr_ = ir.new_gpr();
            ir.load_param(buf_ptr_, offsetof(brgemm_kernel_params_t, ptr_buf));
            buf_stride_ = ir.new_gpr();
            ir.mov_imm(buf_stride_, buf_row_size(cfg));
        }
    }

    bool loads_accumulators() const override { return true; }
    bool stores_accumulators() const override { return true; }
    bool passes_block_in_parts() const override { return true; }

    // Average code size over `n_ops()` of built unrolled TMUL kernels.
    double code_bytes_per_op() const override { return 7.5; }

    // One tile per (M tile, N tile) of the block, in row order.
    std::vector<ir::vreg_t> init_accumulators(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &blk, const prev_block_t &prev) const override {
        return create_accumulators(ir, cfg, blk, ir::vreg_t::none, prev);
    }

    std::vector<ir::vreg_t> load_accumulators(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &blk, ir::vreg_t c_ptr,
            const prev_block_t &prev) const override {
        return create_accumulators(ir, cfg, blk, c_ptr, prev);
    }

    void store_accumulators(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &blk, const std::vector<ir::vreg_t> &acc,
            ir::vreg_t c_ptr) const override {

        for (int i = 0; i < (int)acc.size(); i++) {
            store_accumulator(ir, cfg, blk, acc, i, c_ptr);
        }
    }

    // Stores each tile to the start of `ptr_buf` and passes it to
    // `output_path` `rows_per_output_path_call` rows at a time, before the
    // next tile is stored. One place for every tile is faster than a place per
    // tile.
    void pass_accumulators_to_output_path(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &blk, const std::vector<ir::vreg_t> &acc,
            const output_path_fn_t &output_path) const override {

        for (const out_block_t &rows_blk : output_path_rows(cfg, blk)) {
            const int row = row_in_tile(cfg, blk, rows_blk);
            if (row == 0)
                ir.tstore(buf_ptr_, 0, acc[acc_index(cfg, blk, rows_blk)],
                        buf_stride_);
            output_path(rows_blk,
                    load_rows(ir, cfg, rows_blk, row * buf_row_size(cfg)));
        }
    }

    // Reads the rows from the slots in `ptr_buf` (`slot_off()`) that the last
    // K step stored the tiles to.
    void pass_stored_accumulators_to_output_path(ir::ir_t &ir,
            const conf_t &cfg, const out_block_t &blk,
            const output_path_fn_t &output_path) const override {

        for (const out_block_t &rows_blk : output_path_rows(cfg, blk)) {
            output_path(rows_blk,
                    load_rows(ir, cfg, rows_blk,
                            slot_rows_off(cfg, blk, rows_blk)));
        }
    }

    // `rows_per_output_path_call` rows of one tile in each entry, the tiles in
    // row order.
    std::vector<out_block_t> output_path_rows(
            const conf_t &cfg, const out_block_t &blk) const override {

        const int rows_per_call = cfg.compute_path.rows_per_output_path_call;
        const int n_m = m_tiles(cfg, blk);
        const int n_n = blk.ld_block2;
        std::vector<out_block_t> rows;

        for (int m = 0; m < n_m; m++) {
            for (int n = 0; n < n_n; n++) {
                // The tile store writes only the columns of the tile, so the
                // load of a row of the N tail zeroes the rest.
                const ir::vreg_t ld_tail_mask = is_n_tail(blk, n)
                        ? blk.ld_tail_mask
                        : ir::vreg_t::none;
                const int tile_rows = c_tile_shape(cfg, blk, m, n).rows;

                for (int bd = 0; bd < tile_rows; bd += rows_per_call) {
                    const int bd_block
                            = std::min(rows_per_call, tile_rows - bd);
                    const dim_t bd_start
                            = blk.bd_start + m * m_tile_rows(cfg) + bd;
                    rows.push_back({bd_block, 1, bd_start, cfg.ld_pos(blk, n),
                            ld_tail_mask});
                }
            }
        }
        return rows;
    }

    // Stores each tile to its own slot in `ptr_buf`. The K steps of the next
    // block read the rows from there while the tiles of that block take new
    // values.
    void store_accumulators_for_next_block(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &blk,
            const std::vector<ir::vreg_t> &acc) const override {

        for (int i = 0; i < (int)acc.size(); i++) {
            store_accumulator_to_slot(ir, cfg, acc, i);
        }
    }

    // One prefetch per row of each accumulator tile, the lines in C or D that
    // the row is stored to. A row shorter than a line shares it with the next
    // N tiles, so only every `tiles_per_line`-th N tile prefetches. A looped N
    // level counts the tiles from the first one of the block, so two blocks
    // can prefetch the same line.
    std::vector<std::vector<prefetch_t>> store_prefetches(const conf_t &cfg,
            const nest_conf_t &nest_cfg, const out_block_t &blk,
            ir::vreg_t store_ptr) const override {

        const store_conf_t &store_cfg = nest_cfg.store;
        const dim_t row_size = cfg.blocking.ld_block
                * (dim_t)types::data_type_size(cfg.store_dt(store_cfg));
        const dim_t tiles_per_line = std::max<dim_t>(
                1, platform::get_cache_line_size() / row_size);
        // An unrolled level counts `ld_start` from its first block.
        const dim_t first_n_tile = nest_cfg.n_form == level_form_t::unrolled
                ? blk.ld_start / cfg.blocking.ld_block
                : 0;

        const int n_m = m_tiles(cfg, blk);
        const int n_n = blk.ld_block2;
        std::vector<std::vector<prefetch_t>> prefetches(n_m * n_n);

        for (int m = 0; m < n_m; m++) {
            for (int n = 0; n < n_n; n++) {
                if ((first_n_tile + n) % tiles_per_line != 0) continue;

                const int i = m * n_n + n;
                const dim_t bd = blk.bd_start + m * m_tile_rows(cfg);
                const dim_t off
                        = cfg.store_off(store_cfg, bd, cfg.ld_pos(blk, n));
                const int rows = c_tile_shape(cfg, blk, m, n).rows;
                prefetches[i].reserve(rows);
                for (int r = 0; r < rows; r++) {
                    const dim_t row_off
                            = off + r * cfg.store_off(store_cfg, 1, 0);
                    prefetches[i].push_back(
                            {store_ptr, row_off, ir::prefetch_kind_t::write});
                }
            }
        }
        return prefetches;
    }

    // One `t1` prefetch per row of each A tile.
    std::vector<prefetch_t> next_a_prefetches(const conf_t &cfg,
            const out_block_t &blk, ir::vreg_t a_ptr,
            dim_t rd_start) const override {

        const compute_path_conf_t &compute_path = cfg.compute_path;
        std::vector<prefetch_t> prefetches;
        for (int m = 0; m < m_tiles(cfg, blk); m++) {
            const dim_t bd = blk.bd_start + m * m_tile_rows(cfg)
                    + compute_path.next_a_bd;
            const int rows = compute_path.a_tile[is_m_tail(cfg, blk, m)].rows;
            for (int r = 0; r < rows; r++) {
                const dim_t off = cfg.a_off(bd + r, rd_start);
                prefetches.push_back({a_ptr, off, ir::prefetch_kind_t::t1});
            }
        }
        return prefetches;
    }

    // One `t1` prefetch per row of each B tile.
    std::vector<prefetch_t> next_b_prefetches(const conf_t &cfg,
            const out_block_t &blk, ir::vreg_t b_ptr,
            dim_t rd_start) const override {

        const compute_path_conf_t &compute_path = cfg.compute_path;
        std::vector<prefetch_t> prefetches;
        for (int n = 0; n < blk.ld_block2; n++) {
            const dim_t ld = cfg.ld_pos(blk, n) + compute_path.next_b_ld;
            const int rows = compute_path.b_tile[is_n_tail(blk, n)].rows;
            for (int r = 0; r < rows; r++) {
                const dim_t rd = rd_start + r * compute_path.vnni_granularity;
                const dim_t off = cfg.b_off(rd, ld);
                prefetches.push_back({b_ptr, off, ir::prefetch_kind_t::t1});
            }
        }
        return prefetches;
    }

    // Loads an A tile for each M tile and a B tile for each N tile, and
    // multiplies each pair into its accumulator. The order follows
    // `gemm_microkernel_amx()` in `jit_brgemm_amx_uker.cpp`, which issues each
    // multiplication after the next tile load. For 2x2 tiles the order is A0 B0
    // B1 T00 A1 T01 T10 T11, where Tmn multiplies into the accumulator
    // (`m`, `n`). The `tmma` into accumulator `i` is the (`i` + 1)-th one.
    //
    // The prefetches of accumulator `i` in `interleave` go before the `tmma`
    // into it. Every store of the accumulator follows its `tmma` in the last K
    // step of the block, so each prefetch precedes the store of its line.
    //
    // The rows of `interleave.prev` are spread over the `tmma` of the K step
    // (`prev_rows_pos()`). Each entry goes after a `tmma`, and the prefetches
    // of its rows go right before that `tmma`.
    void emit_microkernel(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &blk, const std::vector<ir::vreg_t> &acc,
            ir::vreg_t a_ptr, ir::vreg_t b_ptr, dim_t rd_start, int rd_loop,
            const k_step_interleave_t &interleave) const override {

        const compute_path_conf_t &compute_path = cfg.compute_path;

        // A row of an A tile holds the whole K block.
        assert(rd_loop * cfg.dt_sz_a() == compute_path.a_tile[0].colsb);

        const int n_m = m_tiles(cfg, blk);
        const int n_n = blk.ld_block2;
        const int n_acc = (int)acc.size();
        std::vector<ir::vreg_t> a(n_m, ir::vreg_t::none);
        std::vector<ir::vreg_t> b(n_n, ir::vreg_t::none);

        for (int m = 0; m < n_m; m++) {
            const dim_t bd = blk.bd_start + m * m_tile_rows(cfg);
            a[m] = ir.new_tile(compute_path.dt_a,
                    compute_path.a_tile[is_m_tail(cfg, blk, m)]);
            ir.tload(a[m], a_ptr, cfg.a_off(bd, rd_start), a_stride_,
                    compute_path.a_load_hint);

            for (int n = 0; n < n_n; n++) {
                if (m == 0) {
                    const dim_t ld = cfg.ld_pos(blk, n);
                    b[n] = ir.new_tile(compute_path.dt_b,
                            compute_path.b_tile[is_n_tail(blk, n)]);
                    ir.tload(b[n], b_ptr, cfg.b_off(rd_start, ld), b_stride_,
                            compute_path.b_load_hint);
                }

                // Multiply the previous pair: (`m`, `n - 1`), or the last pair
                // of the previous M tile when `n` is 0.
                if (n > 0) {
                    const int i = m * n_n + n - 1;
                    emit_prefetches_before_tmma(ir, cfg, interleave, i, n_acc);
                    ir.tmma(acc[i], a[m], b[n - 1]);
                    emit_interleave_after_tmma(
                            ir, cfg, blk, acc, interleave, i + 1);
                } else if (m > 0) {
                    const int i = m * n_n - 1;
                    emit_prefetches_before_tmma(ir, cfg, interleave, i, n_acc);
                    ir.tmma(acc[i], a[m - 1], b[n_n - 1]);
                    emit_interleave_after_tmma(
                            ir, cfg, blk, acc, interleave, i + 1);
                }
            }
        }
        emit_prefetches_before_tmma(ir, cfg, interleave, n_acc - 1, n_acc);
        ir.tmma(acc.back(), a.back(), b.back());
        emit_interleave_after_tmma(ir, cfg, blk, acc, interleave, n_acc);
    }

private:
    // Number of `tmma` after the last `tmma` into an accumulator before its
    // store, when another block follows (`acc_stores_t::next_block`).
    static constexpr int store_delay = 2;

    // Row strides of the A, B, and C tiles in memory, in bytes. They are set
    // once for the whole kernel.
    ir::vreg_t a_stride_, b_stride_, c_stride_;

    // `ptr_buf` and the row stride of a tile there, in bytes. `none` when
    // post-ops are not applicable. `get_wsp_buffer_size()` reserves a tile
    // there for each accumulator of a block.
    ir::vreg_t buf_ptr_ = ir::vreg_t::none;
    ir::vreg_t buf_stride_ = ir::vreg_t::none;

    // Creates the accumulators of `blk` and loads them from C at `c_ptr`, or
    // zeroes them when `c_ptr` is `none`. Those that `init_or_load_pos()`
    // places in the first K step are loaded or zeroed there.
    std::vector<ir::vreg_t> create_accumulators(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &blk, ir::vreg_t c_ptr,
            const prev_block_t &prev) const {

        const int n_m = m_tiles(cfg, blk);
        const int n_n = blk.ld_block2;
        const int n_acc = n_m * n_n;
        std::vector<ir::vreg_t> acc(n_acc, ir::vreg_t::none);

        for (int m = 0; m < n_m; m++) {
            for (int n = 0; n < n_n; n++) {
                const int i = m * n_n + n;
                acc[i] = ir.new_tile(
                        cfg.compute_path.dt_acc, c_tile_shape(cfg, blk, m, n));
                if (init_or_load_pos(i, n_acc, prev) == 0)
                    init_or_load_accumulator(ir, cfg, blk, acc, i, c_ptr);
            }
        }
        return acc;
    }

    // Loads the accumulator `i` of `blk` from C at `c_ptr`, or zeroes it when
    // `c_ptr` is `none`.
    void init_or_load_accumulator(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &blk, const std::vector<ir::vreg_t> &acc, int i,
            ir::vreg_t c_ptr) const {

        const int m = i / blk.ld_block2;
        const int n = i % blk.ld_block2;
        if (c_ptr == ir::vreg_t::none) {
            ir.tzero(acc[i]);
        } else {
            ir.tload(acc[i], c_ptr, c_tile_off(cfg, blk, m, n), c_stride_);
        }
    }

    // Stores the accumulator `i` of `blk` to C at `c_ptr`.
    void store_accumulator(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &blk, const std::vector<ir::vreg_t> &acc, int i,
            ir::vreg_t c_ptr) const {

        const int m = i / blk.ld_block2;
        const int n = i % blk.ld_block2;
        ir.tstore(c_ptr, c_tile_off(cfg, blk, m, n), acc[i], c_stride_);
    }

    // Stores the accumulator `i` to its slot in `ptr_buf`.
    void store_accumulator_to_slot(ir::ir_t &ir, const conf_t &cfg,
            const std::vector<ir::vreg_t> &acc, int i) const {
        ir.tstore(buf_ptr_, slot_off(cfg, i), acc[i], buf_stride_);
    }

    // Stores the accumulator `i` of `blk` in a K step: to its slot with
    // `interleave.to_output_path`, to C or D at `interleave.store_ptr`
    // otherwise.
    void store_accumulator_in_k_step(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &blk, const std::vector<ir::vreg_t> &acc, int i,
            const k_step_interleave_t &interleave) const {

        if (interleave.to_output_path) {
            store_accumulator_to_slot(ir, cfg, acc, i);
        } else {
            store_accumulator(ir, cfg, blk, acc, i, interleave.store_ptr);
        }
    }

    // Emits what goes before the `tmma` into accumulator `i` of a K step with
    // `n_acc` of them: the prefetches of the rows of `interleave.prev` that
    // `prev_rows_pos()` places after it, then the prefetches of `interleave`
    // for the accumulator.
    static void emit_prefetches_before_tmma(ir::ir_t &ir, const conf_t &cfg,
            const k_step_interleave_t &interleave, int i, int n_acc) {

        const prev_block_t &prev = interleave.prev;
        const int n_rows = (int)prev.rows.size();
        for (int j = 0; j < n_rows && !prev.prefetches.empty(); j++) {
            if (prev_rows_pos(cfg, interleave, j, n_acc) != i) continue;

            // One prefetch per row of the accumulator, or none for an N tile
            // that shares its lines with an earlier one.
            const out_block_t &rows_blk = prev.rows[j];
            const std::vector<prefetch_t> &acc_prefetches
                    = prev.prefetches[acc_index(cfg, prev.blk, rows_blk)];
            if (acc_prefetches.empty()) continue;

            const int row = row_in_tile(cfg, prev.blk, rows_blk);
            for (int r = row; r < row + rows_blk.bd_block; r++) {
                const prefetch_t &p = acc_prefetches[r];
                ir.prefetch(p.ptr, p.off, p.kind);
            }
        }

        if (interleave.prefetches.empty()) return;
        for (const prefetch_t &p : interleave.prefetches[i]) {
            ir.prefetch(p.ptr, p.off, p.kind);
        }
    }

    // Emits the part of `interleave` that follows the `n_tmma`-th `tmma` of a
    // K step of `blk`: the stores of `prev`, the loads or zeroes that
    // `init_or_load_pos()` places there, the output path of the rows of
    // `prev` that `prev_rows_pos()` places there, then the stores of `blk`
    // that `acc_store_pos()` places there.
    void emit_interleave_after_tmma(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &blk, const std::vector<ir::vreg_t> &acc,
            const k_step_interleave_t &interleave, int n_tmma) const {

        const prev_block_t &prev = interleave.prev;
        const int n_acc = (int)acc.size();

        for (int i = 0; i < (int)prev.acc.size(); i++) {
            if (prev_store_pos(i, n_acc, prev) != n_tmma) continue;
            store_accumulator_in_k_step(
                    ir, cfg, prev.blk, prev.acc, i, interleave);
        }
        for (int i = 0; i < n_acc; i++) {
            if (init_or_load_pos(i, n_acc, prev) != n_tmma) continue;
            init_or_load_accumulator(ir, cfg, blk, acc, i, interleave.c_ptr);
        }

        const int n_rows = (int)prev.rows.size();
        for (int j = 0; j < n_rows; j++) {
            if (prev_rows_pos(cfg, interleave, j, n_acc) + 1 != n_tmma)
                continue;
            const out_block_t &rows_blk = prev.rows[j];
            prev.output_path(rows_blk,
                    load_rows(ir, cfg, rows_blk,
                            slot_rows_off(cfg, prev.blk, rows_blk)));
        }

        if (interleave.acc_stores == acc_stores_t::none) return;
        for (int i = 0; i < n_acc; i++) {
            if (acc_store_pos(i, n_acc, interleave.acc_stores) != n_tmma)
                continue;
            store_accumulator_in_k_step(ir, cfg, blk, acc, i, interleave);
        }
    }

    // Returns the number of the `tmma` of the last K step of a block with
    // `n_acc` accumulators after which `acc_stores` stores the accumulator
    // `i`, or 0 when the first K step of the next block stores it
    // (`prev_store_pos()`). With `next_block` it is the `store_delay`-th
    // `tmma` after the last one into the accumulator, so the last
    // `store_delay` accumulators are left to the next block. With `block` it
    // is the last one into the accumulator.
    static int acc_store_pos(int i, int n_acc, acc_stores_t acc_stores) {
        int delay = 0;
        if (acc_stores == acc_stores_t::next_block) delay = store_delay;
        const int pos = i + 1 + delay;
        return pos <= n_acc ? pos : 0;
    }

    // Returns the number of the `tmma` of the first K step after which the
    // accumulator `i` of `prev` is stored, or 0 when the last K step of `prev`
    // stores it. It is the `store_delay`-th `tmma` after the last one into the
    // accumulator, but at most `n_acc`, the last `tmma` of the K step. For 2x2
    // blocks, accumulators 2 and 3 of `prev` are stored after `tmma` 1 and 2.
    static int prev_store_pos(int i, int n_acc, const prev_block_t &prev) {
        const int n_prev_tmma = (int)prev.acc.size();
        const int pos = i + 1 + store_delay - n_prev_tmma;
        if (pos <= 0) return 0;
        return std::min(pos, n_acc);
    }

    // Returns the number of the `tmma` of the first K step after which the
    // accumulator `i` is loaded or zeroed, or 0 when it is loaded or zeroed
    // with the others before the K steps. `n_acc` is the number of accumulators
    // of the block.
    //
    // An accumulator is loaded or zeroed right after a store of `prev` when its
    // first `tmma` is the `store_delay`-th one after that store. The stored
    // accumulator is no longer live there, so the number of live tiles does not
    // grow.
    static int init_or_load_pos(int i, int n_acc, const prev_block_t &prev) {
        for (int j = 0; j < (int)prev.acc.size(); j++) {
            const int pos = prev_store_pos(j, n_acc, prev);
            if (pos > 0 && pos + store_delay - 1 == i) return pos;
        }
        return 0;
    }

    // Returns the `tmma` of a K step with `n_tmma` of them that the `j`-th of
    // `n` items goes with, counted from 0. The items are spread evenly, and
    // the first one goes with the first `tmma`.
    static int spread_pos(int j, int n, int n_tmma) {
        return (int)((dim_t)j * n_tmma / n);
    }

    // Returns the `tmma`, counted from 0, of a K step with `n_acc` of them
    // that the entry `j` of the rows of `interleave.prev` goes with. The
    // entries are spread evenly (`spread_pos()`), within two bounds set by
    // the slot that holds the rows of the entry:
    //   - the first K step stores the accumulators that `prev` left to it to
    //     their slots (`prev_store_pos()`), so an entry goes no earlier than
    //     the store to its slot
    //   - with `interleave.to_output_path`, the last K step of a block stores
    //     its accumulators over the slots of `prev` (`acc_store_pos()`), so
    //     an entry goes no later than the store over its slot
    static int prev_rows_pos(const conf_t &cfg,
            const k_step_interleave_t &interleave, int j, int n_acc) {

        const prev_block_t &prev = interleave.prev;
        const int slot = acc_index(cfg, prev.blk, prev.rows[j]);

        int first_pos = 0;
        if (!prev.acc.empty()) {
            const int prev_pos = prev_store_pos(slot, n_acc, prev);
            if (prev_pos > 0) first_pos = prev_pos - 1;
        }
        int pos = std::max(
                spread_pos(j, (int)prev.rows.size(), n_acc), first_pos);

        if (interleave.to_output_path && slot < n_acc
                && interleave.acc_stores != acc_stores_t::none) {
            const int store_pos
                    = acc_store_pos(slot, n_acc, interleave.acc_stores);
            // The store over the slot follows the store of `prev` to it, as a
            // block with `acc_stores_t::block` never has more accumulators
            // than `prev` (only the last block along a level has fewer).
            assert(store_pos == 0 || store_pos - 1 >= first_pos);
            if (store_pos > 0) pos = std::min(pos, store_pos - 1);
        }
        return pos;
    }

    // Loads the rows of `rows_blk` from `ptr_buf` at byte offset `off`, one
    // register per row.
    std::vector<ir::vreg_t> load_rows(ir::ir_t &ir, const conf_t &cfg,
            const out_block_t &rows_blk, dim_t off) const {

        const data_type_t dt_acc = cfg.compute_path.dt_acc;
        std::vector<ir::vreg_t> row_regs(rows_blk.bd_block);

        for (int r = 0; r < rows_blk.bd_block; r++) {
            const dim_t row_off = off + r * buf_row_size(cfg);
            row_regs[r] = ir.new_vec(dt_acc);
            if (rows_blk.ld_tail_mask == ir::vreg_t::none) {
                ir.vload(row_regs[r], buf_ptr_, row_off, dt_acc);
            } else {
                ir.vload_masked(row_regs[r], buf_ptr_, row_off,
                        rows_blk.ld_tail_mask, dt_acc);
            }
        }
        return row_regs;
    }

    // Index of the accumulator of `blk` that holds the rows of `rows_blk`, an
    // entry of `output_path_rows()`.
    static int acc_index(const conf_t &cfg, const out_block_t &blk,
            const out_block_t &rows_blk) {
        const int m
                = (int)((rows_blk.bd_start - blk.bd_start) / m_tile_rows(cfg));
        const int n = (int)((rows_blk.ld_start - blk.ld_start)
                / cfg.blocking.ld_block);
        return m * blk.ld_block2 + n;
    }

    // Row of its tile that `rows_blk`, an entry of `output_path_rows()` for
    // `blk`, starts at.
    static int row_in_tile(const conf_t &cfg, const out_block_t &blk,
            const out_block_t &rows_blk) {
        return (int)((rows_blk.bd_start - blk.bd_start) % m_tile_rows(cfg));
    }

    // Byte offset in `ptr_buf` of the slot of accumulator `i`, see
    // `store_accumulators_for_next_block()`.
    static dim_t slot_off(const conf_t &cfg, int i) {
        return i * m_tile_rows(cfg) * buf_row_size(cfg);
    }

    // Byte offset in `ptr_buf` of the rows of `rows_blk`, an entry of
    // `output_path_rows()` for `blk`, in the slot of their accumulator.
    static dim_t slot_rows_off(const conf_t &cfg, const out_block_t &blk,
            const out_block_t &rows_blk) {
        return slot_off(cfg, acc_index(cfg, blk, rows_blk))
                + row_in_tile(cfg, blk, rows_blk) * buf_row_size(cfg);
    }

    // Rows of the M tiles at index 0 of `a_tile` and `c_tile`. When M has
    // only its tail tile, these are the tail rows.
    static int m_tile_rows(const conf_t &cfg) {
        return cfg.compute_path.c_tile[0][0].rows;
    }

    // Number of M tiles in `blk`. Only the last one can have fewer rows than
    // `m_tile_rows()`.
    static int m_tiles(const conf_t &cfg, const out_block_t &blk) {
        return utils::div_up(blk.bd_block, m_tile_rows(cfg));
    }

    // True if the M tile `m` of `blk` has fewer rows than `m_tile_rows()`,
    // which makes it the M tail. When M has only its tail tile, that tile
    // takes index 0, which holds the tail shape.
    static bool is_m_tail(const conf_t &cfg, const out_block_t &blk, int m) {
        const int tail_rows = blk.bd_block % m_tile_rows(cfg);
        assert(utils::one_of(tail_rows, 0, cfg.compute_path.c_tile[1][0].rows));
        return tail_rows != 0 && m == m_tiles(cfg, blk) - 1;
    }

    // True if the N tile `n` of `blk` holds the N tail, which is the last tile
    // of a block with `ld_tail_mask`.
    static bool is_n_tail(const out_block_t &blk, int n) {
        return blk.ld_tail_mask != ir::vreg_t::none && n == blk.ld_block2 - 1;
    }

    // Shape of the accumulator tile (`m`, `n`) of `blk`.
    static ir::tile_shape_t c_tile_shape(
            const conf_t &cfg, const out_block_t &blk, int m, int n) {
        const compute_path_conf_t &compute_path = cfg.compute_path;
        return compute_path.c_tile[is_m_tail(cfg, blk, m)][is_n_tail(blk, n)];
    }

    // Byte offset in C of the accumulator tile (`m`, `n`) of `blk`.
    static dim_t c_tile_off(
            const conf_t &cfg, const out_block_t &blk, int m, int n) {

        const dim_t bd = blk.bd_start + m * m_tile_rows(cfg);
        return cfg.c_off(bd, cfg.ld_pos(blk, n));
    }

    // Bytes of a row of a tile in `ptr_buf`, one vector register.
    static dim_t buf_row_size(const conf_t &cfg) {
        return cfg.blocking.ld_block
                * (dim_t)types::data_type_size(cfg.compute_path.dt_acc);
    }
};

} // namespace

std::unique_ptr<compute_path_t> make_tmul_compute_path(
        ir::ir_t &ir, const conf_t &cfg) {
    return utils::make_unique<tmul_compute_path_t>(ir, cfg);
}

} // namespace brgemm_ir
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl
