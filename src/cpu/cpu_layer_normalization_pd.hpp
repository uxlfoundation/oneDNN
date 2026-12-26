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

#ifndef CPU_CPU_LAYER_NORMALIZATION_PD_HPP
#define CPU_CPU_LAYER_NORMALIZATION_PD_HPP

#include "common/layer_normalization_pd.hpp"
#include "common/memory_desc_wrapper.hpp"
#include "cpu/cpu_engine.hpp"

namespace dnnl {
namespace impl {
namespace cpu {

// Optimized kernels step over rows by the padded `C` and apply the same offset
// to every data tensor, so the tensors must share the layout. Unit dims are
// skipped because their strides never contribute to an offset.
inline bool has_same_layout(
        const memory_desc_wrapper &lhs, const memory_desc_wrapper &rhs) {
    if (!lhs.is_blocking_desc() || !rhs.is_blocking_desc()) return false;
    if (lhs.ndims() != rhs.ndims()) return false;
    const auto &lhs_blk = lhs.blocking_desc();
    const auto &rhs_blk = rhs.blocking_desc();
    if (lhs_blk.inner_nblks != rhs_blk.inner_nblks) return false;
    for (int i = 0; i < lhs_blk.inner_nblks; i++) {
        if (lhs_blk.inner_blks[i] != rhs_blk.inner_blks[i]
                || lhs_blk.inner_idxs[i] != rhs_blk.inner_idxs[i])
            return false;
    }
    for (int d = 0; d < lhs.ndims(); d++) {
        if (lhs.padded_dims()[d] != rhs.padded_dims()[d]) return false;
        if (lhs.padded_dims()[d] == 1) continue;
        if (lhs_blk.strides[d] != rhs_blk.strides[d]) return false;
    }
    return true;
}

struct cpu_layer_normalization_fwd_pd_t : public layer_normalization_fwd_pd_t {
    using layer_normalization_fwd_pd_t::layer_normalization_fwd_pd_t;
};

struct cpu_layer_normalization_bwd_pd_t : public layer_normalization_bwd_pd_t {
    using layer_normalization_bwd_pd_t::layer_normalization_bwd_pd_t;
};

} // namespace cpu
} // namespace impl
} // namespace dnnl

#endif

// vim: et ts=4 sw=4 cindent cino^=l0,\:0,N-s
