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

#ifndef CPU_X64_SDPA_SDPA_FULL_SOFTMAX_SELECT_IR_HPP
#define CPU_X64_SDPA_SDPA_FULL_SOFTMAX_SELECT_IR_HPP

#include "oneapi/dnnl/dnnl_config.h"

#if DNNL_X64
#include <cstdint>

#include "common/c_types_map.hpp"

#include "cpu/x64/jit_generator.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
namespace sdpa_impl {

struct select_row_args_t {
    float *scores; // in/out: score rows; masked-out lanes become fill
    const uint8_t *cond; // select condition bytes (row 0, column 0)
    const float *fill; // scalar fill for masked-out lanes
    dim_t n_rows; // number of score rows to process
};

// Creates the select pre-pass kernel for a tile of `n_rows` (runtime) score
// rows of width `w` (a 0 `cond_row_stride` broadcasts one condition row over
// all rows). With `invert_select` false, keep scores where cond != 0; with
// it true, where cond == 0.
jit_generator_t *create_select_ir_kernel(cpu_isa_t isa, dim_t w,
        bool invert_select, dim_t scores_row_stride, dim_t cond_row_stride);

} // namespace sdpa_impl
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl

#endif // DNNL_X64
#endif // CPU_X64_SDPA_SDPA_FULL_SOFTMAX_SELECT_IR_HPP
