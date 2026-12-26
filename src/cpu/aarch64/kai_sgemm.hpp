/*******************************************************************************
* Copyright 2026 Yasharth Singh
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

#ifndef CPU_AARCH64_KAI_SGEMM_HPP
#define CPU_AARCH64_KAI_SGEMM_HPP

#include "common/c_types_map.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace aarch64 {

// Column-major C = op(A) * op(B) + beta * C, computed with KleidiAI.
// Returns status::unimplemented when the caller has to use another GEMM.
status_t kai_sgemm(const char *transa, const char *transb, dim_t M, dim_t N,
        dim_t K, float alpha, const float *A, dim_t lda, const float *B,
        dim_t ldb, float beta, float *C, dim_t ldc, const float *bias);

} // namespace aarch64
} // namespace cpu
} // namespace impl
} // namespace dnnl

#endif
