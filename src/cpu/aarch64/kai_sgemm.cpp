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

#include <climits>
#include <memory>

#include "common/dnnl_thread.hpp"
#include "common/memory_debug.hpp"
#include "common/utils.hpp"

#include "cpu/aarch64/cpu_isa_traits.hpp"
#include "cpu/aarch64/kai_sgemm.hpp"
#include "cpu/aarch64/kai_utils.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace aarch64 {

status_t kai_sgemm(const char *transa, const char *transb, dim_t M, dim_t N,
        dim_t K, float alpha, const float *A, dim_t lda, const float *B,
        dim_t ldb, float beta, float *C, dim_t ldc, const float *bias) {
    using namespace kai_utils;

    // At or below this many multiply-adds the reference GEMM is as fast.
    constexpr double max_ref_gemm_work = 8192;
    // Fewer multiply-adds per thread than this make threading cost too much.
    constexpr double min_work_per_thread = 128 * 1024;

    // Without SME the KleidiAI kernels are slower than the reference GEMM for
    // some RNN shapes at high thread counts.
    if (!mayiuse(sme)) return status::unimplemented;

    if (!utils::one_of(*transa, 'n', 'N') || !utils::one_of(*transb, 'n', 'N')
            || alpha != 1.f || M <= 0 || N <= 0 || K <= 0
            || nstl::max(nstl::max(M, N), K) > INT_MAX
            || nstl::max(nstl::max(lda, ldb), ldc) > INT_MAX || bias)
        return status::unimplemented;

    const double work = static_cast<double>(M) * N * K;
    if (work <= max_ref_gemm_work) return status::unimplemented;

    // KleidiAI is row-major: a column-major C (M x N) is its N x M output, so
    // B is its LHS (N x K) and A is its RHS (K x M).
    const int nthr = threads_for_work(
            work, min_work_per_thread, dnnl_get_current_num_threads());
    const kai::ops::GemmArgs args(get_cpu_info(), static_cast<unsigned>(N),
            static_cast<unsigned>(M), static_cast<unsigned>(K), 1, 1, 1, false,
            kai::ops::Activation(), nthr);
    auto kernel = create_kai_gemm(
            args, data_type::f32, data_type::f32, data_type::f32);
    if (!kernel) return status::unimplemented;

    const auto window = kernel->get_window_size();
    const auto partition = make_thread_partition(nthr, window);
    kernel->set_nthreads(partition.nthr);

    // KleidiAI either overwrites C or adds to it, and not every kernel can add,
    // so beta is applied from a temporary.
    const bool need_tmp = beta != 0.f;
    const size_t pack_size = kernel->B_is_pretransposed()
            ? utils::rnd_up(kernel->get_B_pretransposed_array_size(), 64)
            : 0;
    const size_t work_size = utils::rnd_up(kernel->get_working_size(), 64);
    const size_t tmp_size = need_tmp ? sizeof(float) * M * N : 0;

    const size_t size = pack_size + work_size + tmp_size;
    std::unique_ptr<char, void (*)(void *)> mem(
            size ? static_cast<char *>(impl::malloc(size, 64)) : nullptr,
            impl::free);
    if (size && !mem) return status::out_of_memory;

    const void *rhs = A;
    if (pack_size) {
        parallel_pretranspose_B_array(*kernel, mem.get(), A,
                static_cast<int>(lda), 0, false, partition.team_nthr);
        rhs = mem.get();
    }
    if (work_size) kernel->set_working_space(mem.get() + pack_size);

    float *dst = need_tmp
            ? reinterpret_cast<float *>(mem.get() + pack_size + work_size)
            : C;
    const int ld_dst = static_cast<int>(need_tmp ? M : ldc);
    kernel->set_arrays_generic(B, static_cast<int>(ldb), 0, 0, rhs,
            static_cast<int>(lda), 0, dst, ld_dst, 0, 0, nullptr, 0);
    parallel_execute(*kernel, window, partition);

    if (need_tmp) {
        for (dim_t n = 0; n < N; n++) {
            float *c = C + n * ldc;
            const float *t = dst + n * M;
            PRAGMA_OMP_SIMD()
            for (dim_t m = 0; m < M; m++)
                c[m] = beta * c[m] + t[m];
        }
    }

    return status::success;
}

} // namespace aarch64
} // namespace cpu
} // namespace impl
} // namespace dnnl
