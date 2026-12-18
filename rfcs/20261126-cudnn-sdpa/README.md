# RFC: NVIDIA cuDNN implementation for the SDPA primitive

## Introduction

oneDNN implements scaled dot-product attention (SDPA) as an internal
primitive (`src/common/sdpa_pd.hpp`). The Graph API matches attention
patterns and turns them into this primitive
(`doc/graph_api/fusion_patterns/sdpa.md`). Implementations exist for Intel
GPUs only: `src/gpu/gpu_sdpa_list.cpp` registers
`intel::sdpa::micro_fwd_t` as the forward implementation.

On the NVIDIA backend the implementation list is therefore empty, and the
Graph API's Intel-only guard also prevents it from selecting the SDPA
primitive kernel. The attention pattern can still be partitioned, but
compilation selects a decomposed path with separate matmul, softmax and
matmul operations and materialized intermediates. Attention is a large part
of LLM inference time, so this is a visible gap for NVIDIA users of oneDNN.

This RFC proposes adding a forward-inference implementation built on the
cuDNN frontend graph API. It follows the pattern of the existing cuDNN
implementations in `src/gpu/nvidia` (convolution, matmul, softmax) and adds
no public API.

On NVIDIA B300 (sm_103), the fused Graph API f16 MHA partition had
per-case medians of 0.17 to 0.36 ms per attention call across the measured
decode and prefill cases (head size 128, `benchdnn --graph --mode=c`, warm
`ONEDNN_VERBOSE` partition times, median of five processes per case; CUDA
13.2, cuDNN 9.27.0, frontend 1.23.0). Individual runs spread wider than
these medians: one decode case (h2, KV 128) ranged from 0.153 to 1.798 ms.
That spread is host-side submission and waiting: across 204 profiled
executions of the case, the two SDPA kernels took 7.9 us at the median and
stayed within 1% after the first execution. These are absolute fused-path
times. The measurements used the proposed implementation on a branch that
also carries paged attention; this RFC branch contains the document only.

## Proposal

### Scope of the first PR

- Forward inference only.
- f16 or bf16 inputs and output, f32 accumulation, f32 or f16 attention
  scale.
- Shapes known when the primitive is created; runtime dimensions are
  rejected.
- Mask types: none, buffer mask, top-left and bottom-right causal mask.
- Plain BHSD layouts; Q and output also accept BSHD.
- No backward, no quantized K/V, no paged KV, no fp8.

The SDPA primitive stays internal. No header under `include/oneapi/dnnl` is
changed, so there is no API or ABI impact.

### Placement and registration

New files:

- `src/gpu/nvidia/cudnn_sdpa.hpp`
- `src/gpu/nvidia/cudnn_sdpa.cpp`

An entry is added to `src/gpu/gpu_sdpa_list.cpp`. Registration is
conditional on the build gate in addition to the vendor guard:

```cpp
#if DNNL_GPU_VENDOR == DNNL_VENDOR_NVIDIA && defined(DNNL_CUDNN_SDPA_ENABLED)
#include "gpu/nvidia/cudnn_sdpa.hpp"
#endif
...
#if defined(DNNL_CUDNN_SDPA_ENABLED)
        GPU_INSTANCE_NVIDIA(nvidia::cudnn_sdpa_fwd_t)
#endif
```

When `DNNL_CUDNN_SDPA_ENABLED` is undefined (for example, without suitable
frontend headers), the registration is compiled out: the implementation is
not selectable, not merely rejected at dispatch time.
When enabled, the descriptor name is `cuda:cudnn:sdpa`, visible in verbose
output and selectable by `--impl` in benchdnn.

### Supported configurations

| Area | Scope |
|---|---|
| Propagation | forward inference |
| Data types | f16 or bf16 for Q, K, V and output (one type for all four); f16 or f32 scale; mask of the input type or f32 |
| Accumulation | f32 for the KQ and VS matmuls |
| Masks | none, buffer mask, top-left and bottom-right causal |
| Layouts | plain BHSD; Q and output also accept BSHD |
| Head size | multiple of 8, at most 256 |
| Strides | outer dimension strides are multiples of 8 |
| GQA | query heads divisible by KV heads |
| Quantization | none; K/V scales and zero points are rejected |
| Hardware | compute capability major version at least 8 |

The table lists implementation acceptance conditions, not a validation
matrix. Unsupported descriptors, including those with runtime dimensions or
strides, return `status::unimplemented` from `pd_t::init()`.

### Execution model

Every execution is one SYCL command submitted through `compat::host_task`,
which uses `ext_codeplay_enqueue_native_command` when the compiler defines
`SYCL_EXT_ONEAPI_ENQUEUE_NATIVE_COMMAND` (DPC++ 7.2 does) and a host task
otherwise. The SYCL runtime orders the command with the rest of the queue,
for USM and buffer arguments and for in-order and out-of-order queues alike,
and the SYCL interop API returns its completion event. Inside the command, the
native stream waits on the device (`cuStreamWaitEvent`) for each incoming
dependency event, which covers producers on other queues; no queue barrier is
captured. A dependency that has no native event handle is waited for on the
host inside the command.

A path that issued CUDA calls outside a SYCL command was considered and
dropped. It has to read native handles of events that may not be on the
device yet: an event queued behind an unfinished host task has none, and the
call crashed. Waiting for such events on the host makes `execute()` block, and
never return when the host task waits for the caller. Measured against it, the
single path does not add host synchronization (`cuEventSynchronize` count
unchanged).

The table below is the contract of the proposed implementation and the tests
that exercise it. The source change is not part of this RFC PR; the GPU and
result of each run are summarized under "Testing".

| Case | Guarantee | Covered by |
|---|---|---|
| Incoming dependency events | The cuDNN work starts after every incoming event completes; the completion event covers the CUDA work | Tests on sm_80 (A100) and sm_103 (B300) that poison the arguments on the primitive's own stream, restore them from a slow producer on another queue through an explicit event, and read the result back on a third queue; the same with interop buffers and on an out-of-order queue |
| Pending host work | A host task ahead of the call on the same queue, or a dependency queued behind a host task on another queue, is ordered without blocking `execute()` in the tested cases | Four tests on sm_80 (A100) and sm_103 (B300), including a pending upload on the same queue and an explicit dependency on an upload queued behind a host task on another queue. Two tests release the host task only after `execute()` returns. None passes the host task's own event as an explicit dependency. |
| Multiple streams | Callers can supply separate staging buffers in user scratchpad mode; reuse of shared graph state is ordered across streams | Two interleaved streams with distinct inputs, scales and outputs, event chaining and result checks on sm_80 (A100) and sm_103 (B300); the scratchpad prototype was also tested on both GPUs |

In these tests every dependency event had a native handle inside the command,
so the host-wait branch was not taken; its cost has not been measured.

### KV staging and graph caching

The cuDNN graph is built for a padded KV extent, so one graph serves multiple
executions with different KV lengths that fit the same padding bucket; the
extent is rounded up to a fixed bucket of 64 in the current implementation,
up to an extent of 4096; longer KV lengths use an exact graph per length.
CUDA 2D copies (`cuMemcpy2DAsync`) on the stream stage the valid K/V rows,
and the mask when needed, into dense buffers; the padding rows hold finite
values because cuDNN may read them. The graph-cache key holds the padded
extent, not the valid length, so primitives created with concrete shapes for
successive KV lengths share one graph per bucket. A graph build typically
takes 30-70 ms on A100 and B300 (median about 47 ms; 70-120 ms for the first
build in a new process, and 240-580 ms when the cuDNN kernel cache is cold),
longer than a decode step, which is why the graph is not rebuilt per KV
length. Staging costs 3-23 us per execution, up to 60% of the SDPA GPU time
for long-KV decode on B300; summed over the 32 layers of an 8B model on A100 we
estimate it at about 2.5% of a token.

Within an engine, cuDNN graphs are cached and reused by SDPA primitives with
matching graph-cache keys. The key covers the layouts, the input, mask and
scale types, the mask and causal flags, and the padded KV extent, so
unrelated descriptors do not share a graph. The cache holds at most 64
graphs per engine and evicts the oldest; it is independent of
`ONEDNN_PRIMITIVE_CACHE_CAPACITY`.

We propose using the caller's scratchpad for the cuDNN workspace and K/V
and mask staging in `scratchpad_mode::user`. In library mode, the cached
graph retains these buffers to avoid acquiring a new SYCL buffer on each
execution. In both modes, the graph owns the sequence lengths and attention
scale: a mutex orders host submissions, and a CUDA event orders reuse of
shared state across streams. A padded mask is restaged on every execution
because its contents can change even when its address does not.

### Build-time controls

- cuDNN 9.27.0 or later.
- cuDNN frontend headers 1.23 or later. The frontend is header-only, so it
  adds no runtime library dependency.

The current build detects the frontend headers and the cuDNN version and
compiles the implementation out when either is missing or too old, so the
NVIDIA backend keeps its cuDNN 7.6 minimum and is built without this
optional implementation against older cuDNN. The implementation has no
device code of its own.

The exact mechanism (a CMake option, automatic detection, or both) is an
open question below.

### Runtime controls

The proposed implementation does not introduce runtime environment
variables. The tunables (graph cache, padding extent, bucket size) are
compile-time constants. A diagnostic switch can be added later with
documentation in `src/gpu/nvidia/README.md`.

### Fallback

The proposal also extends the Graph API SDPA kernel guard from Intel-only to
Intel and NVIDIA. AMD and generic builds keep the current behavior: the kernel
reports `unimplemented` and the partition uses the decomposition. In
`sdp_base_t::compile_impl`, if the primitive kernel fails to compile, the
Graph API tries the decomposition and then the remaining compile-time
candidates. This does not provide automatic fallback from errors in cuDNN
execution. The guard comparison and the per-GPU results are listed under
"Testing".

### Changes to the common SDPA code

Two small fixes to the common SDPA code are needed and will be submitted
separately:

- a null check in `sdpa_primitive_desc_create()` before the descriptor is
  dereferenced;
- an `ndims >= 2` check in `sdpa_desc_check()`, which currently computes
  `ndims - 2` without a lower bound.

We intentionally do not add NVIDIA-specific constraints to the
backend-independent SDPA descriptor validation
(`src/common/sdpa_utils.hpp`). `kq_attr` and `vs_attr` carry the attributes of
the two matmuls inside SDPA, including K/V scales and zero points. The NVIDIA
implementation rejects the attributes it cannot represent in `pd_t::init()`;
imposing the same limits in the common validation would also reject the K/V
quantization that other backends support.

### Testing

- benchdnn: `--sdpa --impl=cuda:cudnn:sdpa`, correctness and performance,
  including the shapes in `tests/benchdnn/inputs/sdpa`.
- Graph API: the MHA cases under
  `tests/benchdnn/inputs/graph/complex_fusion/mha`, including the fused
  path, and the 5-D GQA graphs with shape and data-type rewrites.
- Dependency contract: xpu tests for explicit incoming and outgoing events,
  interop buffers, an out-of-order queue, two interleaved streams, and host
  tasks pending ahead of the call on the same queue or on another queue.
- Intel GPU regression: the MHA and SDPA benchdnn cases, with and without the
  guard change.
- Unit tests for descriptor rejection and for the numerical results of the
  supported configurations.

Validation coverage already obtained, by GPU:

| Area | GPU |
|---|---|
| SDPA gtests (29 of 31 cases, 2 skipped by design), benchdnn SDPA, Graph API MHA case | sm_80 (A100) and sm_103 (B300) |
| Whole SDPA gtest binary (36 cases: 34 passed, 2 skipped by design), including the five dependency-contract tests (incoming events, interop buffers, out-of-order queue, two interleaved streams, chained decode) | sm_80 (A100) and sm_103 (B300) |
| Single submission path with bf16: whole SDPA gtest binary (45 cases: 43 passed, 2 skipped by design), including the five dependency-contract tests, the four pending-host-work tests and five bf16 tests; common descriptor test; benchdnn SDPA including bf16; Graph API MHA | sm_80 (A100) and sm_103 (B300) |
| Separate scratchpad prototype: user-scratchpad and two-stream tests, benchdnn SDPA and Graph API MHA passed | sm_80 (A100) and sm_103 (B300) |
| benchdnn SDPA and Graph API MHA fused | sm_80 (A100) |
| Attention-only 5-D Graph API GQA: query/KV head configurations of LLaMA-3-8B (32/8) and Qwen2-7B (28/4), decode and prefill, f32 buffer mask; the fused path matches the reference within the test tolerances | sm_103 (B300) |
| Guard change: Graph API forward cases with and without the change | Intel Arc Pro B70 |
| GENERIC: changed translation unit compiles with the GENERIC vendor header (no runtime) | compile only |

The 5-D Graph API GQA results are B300 only. The dependency-contract tests
ran on both GPUs.

`tests/gtests/internals/test_sdpa.cpp` is owned by the Intel GPU team. We
would prefer a separate file for NVIDIA-specific cases, and can move the
generic descriptor tests into the shared file if that is preferred.

### Alternatives considered

**Do nothing.** Attention stays unfused on NVIDIA. This describes the
pre-proposal path.

**Improving the decomposed Graph API path.** On B300, we fixed the
decomposed path and compared it with fused SDPA in the same build on ten
f16 cases. The ratio of median partition times (decomposed / fused) was
1.6–2.6 for decode. For prefill with 2048 tokens, it was 4.3 with 2 heads
and 10.6 with 8 heads. The decomposed path still used reference kernels
for the scale multiply and mask add, so the prefill ratios do not isolate
the benefit of fusion alone.

**A generic SYCL SDPA kernel** under `src/gpu/generic/sycl`. It would need
no new dependency and would also work on other vendors, but it duplicates
a large amount of attention kernel work that cuDNN already provides.

**Calling cuDNN from the framework.** It works, but every consumer has to
reimplement the dispatch, the graph caching and the KV padding, and oneDNN
users get no benefit.

**Using the cuDNN backend API directly.** oneDNN could use the backend
API without the frontend headers, but would need to translate SDPA into
low-level descriptors, query cuDNN for candidate engine configurations,
and build a supported execution plan for the inputs and GPU. We chose the
frontend because it already provides that code. A backend-only build would
likely be smaller; we have not measured the net saving.

**Extending the Graph API pattern to existing operations.** The pattern
already exists and works on other backends. The gap is the primitive
implementation, not the pattern.

### Execution plan

1. Implementation PR, split into commits:
   - common SDPA input-validation fixes (null descriptor and `ndims >= 2`);
   - add the implementation and register it;
   - submit every execution as one native command, wait for incoming
     dependencies on the device, and cover the contract with tests;
   - stage K/V and the mask with CUDA 2D copies;
   - expose workspace and staging through the user scratchpad and propagate
     its descriptor through the Graph API;
   - accept bf16;
   - extend the Graph API SDPA kernel to Intel and NVIDIA, leaving AMD and
     generic builds unchanged;
   - update `src/gpu/nvidia/README.md`;
   - add descriptor and numerical tests.
2. Out of scope for this proposal: backward, quantized K/V, paged KV, fp8,
   and f32 Q/K/V/output data types. The f32 accumulation and the f32 or f16
   attention scale and mask described above remain in scope.

## User Experience Impact

### Limitations related to OS, compiler and tool versions

- Linux only, as for the rest of the NVIDIA backend.
- DPC++ with CUDA support.
- cuDNN 9.27.0 or later is checked at build time, and again at primitive
  creation against the cuDNN loaded at run time. The minimums are the
  versions used by the cited gtests, benchdnn and Graph API validation on
  both sm_80 and sm_103; older versions are not claimed.
- cuDNN frontend headers 1.23 or later are required at build time, the
  version used by the cited tests.
- The compute capability acceptance check is major version at least 8;
  actual tests cited here were on sm_80 and sm_103 only.

### Additional dependencies

The frontend is header-only, so the runtime artifact set does not change.
The build gains a header dependency that is not shipped by cuDNN itself.
We propose keeping the headers external: the build searches the system
paths and `CUDNN_FRONTEND_ROOT`. If suitable headers are absent, only
cuDNN SDPA is compiled out. Builders can pin the cuDNN library and frontend
headers to the tested versions listed above.

### Binary size impact

Measured on a branch that contains this implementation and no paged
attention, so the build gate isolates it. Enabling the implementation grows
`libdnnl.so.3.16` by 2,920,480 bytes unstripped and 2,531,456 bytes after
`strip --strip-unneeded` (5.51%), on one pair of Release builds. The
device-code bundle grows by 23,472 bytes; the rest is host code and data,
dominated by the inlined cuDNN frontend templates. These numbers predate removing the staging kernel and adding bf16 and have
not been re-measured.

### Scope limits

- For a non-inverted, device-resident f32 attention scale, the value is
  copied on the stream without host-side finiteness validation; a NaN or
  infinite value may reach the cuDNN graph. Host-accessible scalars, f16
  scales and inverted scales are read and checked for non-finite values
  (and for zero when inverted).
- A bf16 attention scale is not accepted; with bf16 inputs the scale must be
  f16 or f32.
- A scale held in host-visible USM is read on the host, so `execute()` waits
  for earlier work on the queue before reading it. A host scalar is read
  without waiting.
- Backward attention is outside this proposal, so the Intel-only guard in
  `src/graph/backend/dnnl/kernels/sdp_bwd_primitive.cpp` is kept.
- GQA works through the Graph API only with the 5-D graph form: a 4-D graph
  with StaticReshape cannot be reparameterized with `--in-shapes` (compile
  failure), and an implicit causal mask expressed with GenIndex/Select stops
  at primitive creation.

## Open Questions

### Decisions requested from maintainers

We seek RFC approval before opening an implementation PR, particularly for:

1. Extending the Graph API SDPA kernel selection to Intel and NVIDIA, with
   AMD and generic builds unchanged.
2. Should the frontend headers remain external as proposed, or would a pinned
   copy under `third_party/` or a configure-time fetch be preferable?
3. The single native-command submission and SYCL event contract described
   under "Execution model": incoming dependencies waited for on the native
   stream inside the command, and the completion event from the SYCL interop
   API.
4. The initial f16 and bf16 scope, test placement, and including the two
   generic SDPA validation fixes in the implementation PR.
