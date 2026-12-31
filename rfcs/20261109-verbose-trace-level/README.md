# Introduce `trace` Level for Verbose Mode

## Introduction
This RFC proposes the addition of a new verbose level
`ONEDNN_VERBOSE=trace` to the oneDNN verbose mode infrastructure. The
introduced `trace` level prints start and end trace markers around primitive
creation and execution, and tags each pair with a trace ID that identifies the
call. For successful executions, the end marker follows the same synchronous
or asynchronous completion mechanism as execution profiling. This records
creation and execution calls and helps identify candidates for a crash or hang.

Like `dispatch`, `trace` is an independent flag that can be combined with other
levels. It serves a purpose not covered by existing levels: `dispatch` explains
implementation selection during creation, `check` reports failed validations,
and `profile` reports timings only after a call completes.

## Motivation and Objectives
The case for adding a `trace` level rests on three practical needs:

- **Crash and hang identification during primitive execution**: Currently,
	`ONEDNN_VERBOSE=profile` prints primitive descriptor info (`pd_info`) only
	after an enqueued primitive finishes execution. If a segfault, page fault or
	hang occurs during primitive execution, no verbose output is produced and
	identifying the failing primitive requires rerunning under a debugger or
	adding custom instrumentation. The trace level introduces start and end
	trace markers around execution. The end marker is printed on the
	instrumented return paths, including failed calls.
	An unmatched start marker is a candidate for a crash or hang, but does not
	by itself prove which call failed. For investigation, use
	`ONEDNN_VERBOSE=trace` without profiling to avoid delayed asynchronous
	profiler markers; see Limitations.

- **Start/end matching of concurrent calls**: The existing levels report what
	happened within a call (`dispatch` and `check` on failures, `profile` after
	completion), but do not bracket each call. Trace markers bracket each
	creation and execution call, and the trace ID shared by the start and end
	markers of a call allows matching them when calls with the same descriptor
	run concurrently.

- **Invocation-wise filtering and processing of verbose data**: With each call
	identified by a trace ID, tools such as the verbose converter can select the
	records of a particular invocation and filter or process verbose logs per
	invocation rather than per line. Records are grouped by trace ID, not by
	position: with trace enabled, the profile record of a call carries the trace
	ID of the call, so a call's group consists of its start and end markers and
	its profile record even when concurrent calls interleave.

With these goals in mind, the implementation should meet the following
objectives:

1. Extend the verbose infrastructure with an independently selectable `trace`
	flag, `VTRACE` support, and start/end record subtypes; preserve compatibility
	with existing levels, filters, timestamps, and runtime controls.
2. Instrument primitive creation and execution with trace markers, printing
	the end marker on every return path and excluding marker printing from
	profiled times.
3. Implement trace-ID assignment to correlate the start and end markers of
	concurrent calls; attach each call's ID to its markers, its profile record
	and its asynchronous profiler entry.
4. For successful executions, print the end marker following execution
	profiling: through the asynchronous verbose profiler where it is enabled,
	and after a blocking stream wait otherwise, where supported.
5. Update the verbose converter to recognize trace markers without treating
	them as timing samples, and to use their trace IDs to filter and group
	verbose records by invocation.
6. Preserve existing behavior and overhead when trace is disabled.
	`ONEDNN_VERBOSE=all` includes trace, adding the start and end markers for
	each creation and execution call but no additional synchronization, since
	`all` also enables profiling. Tools that parse the `create`/`exec`
	operation prefix must skip `create:trace` and `exec:trace` records.

## Proposals 

### Proposal 1 — Introduce a Dedicated trace Verbose Level (Recommended)
This proposal is straightforward as it introduces `trace` as a first-class
verbose flag in oneDNN. Like `dispatch`, it is selected independently and can
be combined with other flags, e.g. `ONEDNN_VERBOSE=trace,profile`.

The main implementation steps are:

1. Add a single internal `trace` flag selected by `ONEDNN_VERBOSE=trace` for
	both creation and execution; preserve existing numeric levels and profiling
	API behavior.
2. Define `VTRACE` and the trace record format: trace markers use the existing
	`<operation>:<subtype>` layout with `trace` as the subtype (`create:trace`,
	`exec:trace`), followed by the descriptor and a `start_id:<id>` or
	`end_id:<id>` field identifying the marker and the call.
3. Assign a trace ID to each primitive invocation and propagate it through
	asynchronous profiler entries so concurrent invocations can be correlated.
4. Instrument primitive creation and execution boundaries with trace markers,
	reusing descriptor information where available.
5. Integrate trace with synchronous/asynchronous profiling so successful
	executions follow the profiling completion mechanism, and update the verbose
	converter to recognize trace markers and group records by trace ID.
6. Specify coverage for different components and update the API, documentation,
	and tests.

**Example**: The following example log, produced with
`ONEDNN_VERBOSE=trace,profile`, illustrates how the verbose trace markers
should bracket a successful primitive execution and retain the start marker if
execution crashes:

```text
# Normal execution: start, execution profile, end
onednn_verbose,v1,primitive,exec:trace,cpu,matmul,brg_matmul:avx512_core,undef,src:f32::blocked:abc::f0 wei:f32::blocked:abc::f0 bia:f32::blocked:abc::f0_mask4 dst:f32::blocked:abc::f0,attr-post-ops:eltwise_relu,,3x128x256:3x256x512,start_id:1
onednn_verbose,v1,primitive,exec,cpu,matmul,brg_matmul:avx512_core,undef,src:f32::blocked:abc::f0 wei:f32::blocked:abc::f0 bia:f32::blocked:abc::f0_mask4 dst:f32::blocked:abc::f0,attr-post-ops:eltwise_relu,,3x128x256:3x256x512,trace_id:1,18.0879
onednn_verbose,v1,primitive,exec:trace,cpu,matmul,brg_matmul:avx512_core,undef,src:f32::blocked:abc::f0 wei:f32::blocked:abc::f0 bia:f32::blocked:abc::f0_mask4 dst:f32::blocked:abc::f0,attr-post-ops:eltwise_relu,,3x128x256:3x256x512,end_id:1

# Crash during execution: no profile or end marker
onednn_verbose,v1,primitive,exec:trace,cpu,matmul,brg_matmul:avx512_core,undef,src:f32::blocked:abc::f0 wei:f32::blocked:abc::f0 bia:f32::blocked:abc::f0_mask4 dst:f32::blocked:abc::f0,attr-post-ops:eltwise_relu,,3x128x256:3x256x512,start_id:2
Segmentation fault (core dumped)
```

### Proposal 2 — profile:trace Field Within Existing Profile Logic (Alternative)
This alternative approach emits a primitive start record in the existing
`exec_profile` path, immediately before `enqueue_primitive()`, then retains the
normal `VPROF` record after successful execution. This avoids adding a
separately selectable verbose flag and identifies the primitive when execution
fails before the profile record is emitted.
([reference](https://github.com/uxlfoundation/oneDNN/pull/5089))

```text
# Normal execution
onednn_verbose,v1,primitive,exec:trace_start,cpu,matmul,<implementation>,<descriptor>
onednn_verbose,v1,primitive,exec,cpu,matmul,<implementation>,<descriptor>,18.0879

# Crash during execution
onednn_verbose,v1,primitive,exec:trace_start,cpu,matmul,<implementation>,<descriptor>
Segmentation fault (core dumped)
```

This alternative is limited to workloads with `profile_exec` enabled, so the
markers cannot be enabled without timing output. It provides no creation
markers and no end marker or trace ID to match the start record with its
completion, and duplicates descriptor information when profiling succeeds.
It also requires consumers to handle the additional record subtype.

### Proposal 3 — Reuse ITT Tasks (Alternative)
`primitive_create()` and `primitive_execute()` already begin and end ITT tasks
at the same points where trace markers are proposed. This avoids new verbose
output, but ITT tasks are only recorded when an ITT collector such as VTune is
attached, and their data goes to the collector rather than the verbose log. For
crash and hang identification, the marker must be visible in the `stdout` log
of a regular run, and a collector's result may be incomplete or lost if the
process crashes. ITT tasks and trace markers can be used together.

## Implementation (Proposal 1):
Proposal 1 is recommended because its dedicated trace level supports a broader
scope than the `profile`-only alternative, including creation markers, end
markers with trace IDs, and markers independent of execution profiling. The following
subsections expand on its implementation steps.

### Introduction of the `trace` flag and runtime controls
The dedicated `trace` flag enables both creation and execution markers. It is
independent of legacy `level1` and `level2`, whose meanings remain unchanged,
and follows the component-filtering behavior of profiling.
The corresponding enum and parser updates are shown below.

```cpp
struct verbose_t {
	enum flag_kind : uint32_t {
		// we reserve the 24 lower bits for user info
		none = 0,
		// We reserve bits 0,1 to maintain backward compatibility support
		// of VERBOSE={1,2}
		error = 1 << 2,
		create_check = 1 << 3,
		create_dispatch = 1 << 4,
		create_profile = 1 << 5,
		exec_check = 1 << 6,
		exec_profile = 1 << 7,
		profile_externals = 1 << 8,
		warn = 1 << 9,
		trace = 1 << 10,
		// the upper 8 bits are reserved for devinfo levels
		debuginfo = 1 << 24,
		//
		level1 = error | exec_profile | warn,
		level2 = error | exec_profile | warn | create_profile,
		all = (uint32_t)-1,
	};
};

// ONEDNN_VERBOSE option parsing
auto update_kind = [&](const std::string &s, int &k) {
    // ... Exisiting options
	if (s == "profile_create") k |= verbose_t::create_profile;
	if (s == "profile_exec") k |= verbose_t::exec_profile;
	if (s == "trace") k |= verbose_t::trace;
	if (s == "profile_externals") k |= verbose_t::profile_externals;
	if (s == "warn") k |= verbose_t::warn;
	if (s.rfind("debuginfo=", 0) == 0)
		k |= verbose_t::make_debuginfo(
				std::strtol(s.c_str() + 10, nullptr, 10));
};
```

`ONEDNN_VERBOSE=all` sets every flag and therefore includes trace.

Selecting trace at run time is out of scope for this RFC: `trace` is enabled
through `ONEDNN_VERBOSE` only, and `dnnl_set_verbose()` keeps accepting levels
0, 1 and 2 with unchanged meaning. As the function setting takes precedence,
calling `dnnl_set_verbose()` disables trace enabled from the environment.
`verbose_profiling_enabled()` continues to describe timing profiling, not
trace output. With experimental
logging enabled, the trace flag maps to the `spdlog` `trace` level.

### Definition of `VTRACE` and record format
The trace logging interface comprises a guarded `VTRACE` helper and a single
`trace` record subtype. Trace markers follow the existing
`<operation>:<subtype>` layout used by `create:check` and `create:dispatch`:
the operation is the phase being traced (`create` or `exec`) and the subtype is
`trace`. Each marker ends with a `start_id:<id>` or `end_id:<id>` field, which
identifies both the marker and the call. Both phases are gated by the same
`trace` flag; the phase determines the operation in the output.

```cpp
// Subtype appended to the operation by VFORMAT, e.g. "exec:trace".
#define VERBOSE_trace ":trace"

// Arguments: marker (start|end), API type, phase (create|exec), trace ID,
// descriptor string
#define VTRACE(marker, apitype, phase, trace_id, info) \
	do { \
		if (dnnl::impl::get_verbose(dnnl::impl::verbose_t::trace)) { \
			VFORMAT(dnnl::impl::get_msec(), \
					dnnl::impl::verbose_t::trace, apitype, phase, \
					VERBOSE_trace, "%s," #marker "_id:%llu", (info), \
					static_cast<unsigned long long>(trace_id)); \
		} \
	} while (0)

// Mark entry to primitive execution.
VTRACE(start, primitive, exec, trace_id, pd_info.c_str());

// Mark completion of primitive execution.
VTRACE(end, primitive, exec, trace_id, pd_info.c_str());
```

This produces:

```text
onednn_verbose,v1,primitive,exec:trace,<pd_info>,start_id:1
onednn_verbose,v1,primitive,exec:trace,<pd_info>,end_id:1
```

Formatting and argument evaluation occur only when the corresponding trace
flag is enabled.

When both trace and profiling are enabled, the profile record of a traced call
carries its trace ID before the time, printed by `VPROF_TRACE`, a variant of
`VPROF` used at traced call sites:

```text
onednn_verbose,v1,primitive,exec,<pd_info>,trace_id:1,0.0151367
```

The time remains the last field, so tools reading it as such are unaffected,
and output without trace is unchanged. Since each verbose line is a separate
write, the profile records and end markers of concurrent calls can interleave;
the trace ID in the profile record allows matching it to its call regardless
of position.

### Lifecycle instrumentation
In `primitive_iface.cpp`, the start and end trace markers bracket
`stream->enqueue_primitive()` at primitive execution and
`create_primitive_iface()` at primitive creation. The existing profile
descriptor string, including runtime dimensions and strides, is shared when
either tracing or profiling needs it. Similar markers can potentially cover
primitive descriptor and memory descriptor boundaries during creation.

```cpp
const bool trace_enabled = get_verbose(verbose_t::trace, component);
const bool profile_enabled
		= get_verbose(verbose_t::exec_profile, component);

if (trace_enabled || profile_enabled) {
	// Generate the pd_info string, using runtime descriptors when required.

	// Block around execution unless the runtime supports non-blocking
	// device-measured profiling (GPU runtimes and async threadpool CPU), so
	// that the end trace marker and the profile record follow completion.
	const bool block_on_wait = !stream->is_verbose_profiler_enabled()
			&& stream->is_syncable();

	if (block_on_wait) stream->wait();
	// The trace ID correlates the trace markers and profile record of a call.
	const uint64_t trace_id = trace_enabled ? verbose_t::next_trace_id() : 0;
	// Printed before enqueue to help identify a crash during execution.
	if (trace_enabled) VTRACE(start, primitive, exec, trace_id, pd_info.c_str());
	// Taken after the start marker so that printing it is not profiled.
	double start_ms = get_msec();

	status = stream->enqueue_primitive(primitive_iface, ctx);
	if (block_on_wait) stream->wait();

	if (stream->is_verbose_profiler_enabled()) {
		// The async profiler emits the profile record and end trace marker
		// when it detects that the device events have completed.
		const status_t prof_status
				= stream->run_verbose_profiler(pd_info, start_ms, 0, trace_id);
		if (prof_status != status::success) {
			// Printed on every return path.
			if (trace_enabled) VTRACE(end, primitive, exec, trace_id, pd_info.c_str());
			return prof_status;
		}
	} else {
		if (profile_enabled) {
			const double duration_ms = get_msec() - start_ms;
			VPROF_TRACE(start_ms, primitive, exec, VERBOSE_profile,
					pd_info.c_str(), trace_id, duration_ms);
		}
		if (trace_enabled) VTRACE(end, primitive, exec, trace_id, pd_info.c_str());
	}
} else {
	status = stream->enqueue_primitive(primitive_iface, ctx);
}
```

The start trace marker is always emitted before enqueue, and the profiling
start time is taken after it, so that profiled times with and without trace
are comparable. For successful calls, the end trace marker follows execution
profiling:

- When the asynchronous verbose profiler is enabled (execution profiling on a
	runtime that supports it), the profiler emits the profile record and the end
	trace marker after it detects that the associated device events have
	completed. Polling occurs in post-execution hooks and during profiler
	destruction; a stream wait does not itself poll the profiler.
- Otherwise, including `ONEDNN_VERBOSE=trace` without `profile`, the stream is
	waited before and after enqueue where the stream supports waiting, and the
	end trace marker is emitted after the wait. On synchronous CPU runtimes the
	work is already complete when enqueue returns.

On the blocking path, the earliest unmatched start can help narrow down a
crash or hang on a single in-order stream, but is not a guaranteed culprit.
With asynchronous profiling, even completed work may remain unmatched until
the next poll, so the earliest unmatched start can precede the failing call.
See Limitations for other sources of ambiguity.

The instrumented failure return paths print an end marker before returning the
error status. An unmatched start is therefore a diagnostic clue, not proof of
a crash or hang; for example, logging itself can be interrupted.

Primitive creation follows the same pattern with the `create` phase, gated by
`trace`. Creation is synchronous, so no wait is needed. Graph compiled
partition execution follows the same pattern as primitive execution; the
partition info is computed before the start marker so that it is not included
in the profiled time.

### Updates to verbose profiling and conversion
For asynchronous profiling, the profiler processes completed entries at a
poll and emits the corresponding end trace marker beside the profile record.
A stream wait does not trigger a poll, so a completed call can remain
unmatched until a later post-execution hook or profiler destruction. Synchronous
profiling emits the end trace marker after its blocking wait. Since the
asynchronous verbose profiler is only enabled with execution profiling,
`ONEDNN_VERBOSE=trace` alone uses the blocking path where supported.

```cpp
void verbose_profiler_t::add_to_pending_primitive_list(double start_ms,
		const std::string &pd_info, uint64_t component, uint64_t trace_id) {
	// ... existing metadata
	last_entry.trace_id_ = trace_id; // 0 when trace is disabled
}

void verbose_profiler_t::log_profile(
		const prim_profile_data_t &prof_data, double duration_ms) {
	const char *info = prof_data.pd_info_.c_str();
	const uint64_t id = prof_data.trace_id_;
	switch (static_cast<component_t::flag_kind>(prof_data.component_kind_)) {
		case component_t::graph:
			VPROF_TRACE(prof_data.start_ms_, graph, exec, VERBOSE_profile,
					info, id, duration_ms);
			if (id != 0) VTRACE(end, graph, exec, id, info);
			break;
		// ... ukernel and primitive cases follow the same pattern
	}
}
```

The trace ID assigned at enqueue is passed through `run_verbose_profiler()` to
`add_to_pending_primitive_list()` and stored in the pending entry, so the end
trace marker carries the same ID as the start trace marker emitted at enqueue.
Since IDs start at 1, an ID of 0 marks entries with trace disabled, and
`log_profile()` emits the end trace marker only for entries with a non-zero
ID. The profile record is printed by `VPROF_TRACE`, so it carries the same ID
when trace is enabled and is unchanged otherwise.

The verbose converter is updated to recognize `create:trace` and `exec:trace`
records. They are excluded from the `create` and `exec` events used as timing
samples, since their last field is a trace ID, not a time. The `trace_id`
field of profile records is stripped before parsing, and the `-t/--trace_ids`
option selects profile records by it. Grouping is by trace ID rather than by
position, since with the asynchronous verbose profiler or concurrent calls,
other records can be printed between a call's markers. Nested primitive
executions print no records, and nested creation records carry no trace ID,
so they are not grouped.

### Trace ID generation
Each call needs one ID shared by its start and end trace markers. Worker
threads executing the same call share the ID; separate concurrent calls
receive distinct IDs. `pd_info` alone is not unique because concurrent calls
can use the same primitive descriptor.

**Option 1: derive an ID from `pd_info` and `start_ms`.** This follows the
pattern used for ITT IDs:

```cpp
const size_t trace_id = dnnl::impl::hash_combine(
		dnnl::impl::hash_combine(0, pd_info), start_ms);
```

This is a best-effort key, not a uniqueness guarantee: concurrent calls with
the same descriptor and the same millisecond timestamp produce the same ID.
The resulting IDs are also long and carry no ordering information.

**Option 2: allocate IDs from an atomic counter (preferred).** A counter owned
by the verbose infrastructure in `verbose.hpp` assigns a monotonically
increasing ID to each traced call:

```cpp
struct verbose_t {
	static uint64_t next_trace_id() {
		static std::atomic<uint64_t> counter {1};
		return counter.fetch_add(1, std::memory_order_relaxed);
	}
};

const uint64_t trace_id = trace_enabled ? verbose_t::next_trace_id() : 0;
```

This guarantees unique IDs within the process, keeps them short, and reflects
the order in which calls were made. Creation and execution share the counter,
so an ID is unique across both phases. Since the ID cannot be recomputed later,
it is passed to the asynchronous verbose profiler with the pending entry, as
described above.

### Coverage Considerations
Trace IDs identify primitive invocations, not worker threads: threads executing
one invocation share an ID, while concurrent or nested invocations receive
distinct IDs. Graph compiled partition execution emits the start trace marker
at submission like primitive execution. For graph work routed through the
verbose profiler, the pending profile entry carries the component, `pd_info`,
and trace ID; `log_profile()` then emits the matching end trace marker with the
profile record when completion is detected. Ukernel entries routed
through the profiler are submitted without a trace ID and emit no trace
markers. The `dnnl_*gemm` API calls (component `gemm_api`) emit `exec:trace`
start and end markers around the call; they execute synchronously, so no
stream wait is needed. For the graph API, only compiled partition execution is
traced; partition compilation is not, as the partition descriptor is only
available after compilation and compilation is logged as a separate `compile`
operation. Primitives created during compilation emit their own creation
markers.

## Usage and PoC:

A PoC for the `trace` verbose mode is provided here: [link](https://github.com/uxlfoundation/oneDNN/pull/6527).
The single-flag design above is proposed for a subsequent PoC update.

Example usage with this implemented mode is shown below:

### Example 1: Successful trace logging

```sh
# Standard exec profiling with trace:
ONEDNN_VERBOSE=profile,trace ./benchdnn --conv mb1_ic64oc64_ih56oh56kh3sh1dh0ph1
```

Expected output (shortened; reorders created by benchdnn are omitted):

```text
onednn_verbose,v1,primitive,create:trace,cpu,convolution,brg_conv_fwd:avx512_core,forward_training,src:f32::blocked:acdb::f0 wei:f32::blocked:AcdB16b16a::f0 bia:f32::blocked:a::f0 dst:f32::blocked:acdb::f0,,alg:convolution_direct,mb1_ic64oc64_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1,start_id:1
onednn_verbose,v1,primitive,create:cache_miss,cpu,convolution,brg_conv_fwd:avx512_core,forward_training,src:f32::blocked:acdb::f0 wei:f32::blocked:AcdB16b16a::f0 bia:f32::blocked:a::f0 dst:f32::blocked:acdb::f0,,alg:convolution_direct,mb1_ic64oc64_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1,trace_id:1,0.709961
onednn_verbose,v1,primitive,create:trace,cpu,convolution,brg_conv_fwd:avx512_core,forward_training,src:f32::blocked:acdb::f0 wei:f32::blocked:AcdB16b16a::f0 bia:f32::blocked:a::f0 dst:f32::blocked:acdb::f0,,alg:convolution_direct,mb1_ic64oc64_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1,end_id:1
onednn_verbose,v1,primitive,exec:trace,cpu,convolution,brg_conv_fwd:avx512_core,forward_training,src:f32::blocked:acdb::f0 wei:f32::blocked:AcdB16b16a::f0 bia:f32::blocked:a::f0 dst:f32::blocked:acdb::f0,,alg:convolution_direct,mb1_ic64oc64_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1,start_id:2
onednn_verbose,v1,primitive,exec,cpu,convolution,brg_conv_fwd:avx512_core,forward_training,src:f32::blocked:acdb::f0 wei:f32::blocked:AcdB16b16a::f0 bia:f32::blocked:a::f0 dst:f32::blocked:acdb::f0,,alg:convolution_direct,mb1_ic64oc64_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1,trace_id:2,0.342041
onednn_verbose,v1,primitive,exec:trace,cpu,convolution,brg_conv_fwd:avx512_core,forward_training,src:f32::blocked:acdb::f0 wei:f32::blocked:AcdB16b16a::f0 bia:f32::blocked:a::f0 dst:f32::blocked:acdb::f0,,alg:convolution_direct,mb1_ic64oc64_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1,end_id:2
```

Each profile record carries the trace ID of its call (`trace_id:<id>`, before
the time), matching the `start_id` and `end_id` fields of its trace markers.

### Example 2: Crash Reproducer

```sh
# Demonstrates a convolution crashing during execution due to a corrupted dst pointer.
ONEDNN_VERBOSE=trace ./benchdnn --conv mb1_ic64oc64_ih56oh56kh3sh1dh0ph1 
```
Example output:

```text
onednn_verbose,v1,primitive,create:trace,cpu,convolution,brg_conv_fwd:avx512_core,forward_training,src:f32::blocked:acdb::f0 wei:f32::blocked:AcdB16b16a::f0 bia:f32::blocked:a::f0 dst:f32::blocked:acdb::f0,,alg:convolution_direct,mb1_ic64oc64_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1,start_id:1
onednn_verbose,v1,primitive,create:trace,cpu,convolution,brg_conv_fwd:avx512_core,forward_training,src:f32::blocked:acdb::f0 wei:f32::blocked:AcdB16b16a::f0 bia:f32::blocked:a::f0 dst:f32::blocked:acdb::f0,,alg:convolution_direct,mb1_ic64oc64_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1,end_id:1
onednn_verbose,v1,primitive,exec:trace,cpu,convolution,brg_conv_fwd:avx512_core,forward_training,src:f32::blocked:acdb::f0 wei:f32::blocked:AcdB16b16a::f0 bia:f32::blocked:a::f0 dst:f32::blocked:acdb::f0,,alg:convolution_direct,mb1_ic64oc64_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1,start_id:2
Segmentation fault (core dumped)
```

In this example, the unmatched start trace marker points to the crashing
primitive. Its problem description is in benchdnn format and can be used to
reproduce the crash in isolation.

## Limitations/Drawbacks
- Start and end trace markers add two lines per creation and execution call,
	which increases output volume and can perturb short workloads.
- For crash and hang investigation, prefer `ONEDNN_VERBOSE=trace` without
	profiling. Without the asynchronous verbose profiler, the stream is waited
	before and after execution where supported. On asynchronous runtimes this
	can serialize execution, add overhead, and hide timing-dependent issues.
- With the asynchronous verbose profiler, end markers can be delayed until a
	later post-execution poll or profiler destruction, even after the device
	events complete. A stream wait does not poll the profiler. The earliest
	unmatched start may therefore belong to an earlier completed call, even on a
	single in-order stream.
- Even on the blocking path, an unmatched start is only a candidate, not proof
	of the culprit. Concurrent calls, multiple or out-of-order streams, missing
	or interrupted logging, and unsupported waits can make attribution
	ambiguous. Markers do not carry a stream identifier.
- Initial coverage is limited to instrumented primitive creation, primitive
	and graph compiled partition execution, and profiler paths;
	`dnnl_*gemm` API calls are also covered. Graph partition compilation is not
	traced. Primitive-descriptor,
	memory-descriptor, memory creation, and other component boundaries do not
	emit markers, and ukernel entries emit none.
- The trace ID is not available inside primitive implementations or other
	verbose records, so records other than a call's own profile record, such as
	nested creation records, cannot be attributed to the call by ID.

## Testing
No trace-specific tests are added, consistent with the other verbose flags,
whose output has no dedicated tests. A dedicated verbose gtest suite covering all flags is proposed as future work.

## Future Work
- Add start/end markers to primitive-descriptor, memory-descriptor,
	memory-creation, and other selected lifecycle boundaries.
- Extend trace coverage across remaining components where useful, including
	graph partition compilation, with a pre-compilation partition descriptor
	and a `compile:trace` operation.
- Pair trace markers through a scope object that allocates the trace ID,
	prints the end marker on scope exit and defers it to the asynchronous
	verbose profiler when enabled, instead of pairing them at each call site.
- A dedicated verbose gtest suite covering all verbose flags consistently,
	including trace marker pairing on the blocking and asynchronous profiler
	paths, unique IDs with concurrent calls, failed calls, `filter=` and
	converter grouping by trace ID.
- Enable the asynchronous verbose profiler for `ONEDNN_VERBOSE=trace` without
	execution profiling, so end trace markers are printed from device event
	completion instead of a blocking wait. This requires the profiler to skip
	the profile record for entries without profiling enabled.
- Introduce breakpoint markers that can be placed at selected points inside
	long-running creation or execution, such as nested primitive operations,
	e.g. `exec:trace,<pd_info>,break_id:<id>`. The last breakpoint printed
	before a crash narrows down where within the call the failure occurred.
	This requires the call's trace ID to be available inside primitive
	implementations (see below).
- Propagate trace IDs to primitive implementations and nested invocations;
	consider parent IDs and process IDs for cross-process log correlation, and
	linking execution markers to the creation call of the primitive (e.g. a
	`create_id` field), accounting for primitive cache hits.
- Add a stream identifier to execution trace markers (oneDNN streams currently
	have none), to help distinguish candidates when several streams are in
	flight.
- A flag-based runtime API to enable individual verbose flags, including
	`trace`, as an alternative to the numeric levels of `dnnl_set_verbose()`.

## References:
- [oneDNN verbose mode](https://uxlfoundation.github.io/oneDNN/dev_guide_verbose.html)
- [Verbose message catalogue](https://uxlfoundation.github.io/oneDNN/dev_guide_verbose_table.html)
- [Verbose runtime API](https://github.com/uxlfoundation/oneDNN/blob/main/include/oneapi/dnnl/dnnl_common.h)
- [spdlog log levels](https://github.com/gabime/spdlog#log-levels)
- [Verbose converter](https://github.com/uxlfoundation/oneDNN/tree/main/scripts/verbose_converter)
- [PoC: `trace` verbose mode](https://github.com/uxlfoundation/oneDNN/pull/6527)
- [Proposal 2 reference: start record in profile logic](https://github.com/uxlfoundation/oneDNN/pull/5089)

(EOD)
