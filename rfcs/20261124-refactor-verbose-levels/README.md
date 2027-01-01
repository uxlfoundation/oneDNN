# Proposal for a severity-based level scheme for verbose mode

## Introduction
oneDNN verbose mode is controlled with a set of library-specific flags
(`error`, `warn`, `check`, `profile`, `dispatch`, `debuginfo`, `all`) that
describe oneDNN internals rather than how important a message is.
Common logging frameworks such as spdlog instead use a standard ordered set of
severity levels (`trace`, `debug`, `info`, `warning`, `error`, `critical`),
and users already know how these levels behave.
oneDNN already maps its flags to these levels internally for the experimental
logging feature, but the mapping is not visible to users and is not fully
consistent.
This RFC proposes a new environment variable, `ONEDNN_VERBOSE_SEVERITY`, and
matching runtime APIs that control verbose mode with the standard severity
levels. The variable is introduced as a preview in oneDNN v3 alongside
`ONEDNN_VERBOSE`, and replaces `ONEDNN_VERBOSE` in oneDNN v4.
The following sections describe the problems with the current flags, the
options for solving them, and the proposed implementation and migration plan.

## Considerations and Objectives
The main concern is compatibility with the values `ONEDNN_VERBOSE` already
accepts. There are currently two sets of flags, and both are handled by the
same parser and can be used together:

1. Legacy numeric flags: `ONEDNN_VERBOSE=<0|1|2>`. `0` disables verbose
   output, `1` enables execution profiling, and `2` enables creation and
   execution profiling. Both `1` and `2` also enable `error` and `warn`.
2. Named flags:
   `ONEDNN_VERBOSE=<none|error|warn|check|profile|dispatch|trace|all|debuginfo=<level>>`.
   Each flag enables one kind of message, and flags can be combined, for
   example `ONEDNN_VERBOSE=profile,dispatch`. The `filter=<regex>` option
   limits output to matching components.

This RFC introduces a third set based on the standard logging severity
levels, named after the spdlog levels:

3. Severity levels: `<off|critical|error|warning|info|debug|trace>`.

To decide which messages each severity level covers, this RFC uses the
spdlog levels as a reference, together with the mapping from named flags to
spdlog levels that the experimental logging feature
(`ONEDNN_EXPERIMENTAL_LOGGING`) already uses:

| spdlog level | Named flags (experimental logging)         | Severity level |
|:-------------|:-------------------------------------------|:---------------|
| `trace`      | `all`, `trace`*                            | `trace`        |
| `debug`      | `debuginfo=<level>`                        | `debug`        |
| `info`       | `profile`, `dispatch`, `check`             | `info`         |
| `warn`       | `warn`                                     | `warning`      |
| `err`        | `check`                                    | `error`        |
| `critical`   | `error`                                    | `critical`     |
| `off`        | `none`                                     | `off`          |

**Note**: `trace` is a combinable flag proposed in [#6530] that marks the
    start and end of primitive creation and execution.

The experimental logging feature is not part of the public API, so this
mapping can be changed if that makes the new levels more consistent (see
[Level-to-flag mapping](#level-to-flag-mapping)).

Taken as-is, adding the levels to `ONEDNN_VERBOSE` conflicts with the
existing named flags in two places, because the same name would mean two
different things:

- **`error`:** the named flag `error` turns on only the most severe
  messages, which this mapping places at `critical`. The severity level
  `error` would instead also turn on `check` messages.
- **`trace`:** in [#6530] `trace` is a combinable flag that adds start and
  end markers. In common logging frameworks `trace` is the most verbose
  level and turns on all output, which corresponds to the named flag `all`.

There is also a difference in how the two sets behave. Named flags are
independent and can be combined in any way, for example `dispatch` without
`profile`. Severity levels are ordered, so each level also turns on
everything more severe than it.

The [Proposals](#proposals) section describes different ways to resolve
these conflicts.

[#6530]: https://github.com/uxlfoundation/oneDNN/pull/6530
[#2692]: https://github.com/uxlfoundation/oneDNN/pull/2692
[#6842]: https://github.com/uxlfoundation/oneDNN/pull/6842

The proposed implementation should cover the following items:

- **Add the severity variable.** Accept the severity levels in
  `ONEDNN_VERBOSE_SEVERITY` and convert the level once, at initialization,
  into the same internal flag bitmask that the named flags use, so the checks
  in the library hot paths do not change.
- **Define the level-to-flag mapping.** Document which named flags each
  severity level turns on. Because levels are ordered, each level also
  includes everything more severe than it.
- **Define precedence.** Specify the result when both `ONEDNN_VERBOSE` and
  `ONEDNN_VERBOSE_SEVERITY` are set.
- **Add runtime APIs.** Provide functions to set and query the severity
  level at runtime.
- **Decide the output format.** Choose whether verbose output shows the
  severity level, and whether the format version tag changes.
- **Update the verbose converter.** If the output format changes, add a
  parser for the new format to `scripts/verbose_converter` while keeping the
  `v0` and `v1` parsers.
- **Update the experimental logger.** Use the same mapping for the level of
  each logged message and for the logger threshold.
- **Define how `debuginfo` is handled.** Decide how developer debug output
  relates to the severity levels.
- **Plan the migration.** Define the preview status in v3 and how
  `ONEDNN_VERBOSE` and its options are replaced in v4.

## Proposals

### Proposal 1: Separate severity variable (recommended)

Add a new environment variable, `ONEDNN_VERBOSE_SEVERITY`, that accepts only
the severity levels, and matching runtime APIs. `ONEDNN_VERBOSE` keeps its
current values and meaning in v3 and is replaced by `ONEDNN_VERBOSE_SEVERITY`
in v4.

```
ONEDNN_VERBOSE_SEVERITY=error ./app   # severity level `error`
ONEDNN_VERBOSE=error ./app            # named flag `error`
```

Pros:
- No name clash: the levels are only read from their own variable, so
  `error` and `trace` keep their current meaning in `ONEDNN_VERBOSE`.
- The standard level names are used without changes, in the same way as
  logging frameworks.
- `ONEDNN_VERBOSE` and its existing users are not affected in v3.
- The migration path is clear: in v4 a single variable controls verbose mode,
  so the split between two variables is temporary.

Cons:
- In v3, verbose mode can be controlled by two variables, so a precedence
  rule is needed.
- Adds another environment variable and new public APIs.
- In v4, users can no longer select a single kind of message, such as only
  `dispatch`, without the more severe levels.

### Proposal 2: Prefixed severity levels (not recommended)

Give the severity levels a prefix so they never clash with the named flags,
for example `xcritical`, `xerror`, `xwarning`, `xinfo`, `xdebug` and `xtrace`.

```
ONEDNN_VERBOSE=xerror ./app            # severity level `error`
ONEDNN_VERBOSE=xwarning,dispatch ./app # severity level mixed with a named flag
```

Pros:
- No ambiguity and no extra control.
- Severity levels and named flags can be mixed in one setting.

Cons:
- The names are not the standard ones, which defeats the main goal of this
  RFC.

### Proposal 3: `severity=` option in `ONEDNN_VERBOSE` (not recommended)

Add a `severity=<level>` option to `ONEDNN_VERBOSE`, in the same way as the
existing `filter=` option. The flags enabled by the level are combined with
the named flags.

```
ONEDNN_VERBOSE=severity=info ./app            # info and above
ONEDNN_VERBOSE=dispatch,severity=info ./app   # info and above, plus dispatch
```

Pros:
- No name clash and a single variable.
- Named flags can still add specific messages on top of a level.

Cons:
- `ONEDNN_VERBOSE=severity=info` is longer than a plain level name, and the
  levels stay mixed with the library-specific flags, so there is no clear
  path to replacing those flags.
- Named flags that are already covered by the level have no effect, and
  users may not notice that they are redundant.

## Implementation

This section describes how Proposal 1 addresses each item from
[Considerations and Objectives](#considerations-and-objectives).

### Relation to the `trace` verbose flag

[#6530] is intended to land first, and this RFC builds on it. [#6530] adds the
`create_trace` and `exec_trace` flags using the existing infrastructure:

- It adds the trace flags to the experimental logger map and raises the
  string-based logger threshold to spdlog `trace` when they are set.
- It updates the verbose converter to recognize `create:trace` and
  `exec:trace` records and exclude them from timing samples.

This RFC then replaces the logger map and the string-based threshold with the
per-kind severity mapping and the bitmask-based threshold described below,
and assigns the trace flags to the `trace` severity level.

### Severity variable

`ONEDNN_VERBOSE_SEVERITY` accepts one of `off`, `critical`, `error`,
`warning`, `info`, `debug` or `trace`. It is read once, at verbose
initialization, together with `ONEDNN_VERBOSE`, and converted into the same
flag bitmask:

```cpp
static std::string verbose_opt = getenv_string_user("VERBOSE");
static std::string severity_opt = getenv_string_user("VERBOSE_SEVERITY");

uint32_t flags = verbose_t::error; // default
if (!verbose_opt.empty()) {
    flags = parse_verbose_flags(verbose_opt); // existing parsing
} else if (!severity_opt.empty()) {
    const auto severity = severity_t::from_str(severity_opt);
    if (severity != severity_t::undef)
        flags = severity_t::to_verbose_flags(severity);
}
verbose.set(flags);
```

In v3 the variable accepts only a severity level. The options of
`ONEDNN_VERBOSE` are moved to it in v4 (see [Migration plan](#migration-plan)).

The verbose header reports the result:

- `common,info,printing at severity level: <level>` when a level is applied.
- `common,error,severity level is not recognized and is not applied` for an
  unrecognized value. The default verbose flags are used instead.
- `common,info,ONEDNN_VERBOSE_SEVERITY is ignored as ONEDNN_VERBOSE is set`
  when both variables are set.

### Level-to-flag mapping

The levels are ordered from least to most verbose: `off`, `critical`,
`error`, `warning`, `info`, `debug`, `trace`. Each level is defined as the
previous level plus its own flags:

| Severity   | Flags enabled                                                      |
|:-----------|:-------------------------------------------------------------------|
| `off`      | none                                                               |
| `critical` | `error`                                                            |
| `error`    | `critical` + `check`                                               |
| `warning`  | `error` + `warn`                                                   |
| `info`     | `warning` + `profile_create`, `profile_exec`, `profile_externals`  |
| `debug`    | `info` + `dispatch`                                                |
| `trace`    | `debug` + `create_trace`, `exec_trace`                             |

All profiling is at `info`, so `info` is the level for performance analysis.
`debug` adds the dispatch messages, which explain why implementations were
skipped, and `trace` adds the trace markers.

These are stored as constants next to the existing `level1` and `level2`
values in `verbose_t`. Each level lists its flags explicitly, so a new flag is
not enabled by any severity level until it is assigned one.

Unlike `ONEDNN_VERBOSE`, where the default `error` messages stay enabled
unless `none` is given, `ONEDNN_VERBOSE_SEVERITY=off` disables all verbose
output.

### Precedence

In v3, `ONEDNN_VERBOSE` takes precedence. When it is set,
`ONEDNN_VERBOSE_SEVERITY` is ignored and the verbose header reports this.
This keeps the behavior of existing setups unchanged, even when the new
variable is also set, for example in a shared environment.

At runtime, `dnnl_set_verbose()` and `dnnl_set_verbose_v2()` both replace all
verbose flags, so the last call takes effect.

### Runtime API

A new public enum and two functions are added:

```c
typedef enum {
    dnnl_verbose_severity_off = 0,
    dnnl_verbose_severity_critical,
    dnnl_verbose_severity_error,
    dnnl_verbose_severity_warning,
    dnnl_verbose_severity_info,
    dnnl_verbose_severity_debug,
    dnnl_verbose_severity_trace,
} dnnl_verbose_severity_t;

// Enables all messages at `severity` and at every more severe level.
dnnl_status_t DNNL_API dnnl_set_verbose_v2(dnnl_verbose_severity_t severity);

// Returns the current severity level.
dnnl_status_t DNNL_API dnnl_get_verbose_v2(dnnl_verbose_severity_t *severity);
```

The C API cannot overload `dnnl_set_verbose(int)`, so the new functions follow
the existing `_v2` naming, as in `dnnl_primitive_attr_set_fpmath_mode_v2()`.
The C++ API adds `dnnl::verbose_severity` with overloads
`dnnl::set_verbose(verbose_severity)` and `dnnl::get_verbose()`.

`dnnl_get_verbose_v2()` returns the most verbose severity level among the
enabled verbose flags. When the flags come from `ONEDNN_VERBOSE`, this is the
level of the most verbose enabled flag, for example `info` for
`ONEDNN_VERBOSE=profile`. As for the existing verbose settings, the
environment variables are read once, on the first verbose query or setter
call, and later changes to the environment have no effect. The level then
changes only through `dnnl_set_verbose()` or `dnnl_set_verbose_v2()`.

`dnnl_verbose_profiling_enabled()` returns true for `info` and more verbose
levels, since they enable profiling.

### Name conflict resolution

The severity levels are only read from `ONEDNN_VERBOSE_SEVERITY` and the new
runtime APIs, so they never share a token with a named flag:

- `ONEDNN_VERBOSE=error` keeps its current meaning, while
  `ONEDNN_VERBOSE_SEVERITY=error` also enables `check` messages.
- The `trace` flag from [#6530] stays a named flag in `ONEDNN_VERBOSE` and
  prints only the trace markers, while `ONEDNN_VERBOSE_SEVERITY=trace` prints
  all user-facing output, including the trace markers.

Both differences are documented, and they go away in v4 when `ONEDNN_VERBOSE`
is removed.

### Experimental logger update

The mapping from message kind to spdlog level in `verbose_printf_impl()` is
changed to match the [level-to-flag mapping](#level-to-flag-mapping). The map
lookup with `.at(kind)` is replaced by a per-kind severity function with a
default case, so a kind without an explicit mapping is logged at `info`
instead of throwing:

| Message kind                                           | spdlog level |
|:-------------------------------------------------------|:-------------|
| `error`                                                | `critical`   |
| `create_check`, `exec_check`                           | `err`        |
| `warn`                                                 | `warn`       |
| `create_profile`, `exec_profile`, `profile_externals`  | `info`       |
| `create_dispatch`, `debuginfo`                         | `debug`      |
| `create_trace`, `exec_trace`                           | `trace`      |
| any other kind                                         | `info`       |

The logger threshold is no longer found by searching the `ONEDNN_VERBOSE`
string. It is set to the most verbose level that has any flag enabled in the
final bitmask, for both variables and for both runtime setters. Every enabled
message then passes the threshold, which also fixes creation-time `check`
messages being dropped from the logfile.

Header lines and other messages without a specific kind currently use
`create_check` as their default kind, which maps to `error` with the new
mapping. They are changed to use `verbose_t::none`, which maps to `info`, and
keep the same condition for printing the header.

### Output format

The verbose output version is bumped to `v2`, and the severity level of each
message is added as a separate field after the version:

```
onednn_verbose,v2,info,primitive,create:cache_miss,cpu,matmul,<descriptor>,4.23096
onednn_verbose,v2,debug,primitive,create:dispatch,brgemm_matmul,datatype configuration not supported on this isa,src/cpu/x64/matmul/brgemm_matmul_utils.cpp:2273
onednn_verbose,v2,info,primitive,exec,cpu,matmul,<descriptor>,15.239
```

The field follows the per-kind mapping from
[Experimental logger update](#experimental-logger-update), so the console
output and the logfile use the same level for each message. The rest of the
line has the same format as `v1`. The `v2` format is used for output enabled
by either variable.

The following alternatives were considered:

- Keep the `v1` format and use the severity level only to select messages.
  Existing parsers keep working, but the level of a message is not visible in
  the console output.
- Prefix the operation field with the level. The number of fields stays the
  same, but one field holds two kinds of information.

### Verbose converter update

`scripts/verbose_converter` registers a `v2` parser that skips the severity
field after the version and otherwise reuses the `v1` parser. The `v0` and
`v1` parsers are kept. The `create:trace` and `exec:trace` records are
handled by the converter changes from [#6530]. The converter test script
(`tests/benchdnn_test.py`) skips the severity field in the same way, and the
converter writes its IR entries in the `v2` format.

### Debug information (`debuginfo`)

`debuginfo=<level>` is developer-facing output, limited to
`ONEDNN_DEV_MODE=ON` builds. Its levels are assigned ad hoc (0 to 7 and 16 in
core code, 100 to 200 in Intel GPU code, also set by `xe=<level>`), so it
cannot be mapped to a single severity level. This RFC keeps it separate:

- Severity levels never enable `debuginfo` output, including `trace`.
- In v3, `debuginfo=<level>` stays an option of `ONEDNN_VERBOSE`, and
  `xe=<level>` keeps its current behavior.
- `debuginfo` messages are printed and logged with the `debug` severity level.

Standardizing the `debuginfo` levels on the severity scale, as prototyped in
[#2692], is left as follow-up work.

### Migration plan

- **v3 (preview):** `ONEDNN_VERBOSE_SEVERITY`, `dnnl_set_verbose_v2()` and
  `dnnl_get_verbose_v2()` are added and documented as preview functionality.
  `ONEDNN_VERBOSE` and `dnnl_set_verbose()` are unchanged and take precedence.
- **v4 (production):** `ONEDNN_VERBOSE_SEVERITY` replaces `ONEDNN_VERBOSE`
  entirely. The remaining `ONEDNN_VERBOSE` options are moved to it, for
  example `ONEDNN_VERBOSE_SEVERITY=info,filter=matmul` and
  `ONEDNN_VERBOSE_SEVERITY=debug,debuginfo=2`. The named flags, the legacy
  numeric values and `dnnl_set_verbose(int)` are removed, and users select
  output only by severity level.

### Documentation and test updates

- `doc/performance/verbose.md`: document `ONEDNN_VERBOSE_SEVERITY` as a
  preview, the severity level of each verbose flag, the precedence rule, the
  runtime APIs and the `v2` severity field.
- `doc/advanced_topics/experimental.md`: describe the new logger level
  mapping and how the threshold is chosen.
- Examples: update verbose output samples to `v2`.
- Tests: add tests for each severity level, for precedence over
  `ONEDNN_VERBOSE`, and for the runtime set and get functions.

## Limitations/Concerns

- **Two variables in v3.** Until v4, verbose mode can be controlled by two
  variables. `ONEDNN_VERBOSE` takes precedence, so setting
  `ONEDNN_VERBOSE_SEVERITY` has no effect while `ONEDNN_VERBOSE` is set.
- **Two meanings of `error` and `trace` in v3.** The named flags and the
  severity levels with the same names enable different messages. This has to
  be documented clearly until `ONEDNN_VERBOSE` is removed.
- **Profiling cost at `info`.** `info` and more verbose levels enable
  execution profiling, which waits on the stream around every execution when
  the asynchronous verbose profiler is not available. This serializes
  execution on asynchronous runtimes and adds per-call output.
- **Coarse levels.** Levels are cumulative, so they cannot select a single
  kind of message. In v3, users who need specific messages can still use
  `ONEDNN_VERBOSE`. In v4 this is no longer possible; extending `filter=` to
  levels and to creation vs execution messages is a possible follow-up.
- **No component filtering with the severity variable in v3.**
  `ONEDNN_VERBOSE_SEVERITY` accepts only a level until the `ONEDNN_VERBOSE`
  options are moved to it in v4.
- **Debug output is separate.** Severity levels do not enable `debuginfo`
  output, and `debuginfo` levels are not yet aligned with the severity scale
  (see [Debug information](#debug-information-debuginfo)).
- **Output format change.** `v2` adds a field after the version, so external
  tools that parse verbose lines by field position need to be updated. The
  verbose converter in this repository handles both `v1` and `v2`.
- **Breaking changes in v4.** Removing `ONEDNN_VERBOSE`, its named flags and
  `dnnl_set_verbose(int)` breaks existing scripts and applications, which
  have to move to `ONEDNN_VERBOSE_SEVERITY` and `dnnl_set_verbose_v2()`.

## Future Work

- Extend `filter=` to select severity levels and to separate creation from
  execution messages, which would reduce output when debugging, for example by
  automated agents.
- Standardize the `debuginfo` levels on the severity scale (see
  [Debug information](#debug-information-debuginfo)).

## Examples and PoC

### Common tasks

The following table maps common user tasks to the previous settings and to
the severity levels:

| Task                                                                  | `ONEDNN_VERBOSE`   | `ONEDNN_VERBOSE_SEVERITY` |
|:----------------------------------------------------------------------|:-------------------|:--------------------------|
| Disable verbose output                                                | `none`             | `off`                     |
| See only errors (default)                                             | `error`            | `critical`                |
| Find out why a primitive could not be created                         | `check`            | `error`                   |
| See errors, failed checks and warnings                                | `error,check,warn` | `warning`                 |
| Profile primitive creation and execution                              | `profile`          | `info`                    |
| Understand why an implementation was skipped                          | `dispatch`         | `debug`                   |
| Identify a crashing or hanging primitive                              | `trace`            | `trace`                   |
| Collect all output for a bug report                                   | `all`              | `trace` (no `debuginfo`)  |

Severity levels are cumulative, so a level can print more than one kind of
message. For example, `debug` also prints all profiling output. In v3, when
only one kind of message is needed, a named flag in `ONEDNN_VERBOSE` such as
`dispatch` or `trace` gives less output.

### PoC

A prototype implementing this proposal is available in [#6842]. It adds the
preview `ONEDNN_VERBOSE_SEVERITY` variable with legacy `ONEDNN_VERBOSE`
precedence, the C and C++ runtime severity APIs, and the severity-to-flag
mapping described here. It also emits v2 verbose records with a severity field,
updates the experimental logger and converter, and classifies all profiling
output at `info`.

## References

1. [oneDNN verbose mode documentation](https://uxlfoundation.github.io/oneDNN/dev_guide_verbose.html)
2. [oneDNN experimental features: `ONEDNN_EXPERIMENTAL_LOGGING`](https://uxlfoundation.github.io/oneDNN/dev_guide_experimental.html)
3. [spdlog](https://github.com/gabime/spdlog)
4. [#6530]: RFC proposing the `trace` verbose flag
5. [#6842]: PoC for the severity levels
6. [RFC: Proposal for a logging mechanism in oneDNN](../20240311-verbose-logging-support/README.md)
7. [RFC: DNNL_VERBOSE functionality extension](../20201202-dnnl-verbose-extension/README.md)
