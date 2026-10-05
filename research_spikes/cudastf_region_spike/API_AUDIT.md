# CUDASTF API audit

## Audited checkout

- Remote: `origin https://github.com/NVIDIA/cccl.git` (fetch and push)
- Branch: `main`
- Commit: `d10a88a945caa4ea63dd2a909cf789c6dbe085a4`
- Describe: `v3.6.0.dev-200-gd10a88a945`
- Commit date/subject: `2026-08-21`, `[cudax] Use uint32_t instead of unsigned in groups (#10926)`
- Pre-spike status: `?? CCCL_COMMIT` (unrelated pre-existing untracked file; not modified)
- Encoded version: `CCCL_VERSION=3006000`, hence CCCL/CUDAX 3.6.0, in
  `libcudacxx/include/cuda/std/__cccl/version.h:17` and
  `cudax/include/cuda/experimental/version.cuh:16`.

The checked-in headers/tests below are authoritative. CUDA Runtime documentation was used only to interpret native CUDA ownership rules.

## API matrix

| API | Header/source location | Purpose | Lifetime constraints | Surface | Relevance |
|---|---|---|---|---|---|
| `graph_ctx` | `cudax/include/cuda/experimental/__stf/graph/graph_ctx.cuh:194` | CUDASTF backend that materializes task/data operations into a support CUDA graph | Copies share implementation state. Default `finalize()` blocks; user-stream construction makes finalization nonblocking and requires caller synchronization (lines 180–192). | Public experimental CUDASTF type | Direct graph-materialization backend |
| `graph_task` | `.../__stf/graph/graph_task.cuh:46` | One logical task in `graph_ctx`; may emit direct nodes, a chain, capture into the parent, or an embedded child graph | Task state is cleared by `end()`/the task-body scope. A child graph supplied to the parent is cloned before CUDA 13 and moved in CUDA 13 (lines 250–274). | Public experimental type, low-level API | Only checked-out API that lets S2 explicitly create a per-task child graph |
| `graph_task::get_graph()` | `graph_task.cuh:468` | Lazily creates the task child `cudaGraph_t` for explicit low-level node insertion | Mutually exclusive with direct nodes, node chains, and capture. The submitted child handle is not a stable external identity after `end()`: CUDASTF clones/destroys it before CUDA 13 and moves ownership in CUDA 13. | Public method on experimental type | Supports deliberate child-graph instrumentation, not an automatic persistent task↔parent-node map |
| `graph_task::get_ctx_graph()` | `graph_task.cuh:514` | Returns the containing context graph | Owned by `graph_ctx`; task code must serialize mutation with `lock_ctx_graph()` if necessary | Public low-level method | Diagnostic access, but not a task identity hook |
| `graph_ctx::get_graph()` | `graph_ctx.cuh:432` | Returns the native support `cudaGraph_t&` | Owned by shared context state. Valid while that graph/state remains alive; stage changes replace the current graph | Public | Q1/Q8: topology inspection is direct and does not instantiate |
| `graph_ctx::get_shared_graph()` | `graph_ctx.cuh:427` | Returns `shared_ptr<cudaGraph_t>` for the current support graph | Shared ownership prolongs the graph object; stage changes make it no longer the current graph | Public | Safer topology-handle retention than a raw reference |
| `graph_ctx::get_exec_graph()` | `graph_ctx.cuh:443` | Returns the current `shared_ptr<cudaGraphExec_t>` | Null until instantiation/submission. The executable may be owned by the shared `async_resources_handle` cache | Public, minimally documented | Q8 native executable access |
| `graph_ctx::finalize_as_graph()` | `graph_ctx.cuh:449` | Adds write-back/fence cleanup and returns the finalized support graph without instantiating it | Detaches allocators and erases logical data state; intended as a terminal graph-materialization operation | Public | Topology-only materialization path |
| `graph_ctx::instantiate()` | `graph_ctx.cuh:469` | Calls `finalize_as_graph()`, queries the executable cache, and produces `cudaGraphExec_t` | Executable is shared/cache-owned. Cache hit/miss is recorded in `graph_get_cache_stat()` | Public | Q8 executable access and cache evidence |
| `graph_ctx::print_to_dot()` | `graph_ctx.cuh:552` | Calls `cudaGraphDebugDotPrint` | Graph must remain valid | Public | Native topology export |
| `stackable_ctx` | `.../__stf/stackable/stackable_ctx_impl.cuh:99` | Hierarchical context with stream root and graph children | Copies share state. Must return to root before `finalize()` (lines 1920–1927) | Public experimental CUDASTF type | Region-boundary mechanism |
| `stackable_ctx::push()` | `stackable_ctx_impl.cuh:1565`; implementation line 924 | Creates a graph child below current head | Forbidden while a two-phase pop is pending (lines 930–935) | Public | Region begins at submission time |
| `stackable_ctx::pop()` | `stackable_ctx_impl.cuh:1580`; implementation line 1144 | Finalizes/launches top-level child or embeds a nested child graph | Single-shot; nested graph path does not create an independently launchable handle | Public | Hierarchical grouping, but nested region graphs are not public launchable regions |
| `stackable_ctx::pop_prologue()` | declaration `stackable_ctx_impl.cuh:1601`, implementation `stackable_ctx.cuh:947` | Finalizes a top-level graph and returns a lazy launchable handle without launching/releasing | Only legal when the head is a top-level graph whose parent is the stream root (`stackable_ctx_impl.cuh:1195–1199`). Exactly one matching epilogue is required | Public | Primary region replay mechanism |
| `stackable_ctx::pop_epilogue()` | `stackable_ctx_impl.cuh:1608` | Releases resources/unfreezes data and invalidates every handle from the matching prologue | Must run after all launches complete. The support-stream path is synchronized; callers launching an embedding graph elsewhere must synchronize it themselves | Public | Defines the hard region-handle lifetime boundary |
| `launchable_graph_handle` | `stackable_ctx.cuh:818` | Non-owning/copyable view of a prepared top-level graph | Copies do not prolong validity; all become invalid at epilogue | Public | `graph()`, `exec()`, `stream()`, and repeated `launch()` |
| `launchable_graph_handle::graph()` | `stackable_ctx.cuh:884` | Returns finalized topology without instantiation | Valid only until epilogue; clone before then if CUDA graph content permits cloning | Public | Per-top-level-region `cudaGraph_t` access |
| `launchable_graph_handle::exec()` | `stackable_ctx.cuh:843` | Lazily instantiates/caches and returns `cudaGraphExec_t`; also orders the support stream behind import prerequisites | Valid until epilogue/cache owner teardown; documented for manual `cudaGraphLaunch(exec(), stream())` | Public | Per-top-level-region executable access |
| `launchable_graph_handle::stream()` | `stackable_ctx.cuh:863` | Returns the support stream | Observational only; call `exec()` first before manual launch so prerequisites are ordered | Public | Safe manual launch pairing |
| `launchable_graph_scope` | `stackable_ctx.cuh:1015` | RAII wrapper around push, lazy prologue, and epilogue | Non-copyable/non-movable; destructor releases | Public | Convenient short-lived replay scope |
| `stackable_ctx::launchable_graph` | `stackable_ctx.cuh:1126` | Shared-ownership, storable wrapper returned by `pop_prologue_shared()` | Last copy runs epilogue; can outlive the originating C++ variable because it retains shared context state | Public | Whole-variant coexistence in S4 |
| `async_resources_handle` | `.../__stf/internal/async_resources_handle.cuh:76` | Shared streams, synchronization cache, place resources, and executable-graph cache | All using work must complete before destruction; must not survive CUDA context reset (lines 64–74) | Public namespace/type but implementation-header path is internal; included by public STF umbrella | Cache and reusable-resource substrate. `graph_ctx` accepts it; `stackable_ctx` has no constructor accepting one |
| `exec_place::device(int)` | `cudax/include/cuda/experimental/__places/places.cuh:913,1427` | Selects a concrete CUDA device execution place | Device ordinal must remain visible/valid | Public experimental Places API | Placement variant knob |
| `task` IDs/symbol/deps/place | `.../__stf/internal/task.cuh:197–208,285–304,393–403` | Per-task symbol, dependencies, execution place, unique ID, mapping ID | A retained task object is cleared when the task ends; copies share task state before then | Public methods on a type defined in an internal header | Enough to record our own IR incrementally at submission, not enough to query a completed context DAG |
| `task_dep_untyped` | `.../__stf/internal/task_dep.cuh:48` | Logical-data pointer/state, access mode, requested data place, reduction metadata | Per-task descriptor; scheduling symbol/footprint are populated lazily | Internal-header type with public methods | Data/access metadata visible to internal schedulers and retained task objects |
| `backend_ctx_untyped::schedule_task(const task&)` | `.../__stf/internal/backend_ctx.cuh:695`; scheduler interface `internal/scheduler.cuh:54–74` | Invokes environment-selected internal per-task placement scheduler | Only invoked for `device_auto`; no public custom-scheduler injection point | Internal/reserved | Too late and too narrow for region formation |
| deferred task reordering | `stream_ctx.cuh:549–580,715–798`; `internal/reorderer.cuh:48–105` | Builds predecessor/successor sets for all deferred **stream** tasks, then internally reorders them | Runs at `stream_ctx::submit()` only when `CUDASTF_TASK_ORDER` selects a built-in reorderer | Internal/reserved | Demonstrates that complete DAG payload exists internally in one special path, not as a graph_ctx/public planner interface |

## Existing tests/examples whose idioms are reused

- Low-level child graphs: `cudax/test/stf/graph/graph_ctx_low_level.cu` and `cudax/test/stf/cpp/scoped_graph_task.cu`.
- Native/finalized graph access and repeated launch: `cudax/test/stf/graph/graph_multiple_launch_resources.cu`.
- Executable cache with a shared handle: `cudax/test/stf/graph/get_cache_stats.cu`.
- Stackable scope lifecycle: `cudax/test/stf/stackable/graph_scope_test.cu` and `cudax/examples/stf/graph_scope.cu`.
- Two-phase launch, manual exec/stream launch, invalidation, and child embedding: unit tests embedded in `stackable_ctx.cuh:1724–2024`.
- Multi-device placement: `cudax/test/stf/places/non_current_device.cu`, `cudax/examples/stf/1f1b.cu`, and the multi-GPU heat/FDTD examples.

## Direct answers from the audit

1. Native `graph_ctx` topology and executable handles are exposed publicly.
2. There is no public uninstrumented logical-task-to-parent-node association. An explicit marker placed in a low-level task child graph survives CUDA graph cloning and supports a robust diagnostic mapping, but this is instrumentation, so S2a is PARTIAL.
3. Per-task identity, data, mode, and place are observable while submitting/retaining a task. A complete logical DAG accessor is absent. The only complete predecessor/successor payload found is internal to deferred `stream_ctx` reordering, so S2b is FAIL.
4. Top-level stackable graphs are reusable launchable regions. Nested graphs are grouping boundaries but are not independently launchable through public stackable handles.
5. Region boundaries can be changed only by resubmitting reusable task descriptions. No API regroups already-submitted tasks.
