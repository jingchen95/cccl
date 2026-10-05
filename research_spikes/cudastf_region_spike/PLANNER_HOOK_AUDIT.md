# Scheduler / planner integration audit

## Current submission path

For the graph backend used by the proposed runtime, the checked-out path is:

1. `context::task(exec_place, deps...)` dispatches to the active backend in `internal/context.cuh:653–660`.
2. `graph_ctx::task` constructs `graph_task` immediately with the support graph, graph mutex, stage, execution place, and dependencies in `graph_ctx.cuh:333–341`.
3. The task body calls `graph_task::schedule_task()` and then `start()` in `graph_task.cuh:319–366`.
4. `task::acquire()` / `acquire_release.cuh` resolves logical data instances, access ordering, allocation, and transfers for the selected place.
5. Stream-callable task bodies capture into the parent support graph on CUDA 12.3+; explicit graph-callable bodies populate a task child graph (`graph_task.cuh:400–465`).
6. `graph_task::end_uncleared()` creates completion graph events/nodes and releases logical-data accesses (`graph_task.cuh:172–285`).
7. `graph_ctx::finalize_as_graph()` adds write-back/fence cleanup. `instantiate()` queries `async_resources_handle`'s executable cache, and `submit()` launches the result (`graph_ctx.cuh:376–530`).

Data movement is not a separate user DAG. It is created while dependencies are acquired/released, which is why native parent graph edges/nodes cannot be treated as the original logical task DAG.

## Older DEFT-style hook status

The basic signature still exists internally:

```text
reserved::scheduler::schedule_task(const task&)
  -> pair<exec_place, bool>
```

It is declared in `internal/scheduler.cuh:54–74` and reached through
`backend_ctx_untyped::schedule_task()` at `internal/backend_ctx.cuh:695–700`.
The built-in scheduler is selected from `CUDASTF_SCHEDULE` in the backend implementation constructor (`backend_ctx.cuh:120–127`).

### What a scheduler invocation can see

- Task symbol.
- Unique ID and mapping ID.
- Per-task dependency descriptors.
- Logical-data handle/state, access mode, requested data place, symbol, and populated footprint.
- Current/requested execution place.

### What it can do

- Return an `exec_place`, so it can choose a device for a task submitted with `device_auto()`.
- Return a calibration flag.

### What it cannot do through a public interface

- Register a user-defined scheduler object. Implementations and the factory are `reserved`/internal.
- Attach arbitrary planner metadata to the task. An external registry keyed by mapping ID is possible only if the application already sees submission.
- Defer or batch a graph task. `graph_task` is materialized immediately as its body is submitted.
- Change region boundaries.
- See the complete graph_ctx DAG at once.
- Reorder graph_ctx tasks.

## Reordering path

There is a second, distinct internal facility selected by `CUDASTF_TASK_ORDER`:

- Deferred **stream** tasks are retained until `stream_ctx::submit()`.
- `stream_ctx::build_task_graph()` reconstructs predecessor/successor sets from logical-data symbols/accesses (`stream_ctx.cuh:715–798`).
- `reserved::reorderer_payload` contains symbol, mapping ID, predecessor and successor sets, and dependency descriptors (`internal/reorderer.cuh:48–92`).
- A built-in internal reorderer receives all payloads and an ordering vector.

This is useful evidence that CUDASTF has an internal whole-DAG representation in that special path. It is not a public API, does not apply to immediate graph_ctx materialization, and is not a clean insertion point for a region planner without core changes.

## Candidate boundaries

| Boundary | Evidence-based assessment |
|---|---|
| OPTION A — planner above CUDASTF task submission | Clean for epoch-level planned rematerialization. Our augmented IR owns reusable task descriptions, dependencies, region membership, and placement. It submits each chosen grouping through public stackable/graph APIs. |
| OPTION B — planner through scheduler hooks | Insufficient. The hook is internal, per-task, placement-only, immediate for graph tasks, and never receives the complete graph_ctx DAG. |
| OPTION C — planner below task submission but above graph_ctx | No such public layer was found. Creating it would be a CUDASTF extension. |
| OPTION D — native CUDA Graph backend | Necessary only if the runtime requires arbitrary post-hoc regrouping or several independently launchable sibling regions sharing one CUDASTF logical-data context without an extension. |

## Recommended integration boundary

**OPTION A: planner above CUDASTF task submission.**

The augmented IR should be the canonical task DAG. It should retain task symbol/type, stable application ID, data/access descriptors, kernel submission callable, candidate placement, and region plan. At each epoch, it resubmits the chosen plan. CUDASTF remains responsible for logical-data coherence and graph materialization.

Do not attempt to discover the canonical DAG after graph_ctx materialization, and do not implement region formation in `schedule_task(const task&)`.

One explicit CUDASTF extension would materially improve this boundary: allow a nested stackable graph to be finalized into a storable launchable handle whose logical-data freeze/resource lifetime can coexist with sibling handles. Without it, a single stackable context can expose only one pending top-level launchable graph; nested region graphs are embedded but not independently launchable.
