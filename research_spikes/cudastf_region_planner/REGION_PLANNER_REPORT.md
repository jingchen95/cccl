# CUDASTF Phase 2A region planner report

## Pre-implementation modification record

This section records the selected modification points before implementation.

### Current path

1. `graph_ctx::task(...)` constructs a typed `graph_task` immediately.
2. `graph_task::operator->*` calls `schedule_task()`, `start()`, and
   `acquire(ctx)`. Acquisition resolves logical-data instances and produces
   CUDA Graph prerequisite nodes.
3. The task callable is invoked during `operator->*`. A stream callable is
   captured immediately; a graph callable immediately receives a task child
   graph.
4. `graph_task::end_uncleared()` connects task nodes or the task child graph
   to the context graph, calls `release(ctx, ...)`, and publishes the resulting
   events to logical_data.
5. `graph_ctx::instantiate()` calls `finalize_as_graph()` and only then invokes
   CUDA Graph instantiation. The application task DAG is therefore no longer
   available as task callables at this point.

The stream backend has a separate opt-in `deferred_task` path. Its type-erased
payload retains a `stream_task`, callable, dependencies, symbol, mapping ID,
and execution place until `stream_ctx::submit()`. `build_task_graph()` derives
predecessor/successor sets from logical-data accesses and the reorderer consumes
a metadata-only payload. It cannot be reused directly because it materializes
stream work, not region child graphs, and its edge builder is private to
`stream_ctx` and keyed by logical-data symbols.

### Selected core additions

- Add a small `logical_task_graph` plus `region_plan`/`region_planner` interface
  in the graph backend. Nodes retain task ID, symbol/type, dependency metadata,
  requested execution place, and predecessor/successor relations.
- Add an opt-in `planned_graph_ctx`. Its task builder follows the deferred-task
  payload pattern: typed dependencies and the callable remain alive until
  explicit or automatic materialization.
- Build edges from logical-data unique IDs and access modes before calling the
  planner. Validate complete task assignment, same-place membership within a
  region, and acyclicity of the region condensation graph.
- Materialize regions in region-topological order. Each region becomes one
  outer `graph_task` child-graph boundary. The outer task aggregates the
  region's existing logical_data dependencies, so normal CUDASTF
  acquire/release and data movement remain authoritative. Each retained task
  body becomes a child node inside its region graph, with intra-region edges
  copied from the logical DAG.
- Include the opt-in context from `cuda/experimental/stf.cuh`. Existing
  `graph_ctx`, `stream_ctx`, and per-task `schedule_task()` remain unchanged.

### Intentional Phase 2A limits

- A region must contain tasks with the same requested execution place.
- Regions remain inside one whole-plan CUDA Graph executable.
- No independent sibling-region launch handles or shared-resource injection.
- No optimizer, scheduling heuristic, energy/DVFS model, or cache policy.

## Implementation and validation results

### Exact core changes

- `cudax/include/cuda/experimental/__stf/graph/logical_task_graph.cuh` adds the
  minimal planner-facing node/dependency metadata, RAW/WAR/WAW edge builder,
  deterministic topological ordering and DOT dump, plus `region_plan` and the
  `region_planner` hook.
- `cudax/include/cuda/experimental/__stf/graph/planned_graph_ctx.cuh` adds the
  opt-in deferred task builder, type-erased callable retention, pre-materialize
  planner call, plan validation, and region child-graph materialization.
- `cudax/include/cuda/experimental/stf.cuh` exposes the opt-in experimental
  path from the existing umbrella header.

No existing `graph_ctx`, `graph_task`, `stream_ctx`, reorderer, logical_data,
or `schedule_task()` implementation was changed. Code using the existing
contexts therefore follows the old path.

### Lifetime and control flow

`planned_graph_ctx` owns a shared planned state. A submitted builder moves its
typed callable and copied `task_dep` objects into a type-erased payload in that
state. The payloads, derived logical DAG, and selected plan live until the
context is destroyed. Submitting another planned task after materialization is
rejected.

The planner runs synchronously in `planned_graph_ctx::materialize()`, after all
application tasks have been retained and before any of those task bodies are
turned into CUDA Graph nodes. Calling `submit()`, `finalize()`,
`finalize_as_graph()`, `instantiate()`, or `print_to_dot()` materializes first;
the validation calls `materialize()` explicitly so it can inspect the chosen
plan and native graph before execution.

Plan validation requires:

1. one assignment for every retained task;
2. one execution place per region in this phase; and
3. an acyclic region-condensation graph.

The third check rejects a grouping that would make inter-region dependencies
cycle, even when the original task DAG is acyclic.

Materialization visits regions in condensation-graph topological order. Each
region is one ordinary outer CUDASTF `graph_task` with all original
logical_data dependencies aggregated. `graph_task::start()/end()` remains
responsible for acquisition, allocation/transfer nodes, release, and published
events. The retained task bodies are captured into task child graphs and added
inside the region graph with the logical DAG's intra-region edges. Thus the
new path changes graph boundaries without adding another data manager.

### Relationship to stream_ctx deferred tasks

The stream backend's deferred payload pattern was reused as a design pattern,
not as code. Its concrete payload owns a `stream_task`, and its DAG builder and
reorderer metadata are private to `stream_ctx`; it also identifies data for
ordering through symbols. The Phase 2A graph path instead keys dependencies by
`logical_data_untyped::get_unique_id()` and must materialize CUDA child graphs.
Sharing those implementations would require a broad cross-backend refactor,
which is outside this spike.

### Validation program

`test/region_planner_validation.cu` submits the diamond exactly once:

```text
       T1
      /  \
     T2  T3
      \  /
       T4
```

The retained logical DAG is identical in both runs: four task nodes and the
four edges `T1->T2`, `T1->T3`, `T2->T4`, and `T3->T4`. Plan selection changes
only the `region_planner` object. The native graph inspection counts nested
task child graphs under each top-level region child graph; CUDASTF allocation
and transfer nodes are reported separately and are not counted as regions.

| Run | Task-to-region mapping | Sorted tasks per region | Numerical result |
| --- | --- | --- | --- |
| Plan A | `T1:0, T2:1, T3:1, T4:2` | `1,1,2` | PASS |
| Plan B | `T1:0, T2:0, T3:0, T4:1` | `1,3` | PASS |

The native DOT makes the structural difference visible: Plan A has three
outer region child graphs containing 1, 2, and 1 task child graphs. Plan B has
two outer region child graphs containing 3 and 1 task child graphs; its first
region also contains the expected internal `T1 -> {T2,T3}` edges.

### Minerva evidence

- Source commit: `d10a88a945caa4ea63dd2a909cf789c6dbe085a4`
- Isolated checkout:
  `/data/users/chjing/cccl-cudastf-region-spike-d10a88a`
- Toolchain: NVCC 12.4.131, GCC 13.3.0, CMake 3.30.3, Ninja, `sm_89`
- GPU job `254656`: node `uranus`, one NVIDIA L40S, `COMPLETED 0:0`
- Plan A and Plan B: `PASS`; retained results are under
  `results/minerva_254656/`
- Nearby-test job `254655`: `COMPLETED 0:0`; existing
  `cudax.test.stf.graph.graph_ctx_low_level` and
  `cudax.test.stf.graph.static_graph_ctx` both passed.

The nearby-test preset needed the current source `cudax/include` placed before
the conda environment's installed CUDASTF headers, NCCL disabled because these
single-GPU tests do not use it, and `CCCL_ENABLE_WERROR=OFF` because NVCC 12.4
emits unrelated warnings in the unchanged baseline headers. Those warnings
remain in the retained log.

Local checks:

- `git diff --check`: PASS
- Phase 2A-scoped `git diff --stat`: 42 files changed, 2,848 insertions.
  This includes 30 retained generated result/log files; the implementation and
  documentation account for the other 12 files.
- `bash -n` for all spike shell/Slurm scripts: PASS
- clang-format was not run: local clang-format is absent and Minerva's
  clang-format 18 cannot parse the checkout's newer `KeepEmptyLines` setting.
  Source formatting was therefore checked manually against adjacent CUDASTF
  files.

### Phase 2B boundary and remaining limitations

- All regions are nested inside one `graph_ctx` CUDA Graph and one executable.
  There are no independently launchable sibling handles.
- Region dependencies are represented by the normal outer CUDASTF tasks; no
  explicit reusable region-DAG execution API exists yet.
- Region membership is currently restricted to one execution place.
- Only `planned_graph_ctx::task()` stream/graph callables are retained; other
  CUDASTF submission scopes are not part of this minimum prototype.
- `relaxed`/`none` dependency modes are rejected. Reduction modes are retained
  as write-like ordering metadata but have no region-specific optimization.
- The planner-facing metadata and API are deliberately minimal and not a
  compatibility commitment.
- Payloads are kept for the full context lifetime; a production design could
  release callable storage after materialization.
- There is no optimizer, cost model, HEFT/DEFT, DVFS/energy control, graph
  cache policy, or Mustard integration.

Phase 2B has not been started.
