# CUDASTF Phase 2C: independently launchable regions

## Result

Phase 2C adds an opt-in independent materialization mode to
`planned_graph_ctx`. The Phase 2B whole-plan path remains available and is
still exercised by plans A, B, P0, and P1.

The new path returns one reusable `region_execution_handle` per planned
region. A minimal `region_dag_executor` launches those handles on independent
streams, orders only actual region-DAG edges with CUDA events, and synchronizes
terminal regions at the end of an iteration. No device-wide synchronization
is used between regions.

No DVFS, frequency/energy model, placement or scheduling heuristic,
optimization algorithm, Mustard integration, or cache policy was added.

## Core files changed in Phase 2C

- `cudax/include/cuda/experimental/__stf/graph/planned_graph_ctx.cuh`
  adds independent region materialization, `region_execution_handle`, shared
  execution-resource ownership, and `region_dag_executor`. It also refactors
  the Phase 2B allocation adapter into a shared allocation owner.
- `cudax/include/cuda/experimental/__stf/internal/backend_ctx.cuh` adds an
  internal capability bit identifying graph contexts whose cross-graph
  prerequisites are ordered externally.
- `cudax/include/cuda/experimental/__stf/graph/internal/event_types.cuh`
  rejects cross-graph node dependencies by default and, in the explicit
  independent mode, omits them from the current graph.
- `cudax/include/cuda/experimental/__stf/graph/graph_task.cuh` applies the same
  rule when converting acquired prerequisites into task-ready graph nodes.
- `cudax/include/cuda/experimental/__stf/graph/graph_ctx.cuh` provides the
  protected graph creation/instantiation primitives used by the derived
  planned context and enables external event ordering only for those graphs.

Spike changes are localized to the existing
`research_spikes/cudastf_region_planner` validator, run scripts, README, and
this report. Existing CUDASTF logical-data/MSI, allocator interfaces, data
copy implementations, and normal `graph_ctx` behavior were not replaced.

## Region execution handle

`planned_graph_ctx::materialize_regions()` validates the existing
`region_plan`, derives the same Phase 2B live-in/live-out/internal metadata,
and materializes each region into a fresh top-level `cudaGraph_t`. It then
instantiates every graph once and returns copyable handles.

Each handle's shared state owns or references:

- its `RegionID` and planner-selected `exec_place`;
- one owning `shared_ptr<cudaGraph_t>`;
- one owning `shared_ptr<cudaGraphExec_t>`;
- one reusable CUDA completion event;
- the shared execution-resource state;
- diagnostic creation/instantiation timestamps and a launch counter.

`launch(stream)` calls `cudaGraphLaunch` for that region executable and
records the handle's completion event on the supplied stream. The same graph
and graphExec are reused; replay does not invoke the planner, retained task
callables, region materializer, or CUDA graph instantiator again.

The validation destroys `planned_graph_ctx` before constructing the executor.
All four handles then launch twice successfully, demonstrating that a handle
does not depend on the materializer object's lifetime.

## Graph and resource ownership

All sibling handles point to one `__region_execution_resources` object. It
retains:

1. the allocation owner containing every physical device allocation used by
   the region graphs;
2. one handle to every participating CUDASTF `logical_data` implementation;
3. the shared CUDASTF asynchronous-resource handle.

The logical-data handles keep their original backend context and data
interfaces alive. CUDASTF acquisition and MSI transitions are still used to
choose instances and insert allocation/copy/write-back nodes while the region
graphs are built. The resulting replayable graphs retain the resolved
physical pointers through the shared allocation owner; no parallel data or
coherence table is introduced.

The Phase 2B allocator's explicit “free after whole-plan finalize” rule is
replaced by shared ownership. In independent mode, `planned_graph_ctx` does
not clear the owner. The last relevant handle/resource reference destroys it.
Its idempotent clear routine frees each remembered allocation once, in reverse
allocation order and on the allocation's device. Whole-plan mode still clears
the same owner after its blocking `finalize()`; a later destructor call is a
no-op.

Graph, graphExec, event, logical-data, async-resource, and allocation
lifetimes therefore extend through all sibling handle copies. Destruction is
reference-counted and no handle can remain while its shared physical storage
owner has been destroyed. If a caller releases the last copy of a directly
launched handle without first waiting, the handle state synchronizes its own
completion event before destroying the event and releasing shared resources.

## Cross-graph dependencies

CUDASTF graph prerequisites normally refer to a node in one particular CUDA
graph. Such a node cannot be attached as a dependency in a sibling graph.
Independent materialization therefore has two layers:

- prerequisites produced inside the current region graph remain ordinary
  CUDA graph edges; this includes local allocation, data copy, and task-child
  ordering;
- a prerequisite whose node belongs to an earlier region graph is omitted
  only when the planned context has explicitly enabled external ordering.

Normal graph contexts still assert on a cross-graph event. The omission is
safe for this path because the materializer also emits the region condensation
edges, and the executor installs their runtime equivalents before launch.

## Region DAG executor

The executor validates and topologically orders the fixed region DAG. It owns
one non-blocking stream per region, on that region's selected device. For each
iteration it:

1. visits regions in deterministic topological order;
2. inserts `cudaStreamWaitEvent` for each predecessor handle's current
   completion event;
3. launches the region graph and records its completion event;
4. after all launches have been enqueued, synchronizes only sink completion
   events in `wait()`.

There is no host wait between ordinary regions and no edge between siblings.
Reusing an event is safe because each predecessor records its new iteration
before its successors enqueue their waits. `execute()` rejects a replay while
the previous iteration is still in flight.

## Four-region validation

The application submission function remains the same diamond:

```text
       T1 / R0 / GPU0
          /       \
 T2 / R1 / GPU0  T3 / R2 / GPU1
          \       /
       T4 / R3 / GPU0
```

The region DAG is exactly `R0->R1`, `R0->R2`, `R1->R3`, and `R2->R3`.
Derived boundary data is:

| Region | Live-in | Live-out | Internal |
| --- | --- | --- | --- |
| R0 | none | X | none |
| R1 | X | Y | none |
| R2 | X | Z | none |
| R3 | Y, Z | O | none |

Validation evidence:

- four different graph pointers, graphExec pointers, and completion events
  coexist, while all four report the same resource-owner identity;
- task construction devices are `0,0,1,0`, matching region placement;
- R1 and R2 are both level 1 with only R0 as predecessor; R3 is level 2 and
  has both branches as predecessors;
- a validation-only fixed delay in T2/T3 keeps both branch completion events
  incomplete after all four launches are enqueued. R3 is also incomplete,
  proving it is waiting while both different-GPU branch graphs are in flight;
- R2 contains the X transfer from GPU0 to GPU1; R3 contains the Z transfer
  from GPU1 to GPU0;
- the complete independent graph set has six memcpy nodes: those two
  inter-GPU transfers plus four final host write-backs;
- both iterations numerically verify all 256 X/Y/Z/O elements;
- every handle reports `launch_count == 2`, while graph and graphExec
  identities remain unchanged.

Graph creation, instantiation, ready, and launch host timestamps are retained
only as diagnostics. No timing comparison or performance claim is made.

## Regression evidence

The final clean validation used source commit
`d10a88a945caa4ea63dd2a909cf789c6dbe085a4` plus this localized patch, NVCC
12.4.131, GCC 13.3.0, CMake 3.30.3, Ninja, and `sm_89` on node `neptune`.

- Phase 2C job `254689`: `COMPLETED 0:0`; A, B, P0, P1, and C all
  reported `PASS`.
- The native CUDA multi-device graph control reported `PASS` in the same job.
- Nearby regression job `254688`: `COMPLETED 0:0`;
  `cudax.test.stf.graph.graph_ctx_low_level` and
  `cudax.test.stf.graph.static_graph_ctx` both passed.

The validation job covers:

- Phase 2A Plan A and Plan B;
- Phase 2B P0 and P1;
- Phase 2C Plan C twice;
- the native CUDA multi-device graph control.

Retained artifacts are under `results/minerva_phase2c_254689/`. The final
Slurm logs are `minerva-phase2c-254689.{stdout,stderr}.log` and
`minerva-nearby-254688.{stdout,stderr}.log` alongside this report.

## Remaining blockers before Phase 2D

- Independent materialization currently requires one terminal region so
  normal CUDASTF final write-back can be attached to that region. Supporting
  multiple unrelated sinks needs an explicit finalization object or
  per-output sink ownership.
- A handle replays the materialized pointer/input contract. Updating graph
  parameters or importing new host inputs between iterations is not provided.
- The executor waits before starting another iteration; pipelined overlapping
  iterations are not implemented.
- Streams are allocated per region and allocation uses synchronous
  `cudaMalloc`; no allocator/stream pooling optimization was attempted.
- Only planned stream/graph task callables are supported by this prototype.
- Reduction modes retain the Phase 2B conservative treatment.
- There is still no DVFS control point, frequency field, scheduling or
  placement heuristic, cost/energy model, cache policy, or Mustard hook.

Phase 2D has not been started.

## Exact two-GPU Minerva commands

After synchronizing the patch into the isolated checkout:

```bash
ssh minerva
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a
sbatch research_spikes/cudastf_region_planner/scripts/minerva_phase2c.sbatch
sbatch research_spikes/cudastf_region_planner/scripts/minerva_nearby_tests.sbatch
```

The scripts directly source
`/data/users/chjing/miniforge3/etc/profile.d/conda.sh`, activate `cuda-env`,
and build for `sm_89`; an interactive `.bashrc` is not required.
