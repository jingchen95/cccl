# CUDASTF Phase 2B: joint region formation and GPU placement

## Result

Phase 2B is implemented as an opt-in CUDASTF core path. A `region_plan` now
owns both mappings:

```cpp
plan.assign(task, region);
plan.place(region, exec_place::device(gpu));
```

The application submits the same four diamond tasks for A, B, P0, and P1.
Its requested task places are retained as planner-visible metadata, but do not
constrain a valid plan. During materialization, every inner task uses its
region's planned place.

No DVFS, frequency/energy model, placement heuristic, independent region
launch handle, Mustard integration, or graph cache policy was added.

## Exact files changed

CUDASTF core:

- `cudax/include/cuda/experimental/__stf/graph/logical_task_graph.cuh` adds
  retained logical task/dependency metadata, deterministic DAG construction,
  `region_data_dependency`, and the task/region plus region/place plan API.
- `cudax/include/cuda/experimental/__stf/graph/planned_graph_ctx.cuh` adds the
  opt-in deferred task path, plan validation, boundary derivation, region
  materialization, placement inheritance, and a conservative multi-device
  allocation adapter described below.
- `cudax/include/cuda/experimental/stf.cuh` exposes the opt-in header.

No existing `graph_ctx`, `graph_task`, `stream_ctx`, `logical_data`, or
`schedule_task()` implementation was modified.

Spike and validation:

- `research_spikes/cudastf_region_planner/test/region_planner_validation.cu`
- `research_spikes/cudastf_region_planner/test/native_multidevice_graph_control.cu`
- `research_spikes/cudastf_region_planner/CMakeLists.txt`
- `research_spikes/cudastf_region_planner/scripts/build.sh`
- `research_spikes/cudastf_region_planner/scripts/run.sh`
- `research_spikes/cudastf_region_planner/scripts/minerva_phase2b.sbatch`
- `research_spikes/cudastf_region_planner/scripts/minerva_nearby_tests.sbatch`
- this report and `README.md`

## Execution-plan representation and validation

`region_plan` stores one dense task-assignment vector and one ordered map from
used region IDs to `exec_place`. Materialization rejects a plan unless:

1. its task vector has exactly the retained DAG's size;
2. no task is left at `unassigned_region`;
3. the placement map contains exactly the used regions and each used region
   has a place; and
4. topological sorting of the region condensation graph consumes every
   region.

The map gives one value per key, so duplicate placement state cannot exist.
Extra placements are rejected by the exact-size check. Task-level requested
places are no longer compared with planned region places.

The planner executes synchronously in `planned_graph_ctx::materialize()` after
all task submissions have been retained and before their callables create CUDA
Graph nodes. Existing calls to `task(...)` remain unchanged. P0 proves the
override for T4, while P1 proves it for T1/T2/T3: all were requested on the
initial GPU 0, yet their observed materialization devices follow the plan.

## Region boundary algorithm

Phase 2A copied every inner `task_dep` into the outer region task. Phase 2B
instead creates one deduplicated boundary dependency for each
`(region, logical_data unique ID)` and maps every original typed dependency to
that slot.

For each region, tasks are scanned in logical-DAG topological order. Accesses
to one logical data object within one task are combined before classification:

- read or RW before a region-local producer marks `live_in`;
- read or RW after a region-local producer marks `internal`;
- write, RW, reduce, or reduce-no-init marks a local producer;
- every locally produced object is conservatively marked `live_out`.

The outer boundary mode is `read` for live-in-only data, `write` for a
producer that does not need an incoming value, and `rw` when both are true.
For P0/P1 the derived rows are identical:

| Region | Data | Mode | Live-in | Live-out | Internal |
| --- | --- | --- | --- | --- | --- |
| R0 | X | write | no | yes | yes |
| R0 | Y | write | no | yes | no |
| R0 | Z | write | no | yes | no |
| R1 | Y | read | yes | no | no |
| R1 | Z | read | yes | no | no |
| R1 | O | write | no | yes | no |

Marking all produced data live-out is intentionally conservative: a pure
liveness pass could omit outputs with no outside consumer. It preserves final
host write-back and does not itself copy data unless CUDASTF later needs an
instance elsewhere.

## Coherence and cross-GPU movement

The region representation is metadata, not a second data manager. Each region
is still an ordinary outer CUDASTF `graph_task` with its derived boundary
dependencies. Normal task acquisition resolves an instance at the region's
affine data place; `fetch_data()` inserts prerequisites and device copies when
the currently valid instance is elsewhere. Normal task release publishes the
new logical-data instance and completion event. Inner `get<T>(index)` calls
resolve through the outer task's acquired dependency slots.

Each region is materialized with `graph_ctx::task(planned_place, ...)`. Its
retained tasks are captured as child-graph nodes inside the region graph and
receive `region_task.get_exec_place()`. Intra-region edges come from the
logical DAG. Region ordering and cross-region edges remain governed by the
outer CUDASTF tasks and logical_data state. All regions still belong to one
whole-plan CUDA Graph executable.

CUDA 12.4 testing exposed one conservative substrate requirement. CUDASTF's
default graph memory-allocation nodes produced the expected cross-device copy
nodes but did not preserve the copied values through this nested multi-device
graph on L40S. The Phase 2B path therefore installs a multi-place-only
uncached allocator that performs `cudaMalloc` synchronously on each requested
device and defers `cudaFree` until blocking whole-plan `finalize()` completes.
CUDASTF remains authoritative for instance selection, coherence, transfer
insertion, and write-back; this adapter changes only physical allocation and
lifetime. Single-place A/B retain the normal graph allocator.

The research-only native control separately passed explicit multi-device
kernel nodes, capture into an existing graph on two device streams, and a
GPU0-to-GPU1 graph memcpy followed by a GPU1 kernel. This isolated the issue
from basic CUDA Graph multi-device support.

## Two-GPU validation

The unchanged submission function retains this DAG in every run:

```text
       T1
      /  \
     T2  T3
      \  /
       T4
```

Both P0 and P1 retain four logical nodes and the four edges `T1->T2`,
`T1->T3`, `T2->T4`, and `T3->T4`. Both retain two region child graphs with
sorted inner-task counts `1,3`. Only the planner instance differs.

| Plan | R0 | R1 | Observed task devices | Inter-GPU nodes | Result |
| --- | --- | --- | --- | --- | --- |
| P0 | T1,T2,T3 on GPU 0 | T4 on GPU 1 | 0,0,0,1 | two, 0 -> 1 | PASS |
| P1 | T1,T2,T3 on GPU 1 | T4 on GPU 0 | 1,1,1,0 | two, 1 -> 0 | PASS |

The two copies are Y and Z, each 1,024 bytes. Native DOT shows the same child
graph topology in P0/P1, with two device-to-device memcpy nodes between R0 and
R1; pointer attribution confirms that their direction reverses. All 256
elements of X, Y, Z, and O match the expected values in both runs.

The validator writes:

- logical node/dependency/edge CSV and logical DAG DOT;
- `task_regions.csv` and `region_placements.csv`;
- `region_data.csv`;
- `task_construction_devices.csv`;
- native CUDA Graph DOT and `transfer_nodes.csv`;
- complete numerical `values.csv`, status, and summary.

If fewer than two devices are visible, P0/P1 write
`status=SKIP, reason=INSUFFICIENT_DEVICES` and do not claim PASS.

## Regression and Minerva evidence

Final evidence is from source commit
`d10a88a945caa4ea63dd2a909cf789c6dbe085a4` plus this localized patch in the
isolated checkout `/data/users/chjing/cccl-cudastf-region-spike-d10a88a`.
The environment was NVCC 12.4.131, GCC 13.3.0, CMake 3.30.3, Ninja, and
`sm_89` on two NVIDIA L40S GPUs.

- Phase 2B Slurm job `254680`: `COMPLETED 0:0` on node `neptune`; A, B,
  P0, and P1 all reported `PASS`.
- A/B are the retained Phase 2A regression plans.
- The native multi-device CUDA Graph control reported `PASS` before the four
  plans ran.
- Nearby CUDASTF regression job `254681`: `COMPLETED 0:0`; both
  `cudax.test.stf.graph.graph_ctx_low_level` and
  `cudax.test.stf.graph.static_graph_ctx` passed.

Retained local artifacts and Slurm logs are under
`results/minerva_phase2b_254680/`.

## Remaining Phase 2C limitations

- Regions have no independent launch or completion handles; the plan is one
  CUDA Graph executable.
- The multi-place allocation adapter is tied to blocking whole-plan
  `finalize()`. Returning a graph/exec for a lifetime beyond the context needs
  a resource-owning handle design and is deferred with independent launches.
- Produced values are conservative live-outs; no optimizer performs minimal
  inter-region liveness.
- Only planned stream/graph task callables are retained. Other CUDASTF scopes
  are outside this prototype.
- `relaxed` and `none` dependencies are rejected. Reduction modes participate
  in ordering and boundary classification but have no region-specific
  optimization.
- There is no placement heuristic, cost model, energy/DVFS control, cache
  policy, Mustard integration, or frequency field.

Phase 2C has not been started.

## Exact Minerva commands

From a local shell, after synchronizing this patch into the isolated checkout:

```bash
ssh minerva
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a
sbatch research_spikes/cudastf_region_planner/scripts/minerva_phase2b.sbatch
sbatch research_spikes/cudastf_region_planner/scripts/minerva_nearby_tests.sbatch
```

No interactive `source ~/.bashrc` is required. Each Slurm script directly
sources `/data/users/chjing/miniforge3/etc/profile.d/conda.sh` and activates
`cuda-env`.
