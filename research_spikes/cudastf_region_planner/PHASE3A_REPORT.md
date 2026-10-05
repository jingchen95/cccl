# CUDASTF Phase 3A: reference joint plan evaluator and exhaustive optimizer

## Result

Phase 3A adds an isolated, host-only oracle for small retained logical DAGs.
It jointly enumerates:

```text
task -> region
region -> GPU
region -> GPU core frequency
```

It then enumerates legal region orders on each GPU and evaluates the resulting
concurrent schedules with separate time and energy components. It does not
assume that regions execute serially across GPUs.

The diamond validation considered all 15 task set partitions, retained 11
whose quotient Region DAG is acyclic, and generated 644 complete execution
plans for 2 GPUs and 2 frequencies. Evaluation considered 2,980 per-GPU order
combinations; 772 produced acyclic resource-constrained schedules.

The synthetic model deliberately produced different objective winners:

- minimum energy: a 3-region intermediate coarsening, `19.25 mJ` and
  `38.85 us`;
- minimum EDP: four regions with the independent branches split across two
  GPUs, `22.40 mJ`, `29.45 us`, and `659.68 mJ*us`;
- minimum energy under a `30.9225 us` latency bound: the same feasible
  four-region plan as the EDP winner.

The final Minerva job `254846` completed `0:0`. Both the pure C++ oracle and the
adapter from a real CUDASTF `logical_task_graph` to the oracle and back to a
CUDASTF `region_plan` passed.

No learned model, DEFT model, scalable heuristic, search pruning, energy
measurement, or prediction fitting was added. Phase 2A-D execution mechanisms
were not changed for Phase 3A.

## Files changed in Phase 3A

Oracle implementation:

- `oracle/plan_oracle.hpp` defines the DAG/plan representation, four cost
  interfaces, table/synthetic implementations, metrics, timeline, objective
  interface, evaluator, enumerator, and exhaustive optimizer.
- `oracle/plan_oracle.cpp` implements validation, set-partition enumeration,
  quotient-DAG construction, GPU-order enumeration, concurrent earliest-start
  evaluation, critical-path reconstruction, and objective selection.
- `oracle/logical_task_graph_adapter.cuh` converts the retained CUDASTF DAG to
  the oracle DAG and converts a selected oracle plan to the existing
  `region_plan` representation.

Validation and build support:

- `test/phase3a_oracle_validation.cpp` defines the diamond and synthetic cost
  tables, validates feasibility/concurrency/DVFS constraints, runs the oracle,
  and emits CSV/JSON evidence.
- `test/phase3a_logical_dag_adapter_validation.cu` constructs a real retained
  CUDASTF diamond and validates both adapter directions without launching GPU
  work.
- `CMakeLists.txt` adds the host oracle library and the two validation targets.
- `scripts/build_phase3a_host.sh` provides a CUDA-free host build.
- `scripts/run_phase3a.sh` runs the oracle and, when available, the CUDASTF
  adapter validation.
- `scripts/minerva_phase3a.sbatch` builds and runs both targets under Slurm.
- `scripts/build.sh` includes the Phase 3A targets in the existing spike build.
- `README.md` documents the Phase 3A commands and scope.

There are no Phase 3A changes under `cudax/include`.

## Execution-plan input and adapter

The oracle uses a compact `execution_plan`:

```cpp
struct execution_plan
{
  std::vector<region_id> task_regions;
  std::vector<int> region_gpus;
  std::vector<unsigned int> region_frequencies_mhz;
};
```

Region IDs are canonical, dense, and zero-based. `region_gpus[r]` and
`region_frequencies_mhz[r]` are therefore the unique placement and frequency
for region `r`.

`make_oracle_dag(logical_task_graph)` retains task IDs, symbols, and logical
edges. An optional callback supplies a data symbol and data amount for each
retained edge. The default adapter assigns one synthetic unit per edge. This
is intentionally a modeling annotation; CUDASTF `logical_data` remains the
runtime coherence and transfer authority.

`make_region_plan(execution_plan)` calls the already validated Phase 2 APIs:

```cpp
runtime_plan.assign(task, region);
runtime_plan.place(region, exec_place::device(gpu));
runtime_plan.target_core_clock_mhz(region, frequency_mhz);
```

Thus a selected oracle plan can be fed to `planned_graph_ctx` without changing
application task submission.

## Pluggable cost interface

Time is expressed in synthetic microseconds and energy in synthetic
millijoules. They remain separate until an objective combines them.

Four independent abstract interfaces are provided:

1. `execution_cost_model`
   - `task_cost(task, gpu, frequency)`
   - `region_cost(region, tasks, gpu, frequency)`
2. `transfer_cost_model`
   - `transfer_cost(dependency, source_gpu, destination_gpu)`
3. `dvfs_cost_model`
   - `transition_cost(gpu, old_frequency, new_frequency)`
4. `materialization_cost_model`
   - `materialization_cost(execution_plan)`

The validation supplies `table_execution_cost_model`,
`table_transfer_cost_model`, `table_dvfs_cost_model`, and
`linear_materialization_cost_model`. None is wired into CUDASTF graph code.
Future measured or analytical models can replace any component independently.

### Cost decomposition

Each evaluation reports:

```text
makespan
execution energy
communication time and energy
DVFS transition time and energy
materialization time and energy
number of regions
number of cross-GPU transfers
number of DVFS transitions
critical-path regions
per-GPU order and complete timeline
```

Total energy is:

```text
execution energy
+ communication energy
+ DVFS transition energy
+ materialization energy
```

Makespan includes materialization as an up-front, non-overlapped phase. The
execution portion is the completion time of the concurrent Region DAG
schedule. Communication and DVFS time fields are sums of component costs;
their timeline intervals may overlap, so they are not added again to the
schedule makespan.

## Valid-plan enumeration

### Region formations

Restricted-growth strings enumerate each set partition exactly once. For
every completed partition the oracle contracts cross-region task edges into a
quotient Region DAG and applies Kahn topological validation.

This follows the standard acyclic DAG partition requirement that contracting
each part must leave the quotient graph acyclic, as formalized in
[Özkaya and Çatalyürek](https://arxiv.org/abs/2207.13638).

For example, the diamond partition:

```text
R0 = {T1,T4}
R1 = {T2,T3}
```

is rejected: `T1 -> {T2,T3}` induces `R0 -> R1`, while
`{T2,T3} -> T4` induces `R1 -> R0`.

The diamond counts by region count are:

| Regions | Acyclic partitions | GPU/frequency states per partition | Plans |
| ---: | ---: | ---: | ---: |
| 1 | 1 | `4^1` | 4 |
| 2 | 4 | `4^2` | 64 |
| 3 | 5 | `4^3` | 320 |
| 4 | 1 | `4^4` | 256 |
| Total | 11 | | 644 |

Each region has four states because the validation uses 2 GPUs and 2 supported
target frequencies.

### Placement and frequency feasibility

A plan is feasible only when:

- the task vector matches the logical DAG;
- every task maps to exactly one used region;
- region IDs are dense and no region is empty;
- every region GPU exists in the search space;
- every region frequency is supported by that GPU;
- the quotient Region DAG is acyclic.

Same-GPU regions are non-preemptive and never overlap. Consequently two
same-GPU regions requesting different frequencies are feasible only as an
ordered pair with a modeled transition between them. Regions on different
GPUs may overlap.

## Exact schedule evaluation

An execution plan fixes formation, placement, and frequency, but not the order
of otherwise independent regions placed on one GPU. For this small-DAG oracle,
the evaluator therefore enumerates every permutation of the regions assigned
to each GPU.

For each cross-product of per-GPU orders it:

1. adds the GPU-order edges to the quotient Region DAG;
2. rejects the candidate if the augmented graph is cyclic;
3. computes the earliest-start schedule in augmented topological order;
4. evaluates every cross-GPU dependency delay;
5. inserts a frequency transition after the preceding region on that GPU when
   the target changes;
6. records all region, transfer, transition, and materialization intervals;
7. traces the constraint parent that determined each start time to reconstruct
   an explanatory critical path.

The per-GPU order edges are the machine-capacity, or disjunctive, choices used
in exact job-shop representations: a GPU can execute only one region at a
time, and the oracle selects an orientation/order for those competing jobs.
See the [disjunctive graph machine representation](https://doi.org/10.1016/S0377-2217(99)00486-5).

For one fixed per-GPU order, earliest-start scheduling is exact under the
declared model. Exhaustively considering every acyclic order makes the oracle
exact over the small modeled search space rather than a list-scheduling
heuristic.

### Communication model

A cross-GPU logical edge begins transferring when its producer region
finishes. Its consumer cannot begin until the transfer ends. Transfer time and
energy are charged once per modeled dependency.

Transfers do not reserve a copy-engine or interconnect resource in Phase 3A;
independent transfers may overlap. This is an explicit simplifying assumption,
not a prediction-accuracy claim.

### GPU-global DVFS model

Each GPU starts at its configured initial frequency, LOW in this validation.
The selected per-GPU region order defines its frequency-state sequence.

- same next frequency: zero transition and no transition count;
- different next frequency: charge the injected transition time/energy;
- transition begins only after the preceding region on that GPU finishes;
- transition can overlap dependency/communication waiting and work on another
  GPU;
- the next region begins after both its dependency-ready time and its GPU
  transition-ready time.

This matches the Phase 2D per-device barrier semantics without invoking NVML
inside the predictor.

## Objective interface

`plan_objective::score(evaluation)` returns either a scalar score or
`std::nullopt` when the evaluation violates an objective constraint.

The included objectives are:

- `minimum_energy_objective`: total energy;
- `minimum_edp_objective`: total energy multiplied by makespan;
- `minimum_energy_under_latency_objective`: total energy only when makespan is
  within the supplied bound.

For each plan the evaluator can retain all feasible schedules. The optimizer
selects the objective-best schedule and then the objective-best plan.
Deterministic tie breaking uses makespan, energy, canonical plan encoding, and
GPU order.

`all_plans.csv` contains one row for every complete plan using that plan's
minimum-makespan schedule. The objective-specific JSON files contain the
schedule selected by the named objective.

## Synthetic validation costs

The frequencies are labels `LOW=800` and `HIGH=1800 MHz`; they are not fitted
L40S measurements.

GPU0 task costs are:

| Task | LOW time | LOW energy | HIGH time | HIGH energy | Character |
| --- | ---: | ---: | ---: | ---: | --- |
| T1 | 10 | 10 | 4 | 4 | HIGH-sensitive |
| T2 | 12 | 12 | 5 | 5 | HIGH-sensitive |
| T3 | 8 | 2 | 7 | 12 | weak time sensitivity, LOW-energy |
| T4 | 11 | 11 | 5 | 5 | HIGH-sensitive |

GPU1 multiplies T3 time by `0.85` and energy by `0.95`; it multiplies the
other tasks' time by `1.08` and energy by `1.05`. This creates a mild T3/GPU1
preference without making communication free.

Other injected costs are:

| Component | Time | Energy |
| --- | ---: | ---: |
| Per-region execution overhead | 0.15 | 0.05 |
| Cross-GPU transfer per data unit | 2.5 | 2.0 |
| Changed-frequency DVFS transition | 4.5 | 0.6 |
| Same-frequency transition | 0 | 0 |
| Fixed materialization | 0.5 | 0.1 |
| Materialization per region | 0.8 | 0.4 |

These costs demonstrate all required trade-offs but are not performance or
energy predictions.

## Selected plans

### Minimum energy: intermediate coarsening

Plan 53 is:

```text
R0 = {T1,T2} -> GPU0 HIGH
R1 = {T3}    -> GPU0 LOW
R2 = {T4}    -> GPU0 HIGH
```

Metrics:

```text
makespan                       38.85 us
execution energy               16.15 mJ
communication time/energy       0 / 0
DVFS transition time/energy    13.5 us / 1.8 mJ
materialization time/energy     2.9 us / 1.3 mJ
regions                         3
cross-GPU transfers             0
DVFS transitions                3
total energy                   19.25 mJ
critical path                  R0 -> R1 -> R2
```

It wins because T1 and T2 share HIGH in one region, T3 is isolated at LOW,
and T4 returns to HIGH. The all-merged endpoints must choose one frequency:
the GPU0 all-HIGH plan costs `27.15 mJ`, while all-LOW costs `35.55 mJ`.
The equivalent all-separate single-GPU mixed-frequency plan costs `19.70 mJ`
because its fourth region adds execution and materialization overhead. Thus
the selected 3-region result is genuinely intermediate rather than an endpoint.

### Minimum EDP: concurrent branches

Plan 477 is:

```text
R0 = {T1} -> GPU0 HIGH
R1 = {T2} -> GPU0 HIGH
R2 = {T3} -> GPU1 LOW
R3 = {T4} -> GPU0 HIGH
```

Metrics:

```text
makespan                       29.45 us
execution energy               16.10 mJ
communication time/energy       5.0 us / 4.0 mJ
DVFS transition time/energy     4.5 us / 0.6 mJ
materialization time/energy     3.7 us / 1.7 mJ
regions                         4
cross-GPU transfers             2
DVFS transitions                1
total energy                   22.40 mJ
EDP                            659.68 mJ*us
critical path                  R0 -> R2 -> R3
```

R1 executes from `12.35` to `17.50 us`; after the R0-to-R2 transfer, R2
executes from `14.85` to `21.80 us`. Their `2.65 us` overlap is explicit in
the timeline. GPU0 remains HIGH for R0, R1, and R3, so it pays only the initial
LOW-to-HIGH transition. The two transfers and fourth-region overhead raise
energy versus Plan 53, but branch parallelism reduces makespan enough to win
EDP.

## Validation evidence

Host-only Apple Clang build:

- `-std=c++20 -Wall -Wextra -Wpedantic -Werror`: passed;
- exhaustive oracle assertions: passed;
- generated JSON parsed successfully;
- shell syntax and whitespace checks: passed.

Minerva job `254846` on `callisto`:

- Slurm state: `COMPLETED`, exit `0:0`;
- NVCC `12.4.131`, GCC `13.3.0`, CMake `3.30.3`;
- `phase3a_oracle_validation`: `PASS`;
- real CUDASTF retained-DAG and runtime-plan adapter: `PASS`;
- `all_plans.csv`: 644 data rows plus header;
- status: `PASS`.

Artifacts are under `results/minerva_phase3a_254846/`:

- `all_plans.csv`
- `best_energy_plan.json`
- `best_edp_plan.json`
- `best_latency_bounded_energy_plan.json`
- `parallel_reference_plan.json`
- `summary.txt`
- build environment and validation logs

The Slurm logs are `minerva-phase3a-254846.{stdout,stderr}.log` beside this
report.

Optional execution validation was not run in Phase 3A. The synthetic frequency
labels are model inputs rather than a supported-frequency table for the
physical node. The adapter proves that selected plans can enter the existing
Phase 2 runtime path; Phase 2A-D already provides the numerical execution
mechanism validation. This report makes no prediction-accuracy claim.

## Remaining work before a scalable optimizer

- Set-partition growth is Bell-number scale; placement/frequency states add an
  exponential factor, and exact GPU-order enumeration adds factorial growth.
- No branch-and-bound, dominance pruning, dynamic programming, heuristic, or
  scalable partition generator exists yet.
- Costs are synthetic tables, not profiled kernels, transfer measurements,
  transition measurements, learned models, or DEFT models.
- The default retained-edge adapter carries one aggregate data amount per
  task edge. A production model needs logical-data sizes and may need multiple
  transfers per task pair.
- Transfer overlap assumes unlimited copy-engine/interconnect capacity; PCIe,
  NVLink, copy-engine, and memory-bandwidth contention are not modeled.
- The table region model sums task costs plus overhead. A future region model
  may represent intra-region kernel overlap and fusion effects directly.
- Materialization is modeled as one up-front phase. Incremental graph update,
  cache reuse, and replay amortization are not modeled.
- Initial GPU frequency is supplied by the search problem; external processes
  and multiple executors sharing device-global frequency state are outside the
  oracle.
- No measured execution of selected synthetic plans was used for calibration.

No scalable heuristic work has started.

## Exact commands

Host-only validation from the spike directory:

```bash
BUILD_DIR=build-phase3a-host ./scripts/build_phase3a_host.sh
BUILD_DIR=build-phase3a-host RESULTS_DIR=results/phase3a_local \
  ./scripts/run_phase3a.sh
```

Full Minerva compiler/adapter validation from the isolated checkout:

```bash
ssh minerva
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/cudastf_region_planner
sbatch scripts/minerva_phase3a.sbatch
```

The Phase 3A job is CPU-only at runtime. It still activates `cuda-env` and
uses NVCC to compile the real CUDASTF adapter; it does not request GPUs or
change clocks.
