# Phase 3B-Extended: granularity regime study on Uranus L40S

Date: 2026-08-23  
Status: **COMPLETE**  
CCCL base commit: `d10a88a945caa4ea63dd2a909cf789c6dbe085a4`  
Main transport: `DIRECT_P2P`

## Result and verdict

The measured best granularity changes with both objective and workload. The
minimum-time plan is task-level on four GPUs in all four regimes, while the
minimum-energy plan is monolithic on one GPU. More importantly, the
minimum-EDP plan changes across the controlled workload regimes: it is
monolithic for the first three cases, then becomes a 24-region, two-GPU
structured-intermediate plan for the 6×6/tile2048 case. That structured plan
has 13.66% lower EDP than the best monolithic plan and 4.63% lower EDP than the
best task-level plan in the same regime.

**Scientific verdict: STRONG SUPPORT** for the revised hypothesis:

> The energy/performance-optimal CUDA Graph execution-region granularity is
> workload- and system-dependent, so region formation should be jointly
> planned with GPU placement and DVFS rather than fixed in advance.

This is evidence for the planning problem, not an optimizer-accuracy claim.
No scalable heuristic, learned model, Mustard integration, memory-clock
optimization, or Phase 3C work was started.

## Primary measured winners

Each row is an independently selected winner for the named objective. Time is
median replay makespan, energy is median whole-GPU energy summed over all GPUs
participating in that plan, and EDP is their product.

| Workload | Objective | Plan / granularity | Placement | Clock | Time (ms) | Energy (mJ) | EDP (mJ·ms) |
|---|---|---|---|---:|---:|---:|---:|
| 4×4 / 1024 | time | `task_level_4gpu_high` / task-level, 20 regions | GPU0–3 | 2520 | 26.578 | 11,011.6 | 292,666.9 |
| 4×4 / 1024 | energy | `monolithic_energy` / monolithic, 1 region | GPU0 | 2010 | 45.500 | 4,173.6 | 189,899.0 |
| 4×4 / 1024 | EDP | `monolithic_high` / monolithic, 1 region | GPU0 | 2520 | 36.774 | 4,415.2 | **162,365.1** |
| 4×4 / 2048 | time | `task_level_4gpu_high` / task-level, 20 regions | GPU0–3 | 2520 | 127.293 | 52,910.2 | 6,735,072.1 |
| 4×4 / 2048 | energy | `monolithic_energy` / monolithic, 1 region | GPU0 | 2010 | 233.813 | 21,293.8 | 4,978,759.5 |
| 4×4 / 2048 | EDP | `monolithic_high` / monolithic, 1 region | GPU0 | 2520 | 189.090 | 22,237.0 | **4,204,802.2** |
| 6×6 / 1024 | time | `task_level_4gpu_high` / task-level, 56 regions | GPU0–3 | 2520 | 62.610 | 23,475.9 | 1,469,831.2 |
| 6×6 / 1024 | energy | `monolithic_energy` / monolithic, 1 region | GPU0 | 2010 | 113.452 | 10,810.1 | 1,226,423.5 |
| 6×6 / 1024 | EDP | `monolithic_high` / monolithic, 1 region | GPU0 | 2520 | 92.474 | 11,058.6 | **1,022,633.7** |
| 6×6 / 2048 | time | `task_level_4gpu_high` / task-level, 56 regions | GPU0–3 | 2520 | 308.954 | 128,059.8 | 39,564,542.9 |
| 6×6 / 2048 | energy | `monolithic_energy` / monolithic, 1 region | GPU0 | 2010 | 710.885 | 65,880.0 | 46,833,134.8 |
| 6×6 / 2048 | EDP | `structured_panel_stage_2gpu_high` / structured-intermediate, 24 regions | GPU0–1 | 2520 | 386.666 | 90,117.8 | **34,845,509.2** |

The canonical machine-readable tables are `extended/plan_results.csv`,
`extended/regime_summary.csv`, and
`extended/granularity_class_summary.csv`.

## Hardware and content-verified P2P

Uranus has four NVIDIA L40S GPUs, driver 595.71.05. CUDA 12.4.131 was used for
the programs. CUDA logical IDs were tied to PCI bus IDs and UUIDs rather than
assuming an NVML index mapping:

| CUDA ID | PCI bus ID | UUID |
|---:|---|---|
| 0 | `0000:4A:00.0` | `GPU-6755bd3b-01b2-2c3d-ffd4-0bd39bfa5cbf` |
| 1 | `0000:61:00.0` | `GPU-f86d44b5-2a98-9fec-5dfa-846305de5c6e` |
| 2 | `0000:CA:00.0` | `GPU-486e3468-ebed-0ab2-d394-075b52e54509` |
| 3 | `0000:E1:00.0` | `GPU-cf1b5b7d-8763-6525-9981-6475b78f93ef` |

GPU0↔GPU1 and GPU2↔GPU3 are `NODE` paths; cross-group paths are `SYS`.
`nvidia-smi topo -p2p r/w` reports `OK` for every pair, but those indications
were not accepted as proof. `src/p2p_audit.cu` initialized different 8 MiB
source/destination patterns and checked every destination value after
`cudaMemcpyPeerAsync`. All 12 directed pairs reported peer access, returned
success, and had zero mismatches. Full commands, topology, and raw output are
in `URANUS_P2P_AUDIT.md` and `extended/uranus_p2p_audit/`.

The experimental `planned_graph_ctx` therefore uses its explicit
`region_peer_copy_mode::direct` path for the main comparison. CUDASTF
`logical_data` still discovers and owns coherence requirements; the mode only
selects how an already-derived deferred peer copy is transported. The default
remains staged, preserving Phase 2/3B behavior outside this opt-in experiment.

## Workloads and measured DAG parallelism

The unchanged submission routine is parameterized only by `ntiles` and tile
size. It generated the expected task counts; these were checked from the
retained logical DAG rather than assumed from a formula.

| `ntiles` | Tasks | Edges | POTRF / TRSM / SYRK / GEMM | Critical path (tasks) | Max level width | Deterministic max ready set | Exact antichain width |
|---:|---:|---:|---|---:|---:|---:|---:|
| 4 | 20 | 30 | 4 / 6 / 6 / 4 | 10 | 6 | 4 | 6 |
| 6 | 56 | 105 | 6 / 15 / 15 / 20 | 16 | 15 | 6 | 15 |

Thus `ntiles=4` does not mean width four. The 6×6 DAG offers 2.5× the exact
antichain width and 1.5× the deterministic ready-set width. Per-level widths
and ready-set traces are retained in `extended/dag_ntiles_{4,6}_levels.csv`;
the summary is `extended/dag_parallelism_summary.csv`.

The four controlled regimes separate DAG size from task duration:

- baseline: 4×4/tile1024, 20 tasks;
- longer tasks: 4×4/tile2048, the same 20-task DAG;
- larger DAG: 6×6/tile1024, 56 tasks;
- larger and longer: 6×6/tile2048, 56 tasks.

All four were feasible on the L40S memory capacity; no substitute workload was
needed.

## Measured task, transfer, and DVFS inputs

### Task-frequency curves

The Uranus tile1024 spot check covered all four task types at
210/1500/2010/2265/2520 MHz. Across its 20 matching points versus Neptune,
the median absolute timing difference was 0.016% (maximum 0.250%) and median
absolute energy difference was 2.29% (maximum 16.83% at one point). The nodes
were sufficiently consistent, but the Uranus points themselves were used for
the compact candidate set.

Tile2048 received a full 4-task × 10-frequency Uranus sweep. Its measured
minimum-energy clocks were 2010 MHz for GEMM, SYRK, and TRSM, and 2265 MHz for
POTRF. The high-clock kernel medians were 15.224, 7.613, 8.864, and 6.764 ms,
respectively. Requested and observed clocks agreed at every retained point.

### Direct and staged communication

Both 8 MiB and 32 MiB payloads were content-verified for all 12 directions.
For direct P2P, the across-pair medians were:

| Payload | Topology | Median latency (ms) | Median whole-pair energy (mJ) |
|---:|---|---:|---:|
| 8 MiB | NODE | 0.668 | 65.66 |
| 8 MiB | SYS | 0.668 | 65.65 |
| 32 MiB | NODE | 1.990 | 267.11 |
| 32 MiB | SYS | 2.351 | 267.31 |

A controlled same-Uranus primitive comparison found that direct versus staged
latency was essentially tied for 8 MiB (+0.38% NODE, −2.11% SYS median), while
direct was faster for 32 MiB (−24.35% NODE, −10.83% SYS). Direct primitive
energy was 37–41% lower at both sizes. The direct and staged tables remain
separate under `extended/profiles_uranus_{direct_p2p,staged}_all_pairs/`.

### DVFS amortization

Real NVML locked-clock measurements covered the retained clock set. The median
relevant transition duration among 2010/2265/2520 MHz was 6.659 ms. Compared
with the median useful-clock task duration:

| Tile | Median kernel (ms) | Median transition (ms) | transition / kernel |
|---:|---:|---:|---:|
| 1024 | 2.300 | 6.659 | 2.895× |
| 2048 | 9.202 | 6.659 | 0.724× |

This explains why the measured winners use a uniform frequency: heterogeneous
task-type optima do not repay a transition that costs nearly three tile1024
kernels. The runtime still measured every candidate's actual transition count
and time; nonwinning energy-pattern plans reached a median of 112.84 ms of
transition time per replay. No transition cost was hidden.

## Controlled plan family

Each workload has 16 plans: eight structural/placement choices, each with an
energy-derived frequency pattern and a uniform-2520-MHz pattern. The compact
frequency candidates were 1500, 2010, 2265, and 2520 MHz.

| Structural choice | Class | Regions | Placement intent |
|---|---|---:|---|
| monolithic | monolithic | 1 | all child-graph work on GPU0 |
| panel | panel-coarse | 4 or 6 | panel chain on GPU0; no round-robin without overlap |
| output tile, 2 GPUs | structured-intermediate | 10 or 21 | keep an output tile together; split independent row branches |
| panel/stage, 2 GPUs | structured-intermediate | 14 or 24 | group panel TRSM/update siblings by stage and output-row GPU |
| output tile, 4 GPUs | structured-intermediate | 10 or 21 | spread independent output rows across four GPUs |
| task, 1 GPU | task-level | 20 or 56 | max-fine endpoint without communication |
| task, 2 GPUs | task-level | 20 or 56 | alternating independent output-row branches |
| task, 4 GPUs | task-level | 20 or 56 | spread independent output rows up to useful hardware width |

Every task belongs to exactly one region and all 64 quotient region DAGs are
acyclic. JSON files retain membership, region DAG edges/width, placement,
clock, cross-GPU cuts/bytes, and planned transitions. The catalog is
`extended/plans/candidate_summary.csv`.

The winning 6×6/tile2048 structured plan has 24 regions, region-DAG width two,
15 cross-GPU tile cuts (503,316,480 bytes), and places sibling panel/stage
branches across GPU0/GPU1 at 2520 MHz. This is a genuine intermediate: it is
neither the 1-region nor 56-region endpoint.

## End-to-end protocol and completeness

All 64 candidates ran through the real planned CUDASTF path with direct P2P.
Each plan was materialized once, verified, launched once for first-use, and
then measured in five replay batches using the same graphExec handles. Energy
batches used ten launches for tile1024 and five for tile2048 so NVML total
energy covered a useful interval. Energy includes computation, communication,
wait/idle time, and DVFS on every participating GPU.

The mechanical audit is:

- 64/64 plan rows and 384 raw rows (one first launch plus five replays each);
- all `verification_status=PASS`;
- maximum sampled scaled residual `1.734723475976807e-18`;
- all `graph_exec_reused=true`;
- all `clocks_reset=true`;
- all main rows `transport=DIRECT_P2P`;
- materialization and first-use retained per plan;
- deferred copy counts/bytes, actual DVFS count/time, and per-GPU energy
  retained per replay;
- 1-second `nvidia-smi dmon` diagnostics retained for all plans (4–27 samples
  per GPU/plan, maximum observed SM utilization 100%).

Materialization ranged from 29.5 to 78.0 ms and first-use from 81.8 to
911.9 ms. These are reported separately and are not folded into replay EDP.

## Granularity-regime analysis

At baseline, structured-intermediate is 13.43% faster and task-level is 27.73%
faster than the best monolithic time plan, but their best EDP values are 35.96%
and 18.25% worse. The original coarse preference therefore remains valid for
energy/EDP, but not for latency once true monolithic and four-GPU endpoints are
included.

Increasing only tile size makes structured EDP much more competitive: its gap
to monolithic shrinks from 35.96% to 5.66%, but the winner does not yet change.
Increasing only `ntiles` similarly shrinks the structured EDP gap to 5.87%.
The larger DAG alone also creates more cuts, so the 56-region task endpoint is
still 26.31% worse in EDP than monolithic at tile1024.

Increasing both axes crosses the regime boundary. For 6×6/tile2048:

- structured-intermediate time is 32.47% below the best monolithic time;
- task-level time is 46.04% below it;
- the structured plan's minimum EDP is 13.66% below monolithic;
- it is also 4.63% below the best task-level EDP;
- task-level remains the latency winner, while monolithic remains the energy
  winner.

The result is not “intermediate always wins.” It is the stronger regime
result: a fixed granularity loses under at least one realistic
objective/workload combination, and different objectives select all three of
monolithic, structured-intermediate, and task-level.

## Transport sensitivity and the Neptune baseline

The previous Neptune Phase 3B result remains intact and explicitly labeled
`STAGED_D2H_H2D`. Its cross-node transfer comparison is qualitative because
the node, run time, and candidate family differ. Direct P2P reduced measured
primitive energy by about 41% for the two matching 8 MiB directions, but one
direction's latency was nearly unchanged and the other differed substantially.

The controlled same-Uranus end-to-end A/B is more cautionary. On the identical
`task_level_2gpu_high` plan (six physical copies, 50,331,648 bytes), direct was
1.98% slower and used 12.41% more energy than staged over five replay batches;
both verified correctly. This can arise because the staged source-stream/event
pipeline overlaps differently from a peer copy queued on the destination
stream. Therefore the study does **not** claim that removing staged transport
alone caused the finer-plan wins. Direct has a clear primitive advantage for
32 MiB, but end-to-end overlap, topology, placement, and granularity must be
planned together.

## Runtime blocker found during the study

An initial 6×6 task-level sweep exposed intermittent NaNs with both direct and
staged transport. The transport was not the cause. The experimental executor
had one stream per region, allowing sibling graphExecs on the same GPU to
overlap through a captured library-handle/data path that was not safe under
this resource model. The evaluator already models one GPU as one serialized
resource.

The localized fix gives all regions on the same CUDA device one shared stream;
different GPUs retain separate streams and CUDA-event dependency ordering.
The formerly failing 6×6 plan then passed three consecutive direct runs with a
maximum residual of `8.67e-19`, and the clean 64-plan sweep passed in full.
Pre-fix data is retained under
`extended/end_to_end_uranus_pre_per_gpu_stream_fix/` but excluded from every
summary and conclusion.

The only Phase 2D test adjustment removed a timing-sensitive assertion that a
tiny GPU0 region must still be incomplete at a host query. The deterministic
checks still require the HIGH→LOW transition to synchronize exactly the two
tracked GPU0 regions and finish before R3 is launched; no runtime mechanism
was relaxed.

## Files changed for the extension

The CUDASTF-core extension is localized to
`cudax/include/cuda/experimental/__stf/graph/planned_graph_ctx.cuh`:

- opt-in `region_peer_copy_mode::{staged,direct}`;
- peer-access validation and `cudaMemcpyPeerAsync` for derived coherence
  copies;
- one execution stream per CUDA device in the fixed region-DAG executor.

The experiment changes are under `research_spikes/cholesky_phase3b/`:

- `src/planned_cholesky.cu`: dynamic `ntiles` and explicit transport option;
- `src/p2p_audit.cu`: all-pair content verification;
- `src/transfer_profiler.cu`: direct/staged content-verified profiling;
- `CMakeLists.txt`: audit target;
- `scripts/cholesky_model.py`, `analyze_dag_parallelism.py`, and
  `generate_extended_plans.py`: exact DAG and controlled candidates;
- profiling, execution, aggregation, transport-A/B, regression, and packaging
  scripts in `scripts/`;
- `test/region_planner_validation.cu`: deterministic Phase 2D diagnostic
  assertion.

The application submission DAG is unchanged between plans. No second data
manager, optimizer heuristic, or general CUDASTF redesign was added.

## Validation and regressions

- Uranus P2P audit: 12/12 directed pairs PASS, zero content mismatches.
- Main end-to-end study: 64/64 plans PASS; five replays each.
- Same-node direct/staged application A/B: both PASS.
- Task profiles: all requested/observed clocks match; clocks reset.
- Phase 2A A/B: PASS.
- Phase 2B P0/P1: PASS.
- Phase 2C C: PASS.
- Phase 2D D at 2520/2010 MHz: PASS; clocks reset.
- Phase 3A exhaustive oracle: PASS, 644 plans; logical-DAG adapter PASS.
- Cholesky graph capture: GEMM/SYRK/TRSM/POTRF PASS.
- Nearby CUDASTF `graph_ctx_low_level` and `static_graph_ctx`: PASS.
- Python syntax, shell syntax, and `git diff --check`: PASS.

Raw build/test logs are under
`extended/regressions_post_stream_fix/`.

## Reproduction on Uranus

From the Minerva login node, the direct interactive path is:

```bash
ssh uranus
source ~/.bashrc
conda activate cuda-env
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a
export PATH="${PWD}/.minerva-tools/cmake/data/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

research_spikes/cholesky_phase3b/scripts/build.sh \
  research_spikes/cholesky_phase3b/build-minerva

research_spikes/cholesky_phase3b/scripts/audit_uranus_p2p.sh \
  research_spikes/cholesky_phase3b/extended/uranus_p2p_audit

research_spikes/cholesky_phase3b/scripts/run_extended_plans.sh \
  research_spikes/cholesky_phase3b/extended/end_to_end_uranus
```

The plan generator consumes the retained profile tables:

```bash
python3 research_spikes/cholesky_phase3b/scripts/generate_extended_plans.py \
  --profile-1024 research_spikes/cholesky_phase3b/extended/profiles_uranus_tile1024_spot_v2/task_frequency_summary.csv \
  --profile-2048 research_spikes/cholesky_phase3b/extended/profiles_uranus_tile2048_full/task_frequency_summary.csv \
  --output-dir research_spikes/cholesky_phase3b/extended/plans
```

DVFS profiling and end-to-end runs require the configured passwordless sudo
permission because NVML locked clocks are changed in-process. Every script has
an exit trap that resets clocks; the final check is:

```bash
sudo -n nvidia-smi -i 0,1,2,3 -rgc
nvidia-smi --query-gpu=index,clocks.current.graphics,clocks.max.graphics \
  --format=csv,noheader
```

## Remaining limitations

- This is one four-L40S system and two tiled Cholesky DAG sizes, not a broad
  architecture survey.
- The 64 plans are a controlled family, not an exhaustive 56-task search and
  not a scalable optimizer.
- Whole-GPU NVML energy and 1-second utilization diagnostics are appropriate
  for regime evidence, not fine-grained power attribution.
- Direct/staged end-to-end behavior depends on pipeline overlap; primitive
  transfer tables cannot be substituted directly for application results.
- Same-GPU region execution is deliberately serialized to match the current
  resource model. Safe multi-stream concurrency within one GPU is future work,
  not part of this phase.
- The winning frequency patterns are uniform because measured transitions are
  expensive. This does not establish that region-aware DVFS is useless on
  longer tasks or hardware with cheaper transitions.

Within those bounds, the study answers the intended question: the measured
best granularity changes, and fixing execution-region granularity ahead of
placement, communication, and DVFS decisions is suboptimal. Phase 3C remains
unstarted.
