# Phase 3B: measured Cholesky proof-of-value on L40S

Date: 2026-08-23  
Status: **COMPLETE**  
CCCL base commit: `d10a88a945caa4ea63dd2a909cf789c6dbe085a4`

## Result in one paragraph

The 4×4 tiled Cholesky DAG executes correctly through the planned CUDASTF
runtime for every measured plan. Region granularity is a consequential decision:
the natural four-panel coarse plan was 2.48× faster and used 4.90× less
whole-GPU energy than the fixed 20-region task-level endpoint. However, neither
intermediate family beat the coarse endpoint. The best intermediate plan was
1.47× slower and used 2.87× as much energy as coarse. The evidence therefore
supports making region formation a planning variable, but does not show that a
fine-grained joint placement/DVFS optimizer is needed for this workload.

**Scientific verdict: MODERATE SUPPORT** for the hypothesis that joint region
formation + placement + DVFS is more effective than fixed task granularity on
real Cholesky execution. The large endpoint gain is real; the absence of an
intermediate-over-coarse win and the modest task-type DVFS heterogeneity prevent
a stronger verdict.

Phase 3C has not been started.

## Workload and port

The source audit is in `CHOLESKY_PORT_AUDIT.md`. The retained application DAG
contains exactly 20 compute tasks:

| Task | Count | Implementation |
|---|---:|---|
| POTRF | 4 | `cusolverDnDpotrf` |
| TRSM | 6 | `cublasDtrsm` |
| SYRK | 6 | `cublasDsyrk` |
| GEMM | 4 | `cublasDgemm` |

`src/planned_cholesky.cu` submits the same logical computation for every plan.
The CSV planner alone supplies task→region, region→GPU, and region→clock.
CUDASTF `logical_data` remains authoritative for coherence. cuBLAS/cuSOLVER
handles are initialized once per participating device before capture. The
mandatory capture smoke test passed GEMM, SYRK, TRSM, and POTRF on CUDA
12.4.131 (`sm_89`).

Verification is outside the 20-task compute DAG. Ten copy-out tasks retain the
lower factor, check positive finite diagonal entries, and compare 512
deterministic samples of `A` and `L L^T`. Every representative plan passed with
a maximum sampled scaled residual of `1.734723475976807e-18`.

## Hardware and frequency selection

Measurements used GPUs 0 and 1 of four idle NVIDIA L40S GPUs on `neptune`,
driver 595.71.05. UUID/PCI identity was recorded for every profile and CUDA
devices were mapped to NVML by PCI bus ID.

| GPU | UUID | PCI bus ID |
|---:|---|---|
| 0 | `GPU-35fd1bf9-5849-1263-ccc4-a5ccc837400f` | `00000000:4A:00.0` |
| 1 | `GPU-a59fb458-a10d-49e3-c7e2-39daba72a66d` | `00000000:61:00.0` |

The supported graphics-clock range was 210–2520 MHz in 15 MHz steps; memory
remained at 9001 MHz. The ten retained supported clocks are
`210, 465, 720, 975, 1230, 1500, 1755, 2010, 2265, 2520 MHz`.
Locked clocks used `nvmlDeviceSetGpuLockedClocks`, and every path reset them.

## Tile-size screening

High-clock CUDA-event medians were:

| Tile | POTRF | TRSM | SYRK | GEMM |
|---:|---:|---:|---:|---:|
| 1024 | 3.312 ms | 2.208 ms | 0.959 ms | 1.908 ms |
| 2048 | 6.762 ms | 8.866 ms | 7.610 ms | 15.223 ms |

Tile size 1024 was selected: kernels are long enough for stable device timing,
while communication, DVFS, materialization, and region-boundary costs remain
visible. Raw screening data is retained under `profiles/`.

## Task-type DVFS heterogeneity

The complete hardware sweep contains 4 task types × 10 supported clocks. Each
point has 25 event-timing samples and five adaptive NVML energy batches of
approximately 0.5 seconds or longer. Requested and observed clocks agree at all
40 points.

| Task | Minimum-energy clock | Minimum energy | Minimum-EDP clock | 210→2520 speedup |
|---|---:|---:|---:|---:|
| GEMM | 2010 MHz | 214.281 mJ | 2520 MHz | 11.97× |
| POTRF | 2265 MHz | 313.118 mJ | 2265 MHz | 11.92× |
| SYRK | 2265 MHz | 108.096 mJ | 2520 MHz | 11.96× |
| TRSM | 2010 MHz | 270.685 mJ | 2520 MHz | 11.77× |

The optima differ, but only modestly near the minimum. Using 2265 instead of
2010 MHz costs 0.83% energy for GEMM and 2.00% for TRSM; using 2010 instead of
2265 costs 3.65% for POTRF and 1.07% for SYRK. Thus task-type heterogeneity is
real but weak, and cannot by itself justify many DVFS regions.

Independent configurations were sharded across four identical L40S GPUs. A
cross-device GEMM repeat at 1230 MHz differed by 0.93% in median energy and had
the same 3.905536 ms median latency. This supports a shared L40S table, while
the report does not claim exhaustive per-operation cross-device equivalence.

## Measured cost inputs

| Component | Status | Input |
|---|---|---|
| task time/energy | **MEASURED** | CUDA-event timing and repeated NVML total-energy batches |
| 8 MiB cross-GPU transfer | **MEASURED AND CONTENT-VERIFIED** | asynchronous pinned-host staged D2H→H2D transport in both directions |
| DVFS time | **MEASURED** | 20 samples per directed locked-clock transition |
| DVFS energy | **MEASURED** | 100 alternating transitions per batch; undirected pair average |
| graph materialization model | **APPROXIMATED** | fixed + per-region model; real materialization is also measured end-to-end |

On this L40S pair, `cudaMemcpyPeerAsync` returned success but a content probe
showed unchanged destination data. The earlier peer-copy profile timed that
false-success path and was discarded. The runtime and profiler now use the
same content-verified asynchronous transport: source-device D2H into a retained
pinned buffer, an event hand-off, then destination-device H2D. CUDASTF
`logical_data` still decides when and which instance must move; no second
coherence manager was added.

For one 8 MiB tile, the verified medians were 0.685437 ms / 113.655 mJ for
GPU0→GPU1 and 0.669454 ms / 110.739 mJ for GPU1→GPU0. Independent region
handles retain their staging buffers, streams, events, and allocations. The
whole-plan Phase 2B path materializes the same transport as two native CUDA
Graph memcpy nodes. Non-contiguous independent-region peer slices remain an
explicit unsupported limitation.

The relevant 2010↔2265 MHz transition batch averaged 6.659 ms and 525.8 mJ per
transition. Directed time medians are retained separately; single-transition
NVML energy often read zero, so only the alternating-batch energy is used.

## Candidate classes

Seven plans are retained and all quotient DAGs are acyclic. Four energy plans
were executed end-to-end.

| Candidate | Construction | Regions | Region edges | Cross-GPU cuts | Replay transitions |
|---|---|---:|---:|---:|---:|
| `task_level_plan` | one task per region | 20 | 30 | 7 logical / 6 physical | 12 |
| `coarse_plan` | one region per outer panel, GPU0 | 4 | 3 | 0 | 2 |
| `intermediate_plan_tile` | group by output tile | 10 | 20 | 7 logical / 6 physical | 6 |
| `intermediate_plan_panel_gpu` | group by panel, stage class, and GPU | 14 | 22 | 6 logical / 6 physical | 6 |

EDP variants for task-level, coarse, and intermediate-tile are also retained
for evaluator coverage. The coarse endpoint is not a monolithic region: four
panel regions preserve legal child-graph parallelism inside each outer
Cholesky step. Intermediate rules use DAG structure, measured frequency
preference, and output placement; they are not hand-picked winners or a final
heuristic.

## Real end-to-end results

Each plan was materialized once, numerically verified, launched once for
first-use diagnostics, and measured in five independent replay batches. Each
energy batch contains ten launches of the same graphExec handles, producing a
0.6–1.7 second NVML counter window; table values are per replay. Energy is the
sum over all GPUs participating in the plan and includes work, idle/wait,
communication, and transition intervals.

| Plan | Regions | Materialize | First use (materialize + launch) | Replay time median [min,max] | Replay energy median [min,max] |
|---|---:|---:|---:|---:|---:|
| coarse | 4 | 29.111 ms | 109.563 ms | 65.750 [65.490,66.186] ms | 5065.9 [5050.8,5076.1] mJ |
| panel/GPU intermediate | 14 | 58.847 ms | 152.686 ms | 96.791 [92.644,100.204] ms | 14533.2 [13789.9,15373.7] mJ |
| output-tile intermediate | 10 | 59.310 ms | 166.571 ms | 99.080 [99.003,100.216] ms | 15406.8 [15334.5,15433.6] mJ |
| task-level | 20 | 76.935 ms | 265.712 ms | 163.334 [157.940,168.317] ms | 24804.6 [24158.9,25576.4] mJ |

The coarse plan is 2.48× faster and uses 4.90× less energy than task-level;
its measured EDP is 12.16× lower. Both intermediates substantially beat the
task-level endpoint, but the better intermediate is still 47.2% slower and
uses 186.9% more energy than coarse. Costs are dominated by repeated locked
clock transitions, extra region launches/materialization, two-GPU idle/wait
energy, and six 8 MiB staged transfers. Useful two-GPU concurrency does not
repay those costs for this 20-task, 1024-tile workload.

All four outputs pass numerical verification, reuse their graphExec handles,
and report `clocks_reset=true`. Raw runs, region launches, transition logs,
logical/region DAG metadata, transfer counts, handle identities, and native
DOT files are retained in `end_to_end/`.

## Predicted versus measured

`end_to_end/measured_vs_predicted.csv` is the direct join of the Phase 3A
measured-table evaluator and hardware medians.

| Plan | Predicted / measured time | Predicted / measured energy | Predicted→measured energy rank | Predicted→measured EDP rank |
|---|---:|---:|---:|---:|
| coarse | 61.656 / 65.750 ms | 5480.1 / 5065.9 mJ | 1→1 | 1→1 |
| panel/GPU intermediate | 68.428 / 96.791 ms | 8822.8 / 14533.2 mJ | 3→2 | 3→2 |
| output-tile intermediate | 66.019 / 99.080 ms | 8818.1 / 15406.8 mJ | 2→3 | 2→3 |
| task-level | 88.308 / 163.334 ms | 11972.9 / 24804.6 mJ | 4→4 | 4→4 |

The evaluator correctly identifies coarse as best and task-level as worst for
both energy and EDP. It swaps the two close intermediate plans and increasingly
underpredicts cost as boundaries grow: time error is −6.2% for coarse and
−45.9% for task-level; energy error is +8.2% and −51.7%, respectively. The
missing cost is consistent with real executor/clock-control, staged transport,
and multi-GPU idle/wait effects not captured by summing isolated table rows.
This is a useful qualitative oracle, not an accuracy claim.

## Core/runtime changes required by the experiment

The Cholesky port exposed a real multi-GPU correctness defect that blocked
hardware ground truth. Localized CUDASTF changes now:

- propagate the planner-selected `exec_place` while capturing each task;
- expose source/destination places to graph data interfaces;
- let contiguous slice/scalar coherence copies emit a transport descriptor;
- retain independent-region allocation and staged-copy resources by shared
  ownership;
- enqueue D2H/event/H2D before the destination region graph without global
  device synchronization; and
- materialize D2H→H2D nodes inside whole-plan graphs for Phase 2B.

The application has no transfer decisions and no second data manager.

The focused Phase 3B implementation is under
`research_spikes/cholesky_phase3b/`: `CMakeLists.txt`, the four CUDA/C++
programs in `src/`, the graph-capture smoke test, scripts, measured profiles,
plans, and end-to-end artifacts. The reusable Phase 3A change is limited to
`oracle/plan_oracle.{hpp,cpp}` and its two validation adapters. The core files
changed for the planned path are `planned_graph_ctx.cuh`,
`graph_data_interface.cuh`, graph slice/scalar/void interfaces, and the small
graph context/task/event plumbing needed by Phases 2A–D. No DEFT model code,
scheduler heuristic, Mustard component, or Phase 3C optimizer was added.

## Validation and regressions

- L40S graph capture: GEMM, SYRK, TRSM, POTRF — PASS.
- Four representative Cholesky plans, verification plus replay — PASS.
- Phase 3A exhaustive oracle — PASS, 644 plans; best-energy plan has 3 regions.
- Phase 2A A/B — PASS.
- Phase 2B P0/P1 — PASS with staged graph transfers in both directions.
- Phase 2C C — PASS with four independent reusable handles.
- Phase 2D D — PASS at 2520/2010 MHz; clocks reset.
- Nearby CUDASTF tests `graph_ctx_low_level` and `static_graph_ctx` — PASS in
  Minerva job 254870.
- Python syntax, shell syntax, and `git diff --check` — PASS.

## Reproducibility

On `neptune`, from the existing checkout:

```bash
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a
source ~/.bashrc
conda activate cuda-env

research_spikes/cholesky_phase3b/scripts/build.sh
research_spikes/cholesky_phase3b/scripts/run_plans.sh \
  research_spikes/cholesky_phase3b/end_to_end \
  task_level_plan coarse_plan \
  intermediate_plan_tile intermediate_plan_panel_gpu

research_spikes/cholesky_phase3b/scripts/package_results.sh \
  research_spikes/cholesky_phase3b/end_to_end \
  research_spikes/cholesky_phase3b/phase3b-neptune-l40s.tar.gz
```

Clock control requires the configured passwordless `sudo`; `run_plans.sh`
uses root-owned `/tmp` working directories to avoid NFS root-squash and copies
the readable artifacts back. It always resets GPU clocks on exit/error.

## Final decision

The measured result is not an intermediate-granularity win. On this DAG the
natural coarse panel plan dominates all finer candidates. Nevertheless, the
large coarse-versus-task endpoint gap demonstrates that fixing execution at
task granularity is costly and that region formation belongs in the decision
space. Before investing in a general Phase 3C optimizer, the next scientific
step should test whether larger/more heterogeneous DAGs create an interior
optimum; Phase 3B alone does not establish that need.

**Verdict: MODERATE SUPPORT.**
