# region_scheduler_sim: calibrated simulator for the region scheduler study

Pure-Python (stdlib) model of the CUDASTF planned-region executor, used to compare scheduling
policies on measured operator curves before any runtime work. Decided with the user on 2026-10-13:
the policy under test is an **online region scheduler** (regions partitioned offline; at run time the
free GPU picks a ready region and a clock by extra energy = switch + copies + off-optimum clock,
guarded by per-region latest finish times derived from the deadline), compared against stock
CUDASTF, HEFT + one tuned clock, HEFT + per-GPU static clocks, and an offline per-GPU DP.

## Files

- `model.py`: `Curve` (measured MHz -> time/energy, linear interpolation), `Platform` (idle power,
  switch cost, launch/task overheads, peer-transfer model, fine clock grid), `Task`/`DAG`, `Region`/`Plan`,
  `plan_from_assignment` (merges same-clock consecutive tasks into regions without creating cycles).
- `simulator.py`: one stream per GPU, regions in order, copies on the destination stream before the
  consumer, synchronous clock switches, idle charged at the current clock; allocated-energy accounting.
  Two executor semantics: the stream backend (`planned_gcn_stf`, default: task-level dependencies,
  per-task overhead, a launch gap per region, lanes = stream pools that run the earliest-starting
  ready region) and the graph backend (`Plan.region_deps`, `planned_cholesky`: a region is one graph
  launch, consumers wait for producer regions to complete, a GPU launches ready regions in id order,
  no launch gap or per-task overhead, unlocked GPUs idle at the locked idle power, peer copies cost
  `Transfer.direct_mj_per_gb`). `model.DEFAULT_REGION_DEPS` sets the semantics for a plan generator.
- `coschedule.py`: the SM-partition model from `sm_partition_energy` (per-operator SM curves at the
  default and one locked clock; concurrent pair rows keyed by exact GCN kinds when measured, mixed-size
  pairs `mixedpairs_2232686`, else by operator prefix). Exact-kind slowdowns are fitted against the
  kind's own standalone time (`fit_exact_pairs`, called when the platform curves are known); pair
  powers are rescaled from the pair row's clock; a pair row whose clock has no SM curve uses the
  nearest locked-clock curve.
- `platforms.py`: A100 (Grid'5000 Lille chuc: `gnn_shape_headroom/a100_2230680`, `operator_curves_g5k`
  job 2231139 for DLRM/Transformer curves and NVLink P2P, `gcn_e2e_dvfs` switch cost) and L40S
  (Minerva: `gnn_shape_headroom/raw_275344`, `cholesky_phase3b/profiles`, `gnn_dlrm_full_dag/p2p_curve`).
- `workloads.py`: multi-batch GCN (SpMM + GEMM per batch and layer) and tiled Cholesky from
  `cost_calibration/inputs/*`.
- `policies.py`: `default_plan`, `heft`, `search_uniform`, `search_static`, `offline_dp`, `online`.
- `validate_e2e.py`: replays the measured single-GPU sweep of `gcn_e2e_dvfs` in the simulator
  (`validation_A100.csv`: time error 0.1%, energy +5.7% bias because operator curves are profiled
  back-to-back; island gains are over-estimated by ~2 points).
- `validate_pair.py`, `validate_pipeline.py`: the lane-aware co-scheduling model against the measured
  concurrent pairs and against the full CUDASTF pipeline table (`sm_partition_energy/results/lille/pipe_2232072`,
  18 configurations: time MAPE 3.7%, energy 2.6%; the asymmetric 60/48 split at 1005 MHz is simulated
  ~13% too fast, GEMM on 48 SMs at low clock is slower than the model).
- `calibrate_energy.py`: replay-based energy calibration from `planned_gcn_stf` results (unsplit,
  single-clock plans): `calibration/<platform>.csv` (mhz, factor), loaded by `platforms.PLATFORMS`
  and applied to operator energy at that clock (`Platform.energy_factor`). Fitted on the GCN replays:
  A100 0.875-0.90 at 1110-1245 MHz, 0.94 at 1410; L40S 0.905 at 1440-1500, 0.98 at 2520 (the
  isolated operator profiles draw more power at mid clocks than the same kernels in a pipeline).
- `make_g2_plans.py` (GCN / mixed GCN, `--workload`) and `make_g2_cholesky_plans.py`: the executor plan
  sets with the simulator's prediction per plan (manifest.csv) for `planned_gcn_stf` / `planned_cholesky`
  replays. GCN plans are made on the slot DAG (`workloads.gcn_with_slots`, 2 buffer slots per GPU,
  `slot_assignment`) with a slot-aware batch-level earliest-finish placement (`batch_eft`): task-level
  HEFT orders every layer-0 SpMM first, which the slots cannot honour. Lanes are CUDASTF stream pools
  (`Plan.pool_lanes`): the earliest-starting ready region of a lane runs next.
- `e4_matrix.py`: the cross-workload table `E4_MATRIX.md` (planner pick per workload x platform x slack
  from the STUDY_E4_*.csv rows), with the replay caveats at the bottom.
- `run_study.py`: the study; `STUDY_REPORT_GCN.md`, `STUDY_REPORT_CHOLESKY_*.md`, `study_rows.csv`.

```bash
python3 validate_e2e.py
python3 validate_pipeline.py --platform A100
python3 run_study.py --platforms A100 L40S --report STUDY_REPORT_GCN.md
python3 run_study.py --platforms L40S --workload cholesky:larger_6x6_tile1024
```
- **A100 round two (OAR 2232184, 2 slots per GPU, pool lanes, `G2_REPORT_A100.md`)**: 20 plans,
  wall-time MAPE 1.9% (the only misses are the 72/36 and 84/24 splits nobody picks, −12 / −19%);
  **the planner's pick, split 54/54 at 1020 MHz, measured 0.92x time and 0.63x energy vs stock
  CUDASTF on 4 GPUs (predicted 0.91x / 0.62x)**, both lanes ~100% busy (SpMM 42 ms, GEMM 40 ms).
  It is the measured best at every slack from 0 to 20% (zero regret); uniform clocks alone reach 0.72x
  at 10% and 0.69x at 15%. Energy MAPE 10% against the pre-calibration manifest (and the reference run
  itself drew 5% less than in round one); see the `--recompute A100` figures in the report header.
