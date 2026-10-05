# Full-DAG GNN + DLRM CUDASTF proof of value

## Scope

This experiment evaluates measured joint execution-region formation, GPU placement, and region-aware GPU core-frequency selection on two heterogeneous CUDASTF DAGs. It does not implement or evaluate a scalable optimizer, learned model, Transformer workload, or memory-clock control.

The retained application submission is invariant across plans. CSV `RegionPlan` inputs alone select `task -> region`, `region -> GPU`, and `region -> requested core clock`.

## Workloads and graph compatibility

### Partitioned GNN

Four independent partitions each execute a real cuSPARSE CSR SpMM, a real cuBLAS FP32 GEMM, and a local output validation/readout. A final four-scalar readout provides the single terminal region required by the current independent-region materializer. This adds only three 4-byte peer transfers in the four-GPU plan; it does not force bulk partition outputs through one GPU.

Configuration: 131,072 rows and columns, 32 nonzeros per row, 256 SpMM features, and 512 GEMM output features. The task sizes preserve approximately the same SpMM traffic and GEMM work as the operator screening configurations while making the SpMM output directly consumable by GEMM.

### DLRM

The DLRM DAG contains one bottom cuBLAS GEMM branch and four independent real CUDA embedding-gather branches. Their natural join is a feature-interaction kernel, followed by a top cuBLAS GEMM and output validation. The batch size is 131,072, embedding width is 128, the table has 1,048,576 rows, and the dense widths are 512/512/256.

All cuSPARSE, cuBLAS, and custom CUDA calls capture and instantiate in independently reusable CUDA graphs through the Phase 2A-D planned path. CUDASTF `logical_data` remains the only coherence authority.

## P2P and correctness gate

The exclusive smoke job reran all 12 directed 8 MiB content-verified peer copies before workload execution. Every direction reported peer access, successful copy/synchronization, and zero mismatches. Both four-GPU heterogeneous plans then replayed twice with maximum unit error zero. Graph handles were reused and clocks were reset.

## DAG characterization

Machine-readable graph metadata is in `gnn_dag_summary.csv` and `dlrm_dag_summary.csv`. The final results section reports task count, edge count, critical path, Kahn ready-set width, and exact antichain width computed from the retained logical DAG rather than inferred from operator names.

## Controlled plan space

The experiment evaluates 75 plans total.

- GNN: monolithic, partition-local coarse, stage-structured, and task-level plans.
- DLRM: monolithic, semantic coarse, DVFS-structured, and task-level plans.
- Non-monolithic structures use meaningful 1-, 2-, and 4-GPU placements.
- Uniform LOW/MID/HIGH and, where region boundaries permit it, heterogeneous policies are compared.

LOW is 720 MHz. GNN MID is 1500 MHz and DLRM MID is 1755 MHz, selected from the measured operator curves. HIGH is a 2520 MHz request. Achieved clocks and the NVML software-power-cap reason are sampled every 2 ms; a 2520 MHz request is never treated as proof of sustained 2520 MHz operation.

## Measurement method

Each retained plan has a correctness run and a separate measurement run. The measurement run performs one warm-up, then five samples; each sample is an average over 50 complete graph replays. This keeps even the shortest GNN energy window above approximately 0.5 seconds and avoids the NVML total-energy counter aliasing observed with an earlier 10-replay diagnostic run. Reported energy is the NVML total-energy delta summed over every participating GPU. Time and energy include region launches, actual peer copies, and frequency transitions. Materialization is recorded separately. The L40S enforced power limit remains 350 W.

## Results

The final dataset combines exclusive Slurm job 257357 with job 257412. Job 257412 replaces only the nine GNN partition-local rows after correcting the planner output so the final readout is its own region. The application DAG, executable, kernels, dimensions, frequency set, and measurement protocol are otherwise identical. The `source_job` column records this provenance for every aggregate row. Job 257274 is retained only as a diagnostic run and is excluded from all results below.

Both final jobs completed with exit code zero and empty stderr. The aggregate audit checked exactly 75 plans, five non-warm-up samples per plan, numerical PASS, DIRECT_P2P, graphExec reuse, clock restoration, positive time/energy, and both jobs' 12-direction zero-mismatch P2P audits. It also compared four pairs of semantically identical GNN stage/task-level plans: time differed by at most 1.72% and energy by at most 5.20%, within the predefined 5%/10% limits.

### DAG structure

| Workload | Logical tasks | Edges | Critical path | Maximum ready set | Exact antichain width |
|---|---:|---:|---:|---:|---:|
| GNN | 13 | 12 | 4 tasks | 4 | 4 |
| DLRM | 8 | 7 | 4 tasks | 5 | 5 |

The GNN tasks are four SpMMs, four GEMMs, four partition outputs, and one scalar readout. The DLRM tasks are one bottom GEMM, four embeddings, interaction, top GEMM, and output. These widths are scheduler-visible logical-DAG concurrency, not CUDA threads inside one kernel.

### Objective winners

| Workload | Objective | Plan | GPUs | Frequency | Time (ms) | Energy (mJ) | EDP (mJ·ms) |
|---|---|---|---:|---|---:|---:|---:|
| GNN | Minimum time | stage-structured | 4 | uniform HIGH | 10.204 | 6,429.34 | 65,635.69 |
| GNN | Minimum energy | task-level | 1 | uniform MID | 24.020 | 3,799.28 | 91,262.61 |
| GNN | Minimum EDP | task-level | 4 | uniform MID | 11.203 | 5,109.00 | 57,235.29 |
| GNN | Energy, <=1.10x best time | task-level | 4 | uniform MID | 11.203 | 5,109.00 | 57,235.29 |
| GNN | Energy, <=1.25x best time | task-level | 4 | uniform MID | 11.203 | 5,109.00 | 57,235.29 |
| DLRM | Minimum time | task-level | 1 | uniform HIGH | 37.327 | 4,303.06 | 160,629.06 |
| DLRM | Minimum energy | task-level | 1 | uniform MID | 37.722 | 3,582.72 | 135,137.12 |
| DLRM | Minimum EDP | task-level | 1 | uniform MID | 37.722 | 3,582.72 | 135,137.12 |
| DLRM | Energy, <=1.10x best time | task-level | 1 | uniform MID | 37.722 | 3,582.72 | 135,137.12 |
| DLRM | Energy, <=1.25x best time | task-level | 1 | uniform MID | 37.722 | 3,582.72 | 135,137.12 |

At four GPUs the GNN stage-structured and task-level mappings are the same 13-region execution plan because there is one partition per GPU. Their rows are independent measurement replicates; their category labels must not be interpreted as different boundaries.

Representative granularity/frequency comparisons are:

| Workload | Granularity / placement | Policy | Time (ms) | Energy (mJ) | EDP (mJ·ms) |
|---|---|---|---:|---:|---:|
| GNN | monolithic, 1 GPU | uniform HIGH | 20.013 | 4,159.94 | 83,242.36 |
| GNN | partition-local, 2 GPUs | uniform HIGH | 13.483 | 4,385.52 | 59,129.88 |
| GNN | task-level, 4 GPUs | uniform MID | 11.203 | 5,109.00 | 57,235.29 |
| GNN | task-level, 4 GPUs | heterogeneous | 118.390 | 33,228.30 | 3,933,894.36 |
| DLRM | monolithic, 1 GPU | uniform MID | 37.997 | 3,648.28 | 138,623.18 |
| DLRM | semantic-coarse, 1 GPU | uniform MID | 38.087 | 3,634.50 | 138,412.60 |
| DLRM | task-level, 1 GPU | uniform MID | 37.722 | 3,582.72 | 135,137.12 |
| DLRM | task-level, 1 GPU | heterogeneous | 60.084 | 4,999.16 | 300,006.57 |

### GNN findings

The GNN exposes useful multi-GPU parallelism. The fastest four-GPU plan is 1.96x faster than the fastest monolithic plan (10.204 versus 20.013 ms). The best two-GPU partition-local plan reaches 13.483 ms, a 1.48x speedup.

Granularity matters independently of placement. At two GPUs and uniform HIGH, partition-local coarsening uses five regions and has essentially the same time as task-level execution (13.483 versus 13.488 ms), but consumes 14.8% less energy (4,385.52 versus 5,146.12 mJ) and reduces EDP by 14.8%. Keeping each partition's SpMM/GEMM/output together avoids extra region overhead without hiding cross-partition concurrency.

Frequency also changes the objective. Four-GPU task-level MID is 9.8% slower than the fastest HIGH plan but consumes 20.5% less energy, so it wins EDP and both latency-constrained energy objectives. Relative to the best monolithic EDP, it reduces EDP by 31.2%.

Region-varying DVFS does not win. The best same-structure comparison still raises energy by 42.4% and time by 107%. A one-GPU stage plan incurs two transitions totaling a median 21.50 ms; four-GPU stage/task plans incur eight transitions totaling about 80.5 ms. These transition costs are larger than the useful kernel-time savings. Thus SpMM/GEMM heterogeneity affects the desirable boundary conceptually, but this NVML transition mechanism cannot exploit it at this task duration.

GNN verdict: **MODERATE SUPPORT**. Joint granularity, placement, and selection of a uniform operating point materially improve speed and EDP, and structured intermediate coarsening beats task-level at two GPUs. Per-region heterogeneous DVFS is counterproductive at the measured transition latency.

### DLRM findings

The independent embedding branches do not provide useful multi-GPU speedup at this configuration. The fastest two-GPU and four-GPU task-level plans take 42.794 and 45.520 ms, respectively, versus 37.327 ms on one GPU. Their natural interaction join performs two 128 MiB transfers at two GPUs and three transfers totaling 192 MiB at four GPUs. Whole-GPU energy rises from 4,303.06 mJ to 8,442.20 and 16,826.72 mJ for the comparable uniform-HIGH rows.

Separating embedding and MLP regions does not make heterogeneous DVFS beneficial. Across paired DLRM plans, heterogeneous policy increases energy by 23.7% to 39.7%, time by 38.9% to 59.3%, and EDP by 72.4% to 122.0%. Two device-global transitions cost about 16-22 ms per replay.

Granularity has only a small single-GPU effect. Task-level MID improves time by 0.72%, energy by 1.80%, and EDP by 2.51% relative to monolithic MID. Semantic-coarse MID lies between them. No structured intermediate plan beats task-level on a reported objective, and no multi-GPU plan satisfies the 1.10x latency bound.

DLRM verdict: **WEAK SUPPORT**. The selected granularity/frequency combination gives a small reproducible single-GPU benefit, but placement and heterogeneous DVFS do not add value. Communication and transition overhead dominate the exposed branch parallelism.

### Clock and power observations

Every uniform-HIGH full-DAG sample reports 2520 MHz throughout its measured window, and the NVML software-power-cap reason is absent in every retained plan. This differs from the long power-heavy operator screening: the full DAG's mixed duty cycle does not sustain enough dense work to hit the L40S 350 W cap. MID steady samples are 1500 MHz for GNN and 1755 MHz for DLRM; aggregate means are slightly higher because the first measurement window includes clock-settle samples at the preceding/default state. Requested clocks are therefore retained separately from sampled achieved clocks in the CSVs.

### Limitations

- NVML locked-clock transitions take roughly 8-11 ms each here; sub-millisecond or low-millisecond regions cannot amortize them.
- CUDASTF currently requires one terminal region, motivating the four-scalar GNN readout.
- DLRM's large feature-interaction transfer makes this partitioning unsuitable for scale-out without changing model/data partitioning.
- These results select among controlled plans; they do not fit a model or validate a scalable optimizer.

## Files changed

No CUDASTF core file changed in this phase. The experiment reuses the Phase 2A-D planned-region runtime unchanged.

- `CMakeLists.txt`: isolated build for the full-DAG executable.
- `src/planned_mixed_dags.cu`: retained GNN/DLRM DAGs, graph-compatible cuSPARSE/cuBLAS/custom CUDA tasks, logical-data dependencies, validation, telemetry, and measurement.
- `scripts/generate_plans.py`: 75 controlled planner outputs.
- `scripts/run_full_dag_plans.sh`: correctness and measured replay runner.
- `scripts/uranus_*.sbatch`: exclusive smoke, full-matrix, and focused correction jobs.
- `scripts/analyze_results.py` and `scripts/audit_results.py`: aggregation, objectives, DAG metrics, provenance, and strict completeness/reproducibility checks.
- `gnn_plan_results.csv`, `dlrm_plan_results.csv`, `objective_winners.csv`, and DAG summary/DOT files: final machine-readable outputs.

## Exact Uranus commands

```bash
ssh minerva
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env

python3 research_spikes/gnn_dlrm_full_dag/scripts/generate_plans.py \
  --output-dir research_spikes/gnn_dlrm_full_dag/plans
bash research_spikes/gnn_dlrm_full_dag/scripts/build.sh

mkdir -p research_spikes/gnn_dlrm_full_dag/results
sbatch research_spikes/gnn_dlrm_full_dag/scripts/uranus_capture_smoke.sbatch
sbatch research_spikes/gnn_dlrm_full_dag/scripts/uranus_full_dag.sbatch
```

The final recorded full run is job 257357. After correcting only the GNN partition-local plan grouping, the nine affected rows were rerun with:

```bash
sbatch research_spikes/gnn_dlrm_full_dag/scripts/uranus_partition_fix.sbatch
```

That focused run is job 257412. No scalable optimizer or Transformer experiment was started.

## Verdict

GNN: **MODERATE SUPPORT**.

DLRM: **WEAK SUPPORT**.

The proof of value supports joint granularity and placement for the partitioned GNN, plus objective-dependent selection of a uniform frequency. It does not support per-region NVML DVFS at the measured transition latency, and it does not support multi-GPU placement for this DLRM partitioning. No optimizer phase is started by this experiment.
