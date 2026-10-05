# GNN + DLRM Region Scaling Report

> Superseded measurement analysis. Energy/EDP winners and DVFS-amortisation conclusions below are not validated under the v2 accounting rules. Raw results are preserved; use `GNN_DLRM_MEASUREMENT_REPAIR_V2_REPORT.md` and its audit instead. DVFS amortisation is unresolved after accounting repair until the compact validation gate passes.

## Executive Summary

This phase measured 94 retained GNN plans and 30 retained DLRM plans on exclusive Uranus L40S allocations using DIRECT_P2P. The application DAGs remained unchanged; planner CSVs selected task-to-region, GPU, and requested clock. Region execution intervals use CUDA events, while clocks and power-cap state come from NVML.

GNN fastest retained plan: plan_id=gnn_p16_micro_partition_local_wave16_g4_uniform_high, makespan_ms_median=2.63556844, gpu_count=4, region_count=17.
GNN minimum-energy retained plan: plan_id=gnn_p16_micro_partition_local_wave16_g1_uniform_mid, energy_mj_median=1174.6, gpu_count=1, frequency_policy=uniform_mid.
GNN minimum-EDP retained plan: plan_id=gnn_p16_micro_partition_local_wave16_g4_uniform_mid, edp_mj_ms=4275.572893376, makespan_ms_median=3.1371602000000003.
GNN minimum-energy plan at <=1.10x best time: plan_id=gnn_p16_micro_partition_local_wave16_g4_uniform_high, energy_mj_median=1827.0400000000002, makespan_ms_median=2.63556844.
GNN minimum-energy plan at <=1.25x best time: plan_id=gnn_p16_micro_partition_local_wave16_g4_uniform_mid, energy_mj_median=1362.8799999999999, makespan_ms_median=3.1371602000000003.
DLRM fastest retained plan: plan_id=dlrm_task_level_g1_uniform_high, makespan_ms_median=37.57561616, gpu_count=1, region_count=8.
DLRM minimum-energy retained plan: plan_id=dlrm_task_level_g1_uniform_mid, energy_mj_median=3544.54, gpu_count=1, frequency_policy=uniform_mid.
DLRM minimum-EDP retained plan: plan_id=dlrm_task_level_g1_uniform_mid, edp_mj_ms=134613.4869662752, makespan_ms_median=37.97770288.
DLRM minimum-energy plan at <=1.10x best time: plan_id=dlrm_task_level_g1_uniform_mid, energy_mj_median=3544.54, makespan_ms_median=37.97770288.
DLRM minimum-energy plan at <=1.25x best time: plan_id=dlrm_task_level_g1_uniform_mid, energy_mj_median=3544.54, makespan_ms_median=37.97770288.

## Common graph and measurement gate

The 8-partition GNN gate passed numerical verification, CUDA Graph instantiation, repeated graphExec replay, DIRECT_P2P materialization, and clock reset. The scaled GNN adds a natural binary error reduction for partition counts above four; this is a data-validation tail, not a scheduler dependency inserted into the partition work. The new CUDASTF diagnostic event pair records per-region execution milliseconds without synchronizing sibling regions during execution.

The retained plan files are the planner inputs. `raw_telemetry/<workload>/<plan_id>/` keeps raw replay, clock, transition, launch, and graph-handle records.

## Reproduction commands

On Uranus, load `cuda-env`, build `planned_mixed_dags`, run the content-verified P2P audit, and submit the exclusive Slurm scripts. The corrected GNN chain used jobs 258674 and 258675; the corrected DLRM rerun used 258680. The scripts accept the same filters without hard-coded application plans.

```bash
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a
cmake --build research_spikes/gnn_dlrm_full_dag/build-minerva --target planned_mixed_dags -j 8
python3 research_spikes/gnn_dlrm_full_dag/scripts/generate_scaling_plans.py --output-dir research_spikes/gnn_dlrm_full_dag/plans_scaling
sbatch --export=ALL,SCALING_PLAN_FILTER='^gnn_p8_.*$' research_spikes/gnn_dlrm_full_dag/scripts/uranus_scaling.sbatch
sbatch --dependency=afterok:<gnn_job> --export=ALL,SCALING_PLAN_FILTER='^gnn_p(4|16|32)_.*$' research_spikes/gnn_dlrm_full_dag/scripts/uranus_scaling.sbatch
python3 research_spikes/gnn_dlrm_full_dag/scripts/generate_dlrm_scaling_plans.py --output-dir research_spikes/gnn_dlrm_full_dag/plans_scaling
sbatch --dependency=afterok:<last_gnn_job> --export=ALL,DLRM_PLAN_FILTER='^dlrm_.*$' research_spikes/gnn_dlrm_full_dag/scripts/uranus_dlrm_scaling.sbatch
```

## Stage A: scaled partitioned GNN

Per-partition configurations were recorded in `gnn_scaling_results.csv`: 4/8 partitions use the macro configuration (131072 or 65536 rows, 256 SpMM features, 512 GEMM output features), while 16/32 partitions use a memory-safe micro configuration (32768 rows, 128/256 features). `nnz_per_row=32` and one logical layer were held fixed. The measured region duration, not the requested dimensions, is the authoritative amortisation axis.

| Plan | Partition count | Family | GPUs | Requested policy | Regions | Time ms | Energy mJ | EDP | DVFS transitions/replay | Transition ms/replay | P2P bytes |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| gnn_p4_macro_partition_local_wave4_g4_uniform_high | 4 | partition_local | 4 | uniform_high | 5 | 10.226 | 6000.9 | 61367.2 | 0.00 | 0.00 | 12 |
| gnn_p4_macro_partition_local_wave4_g4_uniform_mid | 4 | partition_local | 4 | uniform_mid | 5 | 11.196 | 5375.3 | 60180.5 | 0.00 | 0.00 | 12 |
| gnn_p4_macro_task_level_wave4_g4_uniform_mid | 4 | task_level | 4 | uniform_mid | 13 | 11.272 | 5526.8 | 62298.8 | 0.00 | 0.00 | 12 |
| gnn_p4_macro_partition_local_wave4_g2_uniform_high | 4 | partition_local | 2 | uniform_high | 5 | 13.491 | 5150.3 | 69483.6 | 0.00 | 0.00 | 8 |
| gnn_p4_macro_partition_local_wave4_g2_uniform_mid | 4 | partition_local | 2 | uniform_mid | 5 | 15.466 | 4444.4 | 68737.9 | 0.00 | 0.00 | 8 |
| gnn_p4_macro_task_level_wave4_g2_uniform_mid | 4 | task_level | 2 | uniform_mid | 13 | 15.506 | 4448.9 | 68984.6 | 0.00 | 0.00 | 8 |
| gnn_p4_macro_monolithic_wave4_g1_uniform_high | 4 | monolithic | 1 | uniform_high | 1 | 19.996 | 4146.6 | 82915.4 | 0.00 | 0.00 | 0 |
| gnn_p4_macro_partition_local_wave4_g1_uniform_high | 4 | partition_local | 1 | uniform_high | 5 | 20.113 | 3967.2 | 79793.7 | 0.00 | 0.00 | 0 |
| gnn_p4_macro_monolithic_wave4_g1_uniform_mid | 4 | monolithic | 1 | uniform_mid | 1 | 23.896 | 3810.2 | 91047.6 | 0.00 | 0.00 | 0 |
| gnn_p4_macro_partition_local_wave4_g1_uniform_mid | 4 | partition_local | 1 | uniform_mid | 5 | 24.048 | 3830.0 | 92105.1 | 0.00 | 0.00 | 0 |
| gnn_p4_macro_task_level_wave4_g1_uniform_mid | 4 | task_level | 1 | uniform_mid | 13 | 24.100 | 3800.5 | 91589.3 | 0.00 | 0.00 | 0 |
| gnn_p4_macro_partition_local_wave4_g4_heterogeneous | 4 | partition_local | 4 | heterogeneous | 5 | 31.136 | 10856.1 | 338018.5 | 10.00 | 99.91 | 12 |
| gnn_p4_macro_monolithic_wave4_g1_uniform_low | 4 | monolithic | 1 | uniform_low | 1 | 31.795 | 4537.7 | 144274.8 | 0.00 | 0.00 | 0 |
| gnn_p4_macro_partition_local_wave4_g2_heterogeneous | 4 | partition_local | 2 | heterogeneous | 5 | 34.271 | 6709.9 | 229952.5 | 10.00 | 94.35 | 8 |
| gnn_p4_macro_partition_local_wave4_g1_heterogeneous | 4 | partition_local | 1 | heterogeneous | 5 | 43.723 | 5518.0 | 241266.0 | 10.00 | 99.05 | 0 |
| gnn_p4_macro_stage_wave_wave8_g2_heterogeneous | 4 | stage_wave | 2 | heterogeneous | 7 | 90.807 | 15244.4 | 1384300.9 | 30.00 | 322.19 | 8 |
| gnn_p4_macro_stage_wave_wave4_g2_heterogeneous | 4 | stage_wave | 2 | heterogeneous | 7 | 93.887 | 15566.1 | 1461456.7 | 30.00 | 336.23 | 8 |
| gnn_p4_macro_task_level_wave4_g1_heterogeneous | 4 | task_level | 1 | heterogeneous | 13 | 125.556 | 11953.5 | 1500837.8 | 50.00 | 492.11 | 0 |
| gnn_p4_macro_stage_wave_wave1_g2_heterogeneous | 4 | stage_wave | 2 | heterogeneous | 13 | 133.025 | 20979.9 | 2790843.6 | 50.00 | 531.83 | 8 |
| gnn_p4_macro_task_level_wave4_g2_heterogeneous | 4 | task_level | 2 | heterogeneous | 13 | 133.531 | 21103.1 | 2817913.0 | 50.00 | 533.76 | 8 |

### DVFS amortisation

`gnn_dvfs_crossover.csv` reports median useful region duration, transition duration per steady replay, and their ratio. Wave coarsening reduces transitions, but it also changes ready-set width and region barriers. The decision is based on measured energy/EDP against the best comparable uniform policy, not on the requested clock alone.

### Representative 8-partition plan

Selected representative plan: `gnn_p8_macro_stage_wave_wave2_g2_heterogeneous`.

Artifacts:
- `figures/representative_gnn_8p/logical_dag.dot`
- `figures/representative_gnn_8p/region_plan.dot`
- `figures/representative_gnn_8p/region_plan.svg` (generated when Graphviz is available)
- `figures/representative_gnn_8p/region_timeline.svg`

Actual region mapping:
- R0: GPU0, 720 MHz, {GNN_SPMM_P0;GNN_SPMM_P2} (SpMM)
- R1: GPU0, 2520 MHz, {GNN_GEMM_P0;GNN_GEMM_P2} (GEMM)
- R2: GPU0, 720 MHz, {GNN_OUTPUT_P0;GNN_OUTPUT_P2} (OUTPUT)
- R3: GPU1, 720 MHz, {GNN_SPMM_P1;GNN_SPMM_P3} (SpMM)
- R4: GPU1, 2520 MHz, {GNN_GEMM_P1;GNN_GEMM_P3} (GEMM)
- R5: GPU1, 720 MHz, {GNN_OUTPUT_P1;GNN_OUTPUT_P3} (OUTPUT)
- R6: GPU0, 720 MHz, {GNN_SPMM_P4;GNN_SPMM_P6} (SpMM)
- R7: GPU0, 2520 MHz, {GNN_GEMM_P4;GNN_GEMM_P6} (GEMM)
- R8: GPU0, 720 MHz, {GNN_OUTPUT_P4;GNN_OUTPUT_P6} (OUTPUT)
- R9: GPU1, 720 MHz, {GNN_SPMM_P5;GNN_SPMM_P7} (SpMM)
- R10: GPU1, 2520 MHz, {GNN_GEMM_P5;GNN_GEMM_P7} (GEMM)
- R11: GPU1, 720 MHz, {GNN_OUTPUT_P5;GNN_OUTPUT_P7} (OUTPUT)
- R12: GPU0, 2520 MHz, {GNN_READOUT_L0_P0;GNN_READOUT_L0_P1;GNN_READOUT_L0_P2;GNN_READOUT_L0_P3;GNN_READOUT_L1_P0;GNN_READOUT_L1_P1;GNN_READOUT_L2_P0} (READOUT)

Measured transition ordering for the representative plan:
```mermaid
sequenceDiagram
    participant H as Host executor
    participant G0 as GPU0
    participant G1 as GPU1
    H->>G0: R0 transition 2520->720 MHz (0)
    Note over G0: transition interval 4339511690166923..4339511703759053
    H->>G0: R1 transition 720->2520 MHz (1)
    Note over G0: transition interval 4339511718657536..4339511726929046
    H->>G0: R2 transition 2520->720 MHz (2)
    Note over G0: transition interval 4339511727814102..4339511734582136
    H->>G1: R3 transition 2520->720 MHz (3)
    Note over G1: transition interval 4339511734621862..4339511748257264
    H->>G1: R4 transition 720->2520 MHz (4)
    Note over G1: transition interval 4339511754569162..4339511768814983
    H->>G1: R5 transition 2520->720 MHz (5)
    Note over G1: transition interval 4339511769702679..4339511782611116
    H->>G0: R7 transition 720->2520 MHz (6)
    Note over G0: transition interval 4339511785559122..4339511793047429
    H->>G0: R8 transition 2520->720 MHz (7)
    Note over G0: transition interval 4339511793902026..4339511808295101
    H->>G1: R10 transition 720->2520 MHz (8)
    Note over G1: transition interval 4339511811180802..4339511825204317
    H->>G1: R11 transition 2520->720 MHz (9)
    Note over G1: transition interval 4339511826056069..4339511832896096
    H->>G0: R12 transition 720->2520 MHz (10)
    Note over G0: transition interval 4339511832919333..4339511847885105
    H->>G0: R0 transition 2520->720 MHz (11)
    Note over G0: transition interval 4339511874441219..4339511888637123
    H->>G0: R1 transition 720->2520 MHz (12)
    Note over G0: transition interval 4339511894346178..4339511909096359
    H->>G0: R2 transition 2520->720 MHz (13)
    Note over G0: transition interval 4339511909980540..4339511923061253
    H->>G1: R4 transition 720->2520 MHz (14)
    Note over G1: transition interval 4339511928767045..4339511942091310
    H->>G1: R5 transition 2520->720 MHz (15)
    Note over G1: transition interval 4339511942973565..4339511950026396
```

## Stage B: communication-aware DLRM

The DLRM planner retains the bottom MLP, four independent embedding gathers, interaction, top MLP, and output. `dlrm_data_objects.csv` records object byte sizes, element type, producers, and consumers. `dlrm_communication_predictions.csv` charges an object once for each producer/consumer placement cut; external inputs are not counted as GPU-to-GPU traffic.

| Plan | Family | GPUs | Regions | Time ms | Energy mJ | EDP | Predicted P2P bytes | Actual P2P bytes | Prediction error |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dlrm_task_level_g1_uniform_high | task_level | 1 | 8 | 37.576 | 4297.9 | 161494.7 | 0 | 0 | 0 |
| dlrm_monolithic_g1_uniform_high | monolithic | 1 | 1 | 37.858 | 4480.2 | 169614.9 | 0 | 0 | 0 |
| dlrm_task_level_g1_uniform_mid | task_level | 1 | 8 | 37.978 | 3544.5 | 134613.5 | 0 | 0 | 0 |
| dlrm_semantic_coarse_g1_uniform_high | semantic_coarse | 1 | 3 | 37.979 | 4441.1 | 168667.6 | 0 | 0 | 0 |
| dlrm_dvfs_structured_g1_uniform_high | dvfs_structured | 1 | 5 | 38.070 | 4470.4 | 170188.8 | 0 | 0 | 0 |
| dlrm_monolithic_g1_uniform_mid | monolithic | 1 | 1 | 38.221 | 3641.3 | 139175.8 | 0 | 0 | 0 |
| dlrm_semantic_coarse_g1_uniform_mid | semantic_coarse | 1 | 3 | 38.368 | 3600.0 | 138124.0 | 0 | 0 | 0 |
| dlrm_dvfs_structured_g1_uniform_mid | dvfs_structured | 1 | 5 | 38.457 | 3647.5 | 140274.1 | 0 | 0 | 0 |
| dlrm_monolithic_g1_uniform_low | monolithic | 1 | 1 | 41.727 | 3763.8 | 157050.8 | 0 | 0 | 0 |
| dlrm_semantic_coarse_g2_uniform_high | semantic_coarse | 2 | 4 | 43.031 | 8737.9 | 376005.3 | 134217728 | 134217728 | 0 |
| dlrm_dvfs_structured_g2_uniform_high | dvfs_structured | 2 | 6 | 43.037 | 8613.5 | 370695.9 | 134217728 | 134217728 | 0 |
| dlrm_task_level_g2_uniform_high | task_level | 2 | 8 | 43.041 | 8734.8 | 375956.8 | 134217728 | 134217728 | 0 |
| dlrm_semantic_coarse_g2_uniform_mid | semantic_coarse | 2 | 4 | 43.417 | 6938.1 | 301234.6 | 134217728 | 134217728 | 0 |
| dlrm_dvfs_structured_g2_uniform_mid | dvfs_structured | 2 | 6 | 43.425 | 7142.4 | 310160.3 | 134217728 | 134217728 | 0 |
| dlrm_task_level_g2_uniform_mid | task_level | 2 | 8 | 43.444 | 7137.5 | 310081.6 | 134217728 | 134217728 | 0 |
| dlrm_task_level_g4_uniform_high | task_level | 4 | 8 | 45.764 | 17063.4 | 780892.7 | 201326592 | 201326592 | 0 |
| dlrm_semantic_coarse_g4_uniform_high | semantic_coarse | 4 | 6 | 45.771 | 17058.2 | 780767.7 | 201326592 | 201326592 | 0 |
| dlrm_dvfs_structured_g4_uniform_high | dvfs_structured | 4 | 8 | 45.776 | 17062.5 | 781057.4 | 201326592 | 201326592 | 0 |
| dlrm_semantic_coarse_g4_uniform_mid | semantic_coarse | 4 | 6 | 46.160 | 13844.5 | 639060.1 | 201326592 | 201326592 | 0 |
| dlrm_task_level_g4_uniform_mid | task_level | 4 | 8 | 46.166 | 13891.4 | 641302.9 | 201326592 | 201326592 | 0 |

Across retained DLRM plans, the communication prediction rows sum to 3019898880 B; the median measured plan-level value is 134217728 B (the comparison is plan-specific in the CSV, because placement changes the cut).

## Limitations and pruning

The sweep intentionally pruned structure-identical combinations and did not search a scheduler space. The 16/32 partition runs use reduced per-partition dimensions to remain within L40S memory; all chosen dimensions are recorded in the machine-readable manifest. A region's transition field is normalized to one steady replay from the 50-replay energy batch. Materialization is reported separately from replay time. P2P bytes are logical-data predictions cross-checked against CUDASTF region-handle copy bytes; no application-level coherence bypass was added.

## Final verdict

**GNN: DVFS amortisation unresolved after accounting repair.** The legacy global useful-work/transition ratio and zero-counter energy handling do not justify a crossover verdict. Use the v2 per-replay/per-GPU frequency epochs and independently measured energy batches before revisiting this conclusion.

**DLRM: COMMUNICATION MODEL USEFUL** if the predicted/actual error in `dlrm_plan_results.csv` remains small for the retained placement cuts. The embedding branches create parallel work, but the interaction join makes large embedding-output cuts explicit; plans with dominant predicted bytes should not be forced onto multiple GPUs. A one-GPU winner is a valid placement result.

**Next step: REFINE COMMUNICATION MODEL FIRST.** Do not start the joint optimizer until the DLRM object-cut estimator is validated across a broader transfer-size curve and the GNN transition crossover is reproduced at a larger useful-region duration.
