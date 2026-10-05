# GNN DVFS Crossover and DLRM Communication Repair

> Superseded by measurement repair v2. The old batch-divided DVFS totals, positive-only energy medians, mixed-replay timelines and placement ranking are invalid. Historical tables remain for provenance, not as current scientific conclusions. See `GNN_DLRM_MEASUREMENT_REPAIR_V2_REPORT.md`.

## Executive Summary

The repaired GNN crossover study retained 248 plans and records host monotonic wall start/end, CUDA-event region time, direct-P2P event time, DVFS wait/transition time, a resource-aware critical-path estimate, and residual host control time for each replay. The accompanying DLRM analysis retained 30 existing plans and adds the completed directional P2P curve. All runs use exclusive Uranus L40S allocations and DIRECT_P2P.

Slurm validation: jobs 258699 (measurement gate), 258700 (focused GNN crossover), and 258701 (directional DLRM P2P) all completed with exit code 0; their recorded status and P2P content-audit files are `PASS`.

The previous scaling result was not used to declare a strong negative crossover conclusion. This report uses measured useful region duration as the independent variable and keeps validation-only OUTPUT/READOUT work at the preceding high clock so it cannot add a synthetic transition.

## Stage 0: timing-accounting audit

The repaired accounting file contains 6598 replay rows. The one-GPU sanity subset contains 3180 PASS, 0 FAIL, and 0 legacy rows without the new fields. For repaired rows, host wall time includes DVFS control calls, per-GPU waits, launches, asynchronous P2P, GPU execution, and terminal completion waits.

A sum of per-region CUDA-event durations can exceed wall time because sibling regions on different GPUs overlap, and even same-GPU region event durations are a sum rather than a union. The critical-path estimate adds region/P2P durations and DVFS transition weights along logical/resource paths; the sanity gate requires one-GPU wall time to cover it within 0.25 ms.

Energy is reported only when the NVML batch delta is positive. Short target_2_5ms/target_8_12ms batches sometimes returned zero counter deltas on this run; those cells are `n.a.` rather than zero joules, and no energy/EDP crossover is inferred from them. Longer plans retain positive energy samples and their coverage is recorded in `energy_positive_fraction`.

Validation-only tasks are `GNN_OUTPUT_*`, `GNN_READOUT_*`, and copyout tasks. They remain in the logical DAG for correctness, are pink in DOT figures, and do not request a new low clock in heterogeneous GNN plans.

## Reproduction

```bash
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a
cmake --build research_spikes/gnn_dlrm_full_dag/build-minerva --target planned_mixed_dags -j 8
python3 research_spikes/gnn_dlrm_full_dag/scripts/generate_crossover_plans.py --output-dir research_spikes/gnn_dlrm_full_dag/plans_crossover
sbatch --dependency=afterok:<gate_job> --export=ALL,CROSSOVER_PLAN_FILTER='<focused_regex>',CROSSOVER_ENERGY_BATCH_REPETITIONS=5,CROSSOVER_REPETITIONS=5 research_spikes/gnn_dlrm_full_dag/scripts/uranus_gnn_crossover.sbatch
sbatch --dependency=afterok:<gnn_job> research_spikes/gnn_dlrm_full_dag/scripts/uranus_dlrm_p2p_curve.sbatch
python3 research_spikes/gnn_dlrm_full_dag/scripts/analyze_repaired.py --gnn-results-root research_spikes/gnn_dlrm_full_dag/results/crossover_<job>/plans --gnn-manifest research_spikes/gnn_dlrm_full_dag/plans_crossover/gnn_crossover_manifest.csv --dlrm-results-root research_spikes/gnn_dlrm_full_dag/results/dlrm_scaling_<job>/plans --dlrm-manifest research_spikes/gnn_dlrm_full_dag/plans_scaling/dlrm_plan_manifest.csv --study-dir research_spikes/gnn_dlrm_full_dag
```

## Stage 1: GNN true crossover

The work ladder independently changes rows/features/output width while keeping the partition count explicit. The target bands are 2–5, 8–12, 15–25, 30–50, and 60–100 ms; the measured `useful_region_ms` and `useful_ms_between_transitions` columns, rather than target names, are authoritative.

`repaired_gnn_plan_results.csv` records logical DAG width, collapsed region-DAG width, effective GPU concurrency, region count, placement, and clock policy for every retained plan. Wave coarsening never changes the application DAG; it changes the planner partitioning and may reduce ready-set width.

| Work scale | Partitions | Structure | GPUs | Policy | Wave | Useful region ms | Transition ms | Useful/transition | Δtime % | Δenergy % | ΔEDP % | Energy comparison |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| target_15_25ms | 4 | partition_local | 1 | heterogeneous | 4 | 4.304 | 105.312 | 0.076 | 82.1 | 71.9 | 213.1 | VALID |
| target_15_25ms | 8 | partition_local | 1 | heterogeneous | 8 | 4.305 | 101.938 | 0.135 | 49.1 | 30.2 | 94.2 | VALID |
| target_15_25ms | 4 | partition_local | 2 | heterogeneous | 4 | 7.692 | 97.744 | 0.105 | 132.2 | 59.1 | 269.3 | VALID |
| target_15_25ms | 8 | partition_local | 2 | heterogeneous | 8 | 4.305 | 105.431 | 0.152 | 82.0 | 6.5 | 93.8 | VALID |
| target_15_25ms | 4 | stage_wave | 1 | heterogeneous | 1 | 1.632 | 443.518 | 0.006 | 374.5 | 280.6 | 1706.0 | VALID |
| target_15_25ms | 8 | stage_wave | 1 | heterogeneous | 1 | 1.631 | 903.477 | 0.003 | 439.3 | 233.9 | 1700.9 | VALID |
| target_15_25ms | 4 | stage_wave | 1 | heterogeneous | 2 | 3.236 | 233.797 | 0.021 | 207.2 | 123.9 | 587.9 | VALID |
| target_15_25ms | 8 | stage_wave | 1 | heterogeneous | 2 | 3.234 | 462.111 | 0.010 | 223.1 | 137.3 | 666.8 | VALID |
| target_15_25ms | 4 | stage_wave | 1 | heterogeneous | 4 | 9.857 | 98.682 | 0.084 | 87.4 | 61.1 | 201.9 | VALID |
| target_15_25ms | 8 | stage_wave | 1 | heterogeneous | 4 | 6.447 | 211.951 | 0.040 | 97.9 | 71.2 | 238.9 | VALID |
| target_15_25ms | 4 | stage_wave | 2 | heterogeneous | 1 | 1.632 | 453.997 | 0.008 | 664.6 | 339.6 | 3261.1 | VALID |
| target_15_25ms | 8 | stage_wave | 2 | heterogeneous | 1 | 1.632 | 906.708 | 0.003 | 963.4 | 376.5 | 4966.5 | VALID |
| target_15_25ms | 4 | stage_wave | 2 | heterogeneous | 2 | 6.606 | 167.986 | 0.038 | 294.7 | 380.3 | 1795.6 | VALID |
| target_15_25ms | 8 | stage_wave | 2 | heterogeneous | 2 | 3.234 | 426.891 | 0.013 | 495.4 | 239.3 | 1920.5 | VALID |
| target_15_25ms | 4 | stage_wave | 2 | heterogeneous | 4 | 6.606 | 169.302 | 0.037 | 297.7 | 167.2 | 962.5 | VALID |
| target_15_25ms | 8 | stage_wave | 2 | heterogeneous | 4 | 9.846 | 184.869 | 0.054 | 283.5 | 110.0 | 705.4 | VALID |
| target_15_25ms | 4 | stage_wave | 4 | heterogeneous | 4 | 5.011 | 369.518 | 0.014 | 933.0 | 559.6 | 6714.2 | VALID |
| target_15_25ms | 8 | stage_wave | 4 | heterogeneous | 4 | 6.617 | 368.086 | 0.019 | 668.7 | 435.2 | 4014.4 | VALID |
| target_15_25ms | 4 | task_level | 1 | heterogeneous | 4 | 1.631 | 450.700 | 0.006 | 386.0 | 294.3 | 1816.3 | VALID |
| target_15_25ms | 8 | task_level | 1 | heterogeneous | 8 | 1.633 | 902.382 | 0.003 | 433.4 | 219.5 | 1604.1 | VALID |
| target_15_25ms | 4 | task_level | 2 | heterogeneous | 4 | 1.632 | 464.941 | 0.008 | 675.3 | 763.6 | 6595.6 | VALID |
| target_15_25ms | 8 | task_level | 2 | heterogeneous | 8 | 1.632 | 930.851 | 0.003 | 807.7 | 366.3 | 4132.3 | VALID |
| target_2_5ms | 4 | partition_local | 1 | heterogeneous | 4 | 0.469 | 99.432 | 0.010 | 646.0 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_2_5ms | 4 | partition_local | 2 | heterogeneous | 4 | 1.166 | 102.944 | 0.015 | 798.2 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_2_5ms | 4 | stage_wave | 1 | heterogeneous | 1 | 0.183 | 440.558 | 0.001 | 3544.7 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_2_5ms | 4 | stage_wave | 1 | heterogeneous | 2 | 0.348 | 216.781 | 0.003 | 1730.9 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_2_5ms | 4 | stage_wave | 1 | heterogeneous | 4 | 1.213 | 107.044 | 0.010 | 730.5 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_2_5ms | 4 | stage_wave | 2 | heterogeneous | 1 | 0.183 | 444.853 | 0.001 | 4361.0 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_2_5ms | 4 | stage_wave | 2 | heterogeneous | 2 | 0.867 | 212.182 | 0.004 | 2059.0 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_2_5ms | 4 | stage_wave | 2 | heterogeneous | 4 | 0.866 | 211.265 | 0.004 | 2014.7 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_2_5ms | 4 | stage_wave | 4 | heterogeneous | 4 | 0.695 | 413.568 | 0.002 | 4101.7 | 1988.6 | 87658.0 | VALID |
| target_2_5ms | 4 | task_level | 1 | heterogeneous | 4 | 0.185 | 444.878 | 0.001 | 2977.6 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_2_5ms | 4 | task_level | 2 | heterogeneous | 4 | 0.186 | 421.983 | 0.001 | 3867.7 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_30_50ms | 4 | partition_local | 1 | heterogeneous | 4 | 8.400 | 100.958 | 0.156 | 37.1 | 32.5 | 81.7 | VALID |
| target_30_50ms | 8 | partition_local | 1 | heterogeneous | 8 | 8.400 | 104.719 | 0.257 | 24.1 | 12.6 | 39.6 | VALID |
| target_30_50ms | 4 | partition_local | 2 | heterogeneous | 4 | 15.155 | 104.471 | 0.194 | 72.4 | 44.7 | 149.5 | VALID |
| target_30_50ms | 8 | partition_local | 2 | heterogeneous | 8 | 8.399 | 93.360 | 0.337 | 34.7 | 23.3 | 66.0 | VALID |
| target_30_50ms | 4 | stage_wave | 1 | heterogeneous | 1 | 3.152 | 471.205 | 0.012 | 204.8 | 150.8 | 664.4 | VALID |
| target_30_50ms | 8 | stage_wave | 1 | heterogeneous | 1 | 3.156 | 932.992 | 0.005 | 230.8 | 129.6 | 659.4 | VALID |
| target_30_50ms | 4 | stage_wave | 1 | heterogeneous | 2 | 6.271 | 248.159 | 0.039 | 152.8 | 54.0 | 289.1 | VALID |
| target_30_50ms | 8 | stage_wave | 1 | heterogeneous | 2 | 6.268 | 468.274 | 0.020 | 119.3 | 79.4 | 293.4 | VALID |
| target_30_50ms | 4 | stage_wave | 1 | heterogeneous | 4 | 19.321 | 101.538 | 0.161 | 46.6 | 82.0 | 166.7 | VALID |
| target_30_50ms | 8 | stage_wave | 1 | heterogeneous | 4 | 12.504 | 196.770 | 0.086 | 51.1 | 42.2 | 114.8 | VALID |
| target_30_50ms | 4 | stage_wave | 2 | heterogeneous | 1 | 3.151 | 448.609 | 0.015 | 429.3 | 281.6 | 1919.8 | VALID |
| target_30_50ms | 8 | stage_wave | 2 | heterogeneous | 1 | 3.152 | 924.213 | 0.006 | 444.0 | 233.4 | 1713.7 | VALID |
| target_30_50ms | 4 | stage_wave | 2 | heterogeneous | 2 | 13.007 | 225.953 | 0.055 | 228.3 | 160.2 | 754.3 | VALID |
| target_30_50ms | 8 | stage_wave | 2 | heterogeneous | 2 | 6.274 | 419.372 | 0.026 | 232.7 | 150.5 | 733.2 | VALID |
| target_30_50ms | 4 | stage_wave | 2 | heterogeneous | 4 | 13.011 | 216.094 | 0.058 | 272.9 | 196.7 | 1006.3 | VALID |
| target_30_50ms | 8 | stage_wave | 2 | heterogeneous | 4 | 19.293 | 192.882 | 0.101 | 152.4 | 94.2 | 390.0 | VALID |
| target_30_50ms | 4 | stage_wave | 4 | heterogeneous | 4 | 9.900 | 415.690 | 0.024 | 620.3 | 460.3 | 3936.1 | VALID |
| target_30_50ms | 8 | stage_wave | 4 | heterogeneous | 4 | 13.026 | 472.527 | 0.029 | 545.1 | 336.6 | 2716.8 | VALID |
| target_30_50ms | 4 | task_level | 1 | heterogeneous | 4 | 3.152 | 478.064 | 0.011 | 210.3 | 79.7 | 457.6 | VALID |
| target_30_50ms | 8 | task_level | 1 | heterogeneous | 8 | 3.154 | 911.282 | 0.005 | 225.8 | 115.4 | 601.7 | VALID |
| target_30_50ms | 4 | task_level | 2 | heterogeneous | 4 | 3.151 | 445.320 | 0.016 | 359.8 | 193.1 | 1247.7 | VALID |
| target_30_50ms | 8 | task_level | 2 | heterogeneous | 8 | 3.154 | 939.055 | 0.006 | 446.4 | 255.6 | 1843.2 | VALID |
| target_60_100ms | 4 | partition_local | 1 | heterogeneous | 4 | 16.547 | 92.499 | 0.336 | 22.1 | 7.8 | 31.5 | VALID |
| target_60_100ms | 4 | partition_local | 2 | heterogeneous | 4 | 30.036 | 105.003 | 0.382 | 33.8 | 22.2 | 63.4 | VALID |
| target_60_100ms | 4 | stage_wave | 1 | heterogeneous | 1 | 6.200 | 446.909 | 0.024 | 96.6 | 62.4 | 219.3 | VALID |
| target_60_100ms | 4 | stage_wave | 1 | heterogeneous | 2 | 12.354 | 213.088 | 0.091 | 48.5 | 30.8 | 94.2 | VALID |
| target_60_100ms | 4 | stage_wave | 1 | heterogeneous | 4 | 37.481 | 116.460 | 0.276 | 28.1 | 16.9 | 49.8 | VALID |
| target_60_100ms | 4 | stage_wave | 2 | heterogeneous | 1 | 6.201 | 353.339 | 0.039 | 173.9 | 119.0 | 499.6 | VALID |
| target_60_100ms | 4 | stage_wave | 2 | heterogeneous | 2 | 25.827 | 244.299 | 0.101 | 161.7 | 110.4 | 450.6 | VALID |
| target_60_100ms | 4 | stage_wave | 2 | heterogeneous | 4 | 25.828 | 262.463 | 0.094 | 164.3 | 111.2 | 458.2 | VALID |
| target_60_100ms | 4 | stage_wave | 4 | heterogeneous | 4 | 19.686 | 389.737 | 0.051 | 427.3 | 284.1 | 1925.2 | VALID |
| target_60_100ms | 4 | task_level | 1 | heterogeneous | 4 | 6.201 | 439.638 | 0.024 | 94.8 | 57.8 | 207.3 | VALID |
| target_60_100ms | 4 | task_level | 2 | heterogeneous | 4 | 6.203 | 389.927 | 0.035 | 197.0 | 123.5 | 563.9 | VALID |
| target_8_12ms | 4 | partition_local | 1 | heterogeneous | 4 | 2.128 | 93.476 | 0.043 | 144.8 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_8_12ms | 8 | partition_local | 1 | heterogeneous | 8 | 2.128 | 112.827 | 0.060 | 104.4 | 55.9 | 218.7 | VALID |
| target_8_12ms | 4 | partition_local | 2 | heterogeneous | 4 | 3.832 | 91.634 | 0.056 | 179.2 | 81.2 | 406.0 | VALID |
| target_8_12ms | 8 | partition_local | 2 | heterogeneous | 8 | 2.128 | 110.815 | 0.072 | 186.9 | 208.4 | 785.0 | VALID |
| target_8_12ms | 4 | stage_wave | 1 | heterogeneous | 1 | 0.807 | 434.831 | 0.003 | 729.9 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_8_12ms | 8 | stage_wave | 1 | heterogeneous | 1 | 0.809 | 889.081 | 0.001 | 868.1 | 494.2 | 5652.7 | VALID |
| target_8_12ms | 4 | stage_wave | 1 | heterogeneous | 2 | 1.582 | 235.458 | 0.010 | 403.6 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_8_12ms | 8 | stage_wave | 1 | heterogeneous | 2 | 1.582 | 452.629 | 0.005 | 458.2 | 292.4 | 2090.1 | VALID |
| target_8_12ms | 4 | stage_wave | 1 | heterogeneous | 4 | 4.865 | 126.456 | 0.032 | 234.0 | 64.0 | 447.7 | VALID |
| target_8_12ms | 8 | stage_wave | 1 | heterogeneous | 4 | 3.154 | 258.972 | 0.016 | 270.4 | 185.1 | 956.2 | VALID |
| target_8_12ms | 4 | stage_wave | 2 | heterogeneous | 1 | 0.805 | 461.196 | 0.004 | 1242.0 | 713.8 | 10821.6 | VALID |
| target_8_12ms | 8 | stage_wave | 2 | heterogeneous | 1 | 0.807 | 932.588 | 0.002 | 1549.8 | 563.1 | 10838.9 | VALID |
| target_8_12ms | 4 | stage_wave | 2 | heterogeneous | 2 | 3.272 | 230.728 | 0.014 | 668.2 | 373.7 | 3538.5 | VALID |
| target_8_12ms | 8 | stage_wave | 2 | heterogeneous | 2 | 1.581 | 490.028 | 0.006 | 1066.1 | 513.9 | 7058.2 | VALID |
| target_8_12ms | 4 | stage_wave | 2 | heterogeneous | 4 | 3.272 | 231.111 | 0.014 | 668.3 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_8_12ms | 8 | stage_wave | 2 | heterogeneous | 4 | 4.856 | 198.912 | 0.025 | 394.9 | 373.5 | 2243.4 | VALID |
| target_8_12ms | 4 | stage_wave | 4 | heterogeneous | 4 | 2.499 | 414.591 | 0.006 | 1662.5 | 932.5 | 18098.1 | VALID |
| target_8_12ms | 8 | stage_wave | 4 | heterogeneous | 4 | 3.276 | 466.410 | 0.007 | 1397.4 | 848.2 | 14098.4 | VALID |
| target_8_12ms | 4 | task_level | 1 | heterogeneous | 4 | 0.806 | 439.914 | 0.003 | 736.2 | n.a. | n.a. | INSUFFICIENT_ENERGY_SAMPLES |
| target_8_12ms | 8 | task_level | 1 | heterogeneous | 8 | 0.806 | 892.042 | 0.001 | 868.3 | 482.3 | 5538.4 | VALID |
| target_8_12ms | 4 | task_level | 2 | heterogeneous | 4 | 0.806 | 460.569 | 0.004 | 1226.7 | 702.4 | 10545.8 | VALID |
| target_8_12ms | 8 | task_level | 2 | heterogeneous | 8 | 0.807 | 910.918 | 0.002 | 1547.5 | 1255.8 | 22237.4 | VALID |

### Representative figures

The same 4-partition, target_15_25ms logical DAG is shown with task-level, wave-2, and wave-4 region formation. Validation-only nodes are pink.

- [region_plan_gnn_4p_target_15_25ms_stage_wave_wave2_g1_heterogeneous.svg](figures/gnn_crossover/region_plan_gnn_4p_target_15_25ms_stage_wave_wave2_g1_heterogeneous.svg)
- [region_plan_gnn_4p_target_15_25ms_stage_wave_wave2_g1_uniform_mid.svg](figures/gnn_crossover/region_plan_gnn_4p_target_15_25ms_stage_wave_wave2_g1_uniform_mid.svg)
- [region_plan_gnn_4p_target_15_25ms_stage_wave_wave4_g1_heterogeneous.svg](figures/gnn_crossover/region_plan_gnn_4p_target_15_25ms_stage_wave_wave4_g1_heterogeneous.svg)
- [region_plan_gnn_4p_target_15_25ms_task_level_wave4_g1_heterogeneous.svg](figures/gnn_crossover/region_plan_gnn_4p_target_15_25ms_task_level_wave4_g1_heterogeneous.svg)
- [logical_dag_gnn_4p_target_15_25ms_stage_wave_wave2_g1_heterogeneous.svg](figures/gnn_crossover/logical_dag_gnn_4p_target_15_25ms_stage_wave_wave2_g1_heterogeneous.svg)
- [logical_dag_gnn_4p_target_15_25ms_stage_wave_wave2_g1_uniform_mid.svg](figures/gnn_crossover/logical_dag_gnn_4p_target_15_25ms_stage_wave_wave2_g1_uniform_mid.svg)
- [logical_dag_gnn_4p_target_15_25ms_stage_wave_wave4_g1_heterogeneous.svg](figures/gnn_crossover/logical_dag_gnn_4p_target_15_25ms_stage_wave_wave4_g1_heterogeneous.svg)
- [logical_dag_gnn_4p_target_15_25ms_task_level_wave4_g1_heterogeneous.svg](figures/gnn_crossover/logical_dag_gnn_4p_target_15_25ms_task_level_wave4_g1_heterogeneous.svg)
- [region_dependency_graph_gnn_4p_target_15_25ms_stage_wave_wave2_g1_heterogeneous.svg](figures/gnn_crossover/region_dependency_graph_gnn_4p_target_15_25ms_stage_wave_wave2_g1_heterogeneous.svg)
- [region_dependency_graph_gnn_4p_target_15_25ms_stage_wave_wave2_g1_uniform_mid.svg](figures/gnn_crossover/region_dependency_graph_gnn_4p_target_15_25ms_stage_wave_wave2_g1_uniform_mid.svg)
- [region_dependency_graph_gnn_4p_target_15_25ms_stage_wave_wave4_g1_heterogeneous.svg](figures/gnn_crossover/region_dependency_graph_gnn_4p_target_15_25ms_stage_wave_wave4_g1_heterogeneous.svg)
- [region_dependency_graph_gnn_4p_target_15_25ms_task_level_wave4_g1_heterogeneous.svg](figures/gnn_crossover/region_dependency_graph_gnn_4p_target_15_25ms_task_level_wave4_g1_heterogeneous.svg)
- [region_timeline_gnn_4p_target_15_25ms_stage_wave_wave2_g1_heterogeneous.svg](figures/gnn_crossover/region_timeline_gnn_4p_target_15_25ms_stage_wave_wave2_g1_heterogeneous.svg)
- [region_timeline_gnn_4p_target_15_25ms_stage_wave_wave2_g1_uniform_mid.svg](figures/gnn_crossover/region_timeline_gnn_4p_target_15_25ms_stage_wave_wave2_g1_uniform_mid.svg)
- [region_timeline_gnn_4p_target_15_25ms_stage_wave_wave4_g1_heterogeneous.svg](figures/gnn_crossover/region_timeline_gnn_4p_target_15_25ms_stage_wave_wave4_g1_heterogeneous.svg)
- [region_timeline_gnn_4p_target_15_25ms_task_level_wave4_g1_heterogeneous.svg](figures/gnn_crossover/region_timeline_gnn_4p_target_15_25ms_task_level_wave4_g1_heterogeneous.svg)
- [energy_improvement_vs_ratio.svg](figures/gnn_crossover/energy_improvement_vs_ratio.svg)
- [edp_improvement_vs_ratio.svg](figures/gnn_crossover/edp_improvement_vs_ratio.svg)

The timeline colors are blue=region execution, green=P2P, red=DVFS transition, with yellow sampled-clock points. The primary crossover plot is reproducible directly from `gnn_crossover_results.csv`; positive delta means heterogeneous is slower/more expensive than its best same-structure uniform baseline.

### Measured transition ordering

```mermaid
sequenceDiagram
    participant H as Host
    participant G0 as GPU0
    H->>G0: R0 2520 -> 720 MHz
    Note over G0: 4492577834790554..4492577849372106
    H->>G0: R1 720 -> 2520 MHz
    Note over G0: 4492577870166655..4492577883713527
    H->>G0: R3 2520 -> 720 MHz
    Note over G0: 4492577888002892..4492577894998541
    H->>G0: R4 720 -> 2520 MHz
    Note over G0: 4492577900357241..4492577910491560
    H->>G0: R0 2520 -> 720 MHz
    Note over G0: 4492577928230070..4492577934929623
    H->>G0: R1 720 -> 2520 MHz
    Note over G0: 4492577946477693..4492577953785369
    H->>G0: R3 2520 -> 720 MHz
    Note over G0: 4492577958066755..4492577968282713
    H->>G0: R4 720 -> 2520 MHz
    Note over G0: 4492577973029639..4492577987892006
    H->>G0: R0 2520 -> 720 MHz
    Note over G0: 4492577992173677..4492578005766844
    H->>G0: R1 720 -> 2520 MHz
    Note over G0: 4492578017288226..4492578029432420
    H->>G0: R3 2520 -> 720 MHz
    Note over G0: 4492578033737790..4492578048068961
    H->>G0: R4 720 -> 2520 MHz
    Note over G0: 4492578052815561..4492578067721277
    H->>G0: R0 2520 -> 720 MHz
    Note over G0: 4492578071990626..4492578091694404
    H->>G0: R1 720 -> 2520 MHz
    Note over G0: 4492578103294606..4492578110836647
    H->>G0: R3 2520 -> 720 MHz
    Note over G0: 4492578115125985..4492578129341123
    H->>G0: R4 720 -> 2520 MHz
    Note over G0: 4492578134092204..4492578149115094
```

### GNN answers

1. The old makespan accounting was incomplete for scientific interpretation because it did not expose per-replay wall bounds and region/P2P/DVFS components. The repaired wall clock is the primary replay time.
2. Yes. The repaired host interval surrounds every transition call, required wait, enqueue, GPU completion wait, and direct-P2P operation.
3. The practical threshold is read from `useful_over_transition`: ratios below one remain transition-dominated; ratios several times above one are the only plausible amortisation regime. No crossover is declared unless a measured plan improves against its uniform baseline.
4. The empirical classification is generated from the repaired crossover table and is intentionally not forced by target dimensions.
5. Legacy aggregate rows are retained in `repaired_gnn_plan_results.csv`, but energy/EDP and latency-constrained winners are withdrawn pending the v2 audit; that CSV does not calculate latency-constrained winners.
6. One, two, and four GPU placement changes the useful ready-set width and the transition count. Wave coarsening trades fewer transitions for fewer concurrently ready regions.
7. The measured region/plan timelines and `gnn_crossover_summary.csv` expose this loss rather than assuming it.

GNN classification: **DVFS amortisation unresolved after accounting repair**. The old global useful/transition ratio cannot support a crossover verdict.

## Stage 2: DLRM communication time/energy

The object-cut byte estimator is retained. The directional P2P curve supplies a simple time/energy estimate without bypassing CUDASTF logical_data. `dlrm_communication_edges.csv` is broken down by object, producer/consumer region, source/destination GPU, bytes, predicted time, and predicted energy.

| Plan | GPUs | Predicted bytes | Actual bytes | Predicted P2P ms | Measured P2P ms | Time error ms | Energy model |
|---|---:|---:|---:|---:|---:|---:|---|
| dlrm_dvfs_structured_g1_heterogeneous | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_dvfs_structured_g1_uniform_high | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_dvfs_structured_g1_uniform_mid | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_monolithic_g1_uniform_high | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_monolithic_g1_uniform_low | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_monolithic_g1_uniform_mid | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_semantic_coarse_g1_heterogeneous | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_semantic_coarse_g1_uniform_high | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_semantic_coarse_g1_uniform_mid | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_task_level_g1_heterogeneous | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_task_level_g1_uniform_high | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_task_level_g1_uniform_mid | 1 | 0 | 0.0 | 0.000 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_dvfs_structured_g2_heterogeneous | 2 | 134217728 | 134217728.0 | 9.390 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_dvfs_structured_g2_uniform_high | 2 | 134217728 | 134217728.0 | 9.390 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_dvfs_structured_g2_uniform_mid | 2 | 134217728 | 134217728.0 | 9.390 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_semantic_coarse_g2_heterogeneous | 2 | 134217728 | 134217728.0 | 9.390 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_semantic_coarse_g2_uniform_high | 2 | 134217728 | 134217728.0 | 9.390 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_semantic_coarse_g2_uniform_mid | 2 | 134217728 | 134217728.0 | 9.390 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_task_level_g2_heterogeneous | 2 | 134217728 | 134217728.0 | 9.390 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_task_level_g2_uniform_high | 2 | 134217728 | 134217728.0 | 9.390 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_task_level_g2_uniform_mid | 2 | 134217728 | 134217728.0 | 9.390 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_dvfs_structured_g4_heterogeneous | 4 | 201326592 | 201326592.0 | 14.204 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_dvfs_structured_g4_uniform_high | 4 | 201326592 | 201326592.0 | 14.204 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_dvfs_structured_g4_uniform_mid | 4 | 201326592 | 201326592.0 | 14.204 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_semantic_coarse_g4_heterogeneous | 4 | 201326592 | 201326592.0 | 14.204 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_semantic_coarse_g4_uniform_high | 4 | 201326592 | 201326592.0 | 14.204 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_semantic_coarse_g4_uniform_mid | 4 | 201326592 | 201326592.0 | 14.204 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_task_level_g4_heterogeneous | 4 | 201326592 | 201326592.0 | 14.204 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_task_level_g4_uniform_high | 4 | 201326592 | 201326592.0 | 14.204 | n.a. | n.a. | directional Uranus P2P curve |
| dlrm_task_level_g4_uniform_mid | 4 | 201326592 | 201326592.0 | 14.204 | n.a. | n.a. | directional Uranus P2P curve |

The legacy DLRM region-plan figure is `figures/dlrm_communication/region_plan.svg`; red dependency edges carry logical byte labels. A one-GPU plan has zero predicted/actual P2P. The ranking in `dlrm_placement_prediction.csv` is withdrawn: it is not an independent placement prediction.
The DLRM logical DAG and collapsed dependency graph are retained beside that figure in `figures/dlrm_communication/`.
The predicted-vs-measured transfer-time plot is `figures/dlrm_communication/predicted_vs_measured_time.svg`.
The directional source curve from job 258701 is retained at `p2p_curve/transfer_summary.csv`. The existing DLRM plan binary did not emit per-replay P2P CUDA events, so plan-level measured P2P time is marked `n.a.`; the curve remains the independent time/energy estimator.

### Directional P2P curve (job 258701)

| Direction | Size MiB | Median time ms | Median pair energy mJ |
|---|---:|---:|---:|
| 0→1 | 1 | 0.058 | 9.50 |
| 0→1 | 4 | 0.339 | 36.84 |
| 0→1 | 16 | 1.327 | 143.25 |
| 0→1 | 64 | 4.695 | 766.47 |
| 0→1 | 128 | 8.444 | 1442.89 |

### DLRM answers

1. Predicted bytes are cross-checked against runtime peer-copy bytes in `dlrm_communication_cost_results.csv`.
2. Transfer time/energy versus size is measured directly by job 258701. Object-level plan timing is unavailable because the existing DLRM executable predates the direct-P2P CUDA-event fields.
3. The communication model is byte-validated and directionally time-characterized, but placement prediction is not yet independent. Measured total already includes communication and must not be reused as a candidate-independent compute estimate.
4. No multi-GPU configuration is promoted unless the measured total time/energy supports it.

DLRM classification: **COMMUNICATION MODEL USEFUL (BYTE-CHECKED; TIME UNAVAILABLE)**.

## Output files

- `timing_accounting_audit.csv`
- `gnn_crossover_results.csv`, `gnn_region_results.csv`, `gnn_crossover_summary.csv`
- `dlrm_communication_edges.csv`, `dlrm_communication_cost_results.csv`, `dlrm_placement_prediction.csv`
- `figures/gnn_crossover/` and `figures/dlrm_communication/`
- `raw_telemetry/<workload>/<plan_id>/`

## Final decision

**NOT READY FOR OPTIMIZER**. GNN heterogeneous DVFS remains transition-dominated in this measured range, and DLRM plan-level P2P timing still needs the repaired event-instrumented replay path. No optimizer or Transformer work was started.
