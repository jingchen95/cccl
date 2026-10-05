# GNN/DLRM Measurement Repair V2

## Executive Summary

The repair code is implemented, eight host regression tests pass, and the targeted CUDA executable compiled successfully on Minerva. Hardware validation is **not complete**. Exclusive Uranus job **272179** contains only the 22-case compact subset and is currently pending with Slurm reason `Priority`; no measurement was run outside its allocation.

The existing raw results were not modified. Six selected legacy plans were analyzed read-only into `measurement_repair_v2_baseline_final/`. Its audit has **25 FAIL** entries identifying validation-induced transitions in the old partition-local plan, and **34 NOT_AVAILABLE** entries identifying missing legacy energy-batch/per-copy/replay evidence. These are failures or gaps in the legacy measurements, not a claim that the new hardware validation passed.

**DVFS amortisation is unresolved after accounting repair.** No energy/EDP crossover, latency-constrained winner, or independent placement winner is claimed. No full sweep, optimizer, JOSS-inspired model, Transformer experiment, commit, or push was started.

## Changes and validation

| Issue | Root cause | Fix | Validation evidence | Status |
|---|---|---|---|---|
| A: transition accounting | All measured replays summed, then divided by a batch factor | Join executor replay ID, verify wall containment/counts, emit replay/GPU rows, aggregate medians | Synthetic two-replay test yields 2/4 ms, median 3 ms; cross-replay timestamp contamination fails | Host PASS; GPU pending |
| B: amortisation | Global GPU work divided by transition count | Per-replay/per-GPU frequency epochs; application-only event work divided by incoming application clock API duration | `frequency_epochs.csv`, `plan_gpu_transition_statistics.csv`; mixed validation/application legacy graphs emit n.a. | Implemented; crossover unresolved |
| C: validation transitions | Mixed application regions request MID, READOUT requests HIGH | Validation-only targets absent (CSV zero); runtime also suppresses validation-only targets; OUTPUT separated from partition-local application regions | Generator tests; legacy partition-local audit detects 25 affected measured replays | Host PASS; GPU pending |
| D: energy | Zero counter deltas or positive-only medians | Complete DAG batches >=1 s, extending to 5 s if unresolved; record every GPU counter endpoint and actual replay count; >=5 independent batches; any unresolved batch invalidates aggregate energy/EDP | Zero/short-window regression tests; legacy energy remains n.a. | Host PASS; adaptive GPU batches pending |
| E: DLRM timing | Old executable lacks replay-level copy timing | Read per-copy CUDA events after completion and before re-recording; retain direction, bytes, event handles and duration | CUDA target compiled; 1/2/4-GPU replay audit queued | GPU pending; copy union unavailable |
| F: placement prediction | Measured total reused as compute, then communication added again | Keep measured total separate from modeled directional communication; no compute subtraction or independent ranking | New tables have n.a. independent compute/winner fields | Implemented |
| G: visualization/barriers | Multiple replays mixed; host enqueue implied GPU start; barriers universally denied | One measured replay, explicit schematic label, telemetry containment and replay filters; added ordering derived from quotient reachability minus task reachability | `figures/<plan_id>/`; reachability regression test | Host PASS; absolute GPU intervals unavailable |
| H: report claims | Legacy rows assigned PASS; unsupported winners/verdicts | Explicit PASS/FAIL/NOT_AVAILABLE audits; conservative report and matched comparison gates; historical claims marked superseded | Reproducible current audit/report | Implemented |

## Accounting and epoch definitions

Raw launch and transition records now include separate `replay_id`, energy-batch `iteration`, and `warmup` fields. Transitions additionally retain wait start, API start/end, duration, GPU, old/new requested frequency and triggering region. Telemetry also records replay ID; samples must satisfy both replay ID and host-wall containment when visualized.

`replay_gpu_accounting.csv` reports each GPU's transition count, sum, median and replay wall time. `plan_gpu_transition_statistics.csv` takes medians across these replay rows. `transitions.csv` retains individual measured transitions. There is no energy-batch divisor.

An epoch starts after its incoming application clock API and ends when the next application clock API starts (or at replay end). The preceding synchronization wait remains in the old-frequency epoch: queued useful GPU work may finish during that wait. Its numerator is the sum of separable application-region CUDA-event durations enqueued in that epoch on that GPU. OUTPUT/READOUT/VERIFY_COPYOUT do not contribute. Its denominator is **only its incoming application clock API duration**; synchronization waits overlap preceding work and are not charged twice. An initial epoch without an incoming transition has an n.a. ratio. Multi-GPU values remain separate; distribution statistics do not divide global GPU work by global clock overhead.

This is an event-work/transition-cost ratio, **not** overlap-aware elapsed execution time or a predicted makespan. The current executor uses one stream per GPU. Without a separable application event interval, useful work is n.a. rather than subtracting an invented validation proxy. Sampled epoch clocks describe GPU state in host time, not the achieved clock of a precisely timestamped region.

The old `gnn_4p_target_15_25ms_stage_wave_wave2_g1_heterogeneous` aggregate reported 233.7973794 ms of transitions. Rejoining its 25 measured replay rows gives a **49.253588 ms per-replay median**. These use different aggregation semantics; the old aggregate must not be interpreted as one replay's transition overhead. The repaired one-GPU check compares event work plus copy durations plus clock API durations against wall time, without adding DVFS waits again.

## Energy semantics

`energy_batches.csv` retains counter before/after/delta per GPU, actual batch replay count, batch window, normalized energy and resolution status. The runtime extends complete-DAG batches until minimum replay count and >=1 s are met, checking positive deltas on every participating GPU; unresolved counters may extend the window to 5 s. All five independent batches contribute, or aggregate energy and EDP are n.a. Medians, min/max and IQR are reported; zero batches are never discarded to select only positive measurements.

Replay wall time is measured around execute/wait only. Whole-participating-GPU energy spans the batch and therefore includes clock transitions, host/control and inter-replay diagnostic gaps. These semantics are explicitly different. Materialization is reported separately. Counter stability/dispersion still needs the queued hardware evidence; the report does not assert it based on code alone.

## DLRM communication

The fixed validated fixture remains FP32: batch 131072, dense/bottom width 512, four embedding branches of width 128, table rows 1048576, top width 256. Byte predictions derive from producer/consumer placement and these shapes, independently of copy counters. Shape/configuration mismatch produces n.a.

| Matched legacy task-level plan | Predicted bytes | Actual bytes | Modeled directional copy-time sum | Measured replay copy time |
|---|---:|---:|---:|---|
| 1 GPU, uniform MID (1755 MHz) | 0 | 0 | 0 ms | n.a. (legacy replay timing absent) |
| 2 GPUs, uniform MID | 134217728 (128 MiB) | 134217728 | 9.389818 ms | n.a. |
| 4 GPUs, uniform MID | 201326592 (192 MiB) | 201326592 | 14.204148 ms | n.a. |

These model values come from the completed directional Uranus transfer curve, not a placement-time prediction. New raw `p2p_copies.csv` will provide replay/region/copy index, source/destination, bytes, event handles and per-copy elapsed CUDA time. The recorder does **not** retain an authoritative logical object ID; that field remains empty. Neither copy-event handles nor event durations provide a common absolute GPU time origin, so communication union/critical-path time and object-level measured timing remain n.a. Copy-duration sums are never subtracted from total makespan to manufacture an independent compute model.

**The communication model is byte-validated and time-characterized, but placement prediction is not yet independent.**

## Compact hardware gate

Job 272179 requests `--exclusive --nodelist=uranus --gres=gpu:L40s:4`; it does not raise power limits. Before measurements it checks for existing GPU processes, reruns the content-verified directed P2P audit, and injects one post-replay failure to test clock reset during unwinding. Root-owned temporary raw directories are preserved, not deleted. Normal and error exits also have a reset safeguard.

The generated manifest contains:

- GNN: three existing work points (32768/128/256, 131072/256/512, 524288/256/512 rows/features/output), four partitions, nnz/row 32, stage-wave size 2, 1/2 GPUs, uniform MID/HIGH and genuine heterogeneous LOW/HIGH: 18 cases.
- GNN: one partition-local mixed-operator MID compromise diagnostic, not evidence of heterogeneous DVFS: 1 case.
- DLRM: unchanged task-level structure, uniform MID, 1/2/4 GPUs: 3 cases.

Each case has separate numerical-verification and measurement modes, warmup, five measured energy batches, and graphExec reuse. The batch job marks PASS only after every derived audit check passes. It does not rerun the 248-plan sweep.

## Files changed / added

Source files:

1. `cudax/include/cuda/experimental/__stf/graph/planned_graph_ctx.cuh` — per-copy timing diagnostic API; pre-existing user edits preserved.
2. `research_spikes/gnn_dlrm_full_dag/src/planned_mixed_dags.cu` — replay/warmup IDs, energy windows/counters, copy diagnostics, validation-clock guard and error-reset probe.
3. `research_spikes/gnn_dlrm_full_dag/scripts/generate_crossover_plans.py` — absent validation clocks, split correctness tails, classifications, exclusive-create plans.
4. `research_spikes/gnn_dlrm_full_dag/scripts/analyze_repaired.py` — v2 entry point.
5. `research_spikes/gnn_dlrm_full_dag/scripts/plot_repaired.py` — v2 entry point.
6. `research_spikes/gnn_dlrm_full_dag/scripts/write_repaired_report.py` — v2 entry point.
7. `research_spikes/gnn_dlrm_full_dag/scripts/collect_and_analyze_repaired.sh` — disjoint new output; no in-place legacy analysis.
8. `research_spikes/gnn_dlrm_full_dag/scripts/measurement_repair_v2.py` — new immutable-input scientific analyzer/report/figures.
9. `research_spikes/gnn_dlrm_full_dag/scripts/test_measurement_repair_v2.py` — eight regression tests.
10. `research_spikes/gnn_dlrm_full_dag/scripts/generate_compact_v2.py` — 22-case manifest.
11. `research_spikes/gnn_dlrm_full_dag/scripts/uranus_measurement_repair_v2.sbatch` — exclusive compact hardware gate.

Documentation: this report; supersession/retraction notices in `GNN_DLRM_REGION_SCALING_REPORT.md` and `GNN_DVFS_CROSSOVER_REPAIRED_REPORT.md`. New plans are under `plans_measurement_repair_v2/`; previous plans/results are untouched.

## Reproducible outputs

Current read-only legacy audit: [measurement_repair_v2_baseline_final/measurement_repair_v2_audit.csv](measurement_repair_v2_baseline_final/measurement_repair_v2_audit.csv). Its generated report includes the exact selected-plan command. That directory contains per-replay/per-GPU transitions, frequency epochs, region summaries, matched-comparison tables, DLRM predictions, one-replay figures and raw-input SHA256/provenance records. SHA256 checks verify that analysis does not change its inputs. Existing exploratory derived directories are preserved as well; `measurement_repair_v2_baseline_final/` is the current baseline.

Host checks:

```bash
python3 -B -m unittest discover -s research_spikes/gnn_dlrm_full_dag/scripts -p test_measurement_repair_v2.py -v
bash -n research_spikes/gnn_dlrm_full_dag/scripts/uranus_measurement_repair_v2.sbatch
git diff --check
```

Remote run (already submitted once as 272179; do not duplicate while pending):

```bash
ssh minerva 'sbatch /data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/scripts/uranus_measurement_repair_v2.sbatch'
ssh minerva 'squeue -j 272179'
```

Future raw/derived output is `/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/results/measurement_repair_v2_272179/`. Before deployment, remote sources were preserved in `/data/users/chjing/measurement-repair-v2-source-backup.LBnm5X/`.

## Current recommendation

**C. MORE INSTRUMENTATION REQUIRED** — the new instrumentation exists but its exclusive hardware gate is pending. This is a conservative provisional status, not a claim that implementation is complete or the full sweep is cleared. Reassess A/B/C after job 272179 passes/fails and the per-copy/energy/reset evidence has been inspected. Do not start modeling or the optimizer yet.
