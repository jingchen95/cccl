#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tables and SVG plots derived only from the focused result CSVs."""
from html import escape
from pathlib import Path


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                     + ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def plot(output, rows, objective):
    valid = [r for r in rows if isinstance(r["delta_"+objective+"_pct"], (int,float))]
    if not valid: return
    groups = sorted({(r["gpu_count"], r["pattern"]) for r in valid})
    colors = ("#1565c0", "#c62828", "#00897b", "#6a1b9a")
    xs = [r["actual_high_useful_ms"] for r in valid]
    ys = [r["delta_"+objective+"_pct"] for r in valid] + [0]
    xmin, xmax = 0., max(xs)*1.05
    ymin, ymax = min(ys)*1.08, max(5., max(ys)*1.08)
    x = lambda value: 100 + 680*(value-xmin)/(xmax-xmin)
    y = lambda value: 400 - 300*(value-ymin)/(ymax-ymin)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="500">', '<style>text{font:13px Arial}</style>',
           f'<text x="100" y="25">{objective.upper()}: switching benefit versus best matched uniform</text>',
           '<text x="100" y="47">Positive = heterogeneous better; x is measured per-GPU useful duration</text>',
           '<path d="M100 80 V400 H800" fill="none" stroke="black"/>',
           f'<path d="M100 {y(0)} H800" stroke="black" stroke-dasharray="6 4"/>']
    for i in range(6):
        xv, yv = xmax*i/5, ymin+(ymax-ymin)*i/5
        svg.extend([f'<text x="{x(xv)-10}" y="425">{xv:.1f}</text>', f'<text x="20" y="{y(yv)+4}">{yv:.0f}%</text>'])
    for index, group in enumerate(groups):
        data = sorted([r for r in valid if (r["gpu_count"], r["pattern"]) == group], key=lambda r:r["actual_high_useful_ms"])
        points = " ".join(f"{x(r['actual_high_useful_ms']):.2f},{y(r['delta_'+objective+'_pct']):.2f}" for r in data)
        svg.append(f'<polyline points="{points}" fill="none" stroke="{colors[index]}" stroke-width="2"/>')
        for r in data: svg.append(f'<circle cx="{x(r["actual_high_useful_ms"])}" cy="{y(r["delta_"+objective+"_pct"])}" r="4" fill="{colors[index]}"/>')
        svg.append(f'<text x="{100+index*190}" y="465" fill="{colors[index]}">{group[0]} GPU {escape(group[1])}</text>')
    svg += ['<text x="320" y="445">Actual HIGH application work per GPU (ms)</text>', '</svg>']
    (output / f"break_even_{objective}.svg").write_text("\n".join(svg))


def emit(output, plans, results, summary, calibration, validation, transitions):
    for objective in ("time", "energy", "edp"): plot(output, results, objective)
    nonzero = [r for r in validation if r["gpu_count"] > 1]
    if nonzero:
        upper = max(max(r["predicted_additive_edge_ms"], r["measured_copy_duration_sum_ms"],
                        r["old_lookup_additive_ms"] if isinstance(r["old_lookup_additive_ms"], (int, float)) else 0)
                    for r in nonzero)*1.1
        svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="700" height="400">',
               '<style>text{font:13px Arial}</style><text x="60" y="25">DLRM additive P2P copy-duration sums (not communication wall)</text>',
               '<path d="M80 60 V320 H650" fill="none" stroke="black"/>']
        for index, row in enumerate(nonzero):
            for offset, (field, color) in enumerate((("measured_copy_duration_sum_ms", "#1565c0"),
                                                   ("predicted_additive_edge_ms", "#00897b"),
                                                   ("old_lookup_additive_ms", "#c62828"))):
                value = row[field]
                if not isinstance(value, (int, float)): continue
                left, height = 120+index*240+offset*55, value/upper*250
                svg.extend([f'<rect x="{left}" y="{320-height}" width="45" height="{height}" fill="{color}"/>',
                            f'<text x="{left}" y="{310-height}">{value:.2f}</text>'])
            svg.append(f'<text x="{140+index*240}" y="345">{row["gpu_count"]} GPUs</text>')
        svg += ['<text x="80" y="380">Blue: measured / green: recalibrated event lookup / red: old host lookup (ms)</text>', '</svg>']
        (output / "p2p_measured_vs_predicted.svg").write_text("\n".join(svg))
    winners = [r for r in summary if r["first_winning_high_useful_ms"] != "n.a."]
    robust = any(r["range_separated_first_win"] for r in winners)
    unresolved = any(r["interpretation"] == "unresolved_energy" for r in summary)
    dvfs = ("A. CLEAR DVFS SWITCHING CROSSOVER OBSERVED" if robust else
            "B. CROSSOVER EXISTS BUT REQUIRES MORE CHARACTERIZATION" if winners else
            "C. NO CROSSOVER OBSERVED IN TESTED RANGE")
    comm = ("A. SIMPLE DIRECTIONAL LOOKUP IS ADEQUATE AFTER RECALIBRATION" if validation and all(abs(r["additive_error_pct"]) <= 10 for r in validation) else
            "B. DIRECTIONAL LOOKUP NEEDS SIZE-AWARE RECALIBRATION")
    text = ["# DVFS switching break-even and P2P recalibration\n", "## Executive summary\n",
            f"Measured {len(plans)} matched policy plans, {len(results)} controlled comparisons and {len(calibration)} directional P2P points. "
            "Positive deltas mean heterogeneous DVFS beats the objective-specific best uniform. These are measured outcomes, not model predictions.\n",
            "## Protocol and unchanged work\n",
            "Two independent partitions in both 1/2-GPU placements. Per partition: 131072 rows, 32 nnz/row, FP32 feature/output width 512. "
            "Real cusparseSpMM -> 1/2/4/8/16/32 chained cublasSgemm tasks -> optional real SpMM consuming the MLP output. "
            "Normalized constant inputs/weights retain the existing unit-output correctness oracle. No sleeps/spins or artificial logical dependencies. "
            "LOW/MID/HIGH are requested 720/1500/2520 MHz; achieved clocks and power caps remain in raw telemetry and repair_gate/frequency_epochs.csv. "
            "Per-partition stage-major RegionIDs give the existing fixed executor LOW roots before HIGH regions, without changing its scheduler. "
            "Frequency is the only difference between the four matched policies. App DAG and planner membership fingerprints are checked. "
            "Policy order rotates deterministically across work amounts. There is no 4-GPU GNN experiment.\n",
            "Steady LOW->HIGH has a HIGH->LOW wraparound reset at the next replay start. It is charged, not hidden: both patterns require a round trip in a repeated workload. "
            "LOW->HIGH->LOW places the return transition before the real trailing SpMM. A single one-shot transition's time is recorded, "
            "but a one-switch-only batched energy result cannot be isolated by this repeated-workload protocol. No such energy claim is made.\n",
            "Verification is a separate run; measured graphs contain no OUTPUT/READOUT/VERIFY_COPYOUT tasks. "
            "The unchanged repaired loop collects five independent >=1s counter batches, including all participating-GPU energy. "
            "Energy per replay is a batch average, not individually measured replay energy. Wall excludes materialization and inter-replay diagnostic gaps; "
            "whole-GPU batch energy includes those control/diagnostic gaps. Primary wall is median of five within-batch replay medians, giving batches equal weight. "
            "EDP uses median energy * median wall (J ms). Min/max energy and batch-wall dispersion are in plan_statistics.csv. "
            "Range-separated win is deliberately conservative: worst heterogeneous batch below best uniform batch; EDP uses bounds of the products. "
            "These are technical replicate ranges, not confidence intervals. Missing/unresolved energy is n.a., never positive-only filtering.\n",
            "## Measured objective comparisons\n",
            table(["GPUs", "Pattern", "GEMMs per partition", "HIGH useful ms/GPU", "LOW useful ms/GPU", "Into / out HIGH ms/GPU", "Time / energy / EDP benefit %"],
                  [[r["gpu_count"], r["pattern"], r["gemm_tasks"], f"{r['actual_high_useful_ms']:.3f}", f"{r['actual_low_useful_ms']:.3f}",
                    f"{r['transition_into_high_ms']:.3f} / {r['transition_out_of_high_ms']:.3f}",
                    " / ".join(f"{r['delta_'+o+'_pct']:.2f}" if isinstance(r['delta_'+o+'_pct'], (int,float)) else "n.a." for o in ("time","energy","edp"))] for r in results]),
            "\n## Crossover bounds\n",
            table(["GPUs", "Pattern", "Objective", "Previous non-win ms", "First median win ms", "Longest measured ms", "Range separated"],
                  [[r[k] for k in ("gpu_count","pattern","objective","previous_nonwinning_high_useful_ms","first_winning_high_useful_ms","longest_tested_high_useful_ms","range_separated_first_win")] for r in summary]),
            "\nFor each n.a. first-win entry with resolved energy, no crossover was observed up to its listed longest actual useful duration. "
            "Other entries bound the observed zero crossing between the preceding non-winning and first winning point, without interpolation. "
            "Patterns have different LOW work because the third island is real work; only comparisons within a pattern are exactly matched. "
            "All useful-work columns retain per-GPU values; they are not summed into an invented multi-GPU wall time.\n",
            "## Planner-useful rule and previous losses\n",
            table(["GPU", "Old MHz", "New MHz", "Samples", "Median ms", "IQR ms", "p95 ms", "Min / max ms"],
                  [[r["gpu"], r["old_mhz"], r["new_mhz"], r["samples"], f"{r['median_ms']:.3f}", f"{r['iqr_ms']:.3f}",
                    f"{r['p95_ms']:.3f}", f"{r['min_ms']:.3f} / {r['max_ms']:.3f}"] for r in transitions]),
            "\nTransition statistics pool individual non-warmup API calls by GPU/direction across the tested cases; "
            "they describe API latency variability, not an independently measured transition energy. Per-replay accounting remains separate.\n",
            "For TIME on one GPU, switch only when independently estimated application execution saving exceeds extra non-application wall overhead plus a variability guard band. "
            "Results expose application_time_saving_vs_fastest_uniform_ms and extra_nonapplication_overhead_ms as a decomposition of measured runs, "
            "not an independent predictive model. A useful guard band can be a high quantile of observed transition/API overhead for the same direction and state, "
            "but no universal constant is installed. For ENERGY/EDP, compare whole-interval counter energy and objective-specific best uniform, not just saved execution time. "
            "Transition energy alone is unavailable from the current NVML batching; no proxy is invented. "
            "Raw duration alone ignores frequency sensitivity and asymmetric island work; predicted execution saving is the more relevant quantity for a future decision rule. "
            "This experiment does not statistically validate an online predictor. No threshold is assumed to work across operators/objectives.\n",
            "The previous plans enlarged LOW SpMM work but retained small HIGH GEMM islands. They paid multi-ms transitions for little HIGH-sensitive benefit. "
            "The present sweep varies HIGH work explicitly, keeps LOW dimensions fixed and directly tests measured net benefit. "
            "One-way versus round-trip differences and one- versus two-GPU behavior can be read from the objective-specific crossover table, "
            "not from target work-scale labels.\n",
            "## Communication mismatch investigation\n",
            "The old lookup has an exact 64-MiB point for each relevant direction: no size extrapolation, latency/bandwidth fit or repeated-startup correction is used. "
            "The old analyzer linearly interpolates only between sizes; at 64 MiB it selects the measured point directly. "
            "There are genuinely two/three 64-MiB transfers, not duplicate logical-byte counts. "
            "Directions 1/2/3->0 match the plans. Comparing additive copy-duration SUMS cannot be explained by cross-copy overlap alone. "
            "The old profiler uses host steady-clock enqueue-to-completion under unlocked clocks; runtime records per-copy CUDA events with locked requested 1755 MHz. "
            "The new probe preserves the same memcpy primitive, destination stream and 0x5a full-content check, and records both host/event times at unlocked/1500/1755 states. "
            "It therefore tests timing semantics and clock/context differences rather than applying a 0.63 multiplier. "
            "Absence of contemporaneous achieved-clock telemetry in the old curve prevents attributing its entire historical error to one cause with certainty.\n",
            table(["Direction", "Requested MHz (0=unlocked)", "64 MiB event ms", "Host ms", "Source / destination endpoint MHz"],
                  [[f"{r['src_gpu']}->{r['dst_gpu']}", r["requested_clock_mhz"], f"{r['median_copy_ms']:.3f}",
                    f"{r['host_median_copy_ms']:.3f}", f"{r['achieved_src_end_mhz']} / {r['achieved_dst_end_mhz']}"]
                   for r in calibration if r["bytes"] == 64*2**20]),
            table(["GPUs", "Bytes MiB", "Old lookup sum ms", "New event lookup sum ms", "Runtime event sum ms", "New error %"],
                  [[r["gpu_count"], r["actual_bytes"]/2**20, r["old_lookup_additive_ms"], r["predicted_additive_edge_ms"],r["measured_copy_duration_sum_ms"],r["additive_error_pct"]] for r in validation]),
            "\nAll calibration rows include measured host/event latency, achieved endpoint clocks, transfer bandwidth and reliable pair-energy deltas where available. "
            "Use 1755 rows to validate job 272179, not 1500 merely because the new GNN MID is 1500. "
            "The 1500 calibration is retained for future matched-state application experiments. "
            "All relevant DLRM transfers execute in one interaction region's GPU0 stream, so the resource-aware serial-destination estimate equals additive edge cost. "
            "This does not make additive edge cost generic communication wall time. Exact common-origin communication union, object-ID timing, independent compute prediction "
            "and placement prediction remain n.a. Source/destination/bytes and measured per-copy durations are retained.\n",
            "## Reproduce\n",
            "```bash\npython3 -B research_spikes/dvfs_break_even/analyze.py --root RESULTS_ROOT --output NEW_DERIVED_DIR \\\n  --dlrm-raw research_spikes/gnn_dlrm_full_dag/results/measurement_repair_v2_272179/runs \\\n  --legacy-p2p research_spikes/gnn_dlrm_full_dag/results/dlrm_p2p_258701/curve/transfer_summary.csv\n```\n",
            "Source SHA256 and Slurm allocation records are captured by the job; analyzed inputs are hashed before/after. "
            "All raw measurements are immutable. No full historical sweep, optimizer, full-curve DVFS model, Transformer or NCU study was started.\n",
            "## Final decisions\n",
            ("Energy is unresolved: the DVFS median classification below applies only to available objectives, not an energy conclusion.\n" if unresolved else ""),
            dvfs + "\n\n" + comm]
    (output / "DVFS_BREAK_EVEN_AND_P2P_REPORT.md").write_text("\n\n".join(text) + "\n")
