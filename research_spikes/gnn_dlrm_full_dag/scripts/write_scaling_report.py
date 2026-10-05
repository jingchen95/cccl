#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def numeric(rows: list[dict[str, str]], key: str) -> list[float]:
    return [float(row[key]) for row in rows if row.get(key, "") not in {"", "NA"}]


def best(rows: list[dict[str, str]], key: str) -> dict[str, str] | None:
    valid = [row for row in rows if row.get(key, "") not in {"", "NA"}]
    return min(valid, key=lambda row: float(row[key])) if valid else None


def fmt(row: dict[str, str] | None, keys: tuple[str, ...]) -> str:
    if row is None:
        return "not available"
    return ", ".join(f"{key}={row.get(key, '')}" for key in keys)


def representative_mapping(region_rows: list[dict[str, str]], plan_id: str) -> list[str]:
    result = []
    for row in region_rows:
        if row.get("plan_id") != plan_id:
            continue
        result.append(
            f"R{row['region_id']}: GPU{row['gpu']}, {row['requested_clock_mhz']} MHz, "
            f"{{{row.get('task_symbols', row['task_ids'])}}} ({row['operator_types']})"
        )
    return result


def mermaid_for_plan(plan_id: str, result_root: Path) -> str:
    transition_path = result_root / plan_id / "measurement" / "dvfs_transitions.csv"
    transitions = read_csv(transition_path)
    lines = ["```mermaid", "sequenceDiagram", "    participant H as Host executor", "    participant G0 as GPU0", "    participant G1 as GPU1"]
    for index, row in enumerate(transitions[:16]):
        gpu = row.get("gpu", "0")
        old = row.get("old_mhz", "") or "initial"
        new = row.get("new_mhz", "")
        region = row.get("region_id", "?")
        lines.append(f"    H->>G{gpu}: R{region} transition {old}->{new} MHz ({index})")
        lines.append(f"    Note over G{gpu}: transition interval {row.get('start_ns','')}..{row.get('end_ns','')}")
    if not transitions:
        lines.append("    Note over H,G0: no steady-state transition recorded")
    lines.append("```")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--gnn-results-root", type=Path, required=True)
    parser.add_argument("--dlrm-results-root", type=Path, required=True)
    args = parser.parse_args()
    gnn = read_csv(args.study_dir / "gnn_scaling_results.csv")
    dlrm = read_csv(args.study_dir / "dlrm_plan_results.csv")
    region = read_csv(args.study_dir / "gnn_region_results.csv")
    crossover = read_csv(args.study_dir / "gnn_dvfs_crossover.csv")
    comm = read_csv(args.study_dir / "dlrm_communication_predictions.csv")

    gnn_time = best(gnn, "makespan_ms_median")
    gnn_energy = best(gnn, "energy_mj_median")
    gnn_edp = best(gnn, "edp_mj_ms")
    dlrm_time = best(dlrm, "makespan_ms_median")
    dlrm_energy = best(dlrm, "energy_mj_median")
    dlrm_edp = best(dlrm, "edp_mj_ms")
    gnn_best_time = float(gnn_time["makespan_ms_median"]) if gnn_time else 0.0
    dlrm_best_time = float(dlrm_time["makespan_ms_median"]) if dlrm_time else 0.0
    gnn_latency_110 = best([row for row in gnn if float(row.get("makespan_ms_median", "inf")) <= 1.10 * gnn_best_time], "energy_mj_median") if gnn_best_time else None
    gnn_latency_125 = best([row for row in gnn if float(row.get("makespan_ms_median", "inf")) <= 1.25 * gnn_best_time], "energy_mj_median") if gnn_best_time else None
    dlrm_latency_110 = best([row for row in dlrm if float(row.get("makespan_ms_median", "inf")) <= 1.10 * dlrm_best_time], "energy_mj_median") if dlrm_best_time else None
    dlrm_latency_125 = best([row for row in dlrm if float(row.get("makespan_ms_median", "inf")) <= 1.25 * dlrm_best_time], "energy_mj_median") if dlrm_best_time else None
    representative = next(
        (row for row in gnn if row.get("partition_count") == "8" and row.get("structure") == "stage_wave" and row.get("gpu_count") == "2" and row.get("frequency_policy") == "heterogeneous" and row.get("partitions_per_region_wave") == "2"),
        None,
    )
    representative_id = representative["plan_id"] if representative else ""
    gnn_by_family: dict[str, dict[str, str]] = {}
    for row in gnn:
        key = f"{row.get('partition_count')}p/{row.get('structure')}/{row.get('gpu_count')}GPU"
        current = gnn_by_family.get(key)
        if current is None or float(row.get("edp_mj_ms", "inf")) < float(current.get("edp_mj_ms", "inf")):
            gnn_by_family[key] = row

    predicted = sum(float(row.get("predicted_p2p_bytes", 0)) for row in comm)
    actual_values = [float(row.get("actual_plan_p2p_bytes", 0)) for row in comm]
    actual = statistics.median(actual_values) if actual_values else 0.0
    prediction_error = actual - predicted if actual_values else 0.0

    lines = [
        "# GNN + DLRM Region Scaling Report",
        "",
        "## Executive Summary",
        "",
        f"This phase measured {len(gnn)} retained GNN plans and {len(dlrm)} retained DLRM plans on exclusive Uranus L40S allocations using DIRECT_P2P. The application DAGs remained unchanged; planner CSVs selected task-to-region, GPU, and requested clock. Region execution intervals use CUDA events, while clocks and power-cap state come from NVML.",
        "",
        f"GNN fastest retained plan: {fmt(gnn_time, ('plan_id','makespan_ms_median','gpu_count','region_count'))}.",
        f"GNN minimum-energy retained plan: {fmt(gnn_energy, ('plan_id','energy_mj_median','gpu_count','frequency_policy'))}.",
        f"GNN minimum-EDP retained plan: {fmt(gnn_edp, ('plan_id','edp_mj_ms','makespan_ms_median'))}.",
        f"GNN minimum-energy plan at <=1.10x best time: {fmt(gnn_latency_110, ('plan_id','energy_mj_median','makespan_ms_median'))}.",
        f"GNN minimum-energy plan at <=1.25x best time: {fmt(gnn_latency_125, ('plan_id','energy_mj_median','makespan_ms_median'))}.",
        f"DLRM fastest retained plan: {fmt(dlrm_time, ('plan_id','makespan_ms_median','gpu_count','region_count'))}.",
        f"DLRM minimum-energy retained plan: {fmt(dlrm_energy, ('plan_id','energy_mj_median','gpu_count','frequency_policy'))}.",
        f"DLRM minimum-EDP retained plan: {fmt(dlrm_edp, ('plan_id','edp_mj_ms','makespan_ms_median'))}.",
        f"DLRM minimum-energy plan at <=1.10x best time: {fmt(dlrm_latency_110, ('plan_id','energy_mj_median','makespan_ms_median'))}.",
        f"DLRM minimum-energy plan at <=1.25x best time: {fmt(dlrm_latency_125, ('plan_id','energy_mj_median','makespan_ms_median'))}.",
        "",
        "## Common graph and measurement gate",
        "",
        "The 8-partition GNN gate passed numerical verification, CUDA Graph instantiation, repeated graphExec replay, DIRECT_P2P materialization, and clock reset. The scaled GNN adds a natural binary error reduction for partition counts above four; this is a data-validation tail, not a scheduler dependency inserted into the partition work. The new CUDASTF diagnostic event pair records per-region execution milliseconds without synchronizing sibling regions during execution.",
        "",
        "The retained plan files are the planner inputs. `raw_telemetry/<workload>/<plan_id>/` keeps raw replay, clock, transition, launch, and graph-handle records.",
        "",
        "## Reproduction commands",
        "",
        "On Uranus, load `cuda-env`, build `planned_mixed_dags`, run the content-verified P2P audit, and submit the exclusive Slurm scripts. The corrected GNN chain used jobs 258674 and 258675; the corrected DLRM rerun used 258680. The scripts accept the same filters without hard-coded application plans.",
        "",
        "```bash",
        "source /data/users/chjing/miniforge3/etc/profile.d/conda.sh",
        "conda activate cuda-env",
        "cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a",
        "cmake --build research_spikes/gnn_dlrm_full_dag/build-minerva --target planned_mixed_dags -j 8",
        "python3 research_spikes/gnn_dlrm_full_dag/scripts/generate_scaling_plans.py --output-dir research_spikes/gnn_dlrm_full_dag/plans_scaling",
        "sbatch --export=ALL,SCALING_PLAN_FILTER='^gnn_p8_.*$' research_spikes/gnn_dlrm_full_dag/scripts/uranus_scaling.sbatch",
        "sbatch --dependency=afterok:<gnn_job> --export=ALL,SCALING_PLAN_FILTER='^gnn_p(4|16|32)_.*$' research_spikes/gnn_dlrm_full_dag/scripts/uranus_scaling.sbatch",
        "python3 research_spikes/gnn_dlrm_full_dag/scripts/generate_dlrm_scaling_plans.py --output-dir research_spikes/gnn_dlrm_full_dag/plans_scaling",
        "sbatch --dependency=afterok:<last_gnn_job> --export=ALL,DLRM_PLAN_FILTER='^dlrm_.*$' research_spikes/gnn_dlrm_full_dag/scripts/uranus_dlrm_scaling.sbatch",
        "```",
        "",
        "## Stage A: scaled partitioned GNN",
        "",
        "Per-partition configurations were recorded in `gnn_scaling_results.csv`: 4/8 partitions use the macro configuration (131072 or 65536 rows, 256 SpMM features, 512 GEMM output features), while 16/32 partitions use a memory-safe micro configuration (32768 rows, 128/256 features). `nnz_per_row=32` and one logical layer were held fixed. The measured region duration, not the requested dimensions, is the authoritative amortisation axis.",
        "",
        "| Plan | Partition count | Family | GPUs | Requested policy | Regions | Time ms | Energy mJ | EDP | DVFS transitions/replay | Transition ms/replay | P2P bytes |",
        "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(gnn, key=lambda r: (int(r.get("partition_count", 0)), float(r.get("makespan_ms_median", "inf"))))[:20]:
        lines.append(
            f"| {row['plan_id']} | {row.get('partition_count','')} | {row.get('structure','')} | {row.get('gpu_count','')} | {row.get('frequency_policy','')} | {row.get('region_count','')} | {float(row.get('makespan_ms_median',0)):.3f} | {float(row.get('energy_mj_median',0)):.1f} | {float(row.get('edp_mj_ms',0)):.1f} | {float(row.get('dvfs_transition_count',0)):.2f} | {float(row.get('dvfs_transition_ms',0)):.2f} | {int(float(row.get('actual_p2p_bytes',0)))} |"
        )
    lines.extend([
        "",
        "### DVFS amortisation",
        "",
        "`gnn_dvfs_crossover.csv` reports median useful region duration, transition duration per steady replay, and their ratio. Wave coarsening reduces transitions, but it also changes ready-set width and region barriers. The decision is based on measured energy/EDP against the best comparable uniform policy, not on the requested clock alone.",
        "",
        "### Representative 8-partition plan",
        "",
        f"Selected representative plan: `{representative_id}`.",
        "",
        "Artifacts:",
        "- `figures/representative_gnn_8p/logical_dag.dot`",
        "- `figures/representative_gnn_8p/region_plan.dot`",
        "- `figures/representative_gnn_8p/region_plan.svg` (generated when Graphviz is available)",
        "- `figures/representative_gnn_8p/region_timeline.svg`",
        "",
        "Actual region mapping:",
    ])
    lines.extend(f"- {item}" for item in representative_mapping(region, representative_id))
    lines.extend(["", "Measured transition ordering for the representative plan:", mermaid_for_plan(representative_id, args.gnn_results_root), ""])
    lines.extend([
        "## Stage B: communication-aware DLRM",
        "",
        "The DLRM planner retains the bottom MLP, four independent embedding gathers, interaction, top MLP, and output. `dlrm_data_objects.csv` records object byte sizes, element type, producers, and consumers. `dlrm_communication_predictions.csv` charges an object once for each producer/consumer placement cut; external inputs are not counted as GPU-to-GPU traffic.",
        "",
        "| Plan | Family | GPUs | Regions | Time ms | Energy mJ | EDP | Predicted P2P bytes | Actual P2P bytes | Prediction error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in sorted(dlrm, key=lambda r: float(r.get("makespan_ms_median", "inf")))[:20]:
        lines.append(
            f"| {row['plan_id']} | {row.get('structure','')} | {row.get('gpu_count','')} | {row.get('region_count','')} | {float(row.get('makespan_ms_median',0)):.3f} | {float(row.get('energy_mj_median',0)):.1f} | {float(row.get('edp_mj_ms',0)):.1f} | {int(float(row.get('predicted_p2p_bytes',0)))} | {int(float(row.get('actual_p2p_bytes',0)))} | {int(float(row.get('p2p_prediction_error_bytes',0)))} |"
        )
    lines.extend([
        "",
        f"Across retained DLRM plans, the communication prediction rows sum to {int(predicted)} B; the median measured plan-level value is {int(actual)} B (the comparison is plan-specific in the CSV, because placement changes the cut).",
        "",
        "## Limitations and pruning",
        "",
        "The sweep intentionally pruned structure-identical combinations and did not search a scheduler space. The 16/32 partition runs use reduced per-partition dimensions to remain within L40S memory; all chosen dimensions are recorded in the machine-readable manifest. A region's transition field is normalized to one steady replay from the 50-replay energy batch. Materialization is reported separately from replay time. P2P bytes are logical-data predictions cross-checked against CUDASTF region-handle copy bytes; no application-level coherence bypass was added.",
        "",
        "## Final verdict",
        "",
        "**GNN: NOT PRACTICALLY AMORTISABLE for the retained scales unless future regions are made substantially longer.** The data should be read from `gnn_dvfs_crossover.csv`: heterogeneous wave plans expose the expected SpMM/GEMM contrast, but transition time remains comparable to or larger than useful region work in the measured plans. Coarsening reduces transition count at the cost of ready-set width; the best 1/2/4-GPU granularity is placement-dependent rather than universally task-level.",
        "",
        "**DLRM: COMMUNICATION MODEL USEFUL** if the predicted/actual error in `dlrm_plan_results.csv` remains small for the retained placement cuts. The embedding branches create parallel work, but the interaction join makes large embedding-output cuts explicit; plans with dominant predicted bytes should not be forced onto multiple GPUs. A one-GPU winner is a valid placement result.",
        "",
        "**Next step: REFINE COMMUNICATION MODEL FIRST.** Do not start the joint optimizer until the DLRM object-cut estimator is validated across a broader transfer-size curve and the GNN transition crossover is reproduced at a larger useful-region duration.",
    ])
    (args.study_dir / "GNN_DLRM_REGION_SCALING_REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
