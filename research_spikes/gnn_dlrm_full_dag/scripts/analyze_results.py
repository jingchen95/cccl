#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import argparse
import csv
import itertools
import math
import shutil
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def read_summary(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def percentile_range(values: list[float]) -> str:
    return f"{min(values):.9g};{max(values):.9g}"


def telemetry_summary(path: Path) -> tuple[float, int, int, float, float]:
    rows = [row for row in read_csv(path) if row["warmup"] in {"0", "false", "False"}]
    if not rows:
        return math.nan, 0, 0, math.nan, math.nan
    clocks = [int(row["observed_sm_clock_mhz"]) for row in rows]
    powers = [int(row["power_mw"]) / 1000.0 for row in rows]
    capped = [row["power_cap_active"] in {"1", "true", "True"} for row in rows]
    return statistics.fmean(clocks), min(clocks), max(clocks), statistics.fmean(powers), statistics.fmean(capped)


def transition_time(path: Path) -> float:
    rows = read_csv(path)
    if not rows:
        return 0.0
    per_replay: dict[int, float] = defaultdict(float)
    for row in rows:
        per_replay[int(row["iteration"])] += (int(row["end_ns"]) - int(row["start_ns"])) / 1.0e6
    return statistics.median(per_replay.values())


def analyze_plan(manifest: dict[str, str], result_dir: Path, source_job: str) -> dict[str, object]:
    measurement = result_dir / manifest["workload"] / manifest["plan_id"] / "measurement"
    verification = result_dir / manifest["workload"] / manifest["plan_id"] / "verification"
    summary = read_summary(measurement / "summary.txt")
    raw = [row for row in read_csv(measurement / "raw_runs.csv") if row["warmup"] in {"0", "false", "False"}]
    times = [float(row["makespan_ms"]) for row in raw]
    energies = [float(row["total_gpu_energy_mj"]) for row in raw]
    edps = [time * energy for time, energy in zip(times, energies)]
    transitions = [float(row["dvfs_transitions"]) / int(row["batch_repetitions"]) for row in raw]
    median_transitions = statistics.median(transitions)
    clock_mean, clock_min, clock_max, power_mean, power_cap_fraction = telemetry_summary(
        measurement / "gpu_telemetry.csv"
    )
    verification_files = sorted(verification.glob("verification_*.txt"))
    verified = bool(verification_files) and all("status=PASS" in path.read_text() for path in verification_files)
    return {
        **manifest,
        "source_job": source_job,
        "replay_makespan_median_ms": statistics.median(times),
        "replay_makespan_range_ms": percentile_range(times),
        "whole_gpu_energy_median_mj": statistics.median(energies),
        "whole_gpu_energy_range_mj": percentile_range(energies),
        "edp_median_mj_ms": statistics.median(edps),
        "dvfs_transitions_per_replay": median_transitions,
        "dvfs_transition_time_median_ms": (
            transition_time(measurement / "dvfs_transitions.csv") if median_transitions > 0.0 else 0.0
        ),
        "actual_p2p_copies": int(summary["actual_peer_copies"]),
        "actual_p2p_bytes": int(summary["actual_peer_copy_bytes"]),
        "achieved_clock_mean_mhz": clock_mean,
        "achieved_clock_min_mhz": clock_min,
        "achieved_clock_max_mhz": clock_max,
        "participating_gpu_power_mean_w": power_mean,
        "power_cap_sample_fraction": power_cap_fraction,
        "materialization_ms": float(summary["materialization_ms"]),
        "numerical_correctness": "PASS" if verified else "FAIL",
        "graph_exec_reused": summary["graph_exec_reused"],
        "clocks_reset": summary["clocks_reset"],
        "transport": summary["transport"],
    }


def operator_name(symbol: str) -> str:
    if symbol.startswith("GNN_SPMM"):
        return "SPMM"
    if symbol.startswith("GNN_GEMM"):
        return "GEMM"
    if symbol.startswith("GNN_OUTPUT"):
        return "OUTPUT"
    if symbol == "GNN_READOUT":
        return "READOUT"
    if symbol.startswith("DLRM_EMBEDDING"):
        return "EMBEDDING"
    if symbol == "DLRM_BOTTOM_GEMM":
        return "BOTTOM_GEMM"
    if symbol == "DLRM_INTERACTION":
        return "INTERACTION"
    if symbol == "DLRM_TOP_GEMM":
        return "TOP_GEMM"
    return "OUTPUT"


def dag_metrics(directory: Path, workload: str) -> dict[str, object]:
    nodes_raw = read_csv(directory / "logical_tasks.csv")
    nodes = [row for row in nodes_raw if not row["symbol"].startswith("VERIFY_COPYOUT_")]
    node_ids = {int(row["task_id"]) for row in nodes}
    edges = [
        (int(row["from_task"]), int(row["to_task"]))
        for row in read_csv(directory / "logical_edges.csv")
        if int(row["from_task"]) in node_ids and int(row["to_task"]) in node_ids
    ]
    successors: dict[int, list[int]] = {node: [] for node in node_ids}
    indegree = {node: 0 for node in node_ids}
    for source, target in edges:
        successors[source].append(target)
        indegree[target] += 1
    remaining = dict(indegree)
    ready = sorted(node for node, degree in remaining.items() if degree == 0)
    levels: dict[int, int] = {}
    max_ready = 0
    while ready:
        max_ready = max(max_ready, len(ready))
        next_ready: list[int] = []
        for node in ready:
            levels[node] = 1 + max((levels[pred] for pred, target in edges if target == node), default=0)
            for target in successors[node]:
                remaining[target] -= 1
                if remaining[target] == 0:
                    next_ready.append(target)
        ready = sorted(next_ready)
    reachability = {(source, target) for source, target in edges}
    for pivot in node_ids:
        for source in node_ids:
            for target in node_ids:
                if (source, pivot) in reachability and (pivot, target) in reachability:
                    reachability.add((source, target))
    exact_width = 0
    ordered_nodes = sorted(node_ids)
    for count in range(1, len(ordered_nodes) + 1):
        if any(
            all((left, right) not in reachability and (right, left) not in reachability for left, right in itertools.combinations(group, 2))
            for group in itertools.combinations(ordered_nodes, count)
        ):
            exact_width = count
        else:
            break
    counts = Counter(operator_name(row["symbol"]) for row in nodes)
    return {
        "workload": workload,
        "logical_tasks": len(nodes),
        "dag_edges": len(edges),
        "task_operator_types": ";".join(f"{name}:{count}" for name, count in sorted(counts.items())),
        "critical_path_tasks": max(levels.values()),
        "maximum_ready_set_width": max_ready,
        "exact_antichain_width": exact_width,
        "supported_gpu_counts": "1;2;4",
        "scheduler_visible_parallelism": "four partition chains" if workload == "gnn" else "bottom MLP plus four embeddings",
    }


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def select_winners(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for workload in ("gnn", "dlrm"):
        candidates = [row for row in rows if row["workload"] == workload]
        best_time = min(float(row["replay_makespan_median_ms"]) for row in candidates)
        objectives = (
            ("minimum_time", "replay_makespan_median_ms", candidates),
            ("minimum_energy", "whole_gpu_energy_median_mj", candidates),
            ("minimum_edp", "edp_median_mj_ms", candidates),
            (
                "minimum_energy_at_1.10x_best_time",
                "whole_gpu_energy_median_mj",
                [row for row in candidates if float(row["replay_makespan_median_ms"]) <= 1.10 * best_time],
            ),
            (
                "minimum_energy_at_1.25x_best_time",
                "whole_gpu_energy_median_mj",
                [row for row in candidates if float(row["replay_makespan_median_ms"]) <= 1.25 * best_time],
            ),
        )
        for objective, metric, feasible in objectives:
            winner = min(feasible, key=lambda row: float(row[metric]))
            result.append(
                {
                    "workload": workload,
                    "objective": objective,
                    "plan_id": winner["plan_id"],
                    "structure": winner["structure"],
                    "gpu_count": winner["gpu_count"],
                    "frequency_policy": winner["frequency_policy"],
                    "source_job": winner["source_job"],
                    "makespan_ms": winner["replay_makespan_median_ms"],
                    "energy_mj": winner["whole_gpu_energy_median_mj"],
                    "edp_mj_ms": winner["edp_median_mj_ms"],
                    "latency_bound_ms": "" if "_at_" not in objective else (1.10 if "1.10" in objective else 1.25) * best_time,
                }
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--override-results-dir", type=Path)
    parser.add_argument("--primary-source-job", default="primary")
    parser.add_argument("--override-source-job", default="override")
    args = parser.parse_args()
    manifest = read_csv(args.study_dir / "plans" / "plan_manifest.csv")
    rows = []
    for row in manifest:
        source_dir = args.results_dir
        source_job = args.primary_source_job
        if args.override_results_dir is not None:
            override = args.override_results_dir / row["workload"] / row["plan_id"] / "measurement" / "summary.txt"
            if override.is_file():
                source_dir = args.override_results_dir
                source_job = args.override_source_job
        rows.append(analyze_plan(row, source_dir, source_job))
    for workload in ("gnn", "dlrm"):
        workload_rows = [row for row in rows if row["workload"] == workload]
        write_rows(args.study_dir / f"{workload}_plan_results.csv", workload_rows)
        first = args.results_dir / workload / str(workload_rows[0]["plan_id"]) / "verification"
        write_rows(args.study_dir / f"{workload}_dag_summary.csv", [dag_metrics(first, workload)])
        shutil.copyfile(first / "logical_dag.dot", args.study_dir / f"{workload}_logical_dag.dot")
    write_rows(args.study_dir / "objective_winners.csv", select_winners(rows))


if __name__ == "__main__":
    main()
