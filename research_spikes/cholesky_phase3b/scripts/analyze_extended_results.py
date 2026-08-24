#!/usr/bin/env python3

"""Aggregate all real Phase 3B-Extended workload/plan measurements."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


def read_key_values(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument("--raw-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    args = parser.parse_args()

    with args.candidate_summary.open(newline="") as input_file:
        candidates = {
            (row["workload"], row["plan"]): row for row in csv.DictReader(input_file)
        }

    raw_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for workload_dir in sorted(path for path in args.results_dir.iterdir() if path.is_dir()):
        workload = workload_dir.name
        for plan_dir in sorted(path for path in workload_dir.iterdir() if path.is_dir()):
            plan = plan_dir.name
            candidate = candidates.get((workload, plan))
            if candidate is None:
                continue
            measurement_dir = plan_dir / "measurement"
            verification_dir = plan_dir / "verification"
            if not (measurement_dir / "raw_runs.csv").exists():
                continue
            metadata = read_key_values(measurement_dir / "summary.txt")
            verification = read_key_values(verification_dir / "summary.txt")
            residuals = [
                float(read_key_values(path)["sampled_scaled_residual"])
                for path in sorted(verification_dir.glob("verification_*.txt"))
            ]
            with (measurement_dir / "raw_runs.csv").open(newline="") as input_file:
                measurements = list(csv.DictReader(input_file))
            for row in measurements:
                raw_rows.append(
                    {
                        "workload": workload,
                        "ntiles": metadata["ntiles"],
                        "tile_size": metadata["tile_size"],
                        "plan": plan,
                        "class": candidate["class"],
                        "frequency_policy": candidate["frequency_policy"],
                        "iteration": row["iteration"],
                        "run_kind": "FIRST_LAUNCH"
                        if row["warmup"] == "1"
                        else "REPLAY",
                        "batch_repetitions": row["batch_repetitions"],
                        "makespan_ms": row["makespan_ms"],
                        "total_gpu_energy_mj": row["total_gpu_energy_mj"],
                        "dvfs_transitions": row["dvfs_transitions"],
                        "gpu0_energy_mj": row.get("gpu0_energy_mj", ""),
                        "gpu1_energy_mj": row.get("gpu1_energy_mj", ""),
                        "source": str(measurement_dir / "raw_runs.csv"),
                    }
                )
            first_launch = next(row for row in measurements if row["warmup"] == "1")
            replays = [row for row in measurements if row["warmup"] == "0"]
            if len(replays) < 5:
                raise RuntimeError(f"{workload}/{plan} has fewer than five replay measurements")
            replay_times = [float(row["makespan_ms"]) for row in replays]
            replay_energies = [float(row["total_gpu_energy_mj"]) for row in replays]
            median_time = statistics.median(replay_times)
            median_energy = statistics.median(replay_energies)
            materialization_ms = float(metadata["materialization_ms"])
            first_launch_ms = float(first_launch["makespan_ms"])
            transition_time_by_iteration: dict[int, float] = {}
            transition_path = measurement_dir / "dvfs_transitions.csv"
            if transition_path.exists():
                with transition_path.open(newline="") as input_file:
                    for transition in csv.DictReader(input_file):
                        iteration = int(transition["iteration"])
                        duration_ms = (
                            int(transition["end_ns"]) - int(transition["start_ns"])
                        ) / 1_000_000.0
                        transition_time_by_iteration[iteration] = (
                            transition_time_by_iteration.get(iteration, 0.0)
                            + duration_ms
                        )
            warmup_iterations = int(metadata["warmup_iterations"])
            replay_transition_times = [
                duration
                for iteration, duration in transition_time_by_iteration.items()
                if iteration >= warmup_iterations
            ]
            replay_transition_counts = [
                float(row["dvfs_transitions"]) / int(row["batch_repetitions"])
                for row in replays
            ]
            summary_rows.append(
                {
                    "workload": workload,
                    "ntiles": metadata["ntiles"],
                    "tile_size": metadata["tile_size"],
                    "computation_tasks": metadata["computation_tasks"],
                    "plan": plan,
                    "class": candidate["class"],
                    "frequency_policy": candidate["frequency_policy"],
                    "transport": metadata["transport"],
                    "regions": metadata["computation_regions"],
                    "region_dag_width": candidate["region_dag_width"],
                    "planned_cross_gpu_cuts": candidate["cross_gpu_cuts"],
                    "planned_cross_gpu_bytes": candidate["cross_gpu_bytes"],
                    "planned_topological_dvfs_transitions": candidate[
                        "topological_frequency_transitions"
                    ],
                    "deferred_peer_copies": metadata["deferred_peer_copies"],
                    "deferred_peer_copy_bytes": metadata["deferred_peer_copy_bytes"],
                    "materialization_ms": materialization_ms,
                    "first_launch_ms": first_launch_ms,
                    "first_use_ms": materialization_ms + first_launch_ms,
                    "first_launch_energy_mj": first_launch["total_gpu_energy_mj"],
                    "replay_samples": len(replays),
                    "replay_makespan_median_ms": median_time,
                    "replay_makespan_min_ms": min(replay_times),
                    "replay_makespan_max_ms": max(replay_times),
                    "replay_energy_median_mj": median_energy,
                    "replay_energy_min_mj": min(replay_energies),
                    "replay_energy_max_mj": max(replay_energies),
                    "replay_edp_mj_ms": median_energy * median_time,
                    "replay_dvfs_transitions_median": statistics.median(
                        replay_transition_counts
                    ),
                    "replay_dvfs_transition_time_median_ms": (
                        statistics.median(replay_transition_times)
                        if replay_transition_times
                        else 0.0
                    ),
                    "verification_status": verification.get("status", "MISSING"),
                    "verification_max_residual": max(residuals) if residuals else "",
                    "graph_exec_reused": metadata["graph_exec_reused"],
                    "clocks_reset": metadata["clocks_reset"],
                }
            )

    if not summary_rows:
        raise RuntimeError("no complete extended-study measurements found")
    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    with args.raw_output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)
    with args.summary_output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)


if __name__ == "__main__":
    main()
