#!/usr/bin/env python3

"""Aggregate real measurements for the same-global-size Cholesky study."""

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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.candidate_summary.open(newline="") as input_file:
        candidates = {
            (row["workload"], row["plan"]): row for row in csv.DictReader(input_file)
        }

    output_rows: list[dict[str, object]] = []
    for (workload, plan), candidate in sorted(candidates.items()):
        plan_dir = args.results_dir / workload / plan
        measurement_dir = plan_dir / "measurement"
        verification_dir = plan_dir / "verification"
        if not (measurement_dir / "raw_runs.csv").exists():
            continue
        metadata = read_key_values(measurement_dir / "summary.txt")
        verification = read_key_values(verification_dir / "summary.txt")
        with (measurement_dir / "raw_runs.csv").open(newline="") as input_file:
            measurements = list(csv.DictReader(input_file))
        with (measurement_dir / "dvfs_transitions.csv").open(
            newline=""
        ) as input_file:
            clock_records = list(csv.DictReader(input_file))
        first_launch = next(row for row in measurements if row["warmup"] == "1")
        replays = [row for row in measurements if row["warmup"] == "0"]
        if len(replays) != 5:
            raise RuntimeError(f"{workload}/{plan}: expected five replay samples")
        replay_times = [float(row["makespan_ms"]) for row in replays]
        replay_energies = [float(row["total_gpu_energy_mj"]) for row in replays]
        median_time = statistics.median(replay_times)
        median_energy = statistics.median(replay_energies)
        residuals = [
            float(read_key_values(path)["sampled_scaled_residual"])
            for path in sorted(verification_dir.glob("verification_*.txt"))
        ]
        transition_counts = [
            float(row["dvfs_transitions"]) / int(row["batch_repetitions"])
            for row in replays
        ]
        per_gpu_energy: dict[int, float] = {}
        for gpu in range(4):
            field = f"gpu{gpu}_energy_mj"
            values = [float(row[field]) for row in replays if row.get(field, "")]
            if values:
                per_gpu_energy[gpu] = statistics.median(values)
        materialization_ms = float(metadata["materialization_ms"])
        first_launch_ms = float(first_launch["makespan_ms"])
        observed_clocks = [int(row["observed_after_mhz"]) for row in clock_records]
        requested_frequency = int(candidate["frequency_mhz"])
        clock_requests_match = bool(clock_records) and all(
            int(row["new_mhz"]) == requested_frequency for row in clock_records
        )
        immediate_observed_match = bool(clock_records) and all(
            int(row["observed_after_mhz"]) == requested_frequency
            for row in clock_records
        )
        output_rows.append(
            {
                "workload": workload,
                "ntiles": candidate["ntiles"],
                "tile_size": candidate["tile_size"],
                "global_matrix_size": candidate["global_matrix_size"],
                "tasks": candidate["tasks"],
                "plan": plan,
                "granularity": candidate["class"],
                "gpu_count": candidate["gpu_count"],
                "frequency_mhz": candidate["frequency_mhz"],
                "clock_transition_records": len(clock_records),
                "clock_request_records_match": str(clock_requests_match).lower(),
                "immediate_observed_clock_min_mhz": min(observed_clocks),
                "immediate_observed_clock_max_mhz": max(observed_clocks),
                "immediate_observed_clock_match": str(immediate_observed_match).lower(),
                "region_count": candidate["regions"],
                "region_dag_width": candidate["region_dag_width"],
                "planned_cross_gpu_transfers": candidate["cross_gpu_cuts"],
                "planned_cross_gpu_bytes": candidate["cross_gpu_bytes"],
                "actual_cross_gpu_transfers": metadata["deferred_peer_copies"],
                "actual_cross_gpu_bytes": metadata["deferred_peer_copy_bytes"],
                "transport": metadata["transport"],
                "materialization_ms": materialization_ms,
                "first_launch_ms": first_launch_ms,
                "first_use_ms": materialization_ms + first_launch_ms,
                "replay_samples": len(replays),
                "replay_time_median_ms": median_time,
                "replay_time_min_ms": min(replay_times),
                "replay_time_max_ms": max(replay_times),
                "replay_energy_median_mj": median_energy,
                "replay_energy_min_mj": min(replay_energies),
                "replay_energy_max_mj": max(replay_energies),
                "replay_edp_mj_ms": median_energy * median_time,
                "replay_dvfs_transitions_median": statistics.median(
                    transition_counts
                ),
                "gpu0_energy_median_mj": per_gpu_energy.get(0, ""),
                "gpu1_energy_median_mj": per_gpu_energy.get(1, ""),
                "gpu2_energy_median_mj": per_gpu_energy.get(2, ""),
                "gpu3_energy_median_mj": per_gpu_energy.get(3, ""),
                "verification_status": verification.get("status", "MISSING"),
                "verification_max_residual": max(residuals) if residuals else "",
                "graph_exec_reused": metadata["graph_exec_reused"],
                "clocks_reset": metadata["clocks_reset"],
                "placement_rationale": candidate["placement_rationale"],
            }
        )

    if not output_rows:
        raise RuntimeError("no complete same-size measurements found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    main()
