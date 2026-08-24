#!/usr/bin/env python3

"""Summarize the same-node direct-versus-staged transport sensitivity run."""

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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    for requested_transport in ("direct", "staged"):
        measurement_dir = args.results_dir / requested_transport / "measurement"
        verification_dir = args.results_dir / requested_transport / "verification"
        metadata = read_key_values(measurement_dir / "summary.txt")
        with (measurement_dir / "raw_runs.csv").open(newline="") as input_file:
            raw_runs = [row for row in csv.DictReader(input_file) if row["warmup"] == "0"]
        times = [float(row["makespan_ms"]) for row in raw_runs]
        energies = [float(row["total_gpu_energy_mj"]) for row in raw_runs]
        residuals = [
            float(read_key_values(path)["sampled_scaled_residual"])
            for path in verification_dir.glob("verification_*.txt")
        ]
        median_time = statistics.median(times)
        median_energy = statistics.median(energies)
        rows.append(
            {
                "transport": metadata["transport"],
                "plan": "task_level_2gpu_high",
                "replay_samples": len(raw_runs),
                "replay_makespan_median_ms": median_time,
                "replay_energy_median_mj": median_energy,
                "replay_edp_mj_ms": median_time * median_energy,
                "deferred_peer_copies": metadata["deferred_peer_copies"],
                "deferred_peer_copy_bytes": metadata["deferred_peer_copy_bytes"],
                "verification_max_residual": max(residuals),
                "graph_exec_reused": metadata["graph_exec_reused"],
                "clocks_reset": metadata["clocks_reset"],
            }
        )

    direct, staged = rows
    direct["time_change_vs_staged_percent"] = (
        float(direct["replay_makespan_median_ms"])
        / float(staged["replay_makespan_median_ms"])
        - 1.0
    ) * 100.0
    direct["energy_change_vs_staged_percent"] = (
        float(direct["replay_energy_median_mj"])
        / float(staged["replay_energy_median_mj"])
        - 1.0
    ) * 100.0
    staged["time_change_vs_staged_percent"] = 0.0
    staged["energy_change_vs_staged_percent"] = 0.0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
