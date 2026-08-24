#!/usr/bin/env python3

"""Select measured time, energy, and EDP winners for each same-size case."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.results.open(newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["workload"], []).append(row)

    fields = [
        "workload",
        "tasks",
        "best_time_plan",
        "best_time_granularity",
        "best_time_gpu_count",
        "best_time_frequency_mhz",
        "best_time_ms",
        "best_time_energy_mj",
        "best_energy_plan",
        "best_energy_granularity",
        "best_energy_gpu_count",
        "best_energy_frequency_mhz",
        "best_energy_mj",
        "best_energy_time_ms",
        "best_edp_plan",
        "best_edp_granularity",
        "best_edp_gpu_count",
        "best_edp_frequency_mhz",
        "best_edp_mj_ms",
        "best_edp_time_ms",
        "best_edp_energy_mj",
    ]
    output_rows: list[dict[str, object]] = []
    for workload, group in sorted(groups.items()):
        best_time = min(group, key=lambda row: float(row["replay_time_median_ms"]))
        best_energy = min(group, key=lambda row: float(row["replay_energy_median_mj"]))
        best_edp = min(group, key=lambda row: float(row["replay_edp_mj_ms"]))
        output_rows.append(
            {
                "workload": workload,
                "tasks": best_time["tasks"],
                "best_time_plan": best_time["plan"],
                "best_time_granularity": best_time["granularity"],
                "best_time_gpu_count": best_time["gpu_count"],
                "best_time_frequency_mhz": best_time["frequency_mhz"],
                "best_time_ms": best_time["replay_time_median_ms"],
                "best_time_energy_mj": best_time["replay_energy_median_mj"],
                "best_energy_plan": best_energy["plan"],
                "best_energy_granularity": best_energy["granularity"],
                "best_energy_gpu_count": best_energy["gpu_count"],
                "best_energy_frequency_mhz": best_energy["frequency_mhz"],
                "best_energy_mj": best_energy["replay_energy_median_mj"],
                "best_energy_time_ms": best_energy["replay_time_median_ms"],
                "best_edp_plan": best_edp["plan"],
                "best_edp_granularity": best_edp["granularity"],
                "best_edp_gpu_count": best_edp["gpu_count"],
                "best_edp_frequency_mhz": best_edp["frequency_mhz"],
                "best_edp_mj_ms": best_edp["replay_edp_mj_ms"],
                "best_edp_time_ms": best_edp["replay_time_median_ms"],
                "best_edp_energy_mj": best_edp["replay_energy_median_mj"],
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    main()
