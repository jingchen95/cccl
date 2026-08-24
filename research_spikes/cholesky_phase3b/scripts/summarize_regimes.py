#!/usr/bin/env python3

"""Select measured time, energy, and EDP winners for each extended regime."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.plan_results.open(newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    by_workload: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_workload.setdefault(row["workload"], []).append(row)

    fields = [
        "workload",
        "ntiles",
        "tile_size",
        "tasks",
        "transport",
        "best_time_plan",
        "best_time_class",
        "best_time_frequency_policy",
        "best_time_ms",
        "best_time_energy_mj",
        "best_energy_plan",
        "best_energy_class",
        "best_energy_frequency_policy",
        "best_energy_mj",
        "best_energy_time_ms",
        "best_edp_plan",
        "best_edp_class",
        "best_edp_frequency_policy",
        "best_edp_mj_ms",
        "best_edp_time_ms",
        "best_edp_energy_mj",
        "distinct_winning_granularities",
    ]
    output_rows: list[dict[str, object]] = []
    for workload, group in sorted(by_workload.items()):
        best_time = min(group, key=lambda row: float(row["replay_makespan_median_ms"]))
        best_energy = min(group, key=lambda row: float(row["replay_energy_median_mj"]))
        best_edp = min(group, key=lambda row: float(row["replay_edp_mj_ms"]))
        output_rows.append(
            {
                "workload": workload,
                "ntiles": best_time["ntiles"],
                "tile_size": best_time["tile_size"],
                "tasks": best_time["computation_tasks"],
                "transport": best_time["transport"],
                "best_time_plan": best_time["plan"],
                "best_time_class": best_time["class"],
                "best_time_frequency_policy": best_time["frequency_policy"],
                "best_time_ms": best_time["replay_makespan_median_ms"],
                "best_time_energy_mj": best_time["replay_energy_median_mj"],
                "best_energy_plan": best_energy["plan"],
                "best_energy_class": best_energy["class"],
                "best_energy_frequency_policy": best_energy["frequency_policy"],
                "best_energy_mj": best_energy["replay_energy_median_mj"],
                "best_energy_time_ms": best_energy["replay_makespan_median_ms"],
                "best_edp_plan": best_edp["plan"],
                "best_edp_class": best_edp["class"],
                "best_edp_frequency_policy": best_edp["frequency_policy"],
                "best_edp_mj_ms": best_edp["replay_edp_mj_ms"],
                "best_edp_time_ms": best_edp["replay_makespan_median_ms"],
                "best_edp_energy_mj": best_edp["replay_energy_median_mj"],
                "distinct_winning_granularities": ";".join(
                    sorted({best_time["class"], best_energy["class"], best_edp["class"]})
                ),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    main()
