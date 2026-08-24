#!/usr/bin/env python3

"""Select measured winners within each workload/granularity class."""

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

    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["workload"], row["class"]), []).append(row)

    fields = [
        "workload",
        "ntiles",
        "tile_size",
        "class",
        "candidate_plans",
        "best_time_plan",
        "best_time_ms",
        "best_time_energy_mj",
        "best_energy_plan",
        "best_energy_mj",
        "best_energy_time_ms",
        "best_edp_plan",
        "best_edp_mj_ms",
        "best_edp_time_ms",
        "best_edp_energy_mj",
    ]
    output_rows: list[dict[str, object]] = []
    for (workload, granularity_class), group in sorted(groups.items()):
        best_time = min(group, key=lambda row: float(row["replay_makespan_median_ms"]))
        best_energy = min(group, key=lambda row: float(row["replay_energy_median_mj"]))
        best_edp = min(group, key=lambda row: float(row["replay_edp_mj_ms"]))
        output_rows.append(
            {
                "workload": workload,
                "ntiles": best_time["ntiles"],
                "tile_size": best_time["tile_size"],
                "class": granularity_class,
                "candidate_plans": len(group),
                "best_time_plan": best_time["plan"],
                "best_time_ms": best_time["replay_makespan_median_ms"],
                "best_time_energy_mj": best_time["replay_energy_median_mj"],
                "best_energy_plan": best_energy["plan"],
                "best_energy_mj": best_energy["replay_energy_median_mj"],
                "best_energy_time_ms": best_energy["replay_makespan_median_ms"],
                "best_edp_plan": best_edp["plan"],
                "best_edp_mj_ms": best_edp["replay_edp_mj_ms"],
                "best_edp_time_ms": best_edp["replay_makespan_median_ms"],
                "best_edp_energy_mj": best_edp["replay_energy_median_mj"],
            }
        )

    if not output_rows:
        raise RuntimeError("no plan results found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    main()
