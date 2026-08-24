#!/usr/bin/env python3

"""Join Phase 3B predictions with measured representative-plan medians."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.predictions.open(newline="") as input_file:
        predictions = {row["plan"]: row for row in csv.DictReader(input_file)}
    with args.measurements.open(newline="") as input_file:
        measurements = list(csv.DictReader(input_file))

    rows: list[dict[str, object]] = []
    for measured in measurements:
        predicted = predictions[measured["plan"]]
        predicted_time = float(predicted["predicted_replay_makespan_ms"])
        measured_time = float(measured["replay_makespan_median_ms"])
        predicted_energy = float(predicted["predicted_total_energy_mj"])
        measured_energy = float(measured["replay_energy_median_mj"])
        rows.append(
            {
                "plan": measured["plan"],
                "class": measured["class"],
                "regions": measured["regions"],
                "predicted_replay_makespan_ms": predicted_time,
                "measured_replay_makespan_median_ms": measured_time,
                "makespan_error_percent": 100.0
                * (predicted_time - measured_time)
                / measured_time,
                "predicted_total_energy_mj": predicted_energy,
                "measured_replay_energy_median_mj": measured_energy,
                "energy_error_percent": 100.0
                * (predicted_energy - measured_energy)
                / measured_energy,
                "predicted_edp_mj_ms": predicted_energy * predicted_time,
                "measured_edp_mj_ms": measured_energy * measured_time,
                "verification_status": measured["verification_status"],
            }
        )

    for metric, field in (
        ("predicted_energy_rank", "predicted_total_energy_mj"),
        ("measured_energy_rank", "measured_replay_energy_median_mj"),
        ("predicted_edp_rank", "predicted_edp_mj_ms"),
        ("measured_edp_rank", "measured_edp_mj_ms"),
    ):
        for rank, row in enumerate(sorted(rows, key=lambda item: float(item[field])), 1):
            row[metric] = rank

    fields = [
        "plan",
        "class",
        "regions",
        "predicted_replay_makespan_ms",
        "measured_replay_makespan_median_ms",
        "makespan_error_percent",
        "predicted_total_energy_mj",
        "measured_replay_energy_median_mj",
        "energy_error_percent",
        "predicted_edp_mj_ms",
        "measured_edp_mj_ms",
        "predicted_energy_rank",
        "measured_energy_rank",
        "predicted_edp_rank",
        "measured_edp_rank",
        "verification_status",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
