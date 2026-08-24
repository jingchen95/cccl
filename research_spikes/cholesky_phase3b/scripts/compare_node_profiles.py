#!/usr/bin/env python3

"""Compare matching Neptune and Uranus tile=1024 task-profile points."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


def load(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    with path.open(newline="") as input_file:
        return {
            (row["task_type"], int(row["frequency_mhz"])): row
            for row in csv.DictReader(input_file)
            if int(row["tile_size"]) == 1024
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neptune", type=Path, required=True)
    parser.add_argument("--uranus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    args = parser.parse_args()
    neptune = load(args.neptune)
    uranus = load(args.uranus)
    keys = sorted(neptune.keys() & uranus.keys())
    if not keys:
        raise RuntimeError("the node profiles have no matching task/frequency points")

    fields = [
        "task_type",
        "frequency_mhz",
        "neptune_latency_ms",
        "uranus_latency_ms",
        "latency_difference_percent",
        "neptune_energy_mj",
        "uranus_energy_mj",
        "energy_difference_percent",
        "uranus_observed_clock_mhz",
    ]
    rows: list[dict[str, object]] = []
    for task_type, frequency in keys:
        left = neptune[(task_type, frequency)]
        right = uranus[(task_type, frequency)]
        neptune_latency = float(left["latency_median_ms"])
        uranus_latency = float(right["latency_median_ms"])
        neptune_energy = float(left["energy_median_mj"])
        uranus_energy = float(right["energy_median_mj"])
        rows.append(
            {
                "task_type": task_type,
                "frequency_mhz": frequency,
                "neptune_latency_ms": neptune_latency,
                "uranus_latency_ms": uranus_latency,
                "latency_difference_percent": 100.0
                * (uranus_latency - neptune_latency)
                / neptune_latency,
                "neptune_energy_mj": neptune_energy,
                "uranus_energy_mj": uranus_energy,
                "energy_difference_percent": 100.0
                * (uranus_energy - neptune_energy)
                / neptune_energy,
                "uranus_observed_clock_mhz": right["observed_clock_mean_mhz"],
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    latency_differences = [abs(float(row["latency_difference_percent"])) for row in rows]
    energy_differences = [abs(float(row["energy_difference_percent"])) for row in rows]
    with args.summary_output.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "matching_points",
                "latency_absolute_difference_median_percent",
                "latency_absolute_difference_max_percent",
                "energy_absolute_difference_median_percent",
                "energy_absolute_difference_max_percent",
                "timing_reuse_assessment",
                "energy_reuse_assessment",
            ]
        )
        writer.writerow(
            [
                len(rows),
                statistics.median(latency_differences),
                max(latency_differences),
                statistics.median(energy_differences),
                max(energy_differences),
                "CONSISTENT" if max(latency_differences) <= 5.0 else "NODE_SPECIFIC",
                "CONSISTENT"
                if statistics.median(energy_differences) <= 10.0
                else "NODE_SPECIFIC_OR_NOISY",
            ]
        )


if __name__ == "__main__":
    main()
