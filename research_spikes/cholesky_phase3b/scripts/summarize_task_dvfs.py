#!/usr/bin/env python3

"""Extract task-type DVFS optima and sensitivity diagnostics from measured rows."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    output_rows: list[dict[str, object]] = []
    for task_type in sorted({row["task_type"] for row in rows}):
        group = [row for row in rows if row["task_type"] == task_type]
        low = min(group, key=lambda row: int(row["frequency_mhz"]))
        high = max(group, key=lambda row: int(row["frequency_mhz"]))
        latency = min(group, key=lambda row: float(row["latency_median_ms"]))
        energy = min(group, key=lambda row: float(row["energy_median_mj"]))
        edp = min(group, key=lambda row: float(row["edp_median_mj_ms"]))
        output_rows.append(
            {
                "task_type": task_type,
                "minimum_latency_frequency_mhz": latency["frequency_mhz"],
                "minimum_latency_ms": latency["latency_median_ms"],
                "minimum_energy_frequency_mhz": energy["frequency_mhz"],
                "minimum_energy_mj": energy["energy_median_mj"],
                "minimum_edp_frequency_mhz": edp["frequency_mhz"],
                "minimum_edp_mj_ms": edp["edp_median_mj_ms"],
                "low_frequency_mhz": low["frequency_mhz"],
                "high_frequency_mhz": high["frequency_mhz"],
                "low_to_high_speedup": float(low["latency_median_ms"])
                / float(high["latency_median_ms"]),
                "observed_clock_matches_requested": all(
                    abs(
                        float(row["observed_clock_mean_mhz"])
                        - int(row["frequency_mhz"])
                    )
                    < 0.5
                    for row in group
                ),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    main()
