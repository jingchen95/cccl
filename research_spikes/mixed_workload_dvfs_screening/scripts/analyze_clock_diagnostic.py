#!/usr/bin/env python3

"""Summarize power-cap evidence from exclusive clock diagnostic job 257115."""

from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path


TELEMETRY_FIELDS = [
    "timestamp",
    "gpu_index",
    "pstate",
    "graphics_clock_mhz",
    "sm_clock_mhz",
    "power_instant_w",
    "power_average_w",
    "power_limit_w",
    "enforced_power_limit_w",
    "temperature_c",
    "active_reason_mask",
    "sw_power_cap",
    "sw_thermal_slowdown",
    "hw_thermal_slowdown",
    "hw_power_brake_slowdown",
]


def main() -> None:
    study = Path(__file__).resolve().parent.parent
    workers = study / "results" / "clock_diagnostic_257115" / "workers"
    summaries: list[dict[str, object]] = []
    for path in sorted(workers.glob("*.telemetry.csv")):
        match = re.fullmatch(r"(.+)_f([0-9]+)_gpu([0-9]+)\.telemetry\.csv", path.name)
        if match is None:
            raise RuntimeError(f"unexpected telemetry filename: {path.name}")
        operator, frequency_text, gpu_text = match.groups()
        requested = int(frequency_text)
        rows: list[dict[str, str]] = []
        with path.open(newline="") as input_file:
            for values in csv.reader(input_file):
                rows.append(dict(zip(TELEMETRY_FIELDS, [value.strip() for value in values])))

        # Exclude the short pre-lock/initialization tail. The measured operators
        # all draw over 300 W in steady state; 200 W is deliberately conservative.
        load_rows = [
            row
            for row in rows
            if float(row["power_instant_w"]) >= 200.0
            and float(row["graphics_clock_mhz"]) <= requested
        ]
        if not load_rows:
            raise RuntimeError(f"no steady-load samples in {path}")
        clocks = [float(row["graphics_clock_mhz"]) for row in load_rows]
        instant_power = [float(row["power_instant_w"]) for row in load_rows]
        average_power = [float(row["power_average_w"]) for row in load_rows]
        temperatures = [float(row["temperature_c"]) for row in load_rows]
        sw_power_samples = sum(row["sw_power_cap"] == "Active" for row in load_rows)
        sw_thermal_samples = sum(row["sw_thermal_slowdown"] == "Active" for row in load_rows)
        hw_thermal_samples = sum(row["hw_thermal_slowdown"] == "Active" for row in load_rows)
        hw_brake_samples = sum(row["hw_power_brake_slowdown"] == "Active" for row in load_rows)
        summaries.append(
            {
                "operator_type": operator,
                "requested_clock_mhz": requested,
                "physical_gpu": int(gpu_text),
                "steady_load_samples": len(load_rows),
                "observed_clock_min_mhz": min(clocks),
                "observed_clock_median_mhz": statistics.median(clocks),
                "observed_clock_max_mhz": max(clocks),
                "sw_power_cap_active_samples": sw_power_samples,
                "sw_power_cap_active_fraction": sw_power_samples / len(load_rows),
                "sw_thermal_active_samples": sw_thermal_samples,
                "hw_thermal_active_samples": hw_thermal_samples,
                "hw_power_brake_active_samples": hw_brake_samples,
                "instant_power_median_w": statistics.median(instant_power),
                "instant_power_max_w": max(instant_power),
                "average_power_median_w": statistics.median(average_power),
                "average_power_max_w": max(average_power),
                "enforced_power_limit_w": float(load_rows[0]["enforced_power_limit_w"]),
                "temperature_min_c": min(temperatures),
                "temperature_max_c": max(temperatures),
                "diagnosis": "SW_POWER_CAP" if sw_power_samples else "REQUESTED_CLOCK_SUSTAINED",
            }
        )

    fields = list(summaries[0])
    with (study / "clock_diagnostic_summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
