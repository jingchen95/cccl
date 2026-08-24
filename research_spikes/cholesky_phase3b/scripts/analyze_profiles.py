#!/usr/bin/env python3

"""Merge raw task-profile CSVs and compute measured summary statistics."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    location = fraction * (len(ordered) - 1)
    lower = math.floor(location)
    upper = math.ceil(location)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (location - lower)


def stats(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "iqr": percentile(values, 0.75) - percentile(values, 0.25),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--raw-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    args = parser.parse_args()

    input_files = sorted(args.input_dir.glob("*.csv"))
    if not input_files:
        raise RuntimeError(f"no profile CSV files found under {args.input_dir}")

    rows: list[dict[str, str]] = []
    fieldnames: list[str] | None = None
    for path in input_files:
        with path.open(newline="") as input_file:
            reader = csv.DictReader(input_file)
            if fieldnames is None:
                fieldnames = reader.fieldnames
            elif reader.fieldnames != fieldnames:
                raise RuntimeError(f"incompatible raw profile schema in {path}")
            rows.extend(reader)
    assert fieldnames is not None

    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    with args.raw_output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                row["task_type"],
                int(row["tile_size"]),
                int(row["requested_clock_mhz"]),
            )
        ].append(row)

    summary_fields = [
        "task_type",
        "tile_size",
        "frequency_mhz",
        "latency_samples",
        "latency_mean_ms",
        "latency_median_ms",
        "latency_min_ms",
        "latency_max_ms",
        "latency_stddev_ms",
        "latency_iqr_ms",
        "energy_batches",
        "energy_mean_mj",
        "energy_median_mj",
        "energy_min_mj",
        "energy_max_mj",
        "energy_stddev_mj",
        "energy_iqr_mj",
        "edp_median_mj_ms",
        "observed_clock_mean_mhz",
        "batch_operations_min",
        "batch_operations_max",
        "gpu_uuids",
        "pci_bus_ids",
        "latency_method",
        "energy_method",
    ]
    with args.summary_output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=summary_fields)
        writer.writeheader()
        for key in sorted(grouped, key=lambda value: (value[1], value[0], value[2])):
            task, tile_size, frequency = key
            group = grouped[key]
            latency_rows = [row for row in group if row["record_kind"] == "latency"]
            energy_rows = [row for row in group if row["record_kind"] == "energy"]
            latencies = [float(row["latency_ms"]) for row in latency_rows]
            energies = [float(row["per_task_energy_mj"]) for row in energy_rows]
            if not latencies or not energies:
                raise RuntimeError(f"missing latency or energy records for {key}")
            latency_stats = stats(latencies)
            energy_stats = stats(energies)
            observed = [float(row["observed_clock_mean_mhz"]) for row in energy_rows]
            operations = [int(row["operations"]) for row in energy_rows]
            writer.writerow(
                {
                    "task_type": task,
                    "tile_size": tile_size,
                    "frequency_mhz": frequency,
                    "latency_samples": len(latencies),
                    "latency_mean_ms": latency_stats["mean"],
                    "latency_median_ms": latency_stats["median"],
                    "latency_min_ms": latency_stats["min"],
                    "latency_max_ms": latency_stats["max"],
                    "latency_stddev_ms": latency_stats["stddev"],
                    "latency_iqr_ms": latency_stats["iqr"],
                    "energy_batches": len(energies),
                    "energy_mean_mj": energy_stats["mean"],
                    "energy_median_mj": energy_stats["median"],
                    "energy_min_mj": energy_stats["min"],
                    "energy_max_mj": energy_stats["max"],
                    "energy_stddev_mj": energy_stats["stddev"],
                    "energy_iqr_mj": energy_stats["iqr"],
                    "edp_median_mj_ms": energy_stats["median"]
                    * latency_stats["median"],
                    "observed_clock_mean_mhz": statistics.fmean(observed),
                    "batch_operations_min": min(operations),
                    "batch_operations_max": max(operations),
                    "gpu_uuids": ";".join(sorted({row["gpu_uuid"] for row in group})),
                    "pci_bus_ids": ";".join(sorted({row["pci_bus_id"] for row in group})),
                    "latency_method": "CUDA_EVENT",
                    "energy_method": "NVML_TOTAL_ENERGY_BATCH",
                }
            )


if __name__ == "__main__":
    main()
