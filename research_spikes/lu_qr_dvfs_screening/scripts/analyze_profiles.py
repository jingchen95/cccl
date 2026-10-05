#!/usr/bin/env python3

"""Aggregate LU/QR task curves and quantify their DVFS optima."""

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
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "iqr": percentile(values, 0.75) - percentile(values, 0.25),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--lu-output", type=Path, required=True)
    parser.add_argument("--qr-output", type=Path, required=True)
    parser.add_argument("--optima-output", type=Path, required=True)
    args = parser.parse_args()

    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for path in sorted(args.input_dir.glob("*.csv")):
        with path.open(newline="") as input_file:
            for row in csv.DictReader(input_file):
                grouped[
                    (
                        row["task_type"],
                        int(row["tile_size"]),
                        int(row["requested_clock_mhz"]),
                    )
                ].append(row)
    if not grouped:
        raise RuntimeError(f"no raw profile CSVs under {args.input_dir}")

    fields = [
        "task_type",
        "primitive",
        "tile_size",
        "frequency_mhz",
        "latency_samples",
        "latency_median_ms",
        "latency_min_ms",
        "latency_max_ms",
        "latency_stddev_ms",
        "latency_iqr_ms",
        "energy_batches",
        "energy_median_mj",
        "energy_min_mj",
        "energy_max_mj",
        "energy_stddev_mj",
        "energy_iqr_mj",
        "edp_mj_ms",
        "observed_clock_mean_mhz",
        "observed_clock_min_mhz",
        "observed_clock_max_mhz",
        "observed_clock_matches_request",
        "batch_operations_min",
        "batch_operations_max",
        "gpu_uuids",
        "pci_bus_ids",
        "latency_method",
        "energy_method",
    ]
    primitives = {
        "LU_GETRF": "cusolverDnDgetrf",
        "LU_TRSM": "cublasDtrsm",
        "LU_GEMM": "cublasDgemm",
        "QR_GEQRF": "cusolverDnDgeqrf",
        "QR_ORMQR": "cusolverDnDormqr",
    }
    summary_rows: list[dict[str, object]] = []
    for (task, tile_size, frequency), rows in sorted(grouped.items()):
        latency_rows = [row for row in rows if row["record_kind"] == "latency"]
        energy_rows = [row for row in rows if row["record_kind"] == "energy"]
        if not latency_rows or not energy_rows:
            raise RuntimeError(f"missing latency or energy records for {task}/{frequency}")
        latencies = [float(row["latency_ms"]) for row in latency_rows]
        energies = [float(row["per_task_energy_mj"]) for row in energy_rows]
        clocks = [float(row["observed_clock_mean_mhz"]) for row in energy_rows]
        clock_minima = [int(row["observed_clock_min_mhz"]) for row in energy_rows]
        clock_maxima = [int(row["observed_clock_max_mhz"]) for row in energy_rows]
        operations = [int(row["operations"]) for row in energy_rows]
        latency = stats(latencies)
        energy = stats(energies)
        summary_rows.append(
            {
                "task_type": task,
                "primitive": primitives[task],
                "tile_size": tile_size,
                "frequency_mhz": frequency,
                "latency_samples": len(latencies),
                "latency_median_ms": latency["median"],
                "latency_min_ms": latency["min"],
                "latency_max_ms": latency["max"],
                "latency_stddev_ms": latency["stddev"],
                "latency_iqr_ms": latency["iqr"],
                "energy_batches": len(energies),
                "energy_median_mj": energy["median"],
                "energy_min_mj": energy["min"],
                "energy_max_mj": energy["max"],
                "energy_stddev_mj": energy["stddev"],
                "energy_iqr_mj": energy["iqr"],
                "edp_mj_ms": energy["median"] * latency["median"],
                "observed_clock_mean_mhz": statistics.fmean(clocks),
                "observed_clock_min_mhz": min(clock_minima),
                "observed_clock_max_mhz": max(clock_maxima),
                "observed_clock_matches_request": str(
                    min(clock_minima) == frequency and max(clock_maxima) == frequency
                ).lower(),
                "batch_operations_min": min(operations),
                "batch_operations_max": max(operations),
                "gpu_uuids": ";".join(sorted({row["gpu_uuid"] for row in rows})),
                "pci_bus_ids": ";".join(sorted({row["pci_bus_id"] for row in rows})),
                "latency_method": "CUDA_EVENT",
                "energy_method": "NVML_TOTAL_ENERGY_BATCH",
            }
        )

    for prefix, output_path in (("LU_", args.lu_output), ("QR_", args.qr_output)):
        selected = [row for row in summary_rows if str(row["task_type"]).startswith(prefix)]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(selected)

    optima_fields = [
        "benchmark",
        "task_type",
        "tile_size",
        "minimum_energy_frequency_mhz",
        "minimum_energy_mj",
        "minimum_edp_frequency_mhz",
        "minimum_edp_mj_ms",
        "latency_210_mhz_ms",
        "latency_2520_mhz_ms",
        "speedup_210_to_2520",
        "lower_neighbor_frequency_mhz",
        "lower_neighbor_energy_penalty_percent",
        "upper_neighbor_frequency_mhz",
        "upper_neighbor_energy_penalty_percent",
        "energy_range_over_min_percent",
    ]
    task_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in summary_rows:
        task_groups[str(row["task_type"])].append(row)
    optima_rows: list[dict[str, object]] = []
    for task, rows in sorted(task_groups.items()):
        ordered = sorted(rows, key=lambda row: int(row["frequency_mhz"]))
        if len(ordered) != 10:
            continue
        energy_best = min(ordered, key=lambda row: float(row["energy_median_mj"]))
        edp_best = min(ordered, key=lambda row: float(row["edp_mj_ms"]))
        optimum_index = ordered.index(energy_best)
        optimum_energy = float(energy_best["energy_median_mj"])
        lower = ordered[optimum_index - 1] if optimum_index > 0 else None
        upper = ordered[optimum_index + 1] if optimum_index + 1 < len(ordered) else None
        optima_rows.append(
            {
                "benchmark": task.split("_", 1)[0],
                "task_type": task,
                "tile_size": energy_best["tile_size"],
                "minimum_energy_frequency_mhz": energy_best["frequency_mhz"],
                "minimum_energy_mj": optimum_energy,
                "minimum_edp_frequency_mhz": edp_best["frequency_mhz"],
                "minimum_edp_mj_ms": edp_best["edp_mj_ms"],
                "latency_210_mhz_ms": ordered[0]["latency_median_ms"],
                "latency_2520_mhz_ms": ordered[-1]["latency_median_ms"],
                "speedup_210_to_2520": float(ordered[0]["latency_median_ms"])
                / float(ordered[-1]["latency_median_ms"]),
                "lower_neighbor_frequency_mhz": lower["frequency_mhz"] if lower else "",
                "lower_neighbor_energy_penalty_percent": (
                    100.0 * (float(lower["energy_median_mj"]) / optimum_energy - 1.0)
                    if lower
                    else ""
                ),
                "upper_neighbor_frequency_mhz": upper["frequency_mhz"] if upper else "",
                "upper_neighbor_energy_penalty_percent": (
                    100.0 * (float(upper["energy_median_mj"]) / optimum_energy - 1.0)
                    if upper
                    else ""
                ),
                "energy_range_over_min_percent": 100.0
                * (
                    max(float(row["energy_median_mj"]) for row in ordered)
                    / optimum_energy
                    - 1.0
                ),
            }
        )

    args.optima_output.parent.mkdir(parents=True, exist_ok=True)
    with args.optima_output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=optima_fields)
        writer.writeheader()
        writer.writerows(optima_rows)


if __name__ == "__main__":
    main()
