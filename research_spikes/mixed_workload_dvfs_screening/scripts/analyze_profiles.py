#!/usr/bin/env python3

"""Aggregate mixed-workload operator curves and quantify DVFS heterogeneity."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


FREQUENCIES = [210, 465, 720, 975, 1230, 1500, 1755, 2010, 2265, 2520]
OPERATORS = [
    "GNN_SPMM",
    "GNN_GEMM",
    "DLRM_EMBEDDING",
    "DLRM_GEMM",
    "TRANSFORMER_GEMM",
    "TRANSFORMER_SOFTMAX",
    "TRANSFORMER_LAYERNORM",
    "TRANSFORMER_QK",
]
PRIMITIVES = {
    "GNN_SPMM": "cusparseSpMM",
    "GNN_GEMM": "cublasSgemm",
    "DLRM_EMBEDDING": "CUDA embedding_gather kernel",
    "DLRM_GEMM": "cublasSgemm",
    "TRANSFORMER_GEMM": "cublasSgemm",
    "TRANSFORMER_SOFTMAX": "CUDA row softmax kernel",
    "TRANSFORMER_LAYERNORM": "CUDA row layernorm kernel",
    "TRANSFORMER_QK": "cublasSgemmStridedBatched",
}


def family(operator: str) -> str:
    return operator.split("_", 1)[0]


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
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for path in sorted(args.input_dir.glob("*.csv")):
        with path.open(newline="") as input_file:
            for row in csv.DictReader(input_file):
                grouped[(row["operator_type"], int(row["requested_clock_mhz"]))].append(row)
    expected = {(operator, frequency) for operator in OPERATORS for frequency in FREQUENCIES}
    if set(grouped) != expected:
        missing = sorted(expected - set(grouped))
        extra = sorted(set(grouped) - expected)
        raise RuntimeError(f"unexpected task-frequency grid; missing={missing}, extra={extra}")

    fields = [
        "family",
        "operator_type",
        "primitive",
        "configuration",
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
        "observed_clock_exact_match",
        "batch_operations_min",
        "batch_operations_max",
        "gpu_uuids",
        "pci_bus_ids",
        "latency_method",
        "energy_method",
    ]
    summaries: list[dict[str, object]] = []
    for (operator, frequency), rows in sorted(grouped.items()):
        latency_rows = [row for row in rows if row["record_kind"] == "latency"]
        energy_rows = [row for row in rows if row["record_kind"] == "energy"]
        latencies = [float(row["latency_ms"]) for row in latency_rows]
        energies = [float(row["per_operation_energy_mj"]) for row in energy_rows]
        clock_means = [float(row["observed_clock_mean_mhz"]) for row in energy_rows]
        clock_minima = [int(row["observed_clock_min_mhz"]) for row in energy_rows]
        clock_maxima = [int(row["observed_clock_max_mhz"]) for row in energy_rows]
        operations = [int(row["operations"]) for row in energy_rows]
        latency = stats(latencies)
        energy = stats(energies)
        summaries.append(
            {
                "family": family(operator),
                "operator_type": operator,
                "primitive": PRIMITIVES[operator],
                "configuration": rows[0]["configuration"],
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
                "observed_clock_mean_mhz": statistics.fmean(clock_means),
                "observed_clock_min_mhz": min(clock_minima),
                "observed_clock_max_mhz": max(clock_maxima),
                "observed_clock_exact_match": str(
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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    by_operator: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in summaries:
        by_operator[str(row["operator_type"])].append(row)
    for operator, rows in by_operator.items():
        output_path = args.output_dir / f"{operator.lower()}_frequency.csv"
        with output_path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: int(row["frequency_mhz"])))

    optima_fields = [
        "family",
        "operator_type",
        "minimum_energy_frequency_mhz",
        "minimum_energy_mj",
        "minimum_edp_frequency_mhz",
        "minimum_edp_mj_ms",
        "latency_210_mhz_ms",
        "latency_2520_mhz_ms",
        "speedup_210_to_2520",
        "energy_range_over_min_percent",
        "latency_at_energy_optimum_ms",
        "latency_penalty_vs_fastest_percent",
    ]
    optima: list[dict[str, object]] = []
    for operator, rows in sorted(by_operator.items()):
        ordered = sorted(rows, key=lambda row: int(row["frequency_mhz"]))
        energy_best = min(ordered, key=lambda row: float(row["energy_median_mj"]))
        edp_best = min(ordered, key=lambda row: float(row["edp_mj_ms"]))
        fastest = min(float(row["latency_median_ms"]) for row in ordered)
        optimum_latency = float(energy_best["latency_median_ms"])
        optimum_energy = float(energy_best["energy_median_mj"])
        optima.append(
            {
                "family": family(operator),
                "operator_type": operator,
                "minimum_energy_frequency_mhz": energy_best["frequency_mhz"],
                "minimum_energy_mj": optimum_energy,
                "minimum_edp_frequency_mhz": edp_best["frequency_mhz"],
                "minimum_edp_mj_ms": edp_best["edp_mj_ms"],
                "latency_210_mhz_ms": ordered[0]["latency_median_ms"],
                "latency_2520_mhz_ms": ordered[-1]["latency_median_ms"],
                "speedup_210_to_2520": float(ordered[0]["latency_median_ms"])
                / float(ordered[-1]["latency_median_ms"]),
                "energy_range_over_min_percent": 100.0
                * (max(float(row["energy_median_mj"]) for row in ordered) / optimum_energy - 1.0),
                "latency_at_energy_optimum_ms": optimum_latency,
                "latency_penalty_vs_fastest_percent": 100.0 * (optimum_latency / fastest - 1.0),
            }
        )
    with (args.output_dir / "operator_optima.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=optima_fields)
        writer.writeheader()
        writer.writerows(optima)

    family_fields = [
        "family",
        "classification",
        "minimum_operator_speedup",
        "maximum_operator_speedup",
        "speedup_ratio_max_over_min",
        "minimum_energy_frequency_mhz",
        "maximum_energy_frequency_mhz",
        "energy_optimum_span_mhz",
        "minimum_edp_frequency_mhz",
        "maximum_edp_frequency_mhz",
        "edp_optimum_span_mhz",
    ]
    family_rows: list[dict[str, object]] = []
    for family_name in ["GNN", "DLRM", "TRANSFORMER"]:
        rows = [row for row in optima if row["family"] == family_name]
        speedups = [float(row["speedup_210_to_2520"]) for row in rows]
        energy_frequencies = [int(row["minimum_energy_frequency_mhz"]) for row in rows]
        edp_frequencies = [int(row["minimum_edp_frequency_mhz"]) for row in rows]
        speedup_ratio = max(speedups) / min(speedups)
        energy_span = max(energy_frequencies) - min(energy_frequencies)
        edp_span = max(edp_frequencies) - min(edp_frequencies)
        classification = "STRONG HETEROGENEITY" if speedup_ratio >= 2.0 else (
            "MODERATE HETEROGENEITY" if speedup_ratio >= 1.35 or energy_span >= 510 else "WEAK / NOT USEFUL"
        )
        family_rows.append(
            {
                "family": family_name,
                "classification": classification,
                "minimum_operator_speedup": min(speedups),
                "maximum_operator_speedup": max(speedups),
                "speedup_ratio_max_over_min": speedup_ratio,
                "minimum_energy_frequency_mhz": min(energy_frequencies),
                "maximum_energy_frequency_mhz": max(energy_frequencies),
                "energy_optimum_span_mhz": energy_span,
                "minimum_edp_frequency_mhz": min(edp_frequencies),
                "maximum_edp_frequency_mhz": max(edp_frequencies),
                "edp_optimum_span_mhz": edp_span,
            }
        )
    with (args.output_dir / "family_heterogeneity.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=family_fields)
        writer.writeheader()
        writer.writerows(family_rows)


if __name__ == "__main__":
    main()
