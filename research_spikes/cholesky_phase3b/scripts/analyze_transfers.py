#!/usr/bin/env python3

"""Summarize real L40S tile-transfer latency and energy batches."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fields = [
        "source_gpu",
        "destination_gpu",
        "bytes",
        "peer_access",
        "latency_samples",
        "latency_mean_ms",
        "latency_median_ms",
        "latency_min_ms",
        "latency_max_ms",
        "latency_stddev_ms",
        "energy_batches",
        "whole_pair_energy_mean_mj",
        "whole_pair_energy_median_mj",
        "whole_pair_energy_min_mj",
        "whole_pair_energy_max_mj",
        "source_uuid",
        "destination_uuid",
        "method",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for path in args.inputs:
            with path.open(newline="") as input_file:
                rows = list(csv.DictReader(input_file))
            latency_rows = [row for row in rows if row["record_kind"] == "latency"]
            energy_rows = [row for row in rows if row["record_kind"] == "energy"]
            latencies = [float(row["latency_ms"]) for row in latency_rows]
            energies = [float(row["per_transfer_energy_mj"]) for row in energy_rows]
            first = rows[0]
            writer.writerow(
                {
                    "source_gpu": first["source_gpu"],
                    "destination_gpu": first["destination_gpu"],
                    "bytes": first["bytes"],
                    "peer_access": first["peer_access"],
                    "latency_samples": len(latencies),
                    "latency_mean_ms": statistics.fmean(latencies),
                    "latency_median_ms": statistics.median(latencies),
                    "latency_min_ms": min(latencies),
                    "latency_max_ms": max(latencies),
                    "latency_stddev_ms": statistics.stdev(latencies),
                    "energy_batches": len(energies),
                    "whole_pair_energy_mean_mj": statistics.fmean(energies),
                    "whole_pair_energy_median_mj": statistics.median(energies),
                    "whole_pair_energy_min_mj": min(energies),
                    "whole_pair_energy_max_mj": max(energies),
                    "source_uuid": first["source_uuid"],
                    "destination_uuid": first["destination_uuid"],
                    "method": first["method"]
                    + "+HOST_STEADY_CLOCK+NVML_TOTAL_ENERGY_BATCH",
                }
            )


if __name__ == "__main__":
    main()
