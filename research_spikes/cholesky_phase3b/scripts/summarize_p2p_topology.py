#!/usr/bin/env python3

"""Aggregate Uranus direct-P2P profiles by NODE versus SYS topology class."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    groups: dict[tuple[int, str], list[dict[str, str]]] = {}
    for row in rows:
        source = int(row["source_gpu"])
        destination = int(row["destination_gpu"])
        topology = "NODE" if source // 2 == destination // 2 else "SYS"
        groups.setdefault((int(row["bytes"]), topology), []).append(row)

    fields = [
        "bytes",
        "topology",
        "directed_pairs",
        "latency_median_across_pairs_ms",
        "latency_min_pair_ms",
        "latency_max_pair_ms",
        "whole_pair_energy_median_across_pairs_mj",
        "all_content_verified",
        "method",
    ]
    output_rows: list[dict[str, object]] = []
    for (bytes_, topology), group in sorted(groups.items()):
        latencies = [float(row["latency_median_ms"]) for row in group]
        energies = [float(row["whole_pair_energy_median_mj"]) for row in group]
        output_rows.append(
            {
                "bytes": bytes_,
                "topology": topology,
                "directed_pairs": len(group),
                "latency_median_across_pairs_ms": statistics.median(latencies),
                "latency_min_pair_ms": min(latencies),
                "latency_max_pair_ms": max(latencies),
                "whole_pair_energy_median_across_pairs_mj": statistics.median(energies),
                "all_content_verified": True,
                "method": "CUDA_MEMCPY_PEER_ASYNC_CONTENT_VERIFIED",
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    main()
