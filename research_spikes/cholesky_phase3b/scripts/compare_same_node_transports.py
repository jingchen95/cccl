#!/usr/bin/env python3

"""Compare content-verified direct and staged transfer tables on one node."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load(path: Path) -> dict[tuple[int, int, int], dict[str, str]]:
    with path.open(newline="") as input_file:
        return {
            (int(row["source_gpu"]), int(row["destination_gpu"]), int(row["bytes"])): row
            for row in csv.DictReader(input_file)
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    staged = load(args.staged)
    direct = load(args.direct)
    keys = sorted(staged.keys() & direct.keys())
    if not keys:
        raise RuntimeError("no direction/payload matches between transport tables")

    fields = [
        "source_gpu",
        "destination_gpu",
        "bytes",
        "topology",
        "staged_latency_median_ms",
        "direct_latency_median_ms",
        "direct_latency_change_percent",
        "staged_energy_median_mj",
        "direct_energy_median_mj",
        "direct_energy_change_percent",
        "comparison_scope",
    ]
    rows: list[dict[str, object]] = []
    for source, destination, bytes_ in keys:
        left = staged[(source, destination, bytes_)]
        right = direct[(source, destination, bytes_)]
        staged_latency = float(left["latency_median_ms"])
        direct_latency = float(right["latency_median_ms"])
        staged_energy = float(left["whole_pair_energy_median_mj"])
        direct_energy = float(right["whole_pair_energy_median_mj"])
        rows.append(
            {
                "source_gpu": source,
                "destination_gpu": destination,
                "bytes": bytes_,
                "topology": "NODE" if source // 2 == destination // 2 else "SYS",
                "staged_latency_median_ms": staged_latency,
                "direct_latency_median_ms": direct_latency,
                "direct_latency_change_percent": 100.0
                * (direct_latency - staged_latency)
                / staged_latency,
                "staged_energy_median_mj": staged_energy,
                "direct_energy_median_mj": direct_energy,
                "direct_energy_change_percent": 100.0
                * (direct_energy - staged_energy)
                / staged_energy,
                "comparison_scope": "SAME_URANUS_L40S_CONTENT_VERIFIED",
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
