#!/usr/bin/env python3

"""Summarize retained nvidia-smi dmon diagnostics for extended plans."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows: list[dict[str, object]] = []
    for path in sorted(args.results_dir.glob("*/*/measurement/gpu_dmon.log")):
        samples: dict[int, list[tuple[float, float]]] = {}
        for line in path.read_text().splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 6 or fields[1] == "-" or fields[4] == "-":
                continue
            gpu = int(fields[0])
            samples.setdefault(gpu, []).append((float(fields[1]), float(fields[4])))
        for gpu, values in sorted(samples.items()):
            powers = [value[0] for value in values]
            utilizations = [value[1] for value in values]
            rows.append(
                {
                    "workload": path.parents[2].name,
                    "plan": path.parents[1].name,
                    "gpu": gpu,
                    "samples": len(values),
                    "sm_utilization_mean_percent": statistics.fmean(utilizations),
                    "sm_utilization_max_percent": max(utilizations),
                    "power_mean_w": statistics.fmean(powers),
                    "power_max_w": max(powers),
                    "method": "NVIDIA_SMI_DMON_1S_DIAGNOSTIC",
                }
            )
    if not rows:
        raise RuntimeError("no dmon samples found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
