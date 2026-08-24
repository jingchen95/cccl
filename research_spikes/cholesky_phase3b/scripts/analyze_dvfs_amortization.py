#!/usr/bin/env python3

"""Compare useful-clock kernel duration with relevant Uranus DVFS transitions."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-1024", type=Path, required=True)
    parser.add_argument("--profile-2048", type=Path, required=True)
    parser.add_argument("--dvfs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    relevant = {2010, 2265, 2520}
    with args.dvfs.open(newline="") as input_file:
        transitions = [
            float(row["transition_time_median_us"]) / 1000.0
            for row in csv.DictReader(input_file)
            if int(row["old_frequency_mhz"]) in relevant
            and int(row["new_frequency_mhz"]) in relevant
        ]
    transition_median = statistics.median(transitions)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "tile_size",
                "kernel_samples",
                "useful_clock_kernel_duration_median_ms",
                "relevant_dvfs_transition_median_ms",
                "transition_to_kernel_ratio",
                "relevant_frequency_set_mhz",
            ]
        )
        for tile_size, profile in ((1024, args.profile_1024), (2048, args.profile_2048)):
            with profile.open(newline="") as input_file:
                kernels = [
                    float(row["latency_median_ms"])
                    for row in csv.DictReader(input_file)
                    if int(row["frequency_mhz"]) in relevant
                ]
            kernel_median = statistics.median(kernels)
            writer.writerow(
                [
                    tile_size,
                    len(kernels),
                    kernel_median,
                    transition_median,
                    transition_median / kernel_median,
                    ";".join(map(str, sorted(relevant))),
                ]
            )


if __name__ == "__main__":
    main()
