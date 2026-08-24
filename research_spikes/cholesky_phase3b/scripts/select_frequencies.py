#!/usr/bin/env python3

"""Query and select ten real, approximately evenly spaced GPU clocks."""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from pathlib import Path


def query_supported(device: int) -> list[int]:
    completed = subprocess.run(
        ["nvidia-smi", "-i", str(device), "-q", "-d", "SUPPORTED_CLOCKS"],
        check=True,
        capture_output=True,
        text=True,
    )
    frequencies = {
        int(match.group(1))
        for match in re.finditer(r"Graphics\s*:\s*(\d+)\s+MHz", completed.stdout)
    }
    if not frequencies:
        raise RuntimeError(f"GPU {device} reported no supported graphics clocks")
    return sorted(frequencies)


def gpu_uuid(device: int) -> str:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(device),
            "--query-gpu=uuid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def select_supported(frequencies: list[int], count: int) -> list[int]:
    if len(frequencies) < count:
        raise RuntimeError("fewer supported clocks than requested selection count")
    low, high = frequencies[0], frequencies[-1]
    selected: list[int] = []
    for index in range(count):
        target = low + (high - low) * index / (count - 1)
        choice = min(frequencies, key=lambda value: (abs(value - target), value))
        if choice not in selected:
            selected.append(choice)
    if len(selected) != count:
        raise RuntimeError("nearest-clock selection produced duplicate frequencies")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    devices = [int(value) for value in args.devices.split(",")]
    queried = {device: query_supported(device) for device in devices}
    reference = queried[devices[0]]
    for device, values in queried.items():
        if values != reference:
            raise RuntimeError(f"GPU {device} has a different supported clock set")
    selected = select_supported(reference, args.count)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "ordinal",
                "frequency_mhz",
                "minimum_supported_mhz",
                "maximum_supported_mhz",
                "supported_clock_count",
                "reference_gpu_uuid",
                "source",
            ]
        )
        for ordinal, frequency in enumerate(selected):
            writer.writerow(
                [
                    ordinal,
                    frequency,
                    reference[0],
                    reference[-1],
                    len(reference),
                    gpu_uuid(devices[0]),
                    "nvidia-smi SUPPORTED_CLOCKS nearest-even selection",
                ]
            )


if __name__ == "__main__":
    main()
