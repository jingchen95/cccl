#!/usr/bin/env python3

"""Measure real locked-core-clock transition API latency and energy deltas."""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import pynvml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--frequencies", default="210,2010,2265,2520")
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--raw-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--batch-energy-output", type=Path, required=True)
    parser.add_argument("--batch-transition-pairs", type=int, default=50)
    args = parser.parse_args()

    frequencies = [int(value) for value in args.frequencies.split(",")]
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.device)
    uuid = pynvml.nvmlDeviceGetUUID(handle)
    pci = pynvml.nvmlDeviceGetPciInfo(handle).busId
    if isinstance(uuid, bytes):
        uuid = uuid.decode()
    if isinstance(pci, bytes):
        pci = pci.decode()

    rows: list[dict[str, object]] = []
    try:
        for old_frequency in frequencies:
            for new_frequency in frequencies:
                if old_frequency == new_frequency:
                    continue
                for repetition in range(args.repetitions):
                    pynvml.nvmlDeviceSetGpuLockedClocks(
                        handle, old_frequency, old_frequency
                    )
                    time.sleep(0.01)
                    observed_before = pynvml.nvmlDeviceGetClockInfo(
                        handle, pynvml.NVML_CLOCK_GRAPHICS
                    )
                    energy_before = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
                    start_ns = time.perf_counter_ns()
                    pynvml.nvmlDeviceSetGpuLockedClocks(
                        handle, new_frequency, new_frequency
                    )
                    end_ns = time.perf_counter_ns()
                    energy_after = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
                    observed_after = pynvml.nvmlDeviceGetClockInfo(
                        handle, pynvml.NVML_CLOCK_GRAPHICS
                    )
                    rows.append(
                        {
                            "gpu": args.device,
                            "gpu_uuid": uuid,
                            "pci_bus_id": pci,
                            "old_frequency_mhz": old_frequency,
                            "new_frequency_mhz": new_frequency,
                            "repetition": repetition,
                            "observed_before_mhz": observed_before,
                            "observed_after_mhz": observed_after,
                            "transition_time_us": (end_ns - start_ns) / 1000.0,
                            "transition_energy_mj": energy_after - energy_before,
                            "method": "NVML_LOCKED_CLOCK_API_AND_TOTAL_ENERGY",
                        }
                    )
        batch_rows: list[dict[str, object]] = []
        for left_index, left_frequency in enumerate(frequencies):
            for right_frequency in frequencies[left_index + 1 :]:
                pynvml.nvmlDeviceSetGpuLockedClocks(
                    handle, left_frequency, left_frequency
                )
                time.sleep(0.01)
                energy_before = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
                start_ns = time.perf_counter_ns()
                for _ in range(args.batch_transition_pairs):
                    pynvml.nvmlDeviceSetGpuLockedClocks(
                        handle, right_frequency, right_frequency
                    )
                    pynvml.nvmlDeviceSetGpuLockedClocks(
                        handle, left_frequency, left_frequency
                    )
                end_ns = time.perf_counter_ns()
                energy_after = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
                transition_count = 2 * args.batch_transition_pairs
                batch_rows.append(
                    {
                        "gpu": args.device,
                        "gpu_uuid": uuid,
                        "pci_bus_id": pci,
                        "frequency_a_mhz": left_frequency,
                        "frequency_b_mhz": right_frequency,
                        "transition_count": transition_count,
                        "batch_time_ms": (end_ns - start_ns) / 1.0e6,
                        "batch_energy_mj": energy_after - energy_before,
                        "mean_time_per_transition_us": (end_ns - start_ns)
                        / 1000.0
                        / transition_count,
                        "mean_energy_per_transition_mj": (
                            energy_after - energy_before
                        )
                        / transition_count,
                        "directional_resolution": "UNDIRECTED_PAIR_AVERAGE",
                        "method": "REPEATED_NVML_LOCKED_CLOCK_TRANSITIONS+TOTAL_ENERGY",
                    }
                )
    finally:
        try:
            pynvml.nvmlDeviceResetGpuLockedClocks(handle)
        finally:
            pynvml.nvmlShutdown()

    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with args.raw_output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary_fields = [
        "gpu",
        "gpu_uuid",
        "pci_bus_id",
        "old_frequency_mhz",
        "new_frequency_mhz",
        "repetitions",
        "transition_time_mean_us",
        "transition_time_median_us",
        "transition_time_min_us",
        "transition_time_max_us",
        "transition_time_stddev_us",
        "transition_energy_mean_mj",
        "transition_energy_median_mj",
        "transition_energy_min_mj",
        "transition_energy_max_mj",
        "energy_counter_zero_fraction",
        "method",
    ]
    with args.summary_output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=summary_fields)
        writer.writeheader()
        for old_frequency in frequencies:
            for new_frequency in frequencies:
                group = [
                    row
                    for row in rows
                    if row["old_frequency_mhz"] == old_frequency
                    and row["new_frequency_mhz"] == new_frequency
                ]
                if not group:
                    continue
                times = [float(row["transition_time_us"]) for row in group]
                energies = [float(row["transition_energy_mj"]) for row in group]
                writer.writerow(
                    {
                        "gpu": args.device,
                        "gpu_uuid": uuid,
                        "pci_bus_id": pci,
                        "old_frequency_mhz": old_frequency,
                        "new_frequency_mhz": new_frequency,
                        "repetitions": len(group),
                        "transition_time_mean_us": statistics.fmean(times),
                        "transition_time_median_us": statistics.median(times),
                        "transition_time_min_us": min(times),
                        "transition_time_max_us": max(times),
                        "transition_time_stddev_us": statistics.stdev(times),
                        "transition_energy_mean_mj": statistics.fmean(energies),
                        "transition_energy_median_mj": statistics.median(energies),
                        "transition_energy_min_mj": min(energies),
                        "transition_energy_max_mj": max(energies),
                        "energy_counter_zero_fraction": sum(value == 0 for value in energies)
                        / len(energies),
                        "method": "NVML_LOCKED_CLOCK_API_AND_TOTAL_ENERGY",
                    }
                )

    args.batch_energy_output.parent.mkdir(parents=True, exist_ok=True)
    with args.batch_energy_output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(batch_rows[0]))
        writer.writeheader()
        writer.writerows(batch_rows)


if __name__ == "__main__":
    try:
        main()
    except (pynvml.NVMLError_NoPermission, pynvml.NVMLError_NotSupported) as error:
        print(f"DVFS_TRANSITION_SKIP_DVFS: {error}", file=sys.stderr)
        raise SystemExit(77) from error
