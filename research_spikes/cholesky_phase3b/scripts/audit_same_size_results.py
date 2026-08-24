#!/usr/bin/env python3

"""Mechanically audit the completed same-global-size measurement table."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


EXPECTED_WORKLOADS = {
    "fine_16x16_tile2048": {"tasks": "816", "ntiles": "16", "tile_size": "2048"},
    "coarse_8x8_tile4096": {"tasks": "120", "ntiles": "8", "tile_size": "4096"},
}
EXPECTED_FREQUENCIES = {"1500", "2010", "2265", "2520"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    with args.results.open(newline="") as input_file:
        rows = list(csv.DictReader(input_file))

    require(len(rows) == 80, f"expected 80 plans, found {len(rows)}")
    workload_counts = Counter(row["workload"] for row in rows)
    require(
        workload_counts == Counter({name: 40 for name in EXPECTED_WORKLOADS}),
        f"unexpected workload counts: {workload_counts}",
    )

    frequencies: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        workload = row["workload"]
        expected = EXPECTED_WORKLOADS[workload]
        require(row["tasks"] == expected["tasks"], f"{row['plan']}: wrong task count")
        require(row["ntiles"] == expected["ntiles"], f"{row['plan']}: wrong tile count")
        require(row["tile_size"] == expected["tile_size"], f"{row['plan']}: wrong tile size")
        require(row["global_matrix_size"] == "32768", f"{row['plan']}: wrong global size")
        require(row["replay_samples"] == "5", f"{row['plan']}: wrong replay count")
        require(row["verification_status"] == "PASS", f"{row['plan']}: verification failed")
        require(row["transport"] == "DIRECT_P2P", f"{row['plan']}: wrong transport")
        require(
            row["clock_request_records_match"] == "true",
            f"{row['plan']}: transition record differs from requested clock",
        )
        require(
            row["clock_transition_records"] == row["gpu_count"],
            f"{row['plan']}: expected one initial clock request per GPU",
        )
        require(row["graph_exec_reused"] == "true", f"{row['plan']}: graphExec not reused")
        require(row["clocks_reset"] == "true", f"{row['plan']}: clocks not reset")
        require(
            float(row["replay_dvfs_transitions_median"]) == 0.0,
            f"{row['plan']}: replay transition under a uniform clock",
        )
        if int(row["gpu_count"]) == 1:
            require(
                int(row["actual_cross_gpu_transfers"]) == 0,
                f"{row['plan']}: one-GPU plan has a peer copy",
            )
        frequencies[workload].add(row["frequency_mhz"])

    for workload, observed in frequencies.items():
        require(
            observed == EXPECTED_FREQUENCIES,
            f"{workload}: unexpected frequency set {observed}",
        )

    maximum_residual = max(float(row["verification_max_residual"]) for row in rows)
    print("SAME_SIZE_AUDIT=PASS")
    print(f"plans={len(rows)}")
    print(f"replay_samples={sum(int(row['replay_samples']) for row in rows)}")
    print(f"maximum_scaled_residual={maximum_residual:.17g}")
    print("transport=DIRECT_P2P")
    immediate_matches = sum(
        row["immediate_observed_clock_match"] == "true" for row in rows
    )
    print("clock_request_records_match=true")
    print(f"immediate_observed_clock_matches={immediate_matches}/{len(rows)}")
    print("uniform_replay_dvfs_transitions=0")
    print("graph_exec_reused=true")
    print("clocks_reset=true")


if __name__ == "__main__":
    main()
