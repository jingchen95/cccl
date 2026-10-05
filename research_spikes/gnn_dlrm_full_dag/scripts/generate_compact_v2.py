#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Generate 22 compact repair cases; never generate the full Cartesian sweep."""
import argparse
import csv
from pathlib import Path
from generate_crossover_plans import WORK_POINTS, tasks, make_assignments, write_plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    study = Path(__file__).resolve().parents[1]
    entries = []
    for point in (WORK_POINTS[0], WORK_POINTS[2], WORK_POINTS[4]):
        for gpu in (1, 2):
            for policy in ("uniform_mid", "uniform_high", "heterogeneous"):
                name = f"gnn_4p_{point.name}_stage_wave_wave2_g{gpu}_{policy}"
                write_plan(args.output / f"{name}.csv", tasks(4), make_assignments(tasks(4), "stage_wave", gpu, policy, 2))
                entries.append(dict(plan_id=name, workload="gnn", plan_file=f"{name}.csv", partitions=4,
                                    rows=point.rows, nnz=point.nnz_per_row, features=point.spmm_features, output_width=point.gemm_output_width))
    point = WORK_POINTS[2]
    name = "gnn_4p_target_15_25ms_partition_local_g1_heterogeneous"
    write_plan(args.output / f"{name}.csv", tasks(4), make_assignments(tasks(4), "partition_local", 1, "heterogeneous", 4))
    entries.append(dict(plan_id=name, workload="gnn", plan_file=f"{name}.csv", partitions=4,
                        rows=point.rows, nnz=point.nnz_per_row, features=point.spmm_features, output_width=point.gemm_output_width))
    for gpu in (1, 2, 4):
        name = f"dlrm_task_level_g{gpu}_uniform_mid"
        with (study / "plans" / "dlrm" / f"task_level_g{gpu}_uniform_mid.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        for row in rows:
            if "OUTPUT" in row["symbol"]:
                row["frequency_mhz"] = "0"
        with (args.output / f"{name}.csv").open("x", newline="") as dest:
            writer = csv.DictWriter(dest, rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        entries.append(dict(plan_id=name, workload="dlrm", plan_file=f"{name}.csv", partitions=0, rows=0, nnz=0, features=0, output_width=0))
    with (args.output / "manifest.csv").open("x", newline="") as dest:
        writer = csv.DictWriter(dest, entries[0].keys()); writer.writeheader(); writer.writerows(entries)
    print(f"Generated {len(entries)} compact cases")


if __name__ == "__main__":
    main()
