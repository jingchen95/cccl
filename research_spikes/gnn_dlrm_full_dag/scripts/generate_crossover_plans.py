#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Generate a deliberately work-scaled GNN crossover plan set.

Partition count and per-partition work are independent inputs.  The generated
CSV files remain the only task-to-region/GPU/clock planner inputs consumed by
the CUDA executable.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


LOW, MID, HIGH = 720, 1500, 2520


@dataclass(frozen=True)
class WorkPoint:
    name: str
    rows: int
    nnz_per_row: int
    spmm_features: int
    gemm_output_width: int


@dataclass(frozen=True)
class Task:
    task_id: int
    symbol: str
    operator: str
    partition: int
    stage: str


WORK_POINTS = (
    WorkPoint("target_2_5ms", 32768, 32, 128, 256),
    WorkPoint("target_8_12ms", 65536, 32, 256, 512),
    WorkPoint("target_15_25ms", 131072, 32, 256, 512),
    WorkPoint("target_30_50ms", 262144, 32, 256, 512),
    WorkPoint("target_60_100ms", 524288, 32, 256, 512),
)


def tasks(partitions: int) -> tuple[Task, ...]:
    result: list[Task] = []
    for partition in range(partitions):
        for stage, operator in (("SPMM", "SPMM"), ("GEMM", "GEMM"), ("OUTPUT", "OUTPUT")):
            result.append(Task(len(result), f"GNN_{stage}_P{partition}", operator, partition, stage))
    if partitions == 4:
        result.append(Task(len(result), "GNN_READOUT", "READOUT", 0, "READOUT"))
        return tuple(result)
    width = partitions
    level = 0
    while width > 1:
        for pair in range(width // 2):
            result.append(
                Task(len(result), f"GNN_READOUT_L{level}_P{pair}", "READOUT", 0, "READOUT")
            )
        width = width // 2 + width % 2
        level += 1
    return tuple(result)


def clock(operator: str, policy: str, mixed: bool) -> int:
    # Zero is an absent clock request, not a request to change the device state.
    if operator in {"OUTPUT", "READOUT", "VERIFY_COPYOUT"} and not mixed:
        return 0
    if policy == "uniform_low":
        return LOW
    if policy == "uniform_mid":
        return MID
    if policy == "uniform_high":
        return HIGH
    if policy != "heterogeneous":
        raise ValueError(policy)
    if mixed:
        return MID
    return LOW if operator == "SPMM" else HIGH


def make_assignments(
    workload_tasks: tuple[Task, ...], structure: str, gpu_count: int, policy: str, wave: int
) -> dict[int, tuple[int, int, int]]:
    if structure == "monolithic" and gpu_count != 1:
        raise ValueError("monolithic is only meaningful with one GPU")
    keys: dict[tuple[object, ...], int] = {}
    result: dict[int, tuple[int, int, int]] = {}
    for task in workload_tasks:
        if structure == "monolithic":
            gpu, key, mixed = 0, ("all",), True
        elif task.stage in {"READOUT", "OUTPUT", "VERIFY_COPYOUT"}:
            gpu = 0 if task.stage == "READOUT" else task.partition % gpu_count
            key, mixed = ("validation", task.stage, task.task_id), False
        elif structure == "partition_local":
            gpu, key, mixed = task.partition % gpu_count, ("partition", task.partition), True
        elif structure == "task_level":
            gpu, key, mixed = task.partition % gpu_count, ("task", task.task_id), False
        elif structure == "stage_wave":
            gpu = task.partition % gpu_count
            gpu_slot = task.partition // max(1, gpu_count)
            wave_index = gpu_slot // max(1, wave)
            key, mixed = (task.stage, gpu, wave_index), False
        else:
            raise ValueError(structure)
        region = keys.setdefault(key, len(keys))
        result[task.task_id] = (region, gpu, clock(task.operator, policy, mixed))
    return result


def write_plan(path: Path, workload_tasks: tuple[Task, ...], assignments: dict[int, tuple[int, int, int]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("task_id", "symbol", "region_id", "gpu", "frequency_mhz"))
        for task in workload_tasks:
            writer.writerow((task.task_id, task.symbol, *assignments[task.task_id]))
    groups: dict[int, list[Task]] = {}
    for task in workload_tasks:
        groups.setdefault(assignments[task.task_id][0], []).append(task)
    with path.with_suffix(".regions.csv").open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("region_id", "gpu", "frequency_mhz", "classification", "task_ids"))
        for region, members in groups.items():
            operators = {task.operator for task in members} - {"OUTPUT", "READOUT", "VERIFY_COPYOUT"}
            kind = ("validation-only region" if not operators else
                    "frequency-compromise mixed application region" if len(operators) > 1 else
                    "frequency-homogeneous application region")
            _, gpu, frequency = assignments[members[0].task_id]
            writer.writerow((region, gpu, frequency, kind, ";".join(str(task.task_id) for task in members)))
    return len({value[0] for value in assignments.values()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    # p4 is used for the complete duration ladder. p8 repeats the middle and
    # large regimes to confirm that the result is not a one-GPU artifact.
    configurations = ((4, WORK_POINTS), (8, WORK_POINTS[1:4]))
    for partitions, points in configurations:
        for point in points:
            workload_tasks = tasks(partitions)
            structures = ("monolithic", "partition_local", "stage_wave", "task_level")
            for structure in structures:
                gpu_counts = (1,) if structure == "monolithic" else (1, 2, 4)
                waves = (1, 2, 4, 8, partitions) if structure == "stage_wave" else (partitions,)
                for wave in sorted(set(waves)):
                    for gpu_count in gpu_counts:
                        for policy in ("uniform_mid", "uniform_high", "heterogeneous"):
                            if structure == "monolithic" and policy == "heterogeneous":
                                continue
                            assignments = make_assignments(workload_tasks, structure, gpu_count, policy, wave)
                            plan_id = (
                                f"gnn_{partitions}p_{point.name}_{structure}_wave{wave}"
                                f"_g{gpu_count}_{policy}"
                            )
                            relative = Path("gnn_crossover") / f"{plan_id}.csv"
                            region_count = write_plan(args.output_dir / relative, workload_tasks, assignments)
                            rows.append(
                                {
                                    "workload": "gnn",
                                    "plan_id": plan_id,
                                    "plan_file": str(relative),
                                    "structure": structure,
                                    "partition_count": partitions,
                                    "work_scale": point.name,
                                    "rows_per_partition": point.rows,
                                    "nnz_per_row": point.nnz_per_row,
                                    "spmm_feature_width": point.spmm_features,
                                    "gemm_output_width": point.gemm_output_width,
                                    "partitions_per_region_wave": wave,
                                    "gpu_count": gpu_count,
                                    "frequency_policy": policy,
                                    "region_count": region_count,
                                    "requested_clocks_mhz": ";".join(
                                        map(str, sorted({value[2] for value in assignments.values()}))
                                    ),
                                }
                            )
    manifest = args.output_dir / "gnn_crossover_manifest.csv"
    with manifest.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"generated {len(rows)} GNN crossover plans")


if __name__ == "__main__":
    main()
