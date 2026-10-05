#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    task_id: int
    symbol: str
    operator: str
    branch: int


GNN_TASKS = tuple(
    Task(3 * partition + stage, f"GNN_{name}_P{partition}", name, partition)
    for partition in range(4)
    for stage, name in enumerate(("SPMM", "GEMM", "OUTPUT"))
) + (Task(12, "GNN_READOUT", "READOUT", 0),)
DLRM_TASKS = (
    Task(0, "DLRM_BOTTOM_GEMM", "BOTTOM_GEMM", 0),
    Task(1, "DLRM_EMBEDDING_B0", "EMBEDDING", 0),
    Task(2, "DLRM_EMBEDDING_B1", "EMBEDDING", 1),
    Task(3, "DLRM_EMBEDDING_B2", "EMBEDDING", 2),
    Task(4, "DLRM_EMBEDDING_B3", "EMBEDDING", 3),
    Task(5, "DLRM_INTERACTION", "INTERACTION", 0),
    Task(6, "DLRM_TOP_GEMM", "TOP_GEMM", 0),
    Task(7, "DLRM_OUTPUT", "OUTPUT", 0),
)


def frequency(operator: str, policy: str, low: int, mid: int, high: int) -> int:
    if policy == "uniform_low":
        return low
    if policy == "uniform_mid":
        return mid
    if policy == "uniform_high":
        return high
    if operator in {"SPMM", "EMBEDDING", "INTERACTION"}:
        return low
    return mid


def write_plan(path: Path, tasks: tuple[Task, ...], assignments: dict[int, tuple[int, int, int]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("task_id", "symbol", "region_id", "gpu", "frequency_mhz"))
        for task in tasks:
            region, gpu, clock = assignments[task.task_id]
            writer.writerow((task.task_id, task.symbol, region, gpu, clock))
    return len({value[0] for value in assignments.values()})


def gnn_assignments(structure: str, gpu_count: int, policy: str) -> dict[int, tuple[int, int, int]]:
    low, mid, high = 720, 1500, 2520
    result: dict[int, tuple[int, int, int]] = {}
    region_keys: dict[tuple[object, ...], int] = {}
    for task in GNN_TASKS:
        gpu = task.branch % gpu_count if task.operator != "READOUT" else 0
        if structure == "monolithic":
            key = ("all",)
            gpu = 0
        elif structure == "partition_local":
            key = ("partition", task.branch) if task.operator != "READOUT" else ("readout",)
        elif structure == "stage_structured":
            key = (task.operator, gpu)
        elif structure == "task_level":
            key = ("task", task.task_id)
        else:
            raise ValueError(structure)
        region = region_keys.setdefault(key, len(region_keys))
        result[task.task_id] = (region, gpu, frequency(task.operator, policy, low, mid, high))
    return result


def dlrm_assignments(structure: str, gpu_count: int, policy: str) -> dict[int, tuple[int, int, int]]:
    low, mid, high = 720, 1755, 2520
    result: dict[int, tuple[int, int, int]] = {}
    region_keys: dict[tuple[object, ...], int] = {}
    for task in DLRM_TASKS:
        gpu = task.branch % gpu_count if task.operator == "EMBEDDING" else 0
        if structure == "monolithic":
            key = ("all",)
            gpu = 0
        elif structure == "semantic_coarse":
            if task.operator == "BOTTOM_GEMM":
                key = ("bottom",)
            elif task.operator == "EMBEDDING":
                key = ("embedding", gpu)
            else:
                key = ("tail",)
        elif structure == "dvfs_structured":
            if task.operator == "BOTTOM_GEMM":
                key = ("bottom",)
            elif task.operator == "EMBEDDING":
                key = ("embedding", gpu)
            elif task.operator == "INTERACTION":
                key = ("interaction",)
            else:
                key = ("top_output",)
        elif structure == "task_level":
            key = ("task", task.task_id)
        else:
            raise ValueError(structure)
        region = region_keys.setdefault(key, len(region_keys))
        operator = task.operator
        if structure == "semantic_coarse" and operator in {"INTERACTION", "OUTPUT"} and policy == "heterogeneous":
            operator = "TOP_GEMM"
        result[task.task_id] = (region, gpu, frequency(operator, policy, low, mid, high))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows: list[dict[str, object]] = []
    policies = ("uniform_low", "uniform_mid", "uniform_high", "heterogeneous")
    specifications = {
        "gnn": (("monolithic", "partition_local", "stage_structured", "task_level"), GNN_TASKS, gnn_assignments),
        "dlrm": (("monolithic", "semantic_coarse", "dvfs_structured", "task_level"), DLRM_TASKS, dlrm_assignments),
    }
    for workload, (structures, tasks, builder) in specifications.items():
        for structure in structures:
            gpu_counts = (1,) if structure == "monolithic" else (1, 2, 4)
            for gpu_count in gpu_counts:
                for policy in policies:
                    if structure == "monolithic" and policy == "heterogeneous":
                        continue
                    if workload == "gnn" and structure == "partition_local" and policy == "heterogeneous":
                        continue
                    plan_id = f"{structure}_g{gpu_count}_{policy}"
                    assignments = builder(structure, gpu_count, policy)
                    region_count = write_plan(args.output_dir / workload / f"{plan_id}.csv", tasks, assignments)
                    requested = sorted({value[2] for value in assignments.values()})
                    rows.append(
                        {
                            "workload": workload,
                            "plan_id": plan_id,
                            "structure": structure,
                            "gpu_count": gpu_count,
                            "frequency_policy": policy,
                            "requested_clocks_mhz": ";".join(map(str, requested)),
                            "region_count": region_count,
                        }
                    )
    with (args.output_dir / "plan_manifest.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
