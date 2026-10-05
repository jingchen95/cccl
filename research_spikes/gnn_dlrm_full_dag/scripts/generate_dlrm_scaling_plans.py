#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


LOW, MID, HIGH = 720, 1755, 2520


@dataclass(frozen=True)
class Task:
    task_id: int
    symbol: str
    operator: str
    branch: int


TASKS = (
    Task(0, "DLRM_BOTTOM_GEMM", "BOTTOM_GEMM", 0),
    *(Task(index + 1, f"DLRM_EMBEDDING_B{index}", "EMBEDDING", index) for index in range(4)),
    Task(5, "DLRM_INTERACTION", "INTERACTION", 0),
    Task(6, "DLRM_TOP_GEMM", "TOP_GEMM", 0),
    Task(7, "DLRM_OUTPUT", "OUTPUT", 0),
)


def frequency(operator: str, policy: str) -> int:
    if policy == "uniform_low":
        return LOW
    if policy == "uniform_mid":
        return MID
    if policy == "uniform_high":
        return HIGH
    if operator in {"EMBEDDING", "INTERACTION", "OUTPUT"}:
        return LOW
    return HIGH


def assignments(structure: str, gpu_count: int, policy: str) -> dict[int, tuple[int, int, int]]:
    keys: dict[tuple[object, ...], int] = {}
    result: dict[int, tuple[int, int, int]] = {}
    for task in TASKS:
        gpu = task.branch % gpu_count if task.operator == "EMBEDDING" else 0
        if structure == "monolithic":
            key, gpu = ("all",), 0
        elif structure == "semantic_coarse":
            key = ("bottom",) if task.operator == "BOTTOM_GEMM" else (("embedding", gpu) if task.operator == "EMBEDDING" else ("tail",))
        elif structure == "dvfs_structured":
            if task.operator == "BOTTOM_GEMM":
                key = ("bottom",)
            elif task.operator == "EMBEDDING":
                key = ("embedding", gpu)
            elif task.operator == "INTERACTION":
                key = ("interaction",)
            elif task.operator == "TOP_GEMM":
                key = ("top",)
            else:
                key = ("output",)
        elif structure == "task_level":
            key = ("task", task.task_id)
        else:
            raise ValueError(structure)
        region = keys.setdefault(key, len(keys))
        mixed = structure in {"monolithic", "semantic_coarse"} and task.operator not in {"EMBEDDING"}
        clock = MID if policy == "heterogeneous" and mixed and structure == "semantic_coarse" else frequency(task.operator, policy)
        result[task.task_id] = (region, gpu, clock)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows: list[dict[str, object]] = []
    for structure in ("monolithic", "semantic_coarse", "dvfs_structured", "task_level"):
        for gpu_count in ((1,) if structure == "monolithic" else (1, 2, 4)):
            for policy in ("uniform_low", "uniform_mid", "uniform_high", "heterogeneous"):
                if structure == "monolithic" and policy == "heterogeneous":
                    continue
                plan_id = f"dlrm_{structure}_g{gpu_count}_{policy}"
                relative = Path("dlrm") / f"{plan_id}.csv"
                values = assignments(structure, gpu_count, policy)
                (args.output_dir / relative).parent.mkdir(parents=True, exist_ok=True)
                with (args.output_dir / relative).open("w", newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(("task_id", "symbol", "region_id", "gpu", "frequency_mhz"))
                    for task in TASKS:
                        region, gpu, clock = values[task.task_id]
                        writer.writerow((task.task_id, task.symbol, region, gpu, clock))
                rows.append(
                    {
                        "workload": "dlrm",
                        "plan_id": plan_id,
                        "plan_file": str(relative),
                        "structure": structure,
                        "gpu_count": gpu_count,
                        "frequency_policy": policy,
                        "region_count": len({value[0] for value in values.values()}),
                        "batch_size": 131072,
                        "embedding_table_count": 4,
                        "embedding_table_rows": 1048576,
                        "embedding_width": 128,
                        "bottom_mlp_width": 512,
                        "top_mlp_width": 256,
                    }
                )
    with (args.output_dir / "dlrm_plan_manifest.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"generated {len(rows)} DLRM plans")


if __name__ == "__main__":
    main()
