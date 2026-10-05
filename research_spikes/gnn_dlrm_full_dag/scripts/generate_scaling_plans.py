#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Generate parameterized GNN scaling plans and the retained DLRM matrix.

The CSV is the only planner input.  The executable remains unchanged when a
different plan is selected; dimensions are passed as manifest parameters.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


LOW = 720
MID = 1500
HIGH = 2520


@dataclass(frozen=True)
class Task:
    task_id: int
    symbol: str
    operator: str
    partition: int
    stage: str


@dataclass(frozen=True)
class GnnConfig:
    partitions: int
    rows: int
    nnz_per_row: int
    spmm_features: int
    gemm_output_width: int
    scale: str


def gnn_tasks(partitions: int) -> tuple[Task, ...]:
    tasks: list[Task] = []
    for partition in range(partitions):
        for stage, operator in (("SPMM", "SPMM"), ("GEMM", "GEMM"), ("OUTPUT", "OUTPUT")):
            task_id = len(tasks)
            tasks.append(Task(task_id, f"GNN_{stage}_P{partition}", operator, partition, stage))
    if partitions == 4:
        tasks.append(Task(len(tasks), "GNN_READOUT", "READOUT", 0, "READOUT"))
    else:
        width = partitions
        level = 0
        while width > 1:
            pair_count = width // 2
            for pair in range(pair_count):
                tasks.append(
                    Task(
                        len(tasks),
                        f"GNN_READOUT_L{level}_P{pair}",
                        "READOUT",
                        0,
                        "READOUT",
                    )
                )
            width = pair_count + (width % 2)
            level += 1
    return tuple(tasks)


def operator_frequency(operator: str, policy: str, mixed_region: bool = False) -> int:
    if policy == "uniform_low":
        return LOW
    if policy == "uniform_mid":
        return MID
    if policy == "uniform_high":
        return HIGH
    if policy != "heterogeneous":
        raise ValueError(policy)
    if mixed_region:
        return MID
    # OUTPUT and READOUT only materialize the validation scalar.  Keep them at
    # the preceding GEMM/high state so validation cannot create an extra
    # LOW<->HIGH transition that is unrelated to application work.
    if operator in {"OUTPUT", "READOUT"}:
        return HIGH
    return LOW if operator == "SPMM" else HIGH


def build_gnn_assignments(
    tasks: tuple[Task, ...], structure: str, gpu_count: int, policy: str, wave: int
) -> dict[int, tuple[int, int, int]]:
    if structure == "monolithic" and gpu_count != 1:
        raise ValueError("monolithic is only meaningful with one GPU")
    if structure == "partition_local" and policy == "heterogeneous":
        # A partition-local region intentionally mixes SpMM/GEMM/OUTPUT, so it
        # cannot hold two requested clocks.  MID is the honest mixed-region
        # setting; the analysis labels it as a uniform mixed-region baseline.
        pass
    assignments: dict[int, tuple[int, int, int]] = {}
    region_keys: dict[tuple[object, ...], int] = {}
    for task in tasks:
        if structure == "monolithic":
            gpu = 0
            key: tuple[object, ...] = ("all",)
            mixed_region = True
        elif task.stage == "READOUT":
            gpu = 0
            key = ("readout",)
            mixed_region = False
        elif structure == "partition_local":
            gpu = task.partition % gpu_count
            key = ("partition", task.partition)
            mixed_region = True
        elif structure == "task_level":
            gpu = task.partition % gpu_count
            key = ("task", task.task_id)
            mixed_region = False
        elif structure in {"stage_wave", "gpu_batched"}:
            gpu = task.partition % gpu_count
            # Wave over the ordered partitions assigned to this GPU, rather
            # than over absolute partition IDs.  With two GPUs, P0/P2 and
            # P1/P3 are the first same-GPU pairs for wave=2.
            gpu_slot = task.partition // max(1, gpu_count)
            wave_index = gpu_slot // max(1, wave)
            key = (task.stage, gpu, wave_index)
            mixed_region = False
        else:
            raise ValueError(structure)
        region = region_keys.setdefault(key, len(region_keys))
        clock = operator_frequency(task.operator, policy, mixed_region)
        assignments[task.task_id] = (region, gpu, clock)
    return assignments


def write_plan(path: Path, tasks: tuple[Task, ...], assignments: dict[int, tuple[int, int, int]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("task_id", "symbol", "region_id", "gpu", "frequency_mhz"))
        for task in tasks:
            region, gpu, clock = assignments[task.task_id]
            writer.writerow((task.task_id, task.symbol, region, gpu, clock))
    return len({value[0] for value in assignments.values()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    configs = (
        GnnConfig(4, 131072, 32, 256, 512, "macro"),
        GnnConfig(8, 65536, 32, 256, 512, "macro"),
        GnnConfig(16, 32768, 32, 128, 256, "micro"),
        GnnConfig(32, 32768, 32, 128, 256, "micro"),
    )
    structures = ("monolithic", "partition_local", "stage_wave", "task_level")
    policies = ("uniform_low", "uniform_mid", "uniform_high", "heterogeneous")
    rows: list[dict[str, object]] = []
    for config in configs:
        tasks = gnn_tasks(config.partitions)
        waves = sorted({1, 2, 4, 8, config.partitions})
        for structure in structures:
            gpu_counts = (1,) if structure == "monolithic" else (1, 2, 4)
            selected_waves = waves if structure == "stage_wave" else (config.partitions,)
            for wave in selected_waves:
                for gpu_count in gpu_counts:
                    for policy in policies:
                        if structure == "monolithic" and policy == "heterogeneous":
                            continue
                        assignments = build_gnn_assignments(tasks, structure, gpu_count, policy, wave)
                        plan_id = (
                            f"gnn_p{config.partitions}_{config.scale}_{structure}"
                            f"_wave{wave}_g{gpu_count}_{policy}"
                        )
                        relative = Path("gnn") / f"{plan_id}.csv"
                        region_count = write_plan(args.output_dir / relative, tasks, assignments)
                        rows.append(
                            {
                                "workload": "gnn",
                                "plan_id": plan_id,
                                "plan_file": str(relative),
                                "structure": structure,
                                "partition_count": config.partitions,
                                "scale": config.scale,
                                "rows_per_partition": config.rows,
                                "nnz_per_row": config.nnz_per_row,
                                "spmm_feature_width": config.spmm_features,
                                "gemm_output_width": config.gemm_output_width,
                                "partitions_per_region_wave": wave,
                                "gpu_count": gpu_count,
                                "frequency_policy": policy,
                                "region_count": region_count,
                                "requested_clocks_mhz": ";".join(
                                    map(str, sorted({value[2] for value in assignments.values()}))
                                ),
                            }
                        )

    manifest = args.output_dir / "scaling_plan_manifest.csv"
    with manifest.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"generated {len(rows)} GNN plans in {args.output_dir}")


if __name__ == "__main__":
    main()
