#!/usr/bin/env python3

"""Generate uniform-clock plans for the same-global-size Cholesky study."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from cholesky_model import (
    Task,
    build_tasks,
    dag_metrics,
    data_edges,
    exact_antichain_width,
    longest_path_levels,
    task_edges,
    topological_order,
)


WORKLOADS = (
    ("fine_16x16_tile2048", 16, 2048),
    ("coarse_8x8_tile4096", 8, 4096),
)


def canonical_regions(keys: list[object]) -> list[int]:
    mapping: dict[object, int] = {}
    result: list[int] = []
    for key in keys:
        if key not in mapping:
            mapping[key] = len(mapping)
        result.append(mapping[key])
    return result


def make_candidate(
    name: str,
    granularity_class: str,
    rationale: str,
    tasks: list[Task],
    tile_size: int,
    region_keys: list[object],
    task_gpus: list[int],
    frequency_mhz: int,
) -> dict[str, object]:
    regions = canonical_regions(region_keys)
    members: dict[int, list[Task]] = defaultdict(list)
    region_gpus: dict[int, int] = {}
    for task, region, gpu in zip(tasks, regions, task_gpus):
        members[region].append(task)
        if region in region_gpus and region_gpus[region] != gpu:
            raise RuntimeError(f"{name}: one region spans multiple GPUs")
        region_gpus[region] = gpu

    edges = task_edges(tasks)
    region_edges = {
        (regions[source], regions[destination])
        for source, destination in edges
        if regions[source] != regions[destination]
    }
    region_order = topological_order(len(members), region_edges)
    region_levels = longest_path_levels(len(members), region_edges)
    cross_gpu_data = {
        (regions[source], regions[destination], tile)
        for source, destination, tile in data_edges(tasks)
        if regions[source] != regions[destination]
        and region_gpus[regions[source]] != region_gpus[regions[destination]]
    }
    used_gpus = sorted(set(region_gpus.values()))
    return {
        "name": name,
        "class": granularity_class,
        "rationale": rationale,
        "frequency_mhz": frequency_mhz,
        "regions": regions,
        "members": members,
        "region_gpus": region_gpus,
        "region_edges": sorted(region_edges),
        "region_order": region_order,
        "region_level_widths": [
            region_levels.count(level) for level in range(max(region_levels) + 1)
        ],
        "region_width": exact_antichain_width(len(members), region_edges),
        "cross_gpu_data": sorted(cross_gpu_data),
        "cross_gpu_bytes": len(cross_gpu_data) * tile_size * tile_size * 8,
        "used_gpus": used_gpus,
    }


def structural_specs(
    tasks: list[Task],
) -> list[tuple[str, str, int, str, list[object], list[int]]]:
    specs: list[tuple[str, str, int, str, list[object], list[int]]] = [
        (
            "monolithic_1gpu",
            "monolithic",
            1,
            "One region is inherently placed on one GPU; internal child-graph parallelism remains available.",
            [0 for _ in tasks],
            [0 for _ in tasks],
        )
    ]
    for gpu_count in (1, 2, 4):
        specs.extend(
            [
                (
                    f"panel_coarse_{gpu_count}gpu",
                    "panel-coarse",
                    gpu_count,
                    "Panels form a chain; alternating devices is a communication-only control with no expected panel overlap."
                    if gpu_count > 1
                    else "One region per panel on one GPU.",
                    [task.panel for task in tasks],
                    [task.panel % gpu_count for task in tasks],
                ),
                (
                    f"structured_output_tile_{gpu_count}gpu",
                    "structured-intermediate",
                    gpu_count,
                    "Tasks updating one output tile stay together; independent output-row branches are distributed across GPUs.",
                    [task.output_tile for task in tasks],
                    [task.output_tile[0] % gpu_count for task in tasks],
                ),
                (
                    f"task_level_{gpu_count}gpu",
                    "task-level",
                    gpu_count,
                    "Each task is a region; independent output-row branches are distributed across GPUs.",
                    [task.id for task in tasks],
                    [task.output_tile[0] % gpu_count for task in tasks],
                ),
            ]
        )
    return specs


def write_candidate(
    candidate: dict[str, object], tasks: list[Task], output_dir: Path
) -> None:
    name = str(candidate["name"])
    regions = candidate["regions"]
    region_gpus = candidate["region_gpus"]
    frequency_mhz = int(candidate["frequency_mhz"])
    with (output_dir / f"{name}.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["task_id", "symbol", "region_id", "gpu", "frequency_mhz"])
        for task in tasks:
            region = regions[task.id]
            writer.writerow(
                [task.id, task.symbol, region, region_gpus[region], frequency_mhz]
            )

    document = {
        "name": name,
        "class": candidate["class"],
        "placement_rationale": candidate["rationale"],
        "gpu_count": len(candidate["used_gpus"]),
        "gpus": candidate["used_gpus"],
        "uniform_frequency_mhz": frequency_mhz,
        "region_count": len(candidate["members"]),
        "region_dag_width": candidate["region_width"],
        "region_level_widths": candidate["region_level_widths"],
        "cross_gpu_cuts": len(candidate["cross_gpu_data"]),
        "cross_gpu_bytes": candidate["cross_gpu_bytes"],
        "region_order": candidate["region_order"],
        "region_edges": candidate["region_edges"],
        "cross_gpu_data": candidate["cross_gpu_data"],
        "regions": [
            {
                "region_id": region,
                "gpu": region_gpus[region],
                "frequency_mhz": frequency_mhz,
                "tasks": [task.symbol for task in candidate["members"][region]],
            }
            for region in sorted(candidate["members"])
        ],
    }
    (output_dir / f"{name}.json").write_text(json.dumps(document, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frequencies", default="1500,2010,2265,2520")
    args = parser.parse_args()
    frequencies = [int(value) for value in args.frequencies.split(",")]
    if not frequencies or any(value <= 0 for value in frequencies):
        raise ValueError("frequencies must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    catalog: list[list[object]] = []
    dag_rows: list[list[object]] = []
    for workload, ntiles, tile_size in WORKLOADS:
        tasks = build_tasks(ntiles)
        metrics = dag_metrics(tasks)
        workload_dir = args.output_dir / workload
        workload_dir.mkdir(parents=True, exist_ok=True)
        for base_name, plan_class, requested_gpus, rationale, keys, gpus in structural_specs(tasks):
            for frequency_mhz in frequencies:
                name = f"{base_name}_f{frequency_mhz}"
                candidate = make_candidate(
                    name,
                    plan_class,
                    rationale,
                    tasks,
                    tile_size,
                    keys,
                    gpus,
                    frequency_mhz,
                )
                write_candidate(candidate, tasks, workload_dir)
                catalog.append(
                    [
                        workload,
                        ntiles,
                        tile_size,
                        ntiles * tile_size,
                        len(tasks),
                        name,
                        plan_class,
                        requested_gpus,
                        len(candidate["used_gpus"]),
                        frequency_mhz,
                        len(candidate["members"]),
                        len(candidate["region_edges"]),
                        candidate["region_width"],
                        len(candidate["cross_gpu_data"]),
                        candidate["cross_gpu_bytes"],
                        rationale,
                        "VALID_ACYCLIC",
                    ]
                )
        counts = metrics["type_counts"]
        dag_rows.append(
            [
                workload,
                ntiles,
                tile_size,
                ntiles * tile_size,
                metrics["tasks"],
                metrics["edges"],
                counts["POTRF"],
                counts["TRSM"],
                counts["SYRK"],
                counts["GEMM"],
                metrics["critical_path_tasks"],
                metrics["maximum_level_width"],
                metrics["maximum_ready_set_width"],
                metrics["exact_antichain_width"],
            ]
        )

    with (args.output_dir / "candidate_summary.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "workload",
                "ntiles",
                "tile_size",
                "global_matrix_size",
                "tasks",
                "plan",
                "class",
                "requested_gpu_count",
                "gpu_count",
                "frequency_mhz",
                "regions",
                "region_edges",
                "region_dag_width",
                "cross_gpu_cuts",
                "cross_gpu_bytes",
                "placement_rationale",
                "status",
            ]
        )
        writer.writerows(catalog)

    with (args.output_dir / "dag_summary.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "workload",
                "ntiles",
                "tile_size",
                "global_matrix_size",
                "tasks",
                "edges",
                "potrf_tasks",
                "trsm_tasks",
                "syrk_tasks",
                "gemm_tasks",
                "critical_path_tasks",
                "maximum_level_width",
                "maximum_ready_set_width",
                "exact_antichain_width",
            ]
        )
        writer.writerows(dag_rows)


if __name__ == "__main__":
    main()
