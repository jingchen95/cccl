#!/usr/bin/env python3

"""Generate the controlled plan family for the Phase 3B-Extended regimes."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Workload:
    name: str
    ntiles: int
    tile_size: int


def load_costs(
    path: Path, tile_size: int
) -> dict[tuple[str, int], tuple[float, float]]:
    result: dict[tuple[str, int], tuple[float, float]] = {}
    with path.open(newline="") as input_file:
        for row in csv.DictReader(input_file):
            if int(row["tile_size"]) != tile_size:
                continue
            result[(row["task_type"], int(row["frequency_mhz"]))] = (
                float(row["latency_median_ms"]),
                float(row["energy_median_mj"]),
            )
    if not result:
        raise RuntimeError(f"no tile={tile_size} costs in {path}")
    return result


def canonical_regions(keys: list[object]) -> list[int]:
    mapping: dict[object, int] = {}
    result: list[int] = []
    for key in keys:
        if key not in mapping:
            mapping[key] = len(mapping)
        result.append(mapping[key])
    return result


def choose_frequency(
    members: list[Task],
    costs: dict[tuple[str, int], tuple[float, float]],
    candidate_frequencies: list[int],
    frequency_policy: str,
) -> int:
    if frequency_policy == "uniform-high":
        return max(candidate_frequencies)
    scored: list[tuple[float, float, int]] = []
    for frequency in candidate_frequencies:
        time_ms = sum(costs[(task.task_type, frequency)][0] for task in members)
        energy_mj = sum(costs[(task.task_type, frequency)][1] for task in members)
        scored.append((energy_mj, time_ms, frequency))
    return min(scored)[2]


def make_candidate(
    name: str,
    plan_class: str,
    frequency_policy: str,
    rationale: str,
    tasks: list[Task],
    tile_size: int,
    costs: dict[tuple[str, int], tuple[float, float]],
    candidate_frequencies: list[int],
    region_keys: list[object],
    task_gpus: list[int],
) -> dict[str, object]:
    regions = canonical_regions(region_keys)
    members: dict[int, list[Task]] = defaultdict(list)
    region_gpus: dict[int, int] = {}
    for task, region, gpu in zip(tasks, regions, task_gpus):
        members[region].append(task)
        if region in region_gpus and region_gpus[region] != gpu:
            raise RuntimeError(f"{name}: region {region} spans multiple GPUs")
        region_gpus[region] = gpu

    region_frequencies = {
        region: choose_frequency(
            region_members,
            costs,
            candidate_frequencies,
            frequency_policy,
        )
        for region, region_members in members.items()
    }
    edges = task_edges(tasks)
    region_edges = {
        (regions[source], regions[destination])
        for source, destination in edges
        if regions[source] != regions[destination]
    }
    region_order = topological_order(len(members), region_edges)
    region_levels = longest_path_levels(len(members), region_edges)
    level_widths = [
        region_levels.count(level) for level in range(max(region_levels) + 1)
    ]

    cross_gpu_data = {
        (regions[source], regions[destination], tile)
        for source, destination, tile in data_edges(tasks)
        if regions[source] != regions[destination]
        and region_gpus[regions[source]] != region_gpus[regions[destination]]
    }
    transitions = 0
    previous_frequency: dict[int, int] = {}
    for region in region_order:
        gpu = region_gpus[region]
        frequency = region_frequencies[region]
        if previous_frequency.get(gpu) != frequency:
            transitions += 1
            previous_frequency[gpu] = frequency

    return {
        "name": name,
        "class": plan_class,
        "frequency_policy": frequency_policy,
        "placement_rationale": rationale,
        "regions": regions,
        "members": members,
        "region_gpus": region_gpus,
        "region_frequencies": region_frequencies,
        "region_edges": sorted(region_edges),
        "region_order": region_order,
        "region_level_widths": level_widths,
        "region_width": exact_antichain_width(len(members), region_edges),
        "cross_gpu_data": sorted(cross_gpu_data),
        "cross_gpu_bytes": len(cross_gpu_data) * tile_size * tile_size * 8,
        "topological_frequency_transitions": transitions,
    }


def write_candidate(
    candidate: dict[str, object], tasks: list[Task], output_dir: Path
) -> None:
    name = str(candidate["name"])
    regions = candidate["regions"]
    region_gpus = candidate["region_gpus"]
    region_frequencies = candidate["region_frequencies"]
    with (output_dir / f"{name}.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["task_id", "symbol", "region_id", "gpu", "frequency_mhz"])
        for task in tasks:
            region = regions[task.id]
            writer.writerow(
                [
                    task.id,
                    task.symbol,
                    region,
                    region_gpus[region],
                    region_frequencies[region],
                ]
            )

    document = {
        "name": name,
        "class": candidate["class"],
        "frequency_policy": candidate["frequency_policy"],
        "placement_rationale": candidate["placement_rationale"],
        "region_count": len(candidate["members"]),
        "region_dag_width": candidate["region_width"],
        "region_level_widths": candidate["region_level_widths"],
        "cross_gpu_cuts": len(candidate["cross_gpu_data"]),
        "cross_gpu_bytes": candidate["cross_gpu_bytes"],
        "topological_frequency_transitions": candidate[
            "topological_frequency_transitions"
        ],
        "region_order": candidate["region_order"],
        "region_edges": candidate["region_edges"],
        "cross_gpu_data": candidate["cross_gpu_data"],
        "regions": [
            {
                "region_id": region,
                "gpu": region_gpus[region],
                "frequency_mhz": region_frequencies[region],
                "tasks": [task.symbol for task in candidate["members"][region]],
            }
            for region in sorted(candidate["members"])
        ],
    }
    (output_dir / f"{name}.json").write_text(json.dumps(document, indent=2) + "\n")


def candidate_specs(tasks: list[Task]) -> list[tuple[str, str, str, list[object], list[int]]]:
    panel_stage_keys = [
        (
            task.panel,
            "POTRF"
            if task.task_type == "POTRF"
            else "TRSM"
            if task.task_type == "TRSM"
            else "TRAILING_UPDATE",
            task.output_gpu,
        )
        for task in tasks
    ]
    return [
        (
            "monolithic",
            "monolithic",
            "All tasks share one GPU; internal child-graph parallelism is retained.",
            [0 for _ in tasks],
            [0 for _ in tasks],
        ),
        (
            "panel_coarse",
            "panel-coarse",
            "Panels form a dependency chain, so moving successive panels would add communication without overlap.",
            [task.panel for task in tasks],
            [0 for _ in tasks],
        ),
        (
            "structured_output_tile_2gpu",
            "structured-intermediate",
            "Tasks updating the same output tile stay together; independent row branches alternate across GPU0/GPU1.",
            [task.output_tile for task in tasks],
            [task.output_gpu for task in tasks],
        ),
        (
            "structured_panel_stage_2gpu",
            "structured-intermediate",
            "Each panel's TRSM and trailing-update sibling branches are grouped by stage and output-row GPU.",
            panel_stage_keys,
            [task.output_gpu for task in tasks],
        ),
        (
            "structured_output_tile_4gpu",
            "structured-intermediate",
            "Output-tile regions distribute independent output-row branches across all four Uranus GPUs.",
            [task.output_tile for task in tasks],
            [task.output_tile[0] % 4 for task in tasks],
        ),
        (
            "task_level_1gpu",
            "task-level",
            "The maximum-fine endpoint isolates every task while avoiding communication.",
            [task.id for task in tasks],
            [0 for _ in tasks],
        ),
        (
            "task_level_2gpu",
            "task-level",
            "The maximum-fine endpoint places independent output-row branches on alternating GPUs.",
            [task.id for task in tasks],
            [task.output_gpu for task in tasks],
        ),
        (
            "task_level_4gpu",
            "task-level",
            "Maximum-fine tasks distribute independent output-row branches across all four Uranus GPUs.",
            [task.id for task in tasks],
            [task.output_tile[0] % 4 for task in tasks],
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-1024", type=Path, required=True)
    parser.add_argument("--profile-2048", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--candidate-frequencies", default="1500,2010,2265,2520"
    )
    args = parser.parse_args()
    requested_frequencies = [
        int(value) for value in args.candidate_frequencies.split(",")
    ]
    workloads = [
        Workload("baseline_4x4_tile1024", 4, 1024),
        Workload("longer_4x4_tile2048", 4, 2048),
        Workload("larger_6x6_tile1024", 6, 1024),
        Workload("larger_longer_6x6_tile2048", 6, 2048),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    catalog_rows: list[list[object]] = []

    for workload in workloads:
        tasks = build_tasks(workload.ntiles)
        metrics = dag_metrics(tasks)
        profile = args.profile_1024 if workload.tile_size == 1024 else args.profile_2048
        costs = load_costs(profile, workload.tile_size)
        supported = {
            frequency
            for task_type, frequency in costs
            if all((kind, frequency) in costs for kind in ("POTRF", "TRSM", "SYRK", "GEMM"))
        }
        candidate_frequencies = [
            frequency for frequency in requested_frequencies if frequency in supported
        ]
        if len(candidate_frequencies) < 2:
            raise RuntimeError(
                f"{workload.name}: fewer than two requested candidate frequencies are profiled"
            )

        workload_dir = args.output_dir / workload.name
        workload_dir.mkdir(parents=True, exist_ok=True)
        candidates: list[dict[str, object]] = []
        for base_name, plan_class, rationale, keys, gpus in candidate_specs(tasks):
            for frequency_policy, suffix in (
                ("energy", "energy"),
                ("uniform-high", "high"),
            ):
                candidates.append(
                    make_candidate(
                        f"{base_name}_{suffix}",
                        plan_class,
                        frequency_policy,
                        rationale,
                        tasks,
                        workload.tile_size,
                        costs,
                        candidate_frequencies,
                        keys,
                        gpus,
                    )
                )
        for candidate in candidates:
            write_candidate(candidate, tasks, workload_dir)
            catalog_rows.append(
                [
                    workload.name,
                    workload.ntiles,
                    workload.tile_size,
                    metrics["tasks"],
                    candidate["name"],
                    candidate["class"],
                    candidate["frequency_policy"],
                    len(candidate["members"]),
                    len(candidate["region_edges"]),
                    candidate["region_width"],
                    len(candidate["cross_gpu_data"]),
                    candidate["cross_gpu_bytes"],
                    candidate["topological_frequency_transitions"],
                    ";".join(
                        map(str, sorted(set(candidate["region_frequencies"].values())))
                    ),
                    candidate["placement_rationale"],
                    "VALID_ACYCLIC",
                ]
            )

    with (args.output_dir / "candidate_summary.csv").open(
        "w", newline=""
    ) as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "workload",
                "ntiles",
                "tile_size",
                "tasks",
                "plan",
                "class",
                "frequency_policy",
                "regions",
                "region_edges",
                "region_dag_width",
                "cross_gpu_cuts",
                "cross_gpu_bytes",
                "topological_frequency_transitions",
                "frequency_set_mhz",
                "placement_rationale",
                "status",
            ]
        )
        writer.writerows(catalog_rows)


if __name__ == "__main__":
    main()
