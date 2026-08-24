#!/usr/bin/env python3

"""Generate systematic Phase 3B plans from the measured L40S task table."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    id: int
    symbol: str
    task_type: str
    panel: int
    output_tile: tuple[int, int]
    reads: tuple[tuple[int, int], ...]

    @property
    def accesses(self) -> tuple[tuple[tuple[int, int], str], ...]:
        return tuple((tile, "read") for tile in self.reads) + (
            (self.output_tile, "rw"),
        )

    @property
    def output_gpu(self) -> int:
        return self.output_tile[0] % 2


def build_tasks() -> list[Task]:
    tasks: list[Task] = []

    def add(
        symbol: str,
        task_type: str,
        panel: int,
        output: tuple[int, int],
        reads: tuple[tuple[int, int], ...],
    ) -> None:
        tasks.append(Task(len(tasks), symbol, task_type, panel, output, reads))

    for panel in range(4):
        add(
            f"POTRF_{panel}",
            "POTRF",
            panel,
            (panel, panel),
            (),
        )
        for row in range(panel + 1, 4):
            add(
                f"TRSM_{row}_{panel}",
                "TRSM",
                panel,
                (row, panel),
                ((panel, panel),),
            )
            for column in range(panel + 1, row):
                add(
                    f"GEMM_{row}_{column}_{panel}",
                    "GEMM",
                    panel,
                    (row, column),
                    ((row, panel), (column, panel)),
                )
            add(
                f"SYRK_{row}_{panel}",
                "SYRK",
                panel,
                (row, row),
                ((row, panel),),
            )
    if [task.task_type for task in tasks].count("POTRF") != 4:
        raise AssertionError("unexpected POTRF count")
    expected = {"POTRF": 4, "TRSM": 6, "SYRK": 6, "GEMM": 4}
    observed = {kind: sum(task.task_type == kind for task in tasks) for kind in expected}
    if observed != expected:
        raise AssertionError(f"unexpected task counts: {observed}")
    return tasks


def task_edges(tasks: list[Task]) -> set[tuple[int, int]]:
    last_writer: dict[tuple[int, int], int] = {}
    readers: dict[tuple[int, int], set[int]] = defaultdict(set)
    edges: set[tuple[int, int]] = set()
    for task in tasks:
        for tile, mode in task.accesses:
            if mode == "rw":
                if tile in last_writer:
                    edges.add((last_writer[tile], task.id))
                edges.update((reader, task.id) for reader in readers[tile])
                readers[tile].clear()
                last_writer[tile] = task.id
            else:
                if tile in last_writer:
                    edges.add((last_writer[tile], task.id))
                readers[tile].add(task.id)
    return edges


def topological_order(node_count: int, edges: set[tuple[int, int]]) -> list[int]:
    successors: dict[int, set[int]] = defaultdict(set)
    indegrees = [0] * node_count
    for source, destination in edges:
        if destination not in successors[source]:
            successors[source].add(destination)
            indegrees[destination] += 1
    ready = [node for node, degree in enumerate(indegrees) if degree == 0]
    result: list[int] = []
    while ready:
        node = min(ready)
        ready.remove(node)
        result.append(node)
        for successor in sorted(successors[node]):
            indegrees[successor] -= 1
            if indegrees[successor] == 0:
                ready.append(successor)
    if len(result) != node_count:
        raise RuntimeError("graph is cyclic")
    return result


def load_costs(path: Path) -> dict[tuple[str, int], tuple[float, float]]:
    result: dict[tuple[str, int], tuple[float, float]] = {}
    with path.open(newline="") as input_file:
        for row in csv.DictReader(input_file):
            result[(row["task_type"], int(row["frequency_mhz"]))] = (
                float(row["latency_median_ms"]),
                float(row["energy_median_mj"]),
            )
    return result


def choose_frequency(
    member_tasks: list[Task],
    costs: dict[tuple[str, int], tuple[float, float]],
    objective: str,
) -> int:
    frequencies = sorted({frequency for _, frequency in costs})
    scored: list[tuple[float, float, int]] = []
    for frequency in frequencies:
        time_ms = sum(costs[(task.task_type, frequency)][0] for task in member_tasks)
        energy_mj = sum(costs[(task.task_type, frequency)][1] for task in member_tasks)
        score = energy_mj if objective == "energy" else energy_mj * time_ms
        scored.append((score, time_ms, frequency))
    return min(scored)[2]


def canonical_regions(keys: list[object]) -> list[int]:
    mapping: dict[object, int] = {}
    result: list[int] = []
    for key in keys:
        if key not in mapping:
            mapping[key] = len(mapping)
        result.append(mapping[key])
    return result


def build_candidate(
    name: str,
    plan_class: str,
    objective: str,
    tasks: list[Task],
    edges: set[tuple[int, int]],
    costs: dict[tuple[str, int], tuple[float, float]],
    region_keys: list[object],
    region_gpu_for_task: list[int],
) -> dict[str, object]:
    task_regions = canonical_regions(region_keys)
    region_count = max(task_regions) + 1
    members: dict[int, list[Task]] = defaultdict(list)
    for task, region in zip(tasks, task_regions):
        members[region].append(task)

    region_gpus: dict[int, int] = {}
    for task, region, gpu in zip(tasks, task_regions, region_gpu_for_task):
        if region in region_gpus and region_gpus[region] != gpu:
            raise RuntimeError(f"candidate {name} region {region} spans two requested GPUs")
        region_gpus[region] = gpu
    region_frequencies = {
        region: choose_frequency(member_tasks, costs, objective)
        for region, member_tasks in members.items()
    }
    region_edges = {
        (task_regions[source], task_regions[destination])
        for source, destination in edges
        if task_regions[source] != task_regions[destination]
    }
    try:
        region_order = topological_order(region_count, region_edges)
    except RuntimeError as error:
        raise RuntimeError(f"candidate {name} has a cyclic quotient graph") from error
    cross_gpu_edges = sum(
        region_gpus[source] != region_gpus[destination]
        for source, destination in region_edges
    )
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
        "objective": objective,
        "task_regions": task_regions,
        "region_gpus": region_gpus,
        "region_frequencies": region_frequencies,
        "region_edges": sorted(region_edges),
        "region_order": region_order,
        "cross_gpu_region_edges": cross_gpu_edges,
        "topological_frequency_transitions": transitions,
        "members": members,
    }


def write_candidate(candidate: dict[str, object], tasks: list[Task], output_dir: Path) -> None:
    stem = str(candidate["name"])
    task_regions = candidate["task_regions"]
    region_gpus = candidate["region_gpus"]
    region_frequencies = candidate["region_frequencies"]
    with (output_dir / f"{stem}.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["task_id", "symbol", "region_id", "gpu", "frequency_mhz"])
        for task in tasks:
            region = task_regions[task.id]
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
        "name": stem,
        "class": candidate["class"],
        "objective": candidate["objective"],
        "region_count": len(candidate["members"]),
        "cross_gpu_region_edges": candidate["cross_gpu_region_edges"],
        "topological_frequency_transitions": candidate[
            "topological_frequency_transitions"
        ],
        "region_order": candidate["region_order"],
        "region_edges": candidate["region_edges"],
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
    (output_dir / f"{stem}.json").write_text(json.dumps(document, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    tasks = build_tasks()
    edges = task_edges(tasks)
    topological_order(len(tasks), edges)
    costs = load_costs(args.profiles)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    task_keys = [task.id for task in tasks]
    task_gpus = [task.output_gpu for task in tasks]
    panel_keys = [task.panel for task in tasks]
    panel_gpus = [0 for _ in tasks]
    tile_keys = [task.output_tile for task in tasks]
    tile_gpus = [task.output_gpu for task in tasks]
    tile_edp_keys = [
        (task.output_tile, task.task_type if task.output_tile[0] == task.output_tile[1] else "OFFDIAG")
        for task in tasks
    ]
    panel_gpu_keys = [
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
    panel_gpu_gpus = [task.output_gpu for task in tasks]

    specifications = [
        ("task_level_plan", "TASK_LEVEL", "energy", task_keys, task_gpus),
        ("task_level_plan_edp", "TASK_LEVEL", "edp", task_keys, task_gpus),
        ("coarse_plan", "COARSE_PANEL", "energy", panel_keys, panel_gpus),
        ("coarse_plan_edp", "COARSE_PANEL", "edp", panel_keys, panel_gpus),
        (
            "intermediate_plan_tile",
            "INTERMEDIATE_OUTPUT_TILE",
            "energy",
            tile_keys,
            tile_gpus,
        ),
        (
            "intermediate_plan_tile_edp",
            "INTERMEDIATE_TILE_DVFS_SPLIT",
            "edp",
            tile_edp_keys,
            tile_gpus,
        ),
        (
            "intermediate_plan_panel_gpu",
            "INTERMEDIATE_PANEL_STAGE_GPU",
            "energy",
            panel_gpu_keys,
            panel_gpu_gpus,
        ),
    ]
    candidates = [
        build_candidate(name, plan_class, objective, tasks, edges, costs, keys, gpus)
        for name, plan_class, objective, keys, gpus in specifications
    ]
    for candidate in candidates:
        write_candidate(candidate, tasks, args.output_dir)

    with (args.output_dir / "candidate_summary.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "plan",
                "class",
                "objective",
                "regions",
                "region_edges",
                "cross_gpu_region_edges",
                "topological_frequency_transitions",
                "frequency_set_mhz",
                "status",
            ]
        )
        for candidate in candidates:
            writer.writerow(
                [
                    candidate["name"],
                    candidate["class"],
                    candidate["objective"],
                    len(candidate["members"]),
                    len(candidate["region_edges"]),
                    candidate["cross_gpu_region_edges"],
                    candidate["topological_frequency_transitions"],
                    ";".join(
                        str(value)
                        for value in sorted(set(candidate["region_frequencies"].values()))
                    ),
                    "VALID_ACYCLIC",
                ]
            )


if __name__ == "__main__":
    main()
