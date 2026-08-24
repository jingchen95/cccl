#!/usr/bin/env python3

"""Logical tiled-Cholesky DAG model shared by the extended-study scripts."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass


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


def build_tasks(ntiles: int) -> list[Task]:
    if ntiles <= 0:
        raise ValueError("ntiles must be positive")
    tasks: list[Task] = []

    def add(
        symbol: str,
        task_type: str,
        panel: int,
        output: tuple[int, int],
        reads: tuple[tuple[int, int], ...],
    ) -> None:
        tasks.append(Task(len(tasks), symbol, task_type, panel, output, reads))

    for panel in range(ntiles):
        add(f"POTRF_{panel}", "POTRF", panel, (panel, panel), ())
        for row in range(panel + 1, ntiles):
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
    return tasks


def data_edges(tasks: list[Task]) -> set[tuple[int, int, tuple[int, int]]]:
    last_writer: dict[tuple[int, int], int] = {}
    readers: dict[tuple[int, int], set[int]] = defaultdict(set)
    edges: set[tuple[int, int, tuple[int, int]]] = set()
    for task in tasks:
        for tile, mode in task.accesses:
            if mode == "rw":
                if tile in last_writer:
                    edges.add((last_writer[tile], task.id, tile))
                edges.update((reader, task.id, tile) for reader in readers[tile])
                readers[tile].clear()
                last_writer[tile] = task.id
            else:
                if tile in last_writer:
                    edges.add((last_writer[tile], task.id, tile))
                readers[tile].add(task.id)
    return edges


def task_edges(tasks: list[Task]) -> set[tuple[int, int]]:
    return {(source, destination) for source, destination, _ in data_edges(tasks)}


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


def longest_path_levels(node_count: int, edges: set[tuple[int, int]]) -> list[int]:
    predecessors: dict[int, list[int]] = defaultdict(list)
    for source, destination in edges:
        predecessors[destination].append(source)
    levels = [0] * node_count
    for node in topological_order(node_count, edges):
        if predecessors[node]:
            levels[node] = 1 + max(levels[parent] for parent in predecessors[node])
    return levels


def deterministic_ready_widths(node_count: int, edges: set[tuple[int, int]]) -> list[int]:
    successors: dict[int, set[int]] = defaultdict(set)
    indegrees = [0] * node_count
    for source, destination in edges:
        if destination not in successors[source]:
            successors[source].add(destination)
            indegrees[destination] += 1
    ready = {node for node, degree in enumerate(indegrees) if degree == 0}
    widths: list[int] = []
    while ready:
        widths.append(len(ready))
        node = min(ready)
        ready.remove(node)
        for successor in successors[node]:
            indegrees[successor] -= 1
            if indegrees[successor] == 0:
                ready.add(successor)
    return widths


def exact_antichain_width(node_count: int, edges: set[tuple[int, int]]) -> int:
    successors: dict[int, set[int]] = defaultdict(set)
    for source, destination in edges:
        successors[source].add(destination)
    reachable = [set() for _ in range(node_count)]
    for node in reversed(topological_order(node_count, edges)):
        for successor in successors[node]:
            reachable[node].add(successor)
            reachable[node].update(reachable[successor])

    right_match = [-1] * node_count

    def augment(left: int, seen: set[int]) -> bool:
        for right in sorted(reachable[left]):
            if right in seen:
                continue
            seen.add(right)
            if right_match[right] == -1 or augment(right_match[right], seen):
                right_match[right] = left
                return True
        return False

    matching = sum(augment(left, set()) for left in range(node_count))
    return node_count - matching


def dag_metrics(tasks: list[Task]) -> dict[str, object]:
    edges = task_edges(tasks)
    levels = longest_path_levels(len(tasks), edges)
    level_widths = [levels.count(level) for level in range(max(levels) + 1)]
    ready_widths = deterministic_ready_widths(len(tasks), edges)
    type_counts = {
        task_type: sum(task.task_type == task_type for task in tasks)
        for task_type in ("POTRF", "TRSM", "SYRK", "GEMM")
    }
    return {
        "tasks": len(tasks),
        "edges": len(edges),
        "type_counts": type_counts,
        "critical_path_tasks": max(levels) + 1,
        "maximum_level_width": max(level_widths),
        "maximum_ready_set_width": max(ready_widths),
        "exact_antichain_width": exact_antichain_width(len(tasks), edges),
        "level_widths": level_widths,
        "ready_widths": ready_widths,
    }
