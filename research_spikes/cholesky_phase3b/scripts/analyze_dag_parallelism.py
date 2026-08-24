#!/usr/bin/env python3

"""Write measured-from-model DAG structure for the two extended Cholesky sizes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from cholesky_model import build_tasks, dag_metrics, longest_path_levels, task_edges


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with (args.output_dir / "dag_parallelism_summary.csv").open(
        "w", newline=""
    ) as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "ntiles",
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
                "level_widths",
                "deterministic_ready_widths",
            ]
        )
        for ntiles in (4, 6):
            tasks = build_tasks(ntiles)
            metrics = dag_metrics(tasks)
            counts = metrics["type_counts"]
            writer.writerow(
                [
                    ntiles,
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
                    ";".join(map(str, metrics["level_widths"])),
                    ";".join(map(str, metrics["ready_widths"])),
                ]
            )

            edges = task_edges(tasks)
            levels = longest_path_levels(len(tasks), edges)
            with (args.output_dir / f"dag_ntiles_{ntiles}_levels.csv").open(
                "w", newline=""
            ) as levels_file:
                level_writer = csv.writer(levels_file, lineterminator="\n")
                level_writer.writerow(["task_id", "symbol", "task_type", "level"])
                for task, level in zip(tasks, levels):
                    level_writer.writerow([task.id, task.symbol, task.task_type, level])


if __name__ == "__main__":
    main()
