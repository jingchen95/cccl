#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def audit_p2p(result_root: Path, label: str) -> None:
    require((result_root / "p2p_audit" / "status.txt").read_text().strip() == "PASS", f"{label} P2P audit failed")
    p2p = rows(result_root / "p2p_audit" / "p2p_content_audit.csv")
    require(len(p2p) == 12, f"{label}: expected 12 directed P2P pairs, found {len(p2p)}")
    require(
        all(row["status"] == "PASS" and row["mismatch_count"] == "0" for row in p2p),
        f"{label} P2P content mismatch",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--override-results-dir", type=Path)
    args = parser.parse_args()
    plan_results_dir = args.results_dir / "plans" if (args.results_dir / "plans").is_dir() else args.results_dir

    manifest = rows(args.study_dir / "plans" / "plan_manifest.csv")
    require(len(manifest) == 75, f"expected 75 plans, found {len(manifest)}")
    audit_p2p(args.results_dir, "primary")
    if args.override_results_dir is not None:
        audit_p2p(args.override_results_dir, "override")

    for plan in manifest:
        selected_results_dir = plan_results_dir
        if args.override_results_dir is not None:
            override_results_dir = (
                args.override_results_dir / "plans"
                if (args.override_results_dir / "plans").is_dir()
                else args.override_results_dir
            )
            override_summary = override_results_dir / plan["workload"] / plan["plan_id"] / "measurement" / "summary.txt"
            if override_summary.is_file():
                selected_results_dir = override_results_dir
        base = selected_results_dir / plan["workload"] / plan["plan_id"]
        for mode in ("verification", "measurement"):
            summary = (base / mode / "summary.txt").read_text()
            require("status=PASS" in summary, f"missing PASS: {plan['plan_id']}/{mode}")
            require("transport=DIRECT_P2P" in summary, f"wrong transport: {plan['plan_id']}/{mode}")
            require("graph_exec_reused=true" in summary, f"no graph reuse: {plan['plan_id']}/{mode}")
            require("clocks_reset=true" in summary, f"clock reset failed: {plan['plan_id']}/{mode}")
            require(
                f"computation_regions={plan['region_count']}\n" in summary,
                f"region count differs from manifest: {plan['plan_id']}/{mode}",
            )
        verification = list((base / "verification").glob("verification_*.txt"))
        require(verification, f"missing verification output: {plan['plan_id']}")
        require(all("status=PASS" in path.read_text() for path in verification), f"numerical failure: {plan['plan_id']}")
        measured = [row for row in rows(base / "measurement" / "raw_runs.csv") if row["warmup"] in {"0", "false", "False"}]
        require(len(measured) == 5, f"expected five measured samples: {plan['plan_id']}")
        require(all(float(row["makespan_ms"]) > 0.0 for row in measured), f"invalid makespan: {plan['plan_id']}")
        require(all(float(row["total_gpu_energy_mj"]) > 0.0 for row in measured), f"invalid energy: {plan['plan_id']}")
        require(rows(base / "measurement" / "gpu_telemetry.csv"), f"missing telemetry: {plan['plan_id']}")

    for workload in ("gnn", "dlrm"):
        output = rows(args.study_dir / f"{workload}_plan_results.csv")
        expected = sum(plan["workload"] == workload for plan in manifest)
        require(len(output) == expected, f"incomplete {workload} aggregate")
        require(all(row["numerical_correctness"] == "PASS" for row in output), f"{workload} aggregate correctness failure")
        if workload == "gnn":
            indexed = {row["plan_id"]: row for row in output}
            for policy in ("uniform_low", "uniform_mid", "uniform_high", "heterogeneous"):
                stage_name = f"stage_structured_g4_{policy}"
                task_name = f"task_level_g4_{policy}"
                require(
                    (args.study_dir / "plans" / "gnn" / f"{stage_name}.csv").read_bytes()
                    == (args.study_dir / "plans" / "gnn" / f"{task_name}.csv").read_bytes(),
                    f"expected semantic replicate plans differ: {policy}",
                )
                stage = indexed[stage_name]
                task = indexed[task_name]
                for metric, tolerance in (
                    ("replay_makespan_median_ms", 0.05),
                    ("whole_gpu_energy_median_mj", 0.10),
                ):
                    left = float(stage[metric])
                    right = float(task[metric])
                    relative_difference = abs(left - right) / math.sqrt(left * right)
                    require(
                        relative_difference <= tolerance,
                        f"semantic replicate mismatch for {policy}/{metric}: {relative_difference:.1%}",
                    )
    require(len(rows(args.study_dir / "objective_winners.csv")) == 10, "objective winner table is incomplete")
    print("FULL_DAG_AUDIT_PASS plans=75 p2p_pairs=12 numerical=PASS")


if __name__ == "__main__":
    main()
