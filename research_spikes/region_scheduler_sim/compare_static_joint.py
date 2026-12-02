#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Controlled, simulation-only A/B/C comparison on one fixed Cholesky search space.

A selects the fastest permitted structure at max clock, then exhaustively tunes its static clock vector.
B exhaustively tunes every permitted structure with the SAME clock grid and solver, then chooses the best.
C retains B's incumbent and refines task mapping and static clocks. Each family/cut starts from its best feasible
static vector, or its lowest-penalty enumerated vector when none is feasible, so mapping refinement can recover feasibility.

The clock-grid product is explicitly bounded; this tool refuses oversized enumeration rather than silently using a
weaker static-clock optimiser. Static enumeration is shared across slacks/seeds. C's additional cache-miss budget is
split equally between cuts (earlier cuts receive the remainder); seed evaluations count against that budget.
All results are exploratory predictions of the current model, not evidence of a hardware joint-search improvement.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import joint_search
import model
import platforms
import policies
import workloads

HERE = Path(__file__).resolve().parent
CUTS = ("merged", "phase", "single", "cap4")


@dataclass(frozen=True)
class Candidate:
    family: str
    cut: str
    assignment: tuple
    clock_indices: tuple
    time_ms: float
    energy_mj: float
    origin: str = "exhaustive-static"

    def record(self, levels):
        return {
            "family": self.family, "cut": self.cut, "assignment": list(self.assignment),
            "clock_indices": list(self.clock_indices), "clocks_mhz": [levels[index] for index in self.clock_indices],
            "time_ms": self.time_ms, "energy_mj": self.energy_mj, "origin": self.origin,
        }


def energy_key(candidate):
    return (candidate.energy_mj, candidate.time_ms, candidate.family, candidate.cut, candidate.clock_indices)


def best_feasible(candidates, deadline):
    return min((candidate for candidate in candidates if candidate.time_ms <= deadline + 1e-9),
               key=energy_key, default=None)


def validate_space(ctx, priority, cuts, max_static_vectors):
    """Validate the common space before running any simulations."""
    dag, platform, k, levels = ctx["dag"], ctx["p"], ctx["k"], ctx["levels"]
    ids = [task.id for task in dag.tasks]
    if not ids or ctx["ids"] != ids:
        raise ValueError("context task IDs must match the non-empty DAG in assignment order")
    if not isinstance(k, int) or not 1 <= k <= platform.max_gpus:
        raise ValueError("k must be within the platform's allocated GPU count")
    if len(priority) != len(ids) or set(priority) != set(ids):
        raise ValueError("priority must contain every task exactly once")
    position = {task: index for index, task in enumerate(priority)}
    if any(position[pred] >= position[task] for task in ids for pred in dag.preds[task]):
        raise ValueError("priority must be topological")
    if not cuts or len(set(cuts)) != len(cuts) or any(cut not in CUTS for cut in cuts):
        raise ValueError(f"cuts must be unique members of {CUTS}")
    if not levels or list(levels) != sorted(set(levels)) or platform.f_max not in levels:
        raise ValueError("clock levels must be unique, ascending, and include platform.f_max")
    if not set(levels).issubset(platform.fine_grid()):
        raise ValueError("clock levels must belong to the platform's supported fine grid")
    vectors = len(levels) ** k
    if max_static_vectors < 1 or vectors > max_static_vectors:
        raise ValueError(f"static grid has {vectors} vectors per structure, exceeding max_static_vectors={max_static_vectors}")
    return vectors


def structured_assignments(ctx):
    dag, platform, k = ctx["dag"], ctx["p"], ctx["k"]
    heft, _, _, _ = policies.heft(dag, k, platform)
    weights = {task.kind: platform.curve(task.kind).time_ms(platform.f_max) for task in dag.tasks}
    owner, _, _ = policies.owner_placement(dag, k, "balanced", weights)
    return {"heft": tuple(heft[task] for task in ctx["ids"]),
            "own": tuple(owner[task] for task in ctx["ids"])}


def compare(ctx, priority, cuts, slacks, seeds, joint_budget, max_static_vectors, ref_ms=None, assignments=None,
            *, restarts=1, sequential_refinement=False, checkpoint_dir=None, resume=False):
    """Compare fixed-space policies without changing the caller's default dependency semantics."""
    previous_region_deps = model.DEFAULT_REGION_DEPS
    try:
        if restarts != 1 or sequential_refinement or checkpoint_dir is not None or resume:
            from bounded_static_comparison import compare_bounded

            return compare_bounded(ctx, priority, cuts, slacks, seeds, joint_budget, max_static_vectors, ref_ms, assignments,
                                   restarts=restarts, sequential_refinement=sequential_refinement,
                                   checkpoint_dir=checkpoint_dir, resume=resume)
        return _compare_legacy(ctx, priority, cuts, slacks, seeds, joint_budget, max_static_vectors, ref_ms, assignments)
    finally:
        model.DEFAULT_REGION_DEPS = previous_region_deps


def _compare_legacy(ctx, priority, cuts, slacks, seeds, joint_budget, max_static_vectors, ref_ms=None, assignments=None):
    """Return the three controlled comparisons; no materialisation or GPU execution is performed.

    `assignments` optionally supplies the two frozen HEFT/owner mappings in ctx['ids'] order. It does not change the
    common cut/priority/clock space; all mappings are evaluated at every permitted cut.
    """
    vectors = validate_space(ctx, priority, cuts, max_static_vectors)
    if joint_budget < 0 or not isinstance(joint_budget, int):
        raise ValueError("joint_budget must be a non-negative integer")
    if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of unique integers")
    if not slacks or len(set(slacks)) != len(slacks) or any(not math.isfinite(s) or s < 0 for s in slacks):
        raise ValueError("slacks must be unique, finite, non-negative percentages")
    if ref_ms is not None and (not math.isfinite(ref_ms) or ref_ms <= 0):
        raise ValueError("ref_ms must be finite and positive")
    assignments = structured_assignments(ctx) if assignments is None else assignments
    if set(assignments) != {"heft", "own"}:
        raise ValueError("the structured families must be exactly heft and own")
    k, levels, ids = ctx["k"], ctx["levels"], ctx["ids"]
    for assignment in assignments.values():
        if len(assignment) != len(ids) or any(not isinstance(gpu, int) or not 0 <= gpu < k for gpu in assignment):
            raise ValueError("each mapping must assign every task to a GPU in [0, k)")

    model.DEFAULT_REGION_DEPS = True
    evaluators = {cut: joint_search.Evaluator(ctx["dag"], ctx["p"], k, priority, levels, cut) for cut in cuts}
    structures = [(family, cut, tuple(assignments[family])) for family in ("heft", "own") for cut in cuts]
    high_clocks = (len(levels) - 1,) * k

    def calls():
        return sum(evaluator.calls for evaluator in evaluators.values())

    def evaluate(structure, clocks):
        family, cut, assignment = structure
        time_ms, energy_mj = evaluators[cut](assignment, clocks)
        return Candidate(family, cut, assignment, clocks, time_ms, energy_mj)

    static_start = time.perf_counter()
    high_start = time.perf_counter()
    high = [(structure, evaluate(structure, high_clocks)) for structure in structures]
    fastest_structure, fastest = min(high, key=lambda row: (row[1].time_ms, energy_key(row[1])))
    high_calls, high_seconds = calls(), time.perf_counter() - high_start
    common_reference = fastest.time_ms if ref_ms is None else ref_ms
    tables = {}

    def enumerate_static(structure):
        table = [evaluate(structure, clocks) for clocks in itertools.product(range(len(levels)), repeat=k)]
        tables[structure[:2]] = table
        return table

    a_start = time.perf_counter()
    sequential_table = enumerate_static(fastest_structure)
    a_calls, a_seconds = calls(), time.perf_counter() - a_start
    b_start = time.perf_counter()
    for structure in structures:
        if structure[:2] not in tables:
            enumerate_static(structure)
    static_seconds = time.perf_counter() - static_start
    portfolio_seconds = time.perf_counter() - b_start
    static_calls = calls()
    all_candidates = [candidate for table in tables.values() for candidate in table]
    quotient, remainder = divmod(joint_budget, len(cuts))
    budgets = {cut: quotient + (index < remainder) for index, cut in enumerate(cuts)}
    rows = []

    for slack in slacks:
        deadline = common_reference * (1 + slack / 100)
        sequential = best_feasible(sequential_table, deadline)
        portfolio = best_feasible(all_candidates, deadline)
        seed_results = []
        for seed in seeds:
            incumbent, cut_results = portfolio, []
            refinement_start = time.perf_counter()
            for cut_index, cut in enumerate(cuts):
                candidates = []
                for family in ("heft", "own"):
                    table = tables[(family, cut)]
                    candidate = best_feasible(table, deadline)
                    if candidate is None:
                        candidate = min(table, key=lambda entry: (
                            joint_search.score((entry.time_ms, entry.energy_mj), deadline), energy_key(entry)))
                    candidates.append(candidate)
                candidates.sort(key=lambda entry: (
                    joint_search.score((entry.time_ms, entry.energy_mj), deadline), energy_key(entry)))
                feasible_count = sum(candidate.time_ms <= deadline + 1e-9 for candidate in candidates)
                starts = [("seq" if candidate.family == "heft" else "own", candidate.assignment, candidate.clock_indices)
                          for candidate in candidates]
                cut_start = time.perf_counter()
                archive, trace = {}, []
                used, best = 0, None
                skip = None
                if k == 1:
                    skip = "one GPU: exhaustive static enumeration already covers this fixed-cut mapping space"
                elif budgets[cut] == 0:
                    skip = "zero allocated refinement budget"
                else:
                    rng = random.Random(7919 * seed + int(round(1000 * slack)) + 104729 * cut_index)
                    best, used = joint_search.search(
                        ctx, cut, deadline, budgets[cut], rng, (), prio=priority, initial_starts=starts,
                        archive=archive, trace=trace,
                    )
                if best is not None:
                    energy_mj, time_ms, assignment, clocks, start = best
                    candidate = Candidate("refined", cut, assignment, clocks, time_ms, energy_mj, f"refinement:{start}")
                    if incumbent is None or energy_key(candidate) < energy_key(incumbent):
                        incumbent = candidate
                cut_results.append({"cut": cut, "allocated_calls": budgets[cut], "used_calls": used,
                                    "elapsed_s": time.perf_counter() - cut_start, "initial_starts": len(starts),
                                    "start_feasible_count": feasible_count,
                                    "start_infeasible_count": len(starts) - feasible_count,
                                    "feasible_evaluated": len(archive), "skip_reason": skip,
                                    "best_energy_checkpoints": [{"calls": count, "energy_mj": energy} for count, energy in trace]})
            seed_results.append({"seed": seed, "selected": incumbent.record(levels) if incumbent else None,
                                 "used_calls": sum(result["used_calls"] for result in cut_results),
                                 "elapsed_s": time.perf_counter() - refinement_start, "cuts": cut_results})
        rows.append({"slack_pct": slack, "deadline_ms": deadline,
                     "A_sequential": sequential.record(levels) if sequential else None,
                     "B_portfolio": portfolio.record(levels) if portfolio else None,
                     "C_joint": seed_results})

    identity = joint_search.model_identity(ctx["p"], ctx["dag"])
    identity["source_sha256"]["compare_static_joint.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {
        "status": "simulation-only/current-model-exploratory",
        "limitations": ["serial intra-region execution model; no explicit graph submission gap",
                        "no candidate-specific materialised copy-order dependencies imported",
                        "no graph-memory capacity model; candidates are not materialised or hardware-verified",
                        "C minus B measures refinement beyond structured mappings, not superiority over an equally strong "
                        "placement-refinement-then-clock search",
                        "infeasible structured starts can be refined; failure to find a feasible mapping does not prove infeasibility"],
        "fixed_space": {"platform": ctx["p"].name, "k": k, "task_ids": ids, "priority": list(priority),
                        "clock_levels_mhz": list(levels), "cuts": list(cuts), "families": ["heft", "own"],
                        "assignments": {family: list(assignment) for family, assignment in assignments.items()},
                        "reference_ms": common_reference,
                        "reference_source": "explicit --ref-ms" if ref_ms is not None else "fastest permitted max-clock structure",
                        "max_clock_fastest": fastest.record(levels)},
        "model_identity": identity,
        "static_optimisation": {"solver": "exhaustive identical per-GPU clock grid for A and B",
                                "vectors_per_structure": vectors, "max_static_vectors": max_static_vectors,
                                "structures": len(structures), "used_calls": static_calls, "elapsed_s": static_seconds,
                                "max_clock_selection_calls": high_calls, "max_clock_selection_s": high_seconds,
                                "A_calls_including_structure_selection": a_calls, "A_clock_enumeration_s": a_seconds,
                                "B_additional_calls_after_A": static_calls - a_calls,
                                "B_additional_s_after_A": portfolio_seconds,
                                "accounting": "shared static tables/cache reused across slacks and seeds; B includes A"},
        "refinement": {"budget_per_slack_seed": joint_budget, "allocation_by_cut": budgets,
                       "budget_scope": "all refinement Evaluator cache misses, including explicit start evaluations",
                       "accounting": "additional to static enumeration; each seed/cut uses a fresh cache",
                       "start_selection": "per family/cut: best feasible static vector, otherwise lowest existing penalty score "
                                          "from that same exhaustive table",
                       "incumbent_rule": "C always retains the best feasible B candidate, including at zero budget"},
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", default="A100")
    parser.add_argument("--input", default="dft_3x3_tile2048")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--levels", type=int, default=6, help="number of evenly selected fine-grid levels, including max")
    parser.add_argument("--clock-levels", nargs="+", type=int, help="explicit frozen grid; overrides --levels")
    parser.add_argument("--cuts", nargs="+", choices=CUTS, default=["merged", "phase"])
    parser.add_argument("--slacks", nargs="+", type=float, default=[5, 10, 15])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--joint-budget", type=int, default=20000)
    parser.add_argument("--max-static-vectors", type=int, default=100000,
                        help="reject if len(clock_levels)**k exceeds this per-structure cap")
    parser.add_argument("--ref-ms", type=float, help="one frozen reference shared by all A/B/C comparisons")
    parser.add_argument("--priority-json", type=Path, help="JSON task-ID array or an artifact containing 'priority'")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--restarts", type=int, default=1, help="divide the total refinement budget across this many restarts")
    parser.add_argument("--sequential-refinement", action="store_true",
                        help="also refine placement at fmax, freeze it, then exhaust static clocks within the SAME extra budget")
    parser.add_argument("--checkpoint-dir", type=Path, help="durable scores and atomic completed-stage checkpoints")
    parser.add_argument("--resume", action="store_true", help="resume only an identical source/model/protocol checkpoint")
    args = parser.parse_args()
    if args.levels < 2 or args.seeds < 1:
        parser.error("--levels must be at least 2 and --seeds must be positive")
    if args.out.exists():
        parser.error("output already exists; choose a new path (completed results are never overwritten)")
    platform = platforms.platform(args.platform, "drain", 15.0)
    if not 1 <= args.k <= platform.max_gpus:
        parser.error("--k must be within the platform's allocated GPU count")
    dag = workloads.cholesky(HERE.parent / "cost_calibration" / "inputs" / args.input)
    if any(task.kind.split("_")[0] not in ("POTRF", "TRSM", "GEMM", "SYRK") for task in dag.tasks):
        parser.error("this comparison driver currently supports tiled Cholesky inputs only")
    grid = platform.fine_grid()
    levels = args.clock_levels or sorted({grid[round(index * (len(grid) - 1) / (args.levels - 1))]
                                         for index in range(args.levels)})
    ctx = {"p": platform, "dag": dag, "k": args.k, "ids": [task.id for task in dag.tasks], "levels": levels}
    if args.priority_json:
        priority = json.loads(args.priority_json.read_text())
        if isinstance(priority, dict):
            priority = priority["priority"]
    else:
        _, _, _, priority = policies.heft(dag, args.k, platform)
    try:
        result = compare(ctx, priority, args.cuts, args.slacks, list(range(args.seeds)), args.joint_budget,
                         args.max_static_vectors, ref_ms=args.ref_ms, restarts=args.restarts,
                         sequential_refinement=args.sequential_refinement,
                         checkpoint_dir=args.checkpoint_dir, resume=args.resume)
    except ValueError as error:
        parser.error(str(error))
    result["input"] = args.input
    args.out.parent.mkdir(parents=True, exist_ok=True)
    from comparison_checkpoint import atomic_json

    atomic_json(args.out, result, overwrite=False)
    allocation = result["refinement"]["allocation_by_cut"]
    print(f"wrote exploratory simulation comparison to {args.out}: {result['static_optimisation']['used_calls']} static calls; "
          f"refinement budget {args.joint_budget} per method/slack/seed, split {allocation}")


if __name__ == "__main__":
    main()
