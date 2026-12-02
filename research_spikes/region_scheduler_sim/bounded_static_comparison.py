# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Budgeted restarts and a separated placement-then-clock comparator for the A/B/C driver.

B's exhaustive structured tables are shared setup. S and C each receive the SAME additional total budget per slack/seed.
S reserves grid_size**k calls per cut for exhaustive clocks after freezing ONE mapping. Its remaining calls refine
placement at fmax, minimizing time, with independent deterministic restarts. C spends its entire extra budget on joint
refinement from B's structured starts, without inheriting S's work. Repeated starts in fresh restart caches are charged.
"""

import hashlib
import itertools
import math
import random
import statistics
import sys
import time
from pathlib import Path

import joint_search
import model
from comparison_checkpoint import ComparisonCheckpoint, digest
from compare_static_joint import Candidate, best_feasible, energy_key, structured_assignments, validate_space

HERE = Path(__file__).resolve().parent


def split_budget(total, count):
    quotient, remainder = divmod(total, count)
    return [quotient + (index < remainder) for index in range(count)]


def comparison_identity(ctx):
    identity = joint_search.model_identity(ctx["p"], ctx["dag"])
    identity["python_version"] = sys.version
    for name in ("compare_static_joint.py", "bounded_static_comparison.py", "comparison_checkpoint.py"):
        identity["source_sha256"][name] = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
    return identity


def from_record(record):
    if record is None:
        return None
    return Candidate(record["family"], record["cut"], tuple(record["assignment"]), tuple(record["clock_indices"]),
                     record["time_ms"], record["energy_mj"], record["origin"])


def from_search(best, cut, origin):
    if best is None:
        return None
    energy, latency, assignment, clocks, start = best
    return Candidate("refined", cut, tuple(assignment), tuple(clocks), latency, energy, f"{origin}:{start}")


def choose(incumbent, candidate):
    return candidate if candidate is not None and (incumbent is None or energy_key(candidate) < energy_key(incumbent)) \
        else incumbent


def seed_summary(rows, portfolio):
    feasible = [row["selected"] for row in rows if row["selected"] is not None]
    energies = [candidate["energy_mj"] for candidate in feasible]
    return {"seeds": len(rows), "selected_feasible_count": len(feasible),
            "raw_feasible_discovery_count": sum(row["raw_feasible_found"] for row in rows),
            "raw_feasible_discovery_rate": sum(row["raw_feasible_found"] for row in rows) / len(rows),
            "novel_mapping_feasible_count": sum(row["novel_mapping_feasible"] for row in rows),
            "novel_mapping_feasible_rate": sum(row["novel_mapping_feasible"] for row in rows) / len(rows),
            "B_fallback_count": sum(row["returned_via_B_fallback"] for row in rows),
            "improved_over_B_count": sum(row["improved_over_B"] for row in rows),
            "improvement_rate_over_B": sum(row["improved_over_B"] for row in rows) / len(rows)
                                      if portfolio is not None else None,
            "median_energy_mj_among_feasible_seeds": statistics.median(energies) if energies else None,
            "worst_energy_mj": max(energies) if len(feasible) == len(rows) else None,
            "median_improvement_pct_over_B": statistics.median(row["improvement_pct_over_B"] for row in rows)
                                            if portfolio is not None else None,
            "worst_improvement_pct_over_B": min(row["improvement_pct_over_B"] for row in rows)
                                           if portfolio is not None else None,
            "infeasible_seeds": len(rows) - len(feasible),
            "used_calls": sum(row["used_calls"] for row in rows)}


def compare_bounded(ctx, priority, cuts, slacks, seeds, joint_budget, max_static_vectors, ref_ms=None, assignments=None,
                    *, restarts=1, sequential_refinement=False, checkpoint_dir=None, resume=False):
    started = time.perf_counter()
    vectors = validate_space(ctx, priority, cuts, max_static_vectors)
    if not isinstance(restarts, int) or restarts < 1:
        raise ValueError("restarts must be positive")
    if not isinstance(joint_budget, int) or joint_budget < 0:
        raise ValueError("joint_budget must be a non-negative integer")
    if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of unique integers")
    if not slacks or len(set(slacks)) != len(slacks) or any(not math.isfinite(s) or s < 0 for s in slacks):
        raise ValueError("slacks must be unique, finite, non-negative percentages")
    if ref_ms is not None and (not math.isfinite(ref_ms) or ref_ms <= 0):
        raise ValueError("ref_ms must be finite and positive")
    budgets = dict(zip(cuts, split_budget(joint_budget, len(cuts))))
    if sequential_refinement and ctx["k"] > 1 and joint_budget:
        if any(budget < vectors + 2 * restarts for budget in budgets.values()):
            raise ValueError("S needs grid_size**k clock calls plus two start evaluations per restart in EVERY cut budget")
    assignments = structured_assignments(ctx) if assignments is None else assignments
    if set(assignments) != {"heft", "own"} or any(
            len(a) != len(ctx["ids"]) or any(not isinstance(g, int) or not 0 <= g < ctx["k"] for g in a)
            for a in assignments.values()):
        raise ValueError("assignments must contain valid heft and own mappings")
    model.DEFAULT_REGION_DEPS = True
    identity = comparison_identity(ctx)  # captured BEFORE the first simulation
    protocol = {"version": 1, "k": ctx["k"], "task_ids": ctx["ids"], "priority": list(priority),
                "levels": ctx["levels"], "cuts": list(cuts), "slacks": list(slacks), "seeds": list(seeds),
                "joint_budget": joint_budget, "max_static_vectors": max_static_vectors, "reference_ms": ref_ms,
                "assignments": {family: list(a) for family, a in assignments.items()},
                "restarts": restarts, "sequential_refinement": sequential_refinement}
    store = ComparisonCheckpoint(checkpoint_dir, identity, protocol, lambda: comparison_identity(ctx), resume)
    try:
        return run_comparison(ctx, priority, cuts, slacks, seeds, budgets, vectors, ref_ms, assignments, restarts,
                              sequential_refinement, store, started, identity, protocol)
    finally:
        store.close()


def run_comparison(ctx, priority, cuts, slacks, seeds, budgets, vectors, ref_ms, assignments, restarts,
                   sequential_refinement, store, started, identity, protocol):
    dag, platform, k, levels = ctx["dag"], ctx["p"], ctx["k"], ctx["levels"]
    high_clocks = (len(levels) - 1,) * k
    structures = [(family, cut, tuple(assignments[family])) for family in ("heft", "own") for cut in cuts]

    def evaluator(cut, evaluate, budget=None):
        def score(assignment, clocks, compute):
            return evaluate((cut, assignment), clocks, compute)

        return joint_search.Evaluator(dag, platform, k, priority, levels, cut, budget=budget, evaluation_fn=score)

    def high_work(evaluate):
        evaluators = {cut: evaluator(cut, evaluate) for cut in cuts}
        rows = []
        for family, cut, assignment in structures:
            latency, energy = evaluators[cut](assignment, high_clocks)
            rows.append(Candidate(family, cut, assignment, high_clocks, latency, energy).record(levels))
        return {"rows": rows, "calls": sum(ev.calls for ev in evaluators.values())}

    high = store.run("max-clock-structure-selection", high_work)
    high_candidates = [from_record(row) for row in high["rows"]]
    fastest = min(high_candidates, key=lambda candidate: (candidate.time_ms, energy_key(candidate)))
    common_reference = fastest.time_ms if ref_ms is None else ref_ms
    tables, static_calls = {}, high["calls"]
    for family, cut, assignment in structures:
        high_candidate = next(row for row in high_candidates if (row.family, row.cut) == (family, cut))

        def static_work(evaluate):
            ev = evaluator(cut, evaluate)
            ev.cache[(assignment, high_clocks)] = (high_candidate.time_ms, high_candidate.energy_mj)
            rows = []
            for clocks in itertools.product(range(len(levels)), repeat=k):
                latency, energy = ev(assignment, clocks)
                rows.append([clocks, latency, energy])
            return {"rows": rows, "calls": ev.calls}

        result = store.run(f"static-{family}-{cut}", static_work)
        static_calls += result["calls"]
        tables[(family, cut)] = [Candidate(family, cut, assignment, tuple(clocks), latency, energy)
                                for clocks, latency, energy in result["rows"]]
    all_static = [candidate for table in tables.values() for candidate in table]
    rows = []

    for slack in slacks:
        deadline = common_reference * (1 + slack / 100)
        portfolio = best_feasible(all_static, deadline)
        results = {"C_joint": [], "S_sequential_refined": []}
        for seed in seeds:
            for method in ("C_joint", "S_sequential_refined"):
                if method.startswith("S") and not sequential_refinement:
                    continue
                incumbent, raw_best, cut_rows = portfolio, None, []
                any_novel = False
                for cut_index, cut in enumerate(cuts):
                    budget = budgets[cut]
                    is_sequential = method.startswith("S")
                    reserve = vectors if is_sequential and budget and k > 1 else 0
                    restart_budgets = split_budget(max(0, budget - reserve), restarts)
                    selected_mapping, fmax_best = None, None
                    restart_rows = []
                    base_mappings = {tuple(a) for a in assignments.values()}
                    starts = []
                    for family in ("heft", "own"):
                        table = tables[(family, cut)]
                        candidate = best_feasible(table, deadline)
                        if candidate is None:
                            candidate = min(table, key=lambda row: (joint_search.score((row.time_ms, row.energy_mj), deadline),
                                                                    energy_key(row)))
                        starts.append(("seq" if family == "heft" else "own", candidate.assignment,
                                       high_clocks if is_sequential else candidate.clock_indices))
                    prefix = f"{method}-slack{slack:g}-seed{seed}-{cut}"
                    for restart, allocated in enumerate(restart_budgets):
                        random_seed = int(digest([seed, slack, cut_index, restart])[:16], 16)

                        def search_work(evaluate):
                            if not allocated or k == 1:
                                return {"best": None, "calls": 0, "feasible_states": 0, "novel_mapping_feasible": False,
                                        "trace": [], "seed": random_seed, "allocated_calls": allocated}
                            archive, trace = {}, []
                            best, calls = joint_search.search(
                                ctx, cut, math.inf if is_sequential else deadline, allocated, random.Random(random_seed),
                                (), prio=priority, initial_starts=starts, archive=archive, trace=trace,
                                objective="time" if is_sequential else "energy",
                                fixed_clocks=high_clocks if is_sequential else None, evaluation_fn=evaluate,
                            )
                            feasible = [(assignment, state) for (assignment, clocks), state in archive.items()
                                        if state[1] <= deadline + 1e-9]
                            return {"best": best, "calls": calls, "feasible_states": len(feasible),
                                    "novel_mapping_feasible": any(a not in base_mappings for a, _ in feasible),
                                    "trace": trace, "seed": random_seed, "allocated_calls": allocated}

                        result = store.run(f"{prefix}-restart{restart}", search_work)
                        restart_rows.append(result)
                        candidate = from_search(result["best"], cut, method)
                        if is_sequential:
                            if candidate is not None and (fmax_best is None or
                                                         (candidate.time_ms, candidate.energy_mj) <
                                                         (fmax_best.time_ms, fmax_best.energy_mj)):
                                fmax_best, selected_mapping = candidate, candidate.assignment
                        else:
                            raw_best = choose(raw_best, candidate)
                            incumbent = choose(incumbent, candidate)
                            any_novel |= result["novel_mapping_feasible"]
                    clock_result = {"rows": [], "calls": 0}
                    if reserve:
                        if selected_mapping is None:
                            raise ValueError("S placement stage returned no mapping despite its reserved start budget")

                        def clock_work(evaluate):
                            ev = evaluator(cut, evaluate, budget=reserve)
                            rows = []
                            for clocks in itertools.product(range(len(levels)), repeat=k):
                                latency, energy = ev(selected_mapping, clocks)
                                rows.append([clocks, latency, energy])
                            return {"rows": rows, "calls": ev.calls}

                        clock_result = store.run(f"{prefix}-frozen-mapping-clocks", clock_work)
                        tuned = best_feasible([Candidate("refined", cut, selected_mapping, tuple(clocks), latency, energy,
                                                        "S:freeze-mapping-then-exhaustive-clocks")
                                               for clocks, latency, energy in clock_result["rows"]], deadline)
                        raw_best = choose(raw_best, tuned)
                        incumbent = choose(incumbent, tuned)
                        any_novel |= tuned is not None and selected_mapping not in base_mappings
                    cut_rows.append({"cut": cut, "allocated_calls": budget,
                                     "placement_or_joint_calls": sum(row["calls"] for row in restart_rows),
                                     "clock_calls": clock_result["calls"], "reserved_clock_calls": reserve,
                                     "used_calls": sum(row["calls"] for row in restart_rows) + clock_result["calls"],
                                     "frozen_mapping": list(selected_mapping) if selected_mapping is not None else None,
                                     "placement_stage_best_fmax": fmax_best.record(levels) if fmax_best else None,
                                     "restarts": restart_rows})
                improved = portfolio is not None and incumbent is not None and incumbent.energy_mj < portfolio.energy_mj - 1e-9
                results[method].append({"seed": seed, "selected": incumbent.record(levels) if incumbent else None,
                                        "raw_best": raw_best.record(levels) if raw_best else None,
                                        "raw_feasible_found": raw_best is not None,
                                        "raw_feasible_definition": "a search/tuning result, including known structured starts; "
                                                                   "novel_mapping_feasible excludes the two B mappings",
                                        "novel_mapping_feasible": any_novel, "improved_over_B": improved,
                                        "improvement_pct_over_B": 100 * (portfolio.energy_mj - incumbent.energy_mj) /
                                                                  portfolio.energy_mj if portfolio is not None else None,
                                        "returned_via_B_fallback": incumbent is not None and incumbent is portfolio,
                                        "used_calls": sum(row["used_calls"] for row in cut_rows), "cuts": cut_rows,
                                        **store.unit_accounting(f"{method}-slack{slack:g}-seed{seed}-")})
        rows.append({"slack_pct": slack, "deadline_ms": deadline,
                     "A_sequential": best_feasible(tables[(fastest.family, fastest.cut)], deadline),
                     "B_portfolio": portfolio, **results,
                     "seed_summary": {method: seed_summary(rs, portfolio) for method, rs in results.items() if rs}})
        rows[-1]["A_sequential"] = rows[-1]["A_sequential"].record(levels) if rows[-1]["A_sequential"] else None
        rows[-1]["B_portfolio"] = portfolio.record(levels) if portfolio else None
    store.assert_identity()
    static_timing = store.unit_accounting("static-")
    high_timing = store.unit_accounting("max-clock-structure-selection")
    fastest_unit = store.state["units"][f"static-{fastest.family}-{fastest.cut}"]
    fastest_timing = store.unit_accounting(f"static-{fastest.family}-{fastest.cut}")
    return {"status": "simulation-only/current-model-exploratory", "model_identity": identity,
            "protocol_sha256": digest(protocol), "protocol": protocol,
            "fixed_space": {"platform": platform.name, "k": k, "task_ids": ctx["ids"], "priority": list(priority),
                            "clock_levels_mhz": list(levels), "families": ["heft", "own"],
                            "cuts": list(cuts), "assignments": protocol["assignments"], "reference_ms": common_reference,
                            "reference_source": "explicit reference" if ref_ms is not None else "fastest permitted fmax structure",
                            "max_clock_fastest": fastest.record(levels)},
            "static_optimisation": {"used_calls": static_calls, "vectors_per_structure": vectors,
                                    "structures": len(structures), "solver": "exhaustive identical static grid for A and B",
                                    "elapsed_s": static_timing["elapsed_s"] + high_timing["elapsed_s"],
                                    "simulation_s": static_timing["simulation_s"] + high_timing["simulation_s"],
                                    "max_clock_selection_calls": high["calls"], "max_clock_selection_s": high_timing["elapsed_s"],
                                    "A_calls_including_structure_selection": high["calls"] + fastest_unit["calls"],
                                    "A_clock_enumeration_s": fastest_timing["elapsed_s"],
                                    "B_additional_calls_after_A": static_calls - high["calls"] - fastest_unit["calls"],
                                    "B_additional_s_after_A": static_timing["elapsed_s"] - fastest_timing["elapsed_s"]},
            "refinement": {"budget_per_method_slack_seed": sum(budgets.values()), "allocation_by_cut": budgets,
                           "restarts": restarts, "scope": "B setup is shared; S and C each receive the stated ADDITIONAL "
                           "budget, including every restart start evaluation and S's exhaustive clock stage. S and C use "
                           "fresh logical caches per restart/stage; no S result is given to C. Journal replay counts in "
                           "the same logical budget; completed scores are never simulated twice on resume."},
            "limitations": ["serial intra-region model; no explicit host enqueue gaps, candidate-specific copy-order "
                             "dependencies, or graph capacity checks", "coarse fixed grid/order/cut restricted comparison; "
                             "simulation evidence does not establish hardware energy or deadline gains"],
            "accounting": {**store.accounting(), "wall_s_this_process": time.perf_counter() - started}, "results": rows}
