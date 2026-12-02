#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Small same-space development calibration; no hardware result or large-DAG search."""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import compare_static_joint
import joint_search
import oracle_small


def main():
    outputs = [HERE / name for name in ("protocol.json", "comparison.json", "oracle.json", "assessment.json")]
    if any(path.exists() for path in outputs):
        raise SystemExit("refuse to overwrite a recorded calibration")
    ctx = oracle_small.setup("A100", "dft_3x3_tile4096", 2, 6)
    priority, cuts, slacks = list(ctx["ids"]), ["merged", "single"], [5, 10, 15]
    seeds, budget = [0, 1, 2], 3000
    oracle_calls = 2 ** (len(ctx["ids"]) - 1) * len(ctx["levels"]) ** ctx["k"] * len(cuts)
    if oracle_calls > 100000:
        raise SystemExit(f"refuse unexpected oracle size {oracle_calls}")
    identity = joint_search.model_identity(ctx["p"], ctx["dag"])
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in HERE.parent.glob("*.py")}
    protocol = {
        "status": "development/simulation-only/step-2 calibration while granularity gate is pending",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": "A100", "input": "dft_3x3_tile4096", "k": ctx["k"], "priority": priority,
        "cuts": cuts, "clock_levels_mhz": ctx["levels"], "reference_ms": ctx["ref"],
        "reference_source": "oracle_small.setup external shared reference; not reselected per method or slack",
        "slack_pct": slacks, "seeds": seeds, "refinement_budget_per_slack_seed": budget,
        "expected_oracle_calls": oracle_calls,
        "oracle_space": "all k=2 mappings modulo identical-GPU relabelling (first task on GPU 0), per-GPU static grid, merged/single, fixed task-ID priority",
        "model_identity": identity, "source_sha256_before": source_hashes,
        "stock_energy_mj": ctx["stock"].energy_mj,
        "limitations": ["not held-out validation", "serial region model; no candidate-specific materialisation or memory-capacity test",
                        "C-B is refinement beyond structured mappings, not proof over equally strong sequential placement refinement"],
    }
    outputs[0].write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    print(f"protocol frozen: {len(ctx['levels'])} actual levels, {oracle_calls} oracle calls", flush=True)
    start = time.perf_counter()
    comparison = compare_static_joint.compare(ctx, priority, cuts, slacks, seeds, budget, 1000, ref_ms=ctx["ref"])
    outputs[1].write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
    print(f"A/B/C complete in {time.perf_counter()-start:.2f}s", flush=True)
    start = time.perf_counter()
    best, calls = oracle_small.oracle_best(ctx, slacks, cuts=(True, False))
    oracle = {"elapsed_s": time.perf_counter()-start, "calls": calls, "results": {}}
    for slack, result in best.items():
        if result:
            sim, mapping, clocks, merge = result
            oracle["results"][slack] = {"time_ms": sim.time_ms, "energy_mj": sim.energy_mj,
                                         "assignment": mapping, "clocks_mhz": clocks, "cut": "merged" if merge else "single"}
        else:
            oracle["results"][slack] = None
    outputs[2].write_text(json.dumps(oracle, indent=2, allow_nan=False) + "\n")
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.parent.glob("*.py")}
    if source_hashes != after or identity != joint_search.model_identity(ctx["p"], ctx["dag"]):
        raise SystemExit("model/source identity changed during calibration; outputs are invalid")
    checks, rows = [], []
    for row in comparison["results"]:
        slack = row["slack_pct"]
        optimum = oracle["results"][slack]
        selected = {"A": row["A_sequential"], "B": row["B_portfolio"]}
        selected.update({f"C_seed{c['seed']}": c["selected"] for c in row["C_joint"]})
        gaps = {}
        for name, candidate in selected.items():
            if candidate is None:
                gaps[name] = None
                continue
            checks.append(candidate["time_ms"] <= row["deadline_ms"] + 1e-8)
            if optimum is None:
                raise AssertionError("candidate feasible but exhaustive oracle has none")
            difference = candidate["energy_mj"] - optimum["energy_mj"]
            checks.append(difference >= -1e-7)
            gaps[name] = 100 * difference / ctx["stock"].energy_mj
        if selected["A"] and selected["B"]:
            checks.append(selected["B"]["energy_mj"] <= selected["A"]["energy_mj"] + 1e-7)
        if selected["B"]:
            for c in row["C_joint"]:
                checks.append(c["selected"] is not None and c["selected"]["energy_mj"] <= selected["B"]["energy_mj"] + 1e-7)
        checks.extend(c["used_calls"] <= budget for c in row["C_joint"])
        gaps_c = [gaps[f"C_seed{s}"] for s in seeds if gaps[f"C_seed{s}"] is not None]
        every_seed_feasible = len(gaps_c) == len(seeds)
        rows.append({"slack_pct": slack, "gap_to_restricted_optimum_baseline_energy_points": gaps,
                     "C_feasible_seed_count": len(gaps_c), "C_total_seed_count": len(seeds),
                     "median_C_gap_points": sorted(gaps_c)[len(gaps_c)//2] if every_seed_feasible else None,
                     "worst_C_gap_points": max(gaps_c) if every_seed_feasible else None,
                     "infeasible_C_seeds": [s for s in seeds if gaps[f"C_seed{s}"] is None],
                     "B_to_C_energy_recovery_fraction": None,
                     "recovery_fraction_note": "not defined when B is infeasible; this run tests feasibility recovery and oracle regret",
                     "refinement_calls": [c["used_calls"] for c in row["C_joint"]]})
    assessment = {"status": "PASS" if all(checks) else "FAIL", "scope": protocol["status"],
                  "meaning": "PASS checks space/feasibility/accounting invariants, not recovery quality or hardware benefit",
                  "checked_invariants": len(checks), "model_and_source_stable": True,
                  "nonempty_search_at_every_oracle_feasible_slack": all(
                      best[row["slack_pct"]] is None or any(calls > 0 for calls in row["refinement_calls"])
                      for row in rows), "results": rows}
    outputs[3].write_text(json.dumps(assessment, indent=2, allow_nan=False) + "\n")
    print(json.dumps(assessment, indent=2), flush=True)
    if not all(checks):
        raise SystemExit("calibration invariants failed")


if __name__ == "__main__":
    main()
