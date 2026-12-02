#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Analysis declared before timing for the E1 L40S follow-up (PREDECLARED.json, schema 2).

Reads TOP/block_<b>/<any>/runs/<plan>/raw_runs.csv (warm-up rows excluded, exactly one measured window per physical plan per
block) and, when TOP/order_actual.csv exists, checks the actual per-block order against the frozen Latin square. Refuses
incomplete data (exit 3). Reports, per model and budget: plan, predicted relative time, measured relative time, strict, deadline
margin, paired strict count, saving (strict only), regret against the measured union (strict only), the logical-vs-feedback energy
comparison (only when both strict), and candidate / reference / relative-runtime prediction errors separately.
With PREDICTIONS_ALL_PLANS.csv (export_all_predictions.py), it also reports the time/energy prediction errors of EVERY physical
plan under all four variants, for attribution after timing (not used for selection, deadlines or credit).
  usage: analyze_e1_l40s.py TOP [--declared PREDECLARED.json] [--predictions CSV] [--out DIR]
"""
import argparse
import csv
import itertools
import json
import statistics
import sys
from pathlib import Path


def load(top, plans, blocks):
    data, problems = {p: {} for p in plans}, []
    for b in range(1, blocks + 1):
        for p in plans:
            hits = sorted((top / f"block_{b}").glob(f"*/runs/{p}/raw_runs.csv"))
            if len(hits) != 1:
                problems.append(f"block {b} {p}: {len(hits)} raw_runs files")
                continue
            rows = [r for r in csv.DictReader(open(hits[0])) if r["warmup"] == "0"]
            if len(rows) != 1 or rows[0]["batch_repetitions"] != "1":
                problems.append(f"block {b} {p}: {len(rows)} measured rows")
                continue
            data[p][b] = (float(rows[0]["makespan_ms"]), float(rows[0]["total_gpu_energy_mj"]) / 1000.0)
    return data, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("top", type=Path)
    ap.add_argument("--declared", type=Path, default=Path(__file__).with_name("PREDECLARED.json"))
    ap.add_argument("--predictions", type=Path, default=Path(__file__).with_name("PREDICTIONS_ALL_PLANS.csv"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    d = json.loads(a.declared.read_text())
    blocks, ref, plans = d["protocol"]["blocks"], d["reference"], d["physical_plans"]
    data, problems = load(a.top, plans, blocks)
    order_file = a.top / "order_actual.csv"
    if order_file.exists():
        actual = {}
        for r in csv.DictReader(open(order_file)):
            actual.setdefault(r["block"], []).append(r["plan"])
        for b, o in d["block_orders"].items():
            if actual.get(b) != o:
                problems.append(f"block {b}: actual order {actual.get(b)} != frozen {o}")
    if problems:
        print("INCOMPLETE: " + "; ".join(problems))
        return 3
    med = {p: (statistics.median(v[0] for v in data[p].values()), statistics.median(v[1] for v in data[p].values())) for p in plans}
    Tref, Eref = med[ref]
    bidx = list(range(1, blocks + 1))
    res = {"stage": "prospective_formal", "declared_sha256_note": "compare with the sha printed by build_predeclared.py",
           "reference": {"plan": ref, "median_time_ms": Tref, "median_energy_j": Eref,
                         "per_block": {str(b): data[ref][b] for b in bidx}},
           "medians": {p: {"time_ms": med[p][0], "energy_j": med[p][1]} for p in plans},
           "measured_union_for_regret": plans, "roles": [], "pairwise_energy": []}
    for v in sorted({r["variant"] for r in d["roles"]}):
        rr = [r for r in d["roles"] if r["variant"] == v]
        t_ref_hat = rr[0]["predicted_reference_time_ms"]
        res.setdefault("reference_prediction_error_pct", {})[v] = 100 * (t_ref_hat / Tref - 1)
    for r in d["roles"]:
        s, p = r["slack_pct"], r["plan"]
        dl = (1 + s / 100) * Tref
        T, E = med[p]
        st = T <= dl
        strict_pool = [q for q in plans if med[q][0] <= dl]
        best = min(strict_pool, key=lambda q: med[q][1]) if strict_pool else None
        diffs = sorted(statistics.median(data[p][b][0] for b in smp) - (1 + s / 100) * statistics.median(data[ref][b][0] for b in smp)
                       for smp in itertools.product(bidx, repeat=blocks))
        e_c = r["predicted_time_ms"] / T - 1
        e_r = r["predicted_reference_time_ms"] / Tref - 1
        res["roles"].append({
            "role": r["role"], "variant": r["variant"], "slack_pct": s, "plan": p,
            "predicted_relative_time": r["predicted_relative_time"], "measured_relative_time": T / Tref,
            "median_time_ms": T, "median_energy_j": E, "hardware_deadline_ms": dl, "strict": st,
            "deadline_margin_pct": 100 * (T / dl - 1),
            "paired_strict_blocks": sum(1 for b in bidx if data[p][b][0] <= (1 + s / 100) * data[ref][b][0]),
            "within_1pct_tolerance": T <= 1.01 * dl,
            "energy_saving_pct": 100 * (1 - E / Eref) if st else None,
            "energy_change_uncredited_pct": 100 * (1 - E / Eref),
            "regret_pool": "measured union of this job", "best_strict_in_measured_union": best,
            "pool_regret_pct": 100 * (E / med[best][1] - 1) if st else None,
            "paired_diff_ms_point": T - dl, "paired_diff_ms_2.5_97.5": [diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]],
            "candidate_time_prediction_error_pct": 100 * e_c, "reference_time_prediction_error_pct": 100 * e_r,
            "relative_time_prediction_error_pct": 100 * ((1 + e_c) / (1 + e_r) - 1)})
    for s in sorted({r["slack_pct"] for r in d["roles"]}):
        by = {x["variant"]: x for x in res["roles"] if x["slack_pct"] == s}
        if set(by) == {"L_cal", "F_cal"}:
            both = by["L_cal"]["strict"] and by["F_cal"]["strict"]
            res["pairwise_energy"].append({"slack_pct": s, "both_strict": both,
                                           "L_minus_F_energy_pct_of_ref": (100 * (by["L_cal"]["median_energy_j"] - by["F_cal"]["median_energy_j"]) / Eref) if both else None,
                                           "note": None if both else "not compared: at least one selection is late"})
    if a.predictions.exists():
        res["all_plan_prediction_errors"] = []
        for r in csv.DictReader(open(a.predictions)):
            p = r["plan"]
            if p not in med:
                continue
            e_c = float(r["predicted_time_ms"]) / med[p][0] - 1
            e_r = float(r["predicted_reference_time_ms"]) / Tref - 1
            res["all_plan_prediction_errors"].append({
                "plan": p, "variant": r["variant"], "copy_order_edges_beyond_data": int(r["copy_order_edges_beyond_data"]),
                "roles_in_this_variant": r["roles_in_this_variant"],
                "candidate_time_prediction_error_pct": 100 * e_c, "reference_time_prediction_error_pct": 100 * e_r,
                "relative_time_prediction_error_pct": 100 * ((1 + e_c) / (1 + e_r) - 1),
                "candidate_energy_prediction_error_pct": 100 * (float(r["predicted_energy_j"]) / med[p][1] - 1),
                "relative_energy_prediction_error_pct": 100 * ((float(r["predicted_energy_j"]) / med[p][1]) /
                                                               (float(r["predicted_reference_energy_j"]) / Eref) - 1)})
    if a.out:
        a.out.mkdir(parents=True, exist_ok=False)
        (a.out / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"reference {ref}: T={Tref:.1f} ms E={Eref:.1f} J; reference prediction error " +
          ", ".join(f"{k} {v:+.2f}%" for k, v in res["reference_prediction_error_pct"].items()))
    for x in res["roles"]:
        print(f"{x['role']:10s} {x['plan']:20s} pred_rel={x['predicted_relative_time']:.4f} meas_rel={x['measured_relative_time']:.4f} "
              f"strict={x['strict']} ({x['paired_strict_blocks']}/{blocks}) margin={x['deadline_margin_pct']:+.2f}% saving={x['energy_saving_pct']} "
              f"regret={x['pool_regret_pct']} err_c={x['candidate_time_prediction_error_pct']:+.2f}% err_ref={x['reference_time_prediction_error_pct']:+.2f}% "
              f"err_rel={x['relative_time_prediction_error_pct']:+.2f}%")
    for x in res["pairwise_energy"]:
        print(f"s={x['slack_pct']:g}: both strict={x['both_strict']} L-F energy (% of ref) = {x['L_minus_F_energy_pct_of_ref']}")
    for x in res.get("all_plan_prediction_errors", []):
        print(f"pred_err {x['variant']:5s} {x['plan']:20s} edges={x['copy_order_edges_beyond_data']:3d} err_c={x['candidate_time_prediction_error_pct']:+.2f}% "
              f"err_ref={x['reference_time_prediction_error_pct']:+.2f}% err_rel={x['relative_time_prediction_error_pct']:+.2f}% "
              f"errE_c={x['candidate_energy_prediction_error_pct']:+.2f}% errE_rel={x['relative_energy_prediction_error_pct']:+.2f}%")
    print("TIMING_COMPLETE_ANALYSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
