#!/usr/bin/env python3
"""Decompose the E1 relative-runtime prediction errors into candidate and reference absolute errors, from the E1 exports.
For variant v, timed non-reference plan p, measured medians T (5 blocks, warm-ups excluded):
  e_cand = T_hat_v(p)/T(p) - 1,   e_ref = T_hat_v(ref)/T(ref) - 1,
  e_rel  = (T_hat_v(p)/T_hat_v(ref)) / (T(p)/T(ref)) - 1 = (1+e_cand)/(1+e_ref) - 1.
Aggregates are unweighted over the listed plans: signed mean of e_rel and mean of |e_rel|. Writes prediction_error_decomposition.csv."""
import csv, statistics, sys
from pathlib import Path
H = Path(__file__).resolve().parent
out = csv.writer(open(H / "prediction_error_decomposition.csv", "w", newline=""))
out.writerow(["campaign", "variant", "plan", "is_reference", "predicted_time_ms", "measured_median_time_ms", "candidate_abs_time_error_pct",
              "reference_abs_time_error_pct", "relative_time_prediction_error_pct"])
for c in ["qr_a100_2242983", "cholesky_l40s_281794"]:
    rows = list(csv.DictReader(open(H / c / "plans.csv")))
    ref = [r for r in rows if r["is_reference"] == "True"][0]
    timed = [r for r in rows if r["timed"] == "True"]
    for v in ["L_raw", "L_cal", "F_raw", "F_cal"]:
        tr, Tr = float(ref[f"{v}_time_ms"]), float(ref["measured_median_time_ms"])
        e_ref = tr / Tr - 1
        rels = []
        for r in timed:
            t, T = float(r[f"{v}_time_ms"]), float(r["measured_median_time_ms"])
            e_c = t / T - 1
            e_rel = (1 + e_c) / (1 + e_ref) - 1
            assert r["is_reference"] == "True" or abs(100 * e_rel - float(r[f"{v}_relative_time_prediction_error_pct"])) < 1e-9
            out.writerow([c, v, r["plan"], r["is_reference"], repr(t), repr(T), repr(100 * e_c), repr(100 * e_ref), repr(100 * e_rel)])
            if r["is_reference"] != "True":
                rels.append(100 * e_rel)
        names = [r["plan"] for r in timed if r["is_reference"] != "True"]
        print(f"{c} {v}: reference abs error {100*e_ref:+.3f}%; n={len(rels)} signed mean e_rel {statistics.mean(rels):+.3f}% mean|e_rel| {statistics.mean(map(abs, rels)):.3f}% over {names}")
