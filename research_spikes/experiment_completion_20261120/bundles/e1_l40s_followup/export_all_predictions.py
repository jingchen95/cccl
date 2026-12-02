#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Export the predictions of EVERY physical plan of the E1 follow-up under all four E1 variants (L_raw, L_cal, F_raw, F_cal),
not only each model's prediction of its own picks. CPU only; no plan, role, deadline or order changes (PREDECLARED.json is read,
not written). Source: the E1 retrospective export e1_feedback_ablation/cholesky_l40s_281794/plans.csv (re-scored with the
current simulator; plan_sha256 asserted equal to PREDECLARED.json).
  usage: export_all_predictions.py  -> writes PREDICTIONS_ALL_PLANS.csv next to this script and prints its sha256"""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
SRC = H.parents[1] / "e1_feedback_ablation/cholesky_l40s_281794/plans.csv"
OUT = H / "PREDICTIONS_ALL_PLANS.csv"
VARIANTS = ["L_raw", "L_cal", "F_raw", "F_cal"]

d = json.loads((H / "PREDECLARED.json").read_text())
rows = {r["plan"]: r for r in csv.DictReader(open(SRC))}
ref = d["reference"]
src_sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
out = []
for p in d["physical_plans"]:
    r = rows[p]
    assert r["plan_sha256"] == d["plan_files"][p]["sha256"], p
    for v in VARIANTS:
        t, e = float(r[f"{v}_time_ms"]), float(r[f"{v}_energy_j"])
        tr, er = float(rows[ref][f"{v}_time_ms"]), float(rows[ref][f"{v}_energy_j"])
        out.append({"plan": p, "plan_sha256": r["plan_sha256"], "is_reference": int(p == ref), "variant": v,
                    "copy_order_edges_beyond_data": r["copy_order_edges_beyond_data"],
                    "predicted_time_ms": repr(t), "predicted_energy_j": repr(e),
                    "predicted_reference_time_ms": repr(tr), "predicted_reference_energy_j": repr(er),
                    "predicted_relative_time": repr(t / tr), "predicted_relative_energy": repr(e / er),
                    "roles_in_this_variant": ";".join(x["role"] for x in d["roles"] if x["variant"] == v and x["plan"] == p),
                    "source_csv_sha256": src_sha})
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(out)
print(OUT.name, hashlib.sha256(OUT.read_bytes()).hexdigest(), f"{len(out)} rows")
