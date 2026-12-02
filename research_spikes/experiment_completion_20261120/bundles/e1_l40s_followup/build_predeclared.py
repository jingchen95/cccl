#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Build the frozen declaration of the E1 L40S follow-up from the 281794 freeze and the E1 re-score records, and print the
two-model x three-budget role mapping. CPU only. Refuses to overwrite PREDECLARED.json.

Every role comes from the E1 selection records (L_cal, F_cal at margin 0); every plan file is the ORIGINAL 18-plan pool file
(cholesky_l40s_chain_20261102/plans_l40s_<family>/<plan>.csv) whose sha256 must equal the freeze's plan_sha256. The physical
timing set is the union {reference} U {all selected plans}; aliases (several roles -> one plan) are listed. The per-block order is
a randomised Latin square (each plan once per block and once per position), seed recorded.
  usage: build_predeclared.py [--print-only]
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # research_spikes/
CAMP = ROOT / "cholesky_l40s_chain_20261102"
FREEZE = CAMP / "results" / "chain_281794" / "freeze" / "frozen_predictions.json"
E1 = ROOT / "experiment_completion_20261120" / "e1_feedback_ablation" / "cholesky_l40s_281794"
VARIANTS = ["L_cal", "F_cal"]
SLACKS = [5.0, 10.0, 15.0]
ORDER_SEED = 20261120


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-only", action="store_true")
    a = ap.parse_args()
    fr = json.loads(FREEZE.read_text())
    frozen_sha = (FREEZE.parent / "frozen.sha256").read_text().split()[0]
    assert sha(FREEZE) == frozen_sha, "freeze sha"
    rec = json.loads((E1 / "selection_records.json").read_text())
    assert rec["frozen_predictions"]["sha256"] == frozen_sha
    preds = {r["plan"]: r for r in csv.DictReader(open(E1 / "plans.csv"))}
    ref = fr["reference"]["plan"]
    roles = []
    for v in VARIANTS:
        for s in SLACKS:
            r = [x for x in rec["selections"] if x["variant"] == v and x["slack_pct"] == s and x["margin_pct"] == 0.0]
            assert len(r) == 1
            r = r[0]
            p = r["selected"]
            assert p is not None, f"{v} {s}: no selection"
            t_hat, e_hat = float(preds[p][f"{v}_time_ms"]), float(preds[p][f"{v}_energy_j"])
            t_ref_hat = float(preds[ref][f"{v}_time_ms"])
            assert abs(t_ref_hat - r["predicted_reference_time_ms"]) < 1e-9 * t_ref_hat
            dl_hat = (1 + s / 100) * t_ref_hat
            roles.append({"role": f"{v}_s{s:g}", "variant": v, "slack_pct": s, "plan": p,
                          "predicted_time_ms": t_hat, "predicted_energy_j": e_hat,
                          "predicted_reference_time_ms": t_ref_hat, "predicted_reference_energy_j": float(preds[ref][f"{v}_energy_j"]),
                          "predicted_deadline_ms": dl_hat, "predicted_headroom_pct": 100 * (1 - t_hat / dl_hat),
                          "predicted_relative_time": t_hat / t_ref_hat, "timed_in_281794": preds[p]["timed"] == "True"})
    physical = [ref] + sorted({r["plan"] for r in roles} - {ref})
    files = {}
    for p in physical:
        fam = fr["plans"][p]["family"]
        f = CAMP / f"plans_l40s_{fam}" / f"{p}.csv"
        fit = CAMP / f"plans_l40s_{fam}_fit" / f"{p}.csv"
        assert sha(f) == fr["plans"][p]["plan_sha256"], f"{p}: original pool file differs from freeze"
        assert sha(fit) == sha(f), f"{p}: _fit copy (the directory 281794 timed from) differs"
        files[p] = {"family": fam, "pool_file": str(f.relative_to(ROOT)), "timed_from_dir": str(fit.parent.relative_to(ROOT)),
                    "sha256": sha(f), "structure_sha256": fr["plans"][p]["structure_sha256"],
                    "pool_member": True, "materialized_in_281794": True}
    aliases = {p: [r["role"] for r in roles if r["plan"] == p] for p in physical}
    aliases[ref] = ["reference"] + aliases[ref]
    # randomised Latin square: base permutation, cyclic shifts, rows shuffled -> each plan once per block and per position
    rng = random.Random(ORDER_SEED)
    base = physical[:]
    rng.shuffle(base)
    rows = [base[i:] + base[:i] for i in range(len(base))]
    rng.shuffle(rows)
    orders = {str(b + 1): rows[b] for b in range(len(rows))}
    print(f"{'role':10s} {'plan':20s} {'sha256':16s} {'T_hat':>10s} {'E_hat_J':>9s} {'Tref_hat':>10s} {'D_hat':>10s} {'headroom%':>9s} timed@281794")
    for r in roles:
        print(f"{r['role']:10s} {r['plan']:20s} {files[r['plan']]['sha256'][:16]} {r['predicted_time_ms']:10.1f} {r['predicted_energy_j']:9.1f} "
              f"{r['predicted_reference_time_ms']:10.1f} {r['predicted_deadline_ms']:10.1f} {r['predicted_headroom_pct']:9.3f} {r['timed_in_281794']}")
    print(f"physical plans ({len(physical)}, reference INCLUDED): " + ", ".join(physical))
    for p, al in aliases.items():
        print(f"  {p}: {', '.join(al)}")
    for b, o in orders.items():
        print(f"  block {b}: {' '.join(o)}")
    if a.print_only:
        return 0
    out = HERE / "PREDECLARED.json"
    if out.exists():
        sys.exit("PREDECLARED.json exists: immutable")
    doc = {
        "schema_version": 2,
        "supersedes": "PREDECLARED_v1_superseded.json (never submitted; its five plans came from a copied subset and its order used the runner's shuf)",
        "stage": "prospective_formal timing of selections fixed before timing; the selections are retrospective re-scores (E1) of the frozen 281794 pool",
        "question": "Where the logical model (L_cal) and the executor-feedback model (F_cal) select different plans from the same frozen L40S Cholesky pool with identical calibration, which selections meet the deadline and at what energy, against one NEW paired reference?",
        "source_campaign": {"job": "Slurm 281794", "frozen_predictions": str(FREEZE.relative_to(ROOT)), "frozen_predictions_sha256": frozen_sha,
                            "binary_sha256": fr["binary_sha256"], "calibration": "frozen calibration.json of 281794 (predictions only; timing uses none)"},
        "e1_records": {"path": str((E1 / "selection_records.json").relative_to(ROOT)), "sha256": sha(E1 / "selection_records.json"),
                       "plans_csv_sha256": sha(E1 / "plans.csv"), "e1_script_sha256": rec["analysis_script_sha256"]},
        "reference": ref,
        "roles": roles,
        "physical_plans": physical,
        "physical_plan_count_note": "the reference is included; L_cal 10% and 15% alias one plan, F_cal 10% and 15% alias one plan",
        "aliases": aliases,
        "plan_files": files,
        "block_orders": orders,
        "order_rule": f"randomised Latin square, random.Random({ORDER_SEED}): base shuffle, cyclic shifts, rows shuffled. Deviation from 281794 (which ran the heft family then the own family in each block, shuffling within family): family-sequential order would put every L_cal pick before every F_cal pick in every block, so the variant would be confounded with position",
        "protocol": {"blocks": 5,
                     "per_plan_process": "run_chol_minerva.sh with PLAN_FILTER = exact basename, plan dir = the 281794 timing dir plans_l40s_<family>_fit, repetitions 1 (1 warm-up + 1 measured replay in one process), SWITCH_MODE drain, ENERGY_BATCH_REPS 1, no EXTRA_ARGS -- the 281794 step-4 settings",
                     "verify_first": "VERIFY=1, 2 measured replays per physical plan before block 1; any failure stops the job (no timing read)",
                     "executor": "build-minerva-qr, sha 392942367a1d9a7bfa0290016d07d905bb6f718831c6113caaca34447d93764e (281794); runner run_chol_minerva.sh sha 9cdf22113ef0e0d8... (checked equal on Minerva 2026-11-20)",
                     "window": "executor replay window; energy = executor NVML counter over the allocated 4 GPUs; input device-resident, restored outside the window (281794 contract)",
                     "no_patches": "no executor/model change in this follow-up; a required correctness fix stops the freeze and is versioned separately"},
        "analysis": {"script": "analyze_e1_l40s.py",
                     "deadline": "(1+s) x unrounded median measured T(reference) over the 5 NEW blocks; never the 281794 medians",
                     "strict": "median T <= deadline before rounding; paired strict count T_b(p) <= (1+s) T_b(ref)",
                     "saving": "100(1 - E/E_ref), allocated-GPU energy, credited only when strict",
                     "energy_comparison": "logical vs feedback energy compared only when both selections are strict at that budget",
                     "regret": "only for a strict selection, against the best strict plan in the MEASURED UNION of this job (5 plans); not an oracle over the 18-plan pool",
                     "prediction_errors": "candidate absolute error T_hat_p/T_p - 1, reference absolute error T_hat_ref/T_ref - 1 (per variant), relative-runtime error (T_hat_p/T_hat_ref)/(T_p/T_ref) - 1 = (1+e_p)/(1+e_ref) - 1",
                     "paired_interval": "all 3125 block-index resamples of median(T_p) - (1+s) median(T_ref)",
                     "tolerance": "1% reported separately, never feasibility"},
        "estimated_wall": "verify ~8 min + 25 per-plan processes x ~70 s (281794 stamps) ~= 40 min; limit 1:30",
        "stop_rule": "complete 5 blocks, analyse, report every outcome including both-late, zero or harmful; no extra blocks or plans; keep 281794 results unchanged even if classifications differ",
        "known_caveats": ["heft-family plans (incl. the reference) fail the copy-source check: 115/595 regions read another source GPU, totals equal; the L40S transfer model is pair-uniform, so priced costs are unaffected; ordering/contention effects are not modelled (e5_audit/AUDIT.md)"],
    }
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {out} sha256 {sha(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
