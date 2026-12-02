#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""E1: offline ablation of executor-structure feedback against EXISTING measurements (no new GPU work).

For a frozen campaign, every materialized plan (and the campaign reference) is re-scored with the current simulator under a
2x2 design that toggles exactly one thing at a time:

  structure  L = logical: the plan CSV's regions with region-level data dependencies only (the generation-time rules)
             F = executor feedback: the same plan plus the copy-order edges the executor materialized for THAT plan
                 (region_edges.csv, copy_order = 1), imported exactly as freeze_qr.py does
  calibration  cal = the campaign's per-kind singleton calibration factors (frozen calibration.json)
               raw = uncalibrated operator curves

Primary pair: L_cal vs F_cal (identical calibrated cost parameters). Separate calibration contrast: F_raw vs F_cal
(structure held at F). The script first asserts that F_cal reproduces every frozen prediction and L_raw every
generation score bit-for-bit (to 1e-6 relative), so the simulator version is the one the campaign used.

Selection under each variant (same rule as the campaign freeze, freeze_qr.py lines 179-195): reference re-scored under the
same variant; D_hat = (1 + s) * T_ref_hat; feasible iff T_hat <= D_hat; the reference is itself eligible; pick the lowest
predicted energy; no fallback when nothing is feasible (selection = none). Measured outcomes come from the campaign's
paper_data runs.csv (warm-ups excluded); untimed plans have no measured outcome and are reported as such.

  usage: e1_ablation.py --campaign {qr_a100_2242983,cholesky_l40s_281794} --out DIR
Refuses to overwrite an existing output directory.
"""
import argparse
import csv
import hashlib
import json
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # research_spikes/
SIM = ROOT / "region_scheduler_sim"
sys.path.insert(0, str(SIM))
import model  # noqa: E402
import platforms  # noqa: E402
import workloads  # noqa: E402
from executor_structure import import_region_edges, plan_from_executor_csv  # noqa: E402
from simulator import simulate  # noqa: E402

CAMPAIGNS = {
    "qr_a100_2242983": {
        "campaign": ROOT / "qr_campaign_20261029",
        "results": ROOT / "qr_campaign_20261029" / "results" / "sweep_2242983",
        "paper": ROOT / "paper_data" / "qr_sweep_a100_2242983",
        "job": "OAR 2242983",
    },
    "cholesky_l40s_281794": {
        "campaign": ROOT / "cholesky_l40s_chain_20261102",
        "results": ROOT / "cholesky_l40s_chain_20261102" / "results" / "chain_281794",
        "paper": ROOT / "paper_data" / "cholesky_l40s_281794",
        "job": "Slurm 281794",
    },
}
SLACKS = [5.0, 10.0, 15.0]
MARGINS_PCT = [0.0, 0.5, 1.0, 2.0]  # secondary, retrospective headroom reading only
VARIANTS = {"L_raw": (False, False), "L_cal": (False, True), "F_raw": (True, False), "F_cal": (True, True)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(a, b):
    return abs(a - b) / abs(b) if b else abs(a)


def measured(paper):
    """plan -> {'blocks': {b: (time_ms, energy_j)}, 'T': median, 'E': median} from runs.csv, warm-ups excluded."""
    per = {}
    for r in csv.DictReader(open(paper / "runs.csv")):
        if r["warmup"] == "1":
            continue
        d = per.setdefault(r["plan"], {})
        b = int(r["block"])
        if b in d:
            sys.exit(f"STOP: two measured windows for {r['plan']} block {b}")
        d[b] = (float(r["time_ms"]), float(r["energy_j"]))
    out = {}
    for p, d in per.items():
        out[p] = {"blocks": d, "T": statistics.median(v[0] for v in d.values()), "E": statistics.median(v[1] for v in d.values())}
    # the exported medians must reproduce the campaign analyser's (recorded in plans.csv)
    for r in csv.DictReader(open(paper / "plans.csv")):
        m = out[r["plan"]]
        if rel(m["T"], float(r["measured_median_time_ms"])) > 1e-9 or rel(m["E"], float(r["measured_median_energy_j"])) > 1e-9:
            sys.exit(f"STOP: median of {r['plan']} does not reproduce plans.csv")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", choices=sorted(CAMPAIGNS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"STOP: {a.out} exists (immutable output)")
    c = CAMPAIGNS[a.campaign]
    frozen_path = c["results"] / "freeze" / "frozen_predictions.json"
    fr = json.loads(frozen_path.read_text())
    recorded = (c["results"] / "freeze" / "frozen.sha256").read_text().split()[0]
    if sha(frozen_path) != recorded:
        sys.exit("STOP: frozen_predictions.json does not match its recorded sha256")
    for rel_manifest, digest in fr["inputs_sha256"].items():
        if sha(c["campaign"] / rel_manifest) != digest:
            sys.exit(f"STOP: {rel_manifest} differs from the frozen identity")
    model.DEFAULT_REGION_DEPS = True  # graph backend semantics, as in the freeze
    dag = workloads.cholesky(ROOT / "cost_calibration" / "inputs" / fr["input"])
    plat = {}
    for cal in (False, True):
        p = platforms.platform(fr["platform"], "drain", 15.0)
        if cal:
            p.kind_time_factor = {k: float(v["factor"]) for k, v in fr["calibration"]["kinds"].items() if k in p.curves}
        plat[cal] = p
    ref = fr["reference"]["plan"]
    pl = fr["plans"]
    preds, structure = {}, {}
    for name, info in pl.items():  # frozen (manifest) order: the freeze's min() breaks exact ties by this order
        fam = info["family"]
        csv_path = c["campaign"] / f"plans_{fr['platform'].lower()}_{fam}" / f"{name}.csv"
        run = c["results"] / "materialize" / fam / "runs" / name
        if sha(csv_path) != info["plan_sha256"] or sha(run / "region_edges.csv") != info["structure_sha256"]:
            sys.exit(f"STOP: identity of {name} differs from the freeze")
        preds[name] = {}
        for v, (imp, cal) in VARIANTS.items():
            plan = plan_from_executor_csv(csv_path)
            if imp:
                n_copy, _, mism = import_region_edges(plan, run, publish_mode="none")
                if mism:
                    sys.exit(f"STOP: {name} release mismatches")
                structure[name] = {"copy_order_rows": n_copy, "copy_order_edges_beyond_data": info["copy_order_edges"],
                                   "pool_edges": info.get("pool_edges", 0), "regions": len(plan.regions)}
            r = simulate(plan, dag, plat[cal])
            preds[name][v] = {"time_ms": r.time_ms, "energy_j": r.energy_mj / 1000.0, "switches": r.switches}
        if info.get("pool_edges"):
            sys.exit("STOP: pool edges present; this ablation imports copy-order edges only")
        # reproduction gate: F_cal == frozen, L_raw == generation score
        f, g = preds[name]["F_cal"], preds[name]["L_raw"]
        if rel(f["time_ms"], info["frozen"]["time_ms"]) > 1e-9 or rel(f["energy_j"] * 1000, info["frozen"]["energy_mj"]) > 1e-9:
            sys.exit(f"STOP: F_cal does not reproduce the frozen prediction of {name}")
        if rel(g["time_ms"], info["generation_prediction"]["time_ms"]) > 1e-6 or rel(g["energy_j"] * 1000, info["generation_prediction"]["energy_mj"]) > 1e-6:
            sys.exit(f"STOP: L_raw does not reproduce the generation score of {name}")
    meas = measured(c["paper"])
    if ref not in meas:
        sys.exit("STOP: reference not measured")
    Tref, Eref = meas[ref]["T"], meas[ref]["E"]
    timed = sorted(meas)
    finite = [n for n in timed]  # finite measured pool = every timed plan, reference included

    def strict_blocks(n, s):
        return sum(1 for b, (t, _) in meas[n]["blocks"].items() if t <= (1 + s / 100) * meas[ref]["blocks"][b][0])

    best_strict = {}
    for s in SLACKS:
        dl = (1 + s / 100) * Tref
        ok = [n for n in finite if meas[n]["T"] <= dl]
        best_strict[s] = min(ok, key=lambda n: meas[n]["E"]) if ok else None

    def outcome(n, s):
        if n is None:
            return {"plan": None, "timed": False, "note": "no plan predicted feasible; no fallback implemented"}
        dl = (1 + s / 100) * Tref
        if n not in meas:
            return {"plan": n, "timed": False, "note": "selected plan was not timed in this campaign: measured outcome unknown"}
        T, E = meas[n]["T"], meas[n]["E"]
        st = T <= dl
        b = best_strict[s]
        return {"plan": n, "timed": True, "measured_time_ms": T, "measured_energy_j": E, "hardware_deadline_ms": dl,
                "strict": st, "deadline_margin_pct": 100 * (T / dl - 1), "strict_blocks": f"{strict_blocks(n, s)}/{len(meas[n]['blocks'])}",
                "energy_saving_pct": 100 * (1 - E / Eref) if st else None,
                "energy_change_vs_reference_pct_uncredited": 100 * (1 - E / Eref),
                "pool_regret_pct": (100 * (E / meas[b]["E"] - 1)) if (st and b) else None,
                "best_measured_strict_in_timed_pool": b}

    selections, classification, headroom = [], [], []
    for v in VARIANTS:
        t_ref_hat = preds[ref][v]["time_ms"]
        for s in SLACKS:
            for m in MARGINS_PCT:
                dl_hat = (1 + s / 100) * t_ref_hat
                feas = {n: p[v] for n, p in preds.items() if p[v]["time_ms"] <= dl_hat * (1 - m / 100)}
                pick = min(feas, key=lambda n: feas[n]["energy_j"]) if feas else None  # first in frozen order on exact ties, as freeze_qr.py
                tied = sorted(n for n in feas if pick and feas[n]["energy_j"] == feas[pick]["energy_j"] and n != pick)
                rec = {"variant": v, "slack_pct": s, "margin_pct": m, "predicted_reference_time_ms": t_ref_hat, "predicted_deadline_ms": dl_hat,
                       "n_predicted_feasible": len(feas), "n_predicted_feasible_timed": sum(1 for n in feas if n in meas),
                       "selected": pick, "exact_prediction_ties": tied,
                       "predicted_relative_runtime": (preds[pick][v]["time_ms"] / t_ref_hat) if pick else None,
                       "predicted_energy_vs_reference_pct": (100 * (preds[pick][v]["energy_j"] / preds[ref][v]["energy_j"] - 1)) if pick else None,
                       "relative_time_prediction_error_pct": (100 * ((preds[pick][v]["time_ms"] / t_ref_hat) / (meas[pick]["T"] / Tref) - 1)) if pick in meas else None,
                       "outcome": outcome(pick, s)}
                (selections if m == 0.0 else headroom).append(rec)
                if m == 0.0:
                    for n in timed:
                        pf = preds[n][v]["time_ms"] <= dl_hat
                        ms = meas[n]["T"] <= (1 + s / 100) * Tref
                        classification.append({"variant": v, "slack_pct": s, "plan": n, "predicted_feasible": pf, "measured_strict": ms,
                                               "class": ("true_accept" if pf and ms else "false_accept" if pf else "false_reject" if ms else "true_reject")})
    # disagreements over the whole materialized pool between the primary pair
    disagreements = []
    for s in SLACKS:
        dl = {v: (1 + s / 100) * preds[ref][v]["time_ms"] for v in ("L_cal", "F_cal")}
        for n in sorted(preds):
            f = {v: preds[n][v]["time_ms"] <= dl[v] for v in dl}
            if f["L_cal"] != f["F_cal"]:
                disagreements.append({"slack_pct": s, "plan": n, "timed": n in meas, "L_cal_feasible": f["L_cal"], "F_cal_feasible": f["F_cal"],
                                      "measured_strict": (meas[n]["T"] <= (1 + s / 100) * Tref) if n in meas else None})

    a.out.mkdir(parents=True)
    shutil.copyfile(c["paper"] / "runs.csv", a.out / "runs.csv")
    with open(a.out / "plans.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["plan", "family", "policy", "timed", "is_reference", "plan_sha256", "structure_sha256", "copy_order_edges_beyond_data", "regions"]
                   + [f"{v}_{q}" for v in VARIANTS for q in ("time_ms", "energy_j", "rel_runtime")]
                   + ["measured_median_time_ms", "measured_median_energy_j", "measured_rel_runtime"]
                   + [f"{v}_relative_time_prediction_error_pct" for v in VARIANTS])
        for n in sorted(preds):
            row = [n, pl[n]["family"], pl[n]["policy"], n in meas, n == ref, pl[n]["plan_sha256"], pl[n]["structure_sha256"],
                   pl[n]["copy_order_edges"], pl[n]["regions"]]
            for v in VARIANTS:
                row += [repr(preds[n][v]["time_ms"]), repr(preds[n][v]["energy_j"]), repr(preds[n][v]["time_ms"] / preds[ref][v]["time_ms"])]
            if n in meas:
                row += [repr(meas[n]["T"]), repr(meas[n]["E"]), repr(meas[n]["T"] / Tref)]
                row += [repr(100 * ((preds[n][v]["time_ms"] / preds[ref][v]["time_ms"]) / (meas[n]["T"] / Tref) - 1)) for v in VARIANTS]
            else:
                row += ["", "", ""] + [""] * len(VARIANTS)
            w.writerow(row)
    with open(a.out / "roles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "slack_pct", "selected", "predicted_relative_runtime", "predicted_energy_vs_reference_pct", "timed", "strict",
                    "strict_blocks", "measured_time_ms", "hardware_deadline_ms", "deadline_margin_pct", "energy_saving_pct", "pool_regret_pct",
                    "best_measured_strict_in_timed_pool", "relative_time_prediction_error_pct", "note"])
        for r in selections:
            o = r["outcome"]
            w.writerow([r["variant"], r["slack_pct"], r["selected"], r["predicted_relative_runtime"], r["predicted_energy_vs_reference_pct"], o["timed"],
                        o.get("strict"), o.get("strict_blocks"), o.get("measured_time_ms"), o.get("hardware_deadline_ms"), o.get("deadline_margin_pct"),
                        o.get("energy_saving_pct"), o.get("pool_regret_pct"), o.get("best_measured_strict_in_timed_pool"),
                        r["relative_time_prediction_error_pct"], o.get("note", "")])
    (a.out / "reference.json").write_text(json.dumps({
        "plan": ref, "plan_sha256": pl[ref]["plan_sha256"], "measured_median_time_ms": Tref, "measured_median_energy_j": Eref,
        "predicted_by_variant": preds[ref], "hardware_deadline_rule": "(1 + s/100) x median measured T(reference) over the same 5 blocks; strict iff median T <= deadline",
        "predicted_deadline_rule": "(1 + s/100) x T_hat(reference) re-scored under the SAME variant; predicted and measured deadlines never mixed in selection",
        "reference_eligible": True}, indent=1) + "\n")
    doc = {
        "stage": "retrospective_analysis",
        "label": "offline ablation against existing measurements; not a new prospective result",
        "campaign": a.campaign, "job": c["job"], "platform": fr["platform"], "factorization": fr["factorization"], "input": fr["input"],
        "frozen_predictions": {"path": str(frozen_path.relative_to(ROOT)), "sha256": recorded},
        "binary_sha256": fr["binary_sha256"], "calibration": fr["calibration"],
        "simulator_sources_sha256": {p.name: sha(p) for p in sorted(SIM.glob("*.py")) if p.name in ("model.py", "simulator.py", "platforms.py", "workloads.py", "executor_structure.py")},
        "analysis_script_sha256": sha(Path(__file__)),
        "reproduction_gate": "F_cal reproduces every frozen prediction (rel 1e-9) and L_raw every generation score (rel 1e-6): PASS",
        "variants": {v: {"imports_executor_copy_order_edges": i, "calibrated": cal} for v, (i, cal) in VARIANTS.items()},
        "copy_sources": "not part of the feedback in this simulator: it charges every cross-GPU input from the producer's GPU and the A100/L40S transfer models price all pairs equally; the executor's actual copy sources would change no cost here (see region_scheduler_sim/copy_source_check.py)",
        "selection_rule": "per variant and slack: reference re-scored under the variant; feasible iff T_hat <= (1+s) T_ref_hat; reference eligible; lowest predicted energy; exact ties go to the first plan in frozen-manifest order (as freeze_qr.py); no fallback",
        "materialized_pool": sorted(preds), "timed_pool": timed, "structure": structure,
        "selections": selections, "pool_disagreements_L_cal_vs_F_cal": disagreements, "timed_classification": classification,
        "headroom_secondary_retrospective": headroom,
        "best_measured_strict_in_timed_pool": best_strict,
    }
    (a.out / "selection_records.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
