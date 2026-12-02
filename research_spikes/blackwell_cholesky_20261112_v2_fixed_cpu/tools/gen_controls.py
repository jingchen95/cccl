#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Same-cut clock controls (v2, Codex review of v1: family + k is not the same placement / order / cut; the HEFT island has
768 regions, HEFT f_max / uniform 762). Runs inside the job after the calibration and before materialization:
for every distinct cut (campaign.cut_fingerprint: task -> region and GPU, hence lanes and per-GPU order) of an admitted k=2
candidate of the heft and own families (default plans excluded), it writes plans that copy that plan file and change ONLY
the frequency column:
  f_max on the cut; per budget s, the model-selected uniform clock (lowest calibrated energy among the 10 declared grid
  clocks with predicted T <= (1 + s/100) T_ref) and the per-GPU static clocks (policies.search_static's coordinate descent
  from that uniform clock, same grid).
The island's mean-clock control stays the generator's dpmean plan (same cut, checked by the freeze). Scoring: shared
simulator, calibrated kind factors, the plan's region dependencies without executor copy-order edges (those exist only after
materialization; the freeze re-scores every plan with its own edges). Controls identical to an admitted plan are not written
(the freeze finds them in the pool by fingerprint); the record lists them. No new grid, shape or knob.
Checks first: entry snapshot, calibration receipt recomputation, generation records.
  usage: gen_controls.py --campaign ADMITTED_DIR --calibration calibration.json --snapshot snapshot.json --out DIR [--allow-synthetic]
DIR receives plans_blackwell_ctl/ (manifest.csv, plan CSVs, workload.txt, generation_record.json)."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_chol  # noqa: E402
import campaign  # noqa: E402
import model  # noqa: E402
import snapshot  # noqa: E402
import workloads  # noqa: E402
from executor_structure import plan_from_executor_csv  # noqa: E402
from simulator import simulate  # noqa: E402

FIELDS = ["plan", "alias", "policy", "k", "slack_pct", "pred_time_ms", "pred_energy_mj", "pred_switches", "regions", "published",
          "splits", "deadline_ms", "file", "cut_fingerprint", "cut_of"]


def with_clocks(rows, clocks_by_gpu):
    return [dict(r, frequency_mhz=str(clocks_by_gpu[int(r["gpu"])])) for r in rows]


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task_id", "symbol", "region_id", "gpu", "frequency_mhz"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-synthetic", action="store_true")
    a = ap.parse_args()
    out = a.out / f"plans_{campaign.PLATFORM.lower()}_{campaign.CONTROL_FAMILY}"
    if out.exists():
        sys.exit(f"STOP: {out} exists")
    started = time.perf_counter()
    p = campaign.platform()
    problems = snapshot.check(a.snapshot, a.allow_synthetic)
    snap = json.loads(a.snapshot.read_text()) if a.snapshot.exists() else {}
    cal, more = calibrate_chol.verify_receipt(a.calibration, snap, p, a.allow_synthetic)
    problems += more
    if problems:
        print("\n".join(f"   {x}" for x in problems[:40]))
        sys.exit(f"STOP: controls not generated -- {len(problems)} problems")
    p.kind_time_factor = {k: float(v["factor"]) for k, v in cal["kinds"].items()}
    model.DEFAULT_REGION_DEPS = True
    dag = workloads.cholesky(campaign.SPIKES / "cost_calibration" / "inputs" / campaign.INPUT)
    calls = [0]

    def score(rows):
        tmp = out.parent / ".score.csv"
        write_rows(tmp, rows)
        calls[0] += 1
        res = simulate(plan_from_executor_csv(tmp), dag, p)
        tmp.unlink()
        return res

    heft_dir = a.campaign / f"plans_{campaign.PLATFORM.lower()}_heft"
    t_ref = simulate(plan_from_executor_csv(heft_dir / f"{campaign.REFERENCE}.csv"), dag, p).time_ms
    existing, cuts = {}, {}
    for fam in campaign.FAMILIES:
        d = a.campaign / f"plans_{campaign.PLATFORM.lower()}_{fam}"
        for m in csv.DictReader(open(d / "manifest.csv")):
            if not m["file"]:
                continue
            existing[campaign.sha(d / m["file"])] = f"{fam}/{m['plan']}"
            if int(m["k"]) == 2 and m["policy"] != "default":
                cuts.setdefault(campaign.cut_fingerprint(d / m["file"]), (fam, m["plan"], d / m["file"]))
    a.out.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    manifest, controls, written = [], [], {}
    for fp, (fam, base, path) in sorted(cuts.items(), key=lambda kv: kv[1][1]):
        rows = list(csv.DictReader(open(path)))
        gpus = sorted({int(r["gpu"]) for r in rows})
        wanted = [("fmax", None, {g: campaign.F_MAX for g in gpus})]
        for s_ in campaign.SLACKS:
            dl = (1 + s_ / 100) * t_ref
            uni = None
            for f in campaign.GRID:
                res = score(with_clocks(rows, {g: f for g in gpus}))
                if res.time_ms <= dl and (uni is None or res.energy_mj < uni[1].energy_mj):
                    uni = (f, res)
            if uni is None:
                controls.append({"cut_of": base, "kind": "uniform", "slack_pct": s_, "note": "no grid clock predicted feasible on this cut"})
                continue
            wanted.append(("uniform", s_, {g: uni[0] for g in gpus}))
            clocks, best = {g: uni[0] for g in gpus}, uni[1]
            improved = True
            while improved:  # policies.search_static's coordinate descent, on this cut
                improved = False
                for g in gpus:
                    for f in campaign.GRID:
                        if f == clocks[g]:
                            continue
                        trial = {**clocks, g: f}
                        r = score(with_clocks(rows, trial))
                        if r.time_ms <= dl and r.energy_mj < best.energy_mj - 1e-6:
                            clocks, best, improved = trial, r, True
            wanted.append(("static", s_, clocks))
        for kind, s_, clocks in wanted:
            new_rows = with_clocks(rows, clocks)
            name = f"ctl_{base}_{kind}" + (f"_s{s_:g}" if s_ is not None else "")
            tmp = out / f"{name}.csv"
            write_rows(tmp, new_rows)
            h = campaign.sha(tmp)
            entry = {"plan": name, "cut_of": base, "cut_fingerprint": fp, "kind": kind, "slack_pct": s_, "clocks_mhz": {str(g): c for g, c in clocks.items()}}
            if campaign.cut_fingerprint(tmp) != fp:
                sys.exit(f"STOP: {name} changed the cut")  # cannot happen when only the clock column is rewritten
            if h in existing or h in written:
                tmp.unlink()
                entry["same_as"] = existing.get(h) or f"{campaign.CONTROL_FAMILY}/{written[h]}"
                controls.append(entry)
                continue
            written[h] = name
            res = score(new_rows)
            controls.append(entry)
            manifest.append({"plan": name, "alias": "", "policy": f"{campaign.CONTROL_FAMILY}+{kind}", "k": len(gpus), "slack_pct": "" if s_ is None else s_,
                             "pred_time_ms": round(res.time_ms, 2), "pred_energy_mj": round(res.energy_mj), "pred_switches": res.switches,
                             "regions": len({r["region_id"] for r in rows}), "published": 0, "splits": "",
                             "deadline_ms": "" if s_ is None else round((1 + s_ / 100) * t_ref, 2), "file": f"{name}.csv",
                             "cut_fingerprint": fp, "cut_of": base})
    with (out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(manifest)
    (out / "workload.txt").write_text((heft_dir / "workload.txt").read_text())
    rec = {"status": "SYNTHETIC self-test controls" if str(cal.get("status", "")).startswith("SYNTHETIC") else "GENERATED after calibration, before materialization",
           "family": campaign.CONTROL_FAMILY, "rule": "per distinct k=2 non-default cut: f_max, per budget model-selected uniform and per-GPU static clocks; only the frequency column changes",
           "reference": {"plan": campaign.REFERENCE, "calibrated_predicted_time_ms": t_ref}, "grid": list(campaign.GRID),
           "cuts": {fp: {"family": fam, "base_plan": base} for fp, (fam, base, _) in cuts.items()}, "controls": controls,
           "search_cost": {"simulate_calls": calls[0], "wall_seconds": round(time.perf_counter() - started, 2)},
           "calibration_sha256": campaign.sha(a.calibration), "snapshot_sha256": campaign.sha(a.snapshot),
           "plans_sha256": {f.name: campaign.sha(f) for f in sorted(out.glob("*.csv"))}, **campaign.tree_identity(p),
           "generator_sha256": campaign.sha(__file__), "campaign_sha256": campaign.sha(campaign.__file__), "identity": campaign.identity(),
           "record_version": campaign.VERSION}
    campaign.dump(out / "generation_record.json", rec)
    print(f"{len(cuts)} cuts, {len(manifest)} new control plans ({sum(1 for c in controls if c.get('same_as'))} equal to existing plans), "
          f"{calls[0]} simulations -> {out}")
    for c in controls:
        print(f"  cut of {c['cut_of']:22s} {c['kind']:8s} s={c.get('slack_pct') if c.get('slack_pct') is not None else '-':>4} "
              f"{c.get('clocks_mhz', c.get('note'))} {('= ' + c['same_as']) if c.get('same_as') else c.get('plan', '')}")


if __name__ == "__main__":
    main()
