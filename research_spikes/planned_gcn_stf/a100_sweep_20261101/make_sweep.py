#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""A100 large-GCN uniform sweep + 1140 MHz verification (PROTOCOL_NEXT_ROUND_20261101 §3): plan set and freeze.

Plans (7 physical): default_k4 (unlocked reference, the file of plans_large/a100), heft_k4_uniform_<f> for
f in {1410, 1275, 1140, 1005, 870} = the frozen batch-EFT placement of plans_large/a100/heft_k4_uniform_s5.csv with every
task's frequency_mhz set to f (identical placement, order, slots; the 1275 and 1005 files equal the measured
heft_k4_uniform_s5 / _s10 of 2241704 except for the comment lines), and heft_k4_fmax as the locked-max control (its file
from plans_large/a100). Predictions: the final calibrated model of a100_campaign_20261028 (calibrated_selection.json
'landscape' per clock: operator curves + init term interpolated linearly in clock between the measured spans at
1410/1275/1005 and clamped outside, + pull term); the reference prediction is the landscape's unlocked entry.
Roles: selected_s10 = heft_k4_uniform_1140 (the calibrated 10 % pick of the retrospective audit, now frozen BEFORE timing);
selected_s5 = heft_k4_uniform_1275 and selected_s15 = heft_k4_uniform_1005 are the same picks as before, re-frozen for
this job's reference. Hardware deadlines come from THIS job's default_k4 blocks. Refuses to overwrite.
  usage: python3 make_sweep.py --binary-sha <sha256 of build-g5k/planned_gcn_stf>
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GCN = HERE.parent
SRC = GCN / "plans_large" / "a100"
CAL = GCN / "a100_campaign_20261028" / "calibrated_selection" / "calibrated_selection.json"
CLOCKS = [1410, 1275, 1140, 1005, 870]
ROLES = {5.0: 1275, 10.0: 1140, 15.0: 1005}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rewrite_uniform(src, dst, f, name):
    lines = Path(src).read_text().splitlines()
    comments = [l for l in lines if l.startswith("#")]
    body = [l for l in lines if not l.startswith("#")]
    rows = list(csv.DictReader(body))
    for r in rows:
        r["frequency_mhz"] = str(f)
    with open(dst, "w", newline="") as fh:
        fh.write(f"# plan={name} policy=heft+uniform platform=A100 workload=gcn k=4 uniform={f} sweep_20261101 (placement/order/slots = plans_large/a100/heft_k4_uniform_s5)\n")
        fh.write("# CPU-preparation/sweep/not-GPU-verified\n")
        for c in comments:
            if c.startswith("# rows=") or c.startswith("# REQUIRED") or "nnz_per_row" in c:
                fh.write(c + "\n")
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary-sha", required=True)
    ap.add_argument("--blocks", type=int, default=5)
    a = ap.parse_args()
    plans_dir = HERE / "plans"
    if plans_dir.exists() or (HERE / "frozen_predictions.json").exists():
        sys.exit("plans/ or frozen_predictions.json exist: immutable")
    cal = json.loads(CAL.read_text())
    land = cal["landscape"]
    plans_dir.mkdir()
    manifest, plans = [], {}
    # reference and locked-max control: the measured files of 2241704, byte-identical
    for name, pol in (("default_k4", "default"), ("heft_k4_fmax", "heft_fmax")):
        shutil.copy(SRC / f"{name}.csv", plans_dir / f"{name}.csv")
        entry = land["0"] if name == "default_k4" else land["1410"]
        plans[name] = {"policy": pol, "k": 4, "clocks": "unlocked x4" if name == "default_k4" else "1410 x4", "plan_sha256": sha(plans_dir / f"{name}.csv"),
                       "frozen": {"time_ms": entry["time_ms"], "energy_mj": entry["energy_mj"]}, "source_file": f"plans_large/a100/{name}.csv"}
        manifest.append({"plan": name, "policy": pol, "k": 4, "clock_mhz": "" if name == "default_k4" else 1410, "pred_time_ms": round(entry["time_ms"], 1), "pred_energy_mj": round(entry["energy_mj"]), "file": f"{name}.csv"})
    for f in CLOCKS:
        name = f"heft_k4_uniform_{f}"
        rewrite_uniform(SRC / "heft_k4_uniform_s5.csv", plans_dir / f"{name}.csv", f, name)
        entry = land[str(f)]
        plans[name] = {"policy": "heft+uniform", "k": 4, "clocks": f"{f} x4", "plan_sha256": sha(plans_dir / f"{name}.csv"),
                       "frozen": {"time_ms": entry["time_ms"], "energy_mj": entry["energy_mj"]}, "init_time_ms": entry["init_time_ms"],
                       "same_replay_as_2241704": {1275: "heft_k4_uniform_s5", 1005: "heft_k4_uniform_s10"}.get(f)}
        manifest.append({"plan": name, "policy": "heft+uniform", "k": 4, "clock_mhz": f, "pred_time_ms": round(entry["time_ms"], 1), "pred_energy_mj": round(entry["energy_mj"]), "file": f"{name}.csv"})
    with open(plans_dir / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0]), lineterminator="\n"); w.writeheader(); w.writerows(manifest)
    # preparation.json: gcn_run_contract verifies the manifest and every plan file against the identities recorded here
    # (2242984 failed in seconds because the source file's identities were copied unchanged); rewrite them for this set
    prep = json.loads((SRC / "preparation.json").read_text())
    template = {e["name"]: e for e in prep["plans"]}
    prep["manifest"] = {"path": "manifest.csv", "sha256": sha(plans_dir / "manifest.csv")}
    new_plans = []
    for m in manifest:
        name = m["plan"]
        base = template.get(name) or template["heft_k4_uniform_s5"]
        new_plans.append({"name": name, "file": {"path": m["file"], "sha256": sha(plans_dir / m["file"])}, "k": 4, "policy": m["policy"],
                          "slack_pct": None, "prediction": {"time_ms": plans[name]["frozen"]["time_ms"], "energy_mj": plans[name]["frozen"]["energy_mj"], "switches": 0},
                          "audit": {**base.get("audit", {}), "sweep_note": "placement/order/slots of plans_large/a100/heft_k4_uniform_s5; clocks rewritten; prediction = calibrated landscape"}})
    prep["plans"] = new_plans
    prep["status"] = "sweep_20261101: identities regenerated for this plan set; predictions = final calibrated landscape"
    (plans_dir / "preparation.json").write_text(json.dumps(prep, indent=1) + "\n")
    t_ref = plans["default_k4"]["frozen"]["time_ms"]
    roles = []
    for s, f in ROLES.items():
        p = f"heft_k4_uniform_{f}"
        dl = (1 + s / 100) * t_ref
        roles.append({"role": f"selected_s{s:g}", "plan": p, "slack_pct": s, "predicted_deadline_ms": dl, "predicted_feasible": plans[p]["frozen"]["time_ms"] <= dl,
                      "predicted_margin": (dl - plans[p]["frozen"]["time_ms"]) / dl, "predicted_energy_vs_reference_pct": 100 * (plans[p]["frozen"]["energy_mj"] / plans["default_k4"]["frozen"]["energy_mj"] - 1),
                      "basis": "calibrated_selection final pick (a100_campaign_20261028), frozen before this job's timing"})
    doc = {"status": "FROZEN before timing; predictions = final calibrated landscape of a100_campaign_20261028 (operator curves + init/pull terms; init interpolated linearly in clock between 1410/1275/1005, clamped outside)",
           "platform": "A100", "binary_sha256_prefix": a.binary_sha[:16], "binary_sha256": a.binary_sha, "calibration": cal["calibration"], "calibration_source": cal["calibration_source"],
           "reference": {"plan": "default_k4", "frozen_time_ms": t_ref, "hardware_deadline_rule": "T(plan) <= (1 + s/100) x median measured T(default_k4) over the same blocks of THIS job"},
           "timing": {"blocks": a.blocks, "per_block": "one gcn_run_contract invocation per block, CHECKSUM=0, GCN_TRACE unset, GCN_SHARED_HOME=gpu, GCN_ORDER_SEED=block, 1 warm-up + 1 measured replay per plan",
                      "sweep": "all 7 plans timed in every block: measured uniform frontier = min measured energy over locked clocks meeting the deadline", "tolerance": "1 % reported separately, never as feasibility"},
           "plans": plans, "roles": roles, "controls": ["default_k4", "heft_k4_fmax"], "shared_home": "gpu",
           "inputs_sha256": {"calibrated_selection.json": sha(CAL), "plans_large/a100/heft_k4_uniform_s5.csv": sha(SRC / "heft_k4_uniform_s5.csv"), "manifest.csv": sha(plans_dir / "manifest.csv")}}
    out = HERE / "frozen_predictions.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    (HERE / "frozen.sha256").write_text(f"{sha(out)}  frozen_predictions.json\n")
    for n, v in plans.items():
        print(f"  {n:22s} {v['clocks']:12s} frozen {v['frozen']['time_ms']:8.1f} ms {v['frozen']['energy_mj'] / 1000:8.1f} J")
    for r in roles:
        print(f"  {r['role']:12s} -> {r['plan']} deadline {r['predicted_deadline_ms']:.1f} feasible={r['predicted_feasible']} margin {100 * r['predicted_margin']:.2f} % E {r['predicted_energy_vs_reference_pct']:+.1f} %")
    print(f"frozen: {out} {sha(out)[:16]}")


if __name__ == "__main__":
    main()
