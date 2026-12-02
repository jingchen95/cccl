#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Candidate pool for the A100 QR 'uniform sweep + island controls' job (PROTOCOL_NEXT_ROUND_20261101 §3), written as a
plan directory in the generator's format so that run_qr_g5k.sh / freeze_qr.py / analyze_qr.py run unchanged:
  - HEFT k=4 placement (the same placement, task order and merged cut as plans_a100_heft's uniform plans) at the uniform
    clocks {1410, 1335, 1275, 1260, 1200, 1140, 1005} -> heft_k4_uniform_<f>;
  - the island plans dp_s5 / dp_s10 / dp_s15 and their mean-clock controls dpmean_s5 / dpmean_s10 / dpmean_s15, copied
    byte-for-byte from plans_a100_heft (so their CSV shas equal the 2242607 materialisation);
  - one model-optimised per-GPU static vector at the 10 % deadline on the same placement/cut (heft_k4_static_s10),
    kept only if its CSV differs from every uniform plan.
Deduplication is by CSV sha: a plan whose CSV equals an earlier one becomes an alias row. Predictions in the manifest are
the generation scores (same scoring path as make_g2_cholesky_plans: graph backend, region deps, A100 drain); the freeze
re-scores with each plan's own structure and the singleton calibration. One pool serves the three deadlines.
  usage: python3 make_qr_sweep_pool.py [--out plans_a100_heft_sweep]   (refuses to overwrite)
"""
import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "region_scheduler_sim"
sys.path.insert(0, str(SIM))
import model  # noqa: E402
import platforms  # noqa: E402
import policies  # noqa: E402
import workloads  # noqa: E402
from simulator import simulate  # noqa: E402
from make_g2_cholesky_plans import write_executor_plan as write_plan  # noqa: E402

UNIFORM = [1410, 1335, 1275, 1260, 1200, 1140, 1005]
COPIED = ["heft_k4_dp_s5", "heft_k4_dp_s10", "heft_k4_dp_s15", "heft_k4_dpmean_s5", "heft_k4_dpmean_s10", "heft_k4_dpmean_s15"]
SRC = HERE / "plans_a100_heft"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "plans_a100_heft_sweep")
    ap.add_argument("--input", default="qr_12x12_tile4096")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: immutable, choose another name")
    model.DEFAULT_REGION_DEPS = True
    p = platforms.platform("A100", "drain", 15.0)
    dag = workloads.cholesky(HERE.parent / "cost_calibration" / "inputs" / a.input)
    k = 4
    gpu_of, orders, _, gorder = policies.heft(dag, k, p)
    a.out.mkdir(parents=True)
    rows, seen = [], {}
    def add(name, policy, slack, plan):
        res = simulate(plan, dag, p)
        path = a.out / f"{name}.csv"
        write_plan(path, plan, dag, comments=[f"plan={name} policy={policy} platform=A100 k={k} sweep_pool_20261101 slack={'' if slack is None else slack}",
                                              "CPU-preparation/sweep-pool/not-frozen/not-GPU-verified"])
        s = sha(path)
        alias = seen.get(s, "")
        if alias:
            path.unlink()
        else:
            seen[s] = name
        rows.append({"plan": alias or name, "alias": name if alias else "", "policy": policy, "k": k, "slack_pct": "" if slack is None else slack,
                     "pred_time_ms": round(res.time_ms, 2), "pred_energy_mj": round(res.energy_mj), "pred_switches": res.switches, "regions": len(plan.regions),
                     "published": 0, "splits": "", "deadline_ms": "", "file": "" if alias else path.name})
        print(f"  {name:26s} T {res.time_ms:8.1f} E {res.energy_mj / 1000:7.1f} J regions {len(plan.regions)}" + (f"  (alias of {alias})" if alias else ""))
    for f in UNIFORM:
        add(f"heft_k4_uniform_{f}", "heft+uniform", None, policies.plan_with_clocks(f"heft_k4_uniform_{f}", dag, k, gpu_of, orders, [f] * k, gorder))
    # per-GPU static control at the 10 % deadline: coordinate descent from the model-selected uniform point, same placement/cut
    ref = simulate(policies.plan_with_clocks("ref", dag, k, gpu_of, orders, [p.f_max] * k, gorder), dag, p).time_ms
    deadline = 1.10 * ref
    uni, _ = policies.search_uniform(dag, k, p, gpu_of, orders, deadline, global_order=gorder)
    if uni:
        f0 = uni[0].regions[uni[0].orders[0][0]].mhz
        stat = policies.search_static(dag, k, p, gpu_of, orders, deadline, [f0] * k, global_order=gorder)
        if stat:
            add("heft_k4_static_s10", "heft+static", 10.0, stat[0])
    for name in COPIED:  # byte-identical copies: the shas must equal the 2242607 materialisation
        src = SRC / f"{name}.csv"
        shutil.copy(src, a.out / f"{name}.csv")
        m = {r["plan"]: r for r in csv.DictReader(open(SRC / "manifest.csv"))}[name]
        rows.append({**m, "file": f"{name}.csv"})
        print(f"  {name:26s} copied (sha {sha(src)[:12]}) gen T {m['pred_time_ms']} E {float(m['pred_energy_mj']) / 1000:.1f} J")
    with (a.out / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    shutil.copy(SRC / "workload.txt", a.out / "workload.txt")
    print(f"{sum(1 for r in rows if r['file'])} physical plans, {sum(1 for r in rows if r['alias'])} aliases -> {a.out} (reference heft_k4_uniform_1410 == heft_k4_fmax by construction: T {ref:.1f} ms)")


if __name__ == "__main__":
    main()
