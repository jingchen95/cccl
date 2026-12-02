#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Structure-aware freeze of a tiled-QR (or Cholesky) candidate campaign after its materialization, BEFORE any timing.

For every distinct plan of every family directory: the materialization run must exist, be absent from failures.txt, and its
summary.txt must carry the declared execution identity (status PASS, mode verification, the factorization, transport
DIRECT_P2P_SRC_STREAM, inline capture, publish none, device input, 1 warm-up + 2 measured replays, verification_failures 0);
every verification_*.txt must be PASS with backward_error below its threshold; raw_runs.csv must hold exactly the 3 rows. The
plan's own copy-order structure (region_edges.csv) is imported and the plan re-scored with the simulator (graph-backend
semantics), which gives the frozen prediction; the reference is the campaign-wide reference plan (heft_k{kmax}_fmax, the
generation's r*); deadlines D_s = (1 + s/100) x T_ref(frozen) are declared strict (1 % tolerance is a separate reporting
rule). Roles = the generation's slack picks (manifest rows with a slack, aliases kept). Refuses to overwrite.
  usage: freeze_qr.py --campaign DIR --materialize DIR --platform A100 --input qr_12x12_tile4096 --families heft ownc ownc1
                      [--factorization qr] [--binary-sha PREFIX] [--blocks 5] [--out DIR]
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "region_scheduler_sim"
sys.path.insert(0, str(SIM))
import model  # noqa: E402
import platforms  # noqa: E402
import workloads  # noqa: E402
from executor_structure import import_region_edges, plan_from_executor_csv  # noqa: E402
from simulator import simulate  # noqa: E402

EXPECTED_SUMMARY = {"status": "PASS", "mode": "verification", "transport": "DIRECT_P2P_SRC_STREAM", "switch_mode": "drain", "publish_mode": "none",
                    "task_capture": "inline", "input_residency": "device", "warmup_iterations": "1", "measured_iterations": "2", "verification_failures": "0",
                    "skipped_tasks": ""}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kv(path):
    return dict(l.rstrip("\n").split("=", 1) for l in open(path) if "=" in l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--materialize", type=Path, required=True, help="materialization top: <family>/runs/<plan>/ and <family>/environment.txt")
    ap.add_argument("--platform", required=True)
    ap.add_argument("--input", required=True, help="cost_calibration/inputs/<name>")
    ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--factorization", default="qr")
    ap.add_argument("--binary-sha", default="", help="required sha256 prefix of the materialization binary (empty = any, recorded)")
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--reference", default=None, help="reference plan name (default heft_k<kmax>_fmax)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--calibration", type=Path, default=None, help="calibration.json from calibrate_qr.py: per-kind time factors applied to the curves before scoring")
    ap.add_argument("--slacks", type=float, nargs="+", default=[5.0, 10.0, 15.0])
    ap.add_argument("--time-all", action="store_true", help="timing set = every materialized plan (sweep campaigns: the measured uniform frontier needs all grid points), not only the selections + controls")
    a = ap.parse_args()
    out = a.out or (a.campaign / f"freeze_{a.materialize.name}")
    if (out / "frozen_predictions.json").exists():
        sys.exit("frozen predictions exist: immutable")
    model.DEFAULT_REGION_DEPS = True
    p = platforms.platform(a.platform, "drain", 15.0)
    calibration = json.loads(a.calibration.read_text()) if a.calibration else None
    if calibration:
        p.kind_time_factor = {k: float(v["factor"]) for k, v in calibration["kinds"].items() if k in p.curves}
    dag = workloads.cholesky(HERE.parent / "cost_calibration" / "inputs" / a.input)
    problems, plans, roles, binaries = [], {}, [], set()
    for fam in a.families:
        pdir, mdir = a.campaign / f"plans_{a.platform.lower()}_{fam}", a.materialize / fam
        env = kv(mdir / "environment.txt") if (mdir / "environment.txt").exists() else {}
        binaries.add(env.get("binary_sha256", "missing"))
        if a.binary_sha and not str(env.get("binary_sha256", "")).startswith(a.binary_sha):
            problems.append(f"{fam}: materialization binary {env.get('binary_sha256')}")
        failed = set()
        if (mdir / "runs" / "failures.txt").exists():
            failed = {l.split()[1].rstrip(":") for l in open(mdir / "runs" / "failures.txt") if l.startswith("FAILED")}
        for m in csv.DictReader(open(pdir / "manifest.csv")):
            if m["slack_pct"]:
                roles.append({"role": m["alias"] or m["plan"], "plan": m["plan"], "family": fam, "policy": m["policy"], "slack_pct": float(m["slack_pct"])})
            if not m["file"]:
                continue
            name = m["plan"]
            if name in plans:
                continue  # default_k* appear in every family: one materialization suffices (first family wins)
            run = mdir / "runs" / name
            csv_path = pdir / m["file"]
            if name in failed or not (run / "summary.txt").exists():
                problems.append(f"{fam}/{name}: failed or not materialized"); continue
            s = kv(run / "summary.txt")
            exp = dict(EXPECTED_SUMMARY, factorization=a.factorization)
            problems += [f"{fam}/{name}: summary {k}={s.get(k)!r} (expected {v!r})" for k, v in exp.items() if s.get(k) != v]
            used = mdir / "plans" / m["file"]
            if used.exists() and sha(used) != sha(csv_path):
                problems.append(f"{fam}/{name}: the plan file the runner used differs from the campaign's plan")
            vers = sorted(run.glob("verification_*.txt"))
            if len(vers) != 3:
                problems.append(f"{fam}/{name}: {len(vers)} verification records (expected 3)")
            for v in vers:
                r = kv(v)
                if float(r.get("backward_error", "inf")) > float(r.get("threshold", "0")):
                    problems.append(f"{fam}/{name}: {v.name} backward error above threshold")
            rows = list(csv.DictReader(open(run / "raw_runs.csv"))) if (run / "raw_runs.csv").exists() else []
            if len(rows) != 3 or any(r["batch_repetitions"] != "1" for r in rows):
                problems.append(f"{fam}/{name}: raw_runs rows {len(rows)}")
            plan = plan_from_executor_csv(csv_path)
            n_copy, n_pub, mism = import_region_edges(plan, run, publish_mode="none")
            if mism:
                problems.append(f"{fam}/{name}: {len(mism)} release mismatches in region_edges")
            # structure consistency as in joint_finalists/freeze_predictions.py: region_edges.csv marks every edge of the
            # copy-order set (also data edges); summary.copy_order_edges counts only the edges added beyond the data edges
            region_of = {t: r.id for r in plan.regions for t in r.tasks}
            data = {(region_of[q], region_of[t.id]) for t in dag.tasks for q in dag.preds[t.id] if region_of[q] != region_of[t.id]}
            erows = list(csv.DictReader(open(run / "region_edges.csv")))
            edges = {(int(r["from_region"]), int(r["to_region"])) for r in erows}
            marked = {(int(r["from_region"]), int(r["to_region"])) for r in erows if r["copy_order"] == "1"}
            if len(erows) != len(edges) or len(erows) != int(s.get("region_edges", -1)):
                problems.append(f"{fam}/{name}: {len(erows)} edge rows ({len(edges)} distinct) vs summary region_edges={s.get('region_edges')}")
            # pooled QR workspaces/scratches (executor --qr-pool-slots) add ordering edges between tasks of the SAME GPU that
            # share a pool slot; they are real completion dependencies between regions and are imported like copy-order
            # edges, but only same-GPU edges are accepted as pool edges
            gpu_of_region = {r.id: r.gpu for r in plan.regions}
            pool = {e for e in edges - data - marked if gpu_of_region.get(e[0]) == gpu_of_region.get(e[1])}
            if edges != data | marked | pool:
                problems.append(f"{fam}/{name}: edges are not data + copy-order + same-GPU pool edges ({len(edges - data - marked - pool)} unexplained, {len(data - edges)} data edges missing)")
            if len(marked - data) != int(s.get("copy_order_edges", -1)):
                problems.append(f"{fam}/{name}: {len(marked - data)} copy-order edges beyond the data edges vs summary copy_order_edges={s.get('copy_order_edges')}")
            for a_, b_ in pool:
                plan.extra_region_preds.setdefault(b_, [])
                if a_ not in plan.extra_region_preds[b_]:
                    plan.extra_region_preds[b_].append(a_)
            n_copy = len(marked - data)
            n_pool = len(pool)
            res = simulate(plan, dag, p)
            plans[name] = {"family": fam, "policy": m["policy"], "k": int(m["k"]), "slack_pct": float(m["slack_pct"]) if m["slack_pct"] else None,
                           "plan_sha256": sha(csv_path), "structure_sha256": sha(run / "region_edges.csv"), "regions": len(plan.regions), "copy_order_edges": n_copy, "pool_edges": n_pool,
                           "qr_buffers": s.get("qr_buffers"), "qr_buffer_sets": s.get("qr_buffer_sets"),
                           "generation_prediction": {"time_ms": float(m["pred_time_ms"]), "energy_mj": float(m["pred_energy_mj"])},
                           "frozen": {"time_ms": res.time_ms, "energy_mj": res.energy_mj, "switches": res.switches},
                           "materialized_verification_ms": [float(r["makespan_ms"]) for r in rows]}
    if len(binaries) != 1:
        problems.append(f"binary not unique across families: {binaries}")
    for x in problems[:60]:
        print("  ", x)
    if problems:
        sys.exit(f"STOP: not frozen -- {len(problems)} problems")
    kmax = max(v["k"] for v in plans.values())
    ref = a.reference or f"heft_k{kmax}_fmax"
    if ref not in plans:
        sys.exit(f"STOP: reference plan {ref} not in the materialized set")
    t_ref = plans[ref]["frozen"]["time_ms"]
    generation_roles = []
    for r in roles:
        r["predicted_deadline_ms"] = (1 + r["slack_pct"] / 100) * t_ref
        r["predicted_feasible"] = plans[r["plan"]]["frozen"]["time_ms"] <= r["predicted_deadline_ms"]
        generation_roles.append(r)
    # re-selection with the frozen (structure-aware, calibrated) costs: per slack the lowest frozen energy among all
    # materialized plans with frozen T <= deadline; the generation's picks are kept for comparison only
    selected_roles = []
    for s_ in a.slacks:
        dl = (1 + s_ / 100) * t_ref
        feas = {n: v for n, v in plans.items() if v["frozen"]["time_ms"] <= dl}
        if not feas:
            selected_roles.append({"role": f"selected_s{s_:g}", "slack_pct": s_, "plan": None, "predicted_deadline_ms": dl, "note": "no materialized plan predicted feasible"})
            continue
        best = min(feas, key=lambda n: feas[n]["frozen"]["energy_mj"])
        gen = [r["plan"] for r in generation_roles if r["slack_pct"] == s_]
        selected_roles.append({"role": f"selected_s{s_:g}", "slack_pct": s_, "plan": best, "predicted_deadline_ms": dl,
                               "predicted_margin": (dl - plans[best]["frozen"]["time_ms"]) / dl, "predicted_feasible": True,
                               "predicted_energy_vs_reference_pct": 100 * (plans[best]["frozen"]["energy_mj"] / plans[ref]["frozen"]["energy_mj"] - 1),
                               "generation_picks_at_this_slack": sorted(set(gen)), "same_as_generation": best in gen,
                               "runner_up": sorted(feas, key=lambda n: feas[n]["frozen"]["energy_mj"])[1] if len(feas) > 1 else None})
    controls = sorted({ref} | {n for n, v in plans.items() if v["policy"].endswith("_fmax") or v["policy"] == "default"})
    timing_plans = sorted(plans) if a.time_all else sorted({r["plan"] for r in selected_roles if r["plan"]} | set(controls))
    # each timed plan is run from ONE family directory only: the family that materialized it (default_k* exist in every
    # family's set and are materialized from the first family; timing them from every family ran them twice per block)
    timing_by_family = {fam: [n for n in timing_plans if plans[n]["family"] == fam] for fam in a.families}
    modes = {v.get("qr_buffers") for v in plans.values()}
    # the executor writes qr_buffers=n/a for Cholesky (no QR workspaces); QR plans must agree on region or task
    allowed = ("region", "task") if a.factorization == "qr" else ("n/a",)
    if len(modes) != 1 or next(iter(modes)) not in allowed:
        sys.exit(f"STOP: materialized plans disagree on qr_buffers or lack it: {modes} (allowed for {a.factorization}: {allowed})")
    if any(v["pool_edges"] for v in plans.values()):
        sys.exit("STOP: same-GPU edges beyond data + copy-order edges found; raw region buffers must add none")
    doc = {"status": f"FROZEN after materialization {a.materialize.name}, before timing; structure-aware (own copy-order edges per plan)",
           "qr_buffers": next(iter(modes)),
           "platform": a.platform, "factorization": a.factorization, "input": a.input, "binary_sha256": next(iter(binaries)),
           "transport": "direct_src", "families": a.families, "reference": {"plan": ref, "frozen_time_ms": t_ref, "rule": "r* = fastest fmax plan over all families at generation; hardware deadline = (1 + s/100) x median measured T(reference) over the same blocks"},
           "timing": {"blocks": a.blocks, "per_block": "one run_qr_g5k.sh invocation per family with SHUF_SEED = block, 1 warm-up + 1 measured replay, drain, locked clocks per plan", "tolerance": "1 % reported separately, never as feasibility"},
           "plans": plans, "roles": selected_roles, "generation_roles": generation_roles, "controls": controls, "timing_plans": timing_plans, "timing_plans_by_family": timing_by_family,
           "calibration": calibration, "selection_rule": "per slack: lowest frozen energy among the materialized plans with frozen T <= (1 + s/100) x T(reference); frozen = structure-aware + calibrated",
           "inputs_sha256": {f"plans_{a.platform.lower()}_{fam}/manifest.csv": sha(a.campaign / f"plans_{a.platform.lower()}_{fam}" / "manifest.csv") for fam in a.families}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "frozen_predictions.json").write_text(json.dumps(doc, indent=1) + "\n")
    (out / "frozen.sha256").write_text(f"{sha(out / 'frozen_predictions.json')}  frozen_predictions.json\n")
    (out / "timing_plans.txt").write_text("\n".join(timing_plans) + "\n")
    for fam, names in timing_by_family.items():
        (out / f"timing_plans_{fam}.txt").write_text("".join(f"{n}\n" for n in names))
    print(f"frozen {len(plans)} plans; reference {ref} {t_ref:.1f} ms; timing set {timing_plans} -> {out}")
    for r in selected_roles:
        print(f"  {r['role']:14s} -> {r['plan']}" + (f" (margin {100 * r['predicted_margin']:.2f} %, E {r['predicted_energy_vs_reference_pct']:+.1f} % vs ref; generation picked {r['generation_picks_at_this_slack']}, same={r['same_as_generation']})" if r.get("plan") else " (none feasible)"))
    for n, v in plans.items():
        print(f"  {n:24s} gen {v['generation_prediction']['time_ms']:8.1f} -> frozen {v['frozen']['time_ms']:8.1f} ms  E {v['frozen']['energy_mj'] / 1000:7.1f} J  copy-order edges {v['copy_order_edges']}")


if __name__ == "__main__":
    main()
