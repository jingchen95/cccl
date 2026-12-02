#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Structure-aware freeze of the Blackwell Cholesky campaign after materialization, BEFORE any formal timing (private copy of
qr_campaign_20261029/freeze_qr.py, base hash in ../BASE_SOURCES.sha256; v2 after Codex's review of v1). Kept from the base:
every distinct plan of every family is materialized and verified, its own region_edges.csv imported and the plan re-scored
with the calibrated simulator; D_s = (1 + s/100) x T_ref(frozen); re-selection by lowest frozen energy among predicted-
feasible plans; qr_buffers=n/a; one owner family per physical plan. Every item below is a STOP:
- entry snapshot (snapshot.check: tools, scripts, plans, CPU tree) and the runner sha256 of every environment.txt;
- calibration receipt: its files re-read, hashed and the factors recomputed (calibrate_chol.verify_receipt);
- generation records (heft, own, heft1, ctl): CPU-tree identity, campaign identity, fixed reference; the admitted manifest is
  the generated one minus exactly the admission's exclusions; the ctl record names this calibration and snapshot;
- per materialized run: runner token transport=staged, verify=1, repetitions 2; run_log exactly the family's plans, exit 0;
  summary identity (STAGED_D2H_H2D, inline, publish none, drain, device input, 1 + 2 replays); verification_0/1/2 each with
  status=PASS, diagonal_ok=true, skipped_tasks=0, positions > 0 and finite backward_error <= the expected gamma_(N+1),
  a matching reported threshold and finite residual; raw_runs exactly iterations 0 warm-up, 1, 2 measured, batch 1, finite;
  executor regions and task -> region -> GPU map (task_regions.csv, region_handles.csv; only VERIFY_COPYOUT_* and
  VERIFY_PEER_PROBE_A00 helpers excluded, any other extra task a STOP) equal to the plan;
  region edges = data + copy-order; copy sources MATCH (copy_source.check);
- controls: per budget, on the SELECTED plan's cut (same fingerprint: placement, order, regions, lanes), the f_max plan, the
  lowest-frozen-energy feasible uniform and per-GPU static plans of that cut, and for a returned island its dpmean on the
  same cut; plus the reference, admitted default k2 / owner k2 f_max and the one-GPU f_max plan. Missing = STOP;
- the per-block timing order: one seeded permutation of all timed physical plans across families per block, written before
  timing (timing_order_block_<b>.csv: index, family, plan, csv), each plan once per block, owner family kept.
SYNTHETIC inputs are refused unless --allow-synthetic; the output is then labelled SYNTHETIC and is not a freeze.
  usage: freeze_chol.py --campaign ADMITTED --controls ADMITTED_CTL --materialize DIR --calibration calibration.json
                        --snapshot snapshot.json --binary-sha SHA256 --out DIR [--allow-synthetic]
"""
import argparse
import csv
import datetime
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_chol  # noqa: E402
import campaign  # noqa: E402
import copy_source  # noqa: E402
import model  # noqa: E402
import snapshot  # noqa: E402
import workloads  # noqa: E402
from executor_structure import import_region_edges, plan_from_executor_csv  # noqa: E402
from simulator import simulate  # noqa: E402

ONE_GPU_CONTROL = "heft_k1_fmax"
FIXED_CONTROLS = (campaign.REFERENCE, "default_k2", "own_k2_fmax", ONE_GPU_CONTROL)
ORDER_SEED = "blackwell-cholesky-v2-block-{b}"
VERIFICATION_ITERATIONS = (0, 1, 2)


def finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def expected_cholesky_threshold():
    """The executor's gamma_(N+1) bound for this fixed FP64 Cholesky instance."""
    unit_roundoff = math.ldexp(1.0, -53)
    nu = (campaign.NTILES * campaign.TILE + 1) * unit_roundoff
    if not 0 < nu < 1:
        raise ValueError("Cholesky instance has no finite positive gamma_(N+1) bound")
    return nu / (1.0 - nu)


def check_verification(tag, run, problems):
    files = sorted(f.name for f in run.glob("verification_*.txt"))
    if files != [f"verification_{i}.txt" for i in VERIFICATION_ITERATIONS]:
        problems.append(f"{tag}: verification records {files}, expected one per iteration {list(VERIFICATION_ITERATIONS)}")
        return
    expected_threshold = expected_cholesky_threshold()
    for i in VERIFICATION_ITERATIONS:
        r = campaign.kv(run / f"verification_{i}.txt")
        ok = r.get("status") == "PASS" and r.get("diagonal_ok") == "true" and r.get("skipped_tasks") == "0" \
            and str(r.get("positions", "")).isdigit() and int(r["positions"]) > 0 \
            and all(finite(r.get(k)) for k in ("backward_error", "threshold", "sampled_scaled_residual"))
        if ok:
            be, th, res = float(r["backward_error"]), float(r["threshold"]), float(r["sampled_scaled_residual"])
            # Allow only floating-point text serialization variation in the bound,
            # never let an arbitrary reported threshold relax the numerical check.
            ok = math.isclose(th, expected_threshold, rel_tol=8 * sys.float_info.epsilon, abs_tol=0.0) \
                and 0 <= be <= expected_threshold and res >= 0
        if not ok:
            problems.append(f"{tag}: verification_{i} not a valid PASS (status {r.get('status')}, diagonal_ok {r.get('diagonal_ok')}, "
                            f"skipped {r.get('skipped_tasks')}, positions {r.get('positions')}, backward {r.get('backward_error')} / threshold {r.get('threshold')}, "
                            f"expected gamma_(N+1) {expected_threshold:.17g})")


def check_raw(tag, run, iterations, problems):
    """raw_runs.csv rows exactly (iteration, warm-up flag) in order, batch 1, finite positive time and energy."""
    rows = list(csv.DictReader(open(run / "raw_runs.csv"))) if (run / "raw_runs.csv").exists() else []
    got = [(r.get("iteration"), r.get("warmup"), r.get("batch_repetitions")) for r in rows]
    want = [(str(i), "1" if i == 0 else "0", "1") for i in iterations]
    if got != want or not all(campaign.finite_positive(r["makespan_ms"]) and campaign.finite_positive(r["total_gpu_energy_mj"]) for r in rows):
        problems.append(f"{tag}: raw_runs {got} -- expected exactly {want} with finite positive time and energy")
        return []
    return rows


def executor_map_fingerprint(run, plan_csv):
    """The executor's own task -> (region, GPU) map of the plan's computation tasks, in the cut_fingerprint form (symbols from
    logical_tasks.csv, GPUs from region_handles.csv). In verification mode planned_cholesky adds VERIFY_COPYOUT_* and
    optional VERIFY_PEER_PROBE_A00 tasks (ids beyond the factorisation); only these helpers are excluded here.
    -> (fingerprint, extra non-verification tasks)."""
    import hashlib
    ids = {int(r["task_id"]) for r in csv.DictReader(open(plan_csv))}
    sym = {int(r["task_id"]): r["symbol"] for r in csv.DictReader(open(run / "logical_tasks.csv"))}
    gpu = {int(r["region_id"]): int(r["gpu"]) for r in csv.DictReader(open(run / "region_handles.csv"))}
    pairs = [(int(r["task_id"]), int(r["region_id"])) for r in csv.DictReader(open(run / "task_regions.csv"))]
    def known_verification_helper(symbol):
        return symbol == "VERIFY_PEER_PROBE_A00" or symbol.startswith("VERIFY_COPYOUT_")
    extra = sorted(sym.get(t, f"task {t}") for t, _ in pairs if t not in ids and not known_verification_helper(sym.get(t, "")))
    rows = sorted((t, sym[t], reg, gpu[reg]) for t, reg in pairs if t in ids)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest(), extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True, help="admission output: plans_blackwell_{heft,own,heft1}/ and admission.json")
    ap.add_argument("--controls", type=Path, required=True, help="admission output of the ctl family: plans_blackwell_ctl/ and admission.json")
    ap.add_argument("--materialize", type=Path, required=True, help="<family>/runs/<plan>/, <family>/environment.txt, <family>/run_log.csv")
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--binary-sha", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-synthetic", action="store_true", help="CPU self-test only")
    a = ap.parse_args()
    if (a.out / "frozen_predictions.json").exists():
        sys.exit("frozen predictions exist: immutable")
    if len(a.binary_sha) != 64:
        sys.exit("STOP: --binary-sha must be the full 64-hex sha256 (no prefix match)")
    model.DEFAULT_REGION_DEPS = True
    p = campaign.platform()
    problems, synthetic = [], False
    problems += snapshot.check(a.snapshot, a.allow_synthetic)
    snap = json.loads(a.snapshot.read_text()) if a.snapshot.exists() else {}
    if snap.get("binary_sha256") != a.binary_sha:
        problems.append(f"binary {a.binary_sha} is not the entry snapshot's {snap.get('binary_sha256')}")
    cal, more = calibrate_chol.verify_receipt(a.calibration, snap, p, a.allow_synthetic)
    problems += more
    cal = cal or {}
    synthetic |= str(cal.get("status", "")).startswith("SYNTHETIC") or bool(snap.get("synthetic"))
    # --- generation records and admission
    dirs = {fam: a.campaign / f"plans_{campaign.PLATFORM.lower()}_{fam}" for fam in campaign.FAMILIES + (campaign.CALIBRATION_FAMILY,)}
    dirs[campaign.CONTROL_FAMILY] = a.controls / f"plans_{campaign.PLATFORM.lower()}_{campaign.CONTROL_FAMILY}"
    admissions = {}
    for top in (a.campaign, a.controls):
        adm = json.loads((top / "admission.json").read_text()) if (top / "admission.json").exists() else {}
        if not str(adm.get("status", "")).startswith("ADMITTED"):
            problems.append(f"{top.name}: admission status {adm.get('status')!r}: actual node capacity not admitted")
        admissions.update(adm.get("families", {}))
    for fam, d in dirs.items():
        rec = json.loads((d / "generation_record.json").read_text()) if (d / "generation_record.json").exists() else {}
        diff = campaign.tree_differences(rec, p)
        if diff:
            problems.append(f"{fam}: generation CPU-tree identity differs from this tree: {diff}")
        if rec.get("identity") != campaign.identity():
            problems.append(f"{fam}: generation identity differs from campaign.py")
        if rec.get("reference", {}).get("plan") != campaign.REFERENCE:
            problems.append(f"{fam}: generation reference {rec.get('reference', {}).get('plan')!r}")
        if fam == campaign.CONTROL_FAMILY and (rec.get("calibration_sha256") != (campaign.sha(a.calibration) if a.calibration.exists() else None)
                                             or rec.get("snapshot_sha256") != (campaign.sha(a.snapshot) if a.snapshot.exists() else None)):
            problems.append("ctl: controls were generated from another calibration / snapshot")
        for f, h in rec.get("plans_sha256", {}).items():
            path = d / (f if f != "manifest.csv" else "manifest_generated.txt")
            if f != "manifest.csv" and not path.exists():
                continue
            if f == "manifest.csv" and fam == campaign.CONTROL_FAMILY:
                continue
            if not path.exists() or campaign.sha(path) != h:
                problems.append(f"{fam}/{f}: admitted file differs from the generated one")
        gen_path = d / "manifest_generated.txt"
        if not gen_path.exists():
            problems.append(f"{fam}: generated manifest missing")
        else:
            excluded = {p_ for p_, v in admissions.get(d.name, {}).items() if v.get("fits") is False}
            if list(csv.DictReader(open(d / "manifest.csv"))) != [m for m in csv.DictReader(open(gen_path)) if m["plan"] not in excluded]:
                problems.append(f"{fam}: admitted manifest is not the generated manifest minus the admission's exclusions {sorted(excluded)}")
    p.kind_time_factor = {k: float(v["factor"]) for k, v in cal.get("kinds", {}).items() if k in p.curves and campaign.finite_positive(v.get("factor"))}
    dag = workloads.cholesky(campaign.SPIKES / "cost_calibration" / "inputs" / campaign.INPUT)
    plans, roles, by_sha = {}, [], {}
    families = campaign.FAMILIES + (campaign.CONTROL_FAMILY,)
    for fam in families:
        pdir, mdir = dirs[fam], a.materialize / fam
        manifest = list(csv.DictReader(open(pdir / "manifest.csv"))) if (pdir / "manifest.csv").exists() else []
        files = [m for m in manifest if m["file"]]
        for m in manifest:
            roles.append({"role": m["alias"] or m["plan"], "plan": m["plan"], "family": fam, "policy": m["policy"], "k": int(m["k"]),
                          "slack_pct": float(m["slack_pct"]) if m["slack_pct"] else None})
        if not files and fam == campaign.CONTROL_FAMILY:
            continue  # every same-cut control equals an admitted plan: nothing to materialize
        env = campaign.kv(mdir / "environment.txt") if (mdir / "environment.txt").exists() else {}
        tokens = campaign.env_tokens(env)
        synthetic |= campaign.is_synthetic(env)
        if env.get("binary_sha256") != a.binary_sha:
            problems.append(f"{fam}: materialization binary {env.get('binary_sha256')} != {a.binary_sha}")
        if env.get("runner_sha256") != snap.get("runner_sha256"):
            problems.append(f"{fam}: runner script {env.get('runner_sha256')} is not the snapshot's runner")
        for key, val in dict(campaign.ENV_TOKENS, verify="1", repetitions=campaign.STEPS["verify"]["measured_iterations"]).items():
            if tokens.get(key) != val:
                problems.append(f"{fam}: environment {key}={tokens.get(key)!r} (expected {val!r})")
        if env.get("gpu_count") != str(campaign.GPUS) or set(env.get("gpu_names", "").split(";")) != {campaign.GPU_NAME}:
            problems.append(f"{fam}: node GPUs {env.get('gpu_count')!r} {env.get('gpu_names')!r} (expected {campaign.GPUS} x {campaign.GPU_NAME})")
        status = (mdir / "status.txt").read_text().strip() if (mdir / "status.txt").exists() else "missing"
        if status != "PASS":
            problems.append(f"{fam}: runner status {status}")
        log = list(csv.DictReader(open(mdir / "run_log.csv"))) if (mdir / "run_log.csv").exists() else []
        if sorted(r["plan"] for r in log) != sorted(m["plan"] for m in files) or any(r["exit_code"] != "0" for r in log):
            problems.append(f"{fam}: run_log {[(r['plan'], r['exit_code']) for r in log]} is not each admitted plan once with exit 0")
        for m in files:
            name, csv_path, run = m["plan"], pdir / m["file"], mdir / "runs" / m["plan"]
            tag = f"{fam}/{name}"
            if not (run / "summary.txt").exists():
                problems.append(f"{tag}: not materialized"); continue
            s = campaign.kv(run / "summary.txt")
            exp = dict(campaign.SUMMARY_IDENTITY, **campaign.STEPS["verify"])
            problems += [f"{tag}: summary {k}={s.get(k)!r} (expected {v!r})" for k, v in exp.items() if s.get(k) != v]
            used = mdir / "plans" / m["file"]
            if not used.exists() or campaign.sha(used) != campaign.sha(csv_path):
                problems.append(f"{tag}: the plan file the runner used differs from the admitted plan")
            check_verification(tag, run, problems)
            rows = check_raw(tag, run, VERIFICATION_ITERATIONS, problems)
            plan = plan_from_executor_csv(csv_path)
            gpus = {r.gpu for r in plan.regions}
            clocks = {r.mhz for r in plan.regions}
            if plan.k != int(m["k"]) or not gpus <= set(range(campaign.GPUS)) or len(gpus) != int(m["k"]):
                problems.append(f"{tag}: plan uses GPUs {sorted(gpus)} but declares k={m['k']} on a {campaign.GPUS}-GPU node")
            if not clocks <= set(campaign.GRID) | ({0} if m["policy"] == "default" else set()):
                problems.append(f"{tag}: clocks {sorted(clocks - set(campaign.GRID))} off the declared grid")
            if s.get("computation_regions") != str(len(plan.regions)) or s.get("materialized_regions") != str(len(plan.regions)):
                problems.append(f"{tag}: executor regions {s.get('computation_regions')}/{s.get('materialized_regions')} vs plan {len(plan.regions)}")
            cut = campaign.cut_fingerprint(csv_path)
            try:
                ex_cut, extra = executor_map_fingerprint(run, csv_path)
                if ex_cut != cut:
                    problems.append(f"{tag}: the executor's task -> region -> GPU map differs from the plan's cut")
                if extra:
                    problems.append(f"{tag}: executor tasks outside the plan that are not verification copy-outs: {extra[:5]}")
            except (OSError, KeyError, ValueError) as error:
                problems.append(f"{tag}: executor structure files unreadable: {error}")
            if not (run / "region_edges.csv").exists():
                problems.append(f"{tag}: region_edges.csv missing"); continue
            _n, _p, mism = import_region_edges(plan, run, publish_mode="none")
            if mism:
                problems.append(f"{tag}: {len(mism)} release mismatches in region_edges"); continue
            region_of = {t: r.id for r in plan.regions for t in r.tasks}
            data = {(region_of[q], region_of[t.id]) for t in dag.tasks for q in dag.preds[t.id] if region_of[q] != region_of[t.id]}
            erows = list(csv.DictReader(open(run / "region_edges.csv")))
            edges = {(int(r["from_region"]), int(r["to_region"])) for r in erows}
            marked = {(int(r["from_region"]), int(r["to_region"])) for r in erows if r["copy_order"] == "1"}
            if len(erows) != len(edges) or len(erows) != int(s.get("region_edges", -1)):
                problems.append(f"{tag}: {len(erows)} edge rows ({len(edges)} distinct) vs summary region_edges={s.get('region_edges')}")
            if edges != data | marked:
                problems.append(f"{tag}: edges are not data + copy-order edges ({len(edges - data - marked)} unexplained, {len(data - edges)} data edges missing)")
            if len(marked - data) != int(s.get("copy_order_edges", -1)):
                problems.append(f"{tag}: {len(marked - data)} copy-order edges beyond data vs summary copy_order_edges={s.get('copy_order_edges')}")
            cs = copy_source.check(csv_path, run, dag, p)
            if cs["status"] != "MATCH":
                problems.append(f"{tag}: copy-source {cs['status']}: {cs.get('detail', '')}")
            plan_sha = campaign.sha(csv_path)
            if plan_sha in by_sha:
                plans[by_sha[plan_sha]]["aliases"].append(tag)
                continue
            res = simulate(plan, dag, p)
            if not (math.isfinite(res.time_ms) and math.isfinite(res.energy_mj)):
                problems.append(f"{tag}: non-finite frozen prediction"); continue
            by_sha[plan_sha] = name
            plans[name] = {"family": fam, "policy": m["policy"], "k": int(m["k"]), "aliases": [], "plan_sha256": plan_sha, "csv": str(csv_path.resolve()),
                           "cut_fingerprint": cut, "clock_pattern": campaign.clock_pattern(csv_path), "clocks_mhz": sorted(clocks),
                           "structure_sha256": campaign.sha(run / "region_edges.csv"), "peer_copies_sha256": cs.get("peer_copies_sha256"),
                           "copy_source": {k: v for k, v in cs.items() if k != "detail"}, "regions": len(plan.regions), "copy_order_edges": len(marked - data),
                           "qr_buffers": s.get("qr_buffers"), "generation_prediction": {"time_ms": float(m["pred_time_ms"]), "energy_mj": float(m["pred_energy_mj"])},
                           "frozen": {"time_ms": res.time_ms, "energy_mj": res.energy_mj, "switches": res.switches},
                           "materialized_verification_ms": [float(r["makespan_ms"]) for r in rows]}
    if synthetic and not a.allow_synthetic:
        problems.append("SYNTHETIC inputs: refused (CPU self-tests use --allow-synthetic)")
    for x in problems[:60]:
        print("  ", x)
    if problems:
        sys.exit(f"STOP: not frozen -- {len(problems)} problems")
    physical = {f"{v['family']}/{n}": n for n, v in plans.items()}
    for n, v in plans.items():
        for al in v["aliases"]:
            physical[al] = n
    role_plan = {}
    for r in roles:
        r["physical_plan"] = physical.get(f"{r['family']}/{r['plan']}")
        role_plan[f"{r['family']}/{r['role']}"] = r["physical_plan"]
    ref = campaign.REFERENCE
    if ref not in plans or plans[ref]["family"] != "heft":
        sys.exit(f"STOP: reference plan {ref} not materialized by the heft family")
    t_ref, e_ref = plans[ref]["frozen"]["time_ms"], plans[ref]["frozen"]["energy_mj"]

    def lowest(cands, dl):
        return sorted((n for n in cands if plans[n]["frozen"]["time_ms"] <= dl * (1 - campaign.MARGIN)), key=lambda n: plans[n]["frozen"]["energy_mj"])

    candidates = [n for n in plans if plans[n]["family"] in campaign.FAMILIES]  # ctl plans are controls, never returned roles
    selected_roles, control_roles = [], []
    for s_ in campaign.SLACKS:
        dl = (1 + s_ / 100) * t_ref
        feas = lowest(candidates, dl)
        best = feas[0] if feas else ref
        selected_roles.append({"role": f"selected_s{s_:g}", "slack_pct": s_, "plan": best, "predicted_deadline_ms": dl, "margin_rule": campaign.MARGIN,
                               "predicted_margin": (dl - plans[best]["frozen"]["time_ms"]) / dl, "predicted_feasible": bool(feas),
                               "predicted_energy_vs_reference_pct": 100 * (plans[best]["frozen"]["energy_mj"] / e_ref - 1),
                               "runner_up": feas[1] if len(feas) > 1 else None, "clock_pattern": plans[best]["clock_pattern"],
                               "note": None if feas else "empty feasible set: the reference is returned, no predicted saving"})
        if plans[best]["policy"] == "default" or plans[best]["k"] != 2:
            sys.exit(f"STOP: selected {best} for s={s_:g} has no same-cut clock controls (default or k!=2): protocol controls cannot be closed")
        pool = [n for n in plans if plans[n]["cut_fingerprint"] == plans[best]["cut_fingerprint"]]
        fmax = [n for n in pool if plans[n]["clock_pattern"] == "uniform" and plans[n]["clocks_mhz"] == [campaign.F_MAX]]
        uniform = [n for n in pool if plans[n]["clock_pattern"] == "uniform"]
        static = [n for n in pool if plans[n]["clock_pattern"] in ("uniform", "static")]
        if not fmax or len(uniform) < 1 or len(static) < 1:
            sys.exit(f"STOP: same-cut controls of {best} missing (f_max {fmax}, uniform {uniform}, static {static})")
        cut = {"cut_of": best, "cut_fingerprint": plans[best]["cut_fingerprint"], "pool": sorted(pool)}
        control_roles.append(dict(cut, role=f"fmax_cut_control_s{s_:g}", slack_pct=s_, plan=fmax[0]))
        for kind, cands in (("uniform", uniform), ("static", static)):
            f_ = lowest(cands, dl)
            control_roles.append(dict(cut, role=f"{kind}_cut_control_s{s_:g}", slack_pct=s_, candidates=sorted(cands), plan=f_[0] if f_ else None,
                                      note=None if f_ else f"no {kind} plan on this cut is predicted feasible"))
        if plans[best]["clock_pattern"] == "island":
            dp_roles = [r["role"] for r in roles if r["physical_plan"] == best and r["policy"].endswith("+dp")]
            means = {role_plan.get(f"{plans[best]['family']}/{r.replace('_dp_', '_dpmean_')}") for r in dp_roles}
            means.discard(None)
            if len(means) != 1:
                sys.exit(f"STOP: island {best} returned for s={s_:g} but its mean-clock control is not materialized ({dp_roles})")
            mean = means.pop()
            if plans[mean]["cut_fingerprint"] != plans[best]["cut_fingerprint"]:
                sys.exit(f"STOP: mean-clock control {mean} of island {best} is on another cut")
            control_roles.append(dict(cut, role=f"meanclock_cut_control_s{s_:g}", slack_pct=s_, island=best, plan=mean))
    fixed = []
    excluded = {fam: {p_ for p_, v in admissions.get(dirs[fam].name, {}).items() if v.get("fits") is False} for fam in campaign.FAMILIES}
    for c in FIXED_CONTROLS:
        owner_fam = "own" if c.startswith("own") else "heft"
        n = role_plan.get(f"{owner_fam}/{c}")
        if n is None:
            if c in excluded.get(owner_fam, set()) and c != ref:
                fixed.append({"role": f"control_{c}", "plan": None, "note": "excluded by the actual-capacity admission (recorded, not timed)"}); continue
            sys.exit(f"STOP: required control {c} is neither materialized nor excluded by admission")
        fixed.append({"role": f"control_{c}", "plan": n})
    timed_roles = selected_roles + control_roles + fixed
    timing_plans = sorted({r["plan"] for r in timed_roles if r.get("plan")})
    roles_of = {n: sorted(r["role"] for r in timed_roles if r.get("plan") == n) for n in timing_plans}
    if {v.get("qr_buffers") for v in plans.values()} != {"n/a"}:
        sys.exit("STOP: Cholesky plans must report qr_buffers=n/a")
    order = {}
    for b in range(1, campaign.BLOCKS + 1):
        seq = list(timing_plans)
        random.Random(ORDER_SEED.format(b=b)).shuffle(seq)
        order[str(b)] = [{"index": i, "family": plans[n]["family"], "plan": n, "csv": plans[n]["csv"]} for i, n in enumerate(seq)]
    status = ("SYNTHETIC self-test, NOT a freeze" if synthetic else
              f"FROZEN after materialization {a.materialize.name}, before timing; structure-aware, calibrated, copy sources and cuts checked")
    doc = {"status": status, "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "identity": campaign.identity(), "qr_buffers": "n/a", "platform": campaign.PLATFORM, "factorization": "cholesky", "input": campaign.INPUT,
           "binary_sha256": a.binary_sha, "runner_sha256": snap.get("runner_sha256"), "snapshot_sha256": campaign.sha(a.snapshot),
           "transport": campaign.TRANSPORT, "transport_summary": campaign.TRANSPORT_SUMMARY, "families": list(families),
           "reference": {"plan": ref, "frozen_time_ms": t_ref, "frozen_energy_mj": e_ref,
                         "rule": "fixed HEFT k=2 at 2430 MHz; hardware deadline = (1 + s/100) x median measured T(reference) in the same job"},
           "timing": {"blocks": campaign.BLOCKS, "per_block": "one runner invocation per block over timing_order_block_<b>.csv (all families interleaved), 1 warm-up + 1 measured replay, batch 1, drain",
                      "order_rule": f"random.Random('{ORDER_SEED}').shuffle(sorted timing plans)", "tolerance": "1 % reported separately, never as feasibility"},
           "timing_order": order, "plans": plans, "roles": selected_roles, "control_roles": control_roles, "fixed_controls": fixed, "generation_roles": roles,
           "timing_plans": timing_plans, "timing_roles": roles_of, "controls": sorted({r["plan"] for r in control_roles + fixed if r.get("plan")}),
           "admission": {"excluded": {f: sorted(v) for f, v in excluded.items()}, "sha256": {t.name: campaign.sha(t / "admission.json") for t in (a.campaign, a.controls)}},
           "calibration": cal, "calibration_sha256": campaign.sha(a.calibration),
           "selection_rule": "per budget: lowest frozen energy among materialized heft/own plans with frozen T <= (1 + s/100) x T(reference), M=0; empty -> reference",
           "comparator_space": "the materialized heft/own pool on the declared 10-point grid plus same-cut clock controls; not a complete frequency frontier or an unrestricted oracle",
           "tree": campaign.tree_identity(p)}
    a.out.mkdir(parents=True, exist_ok=True)
    campaign.dump(a.out / "frozen_predictions.json", doc)
    (a.out / "frozen.sha256").write_text(f"{campaign.sha(a.out / 'frozen_predictions.json')}  frozen_predictions.json\n")
    (a.out / "timing_plans.txt").write_text("\n".join(timing_plans) + "\n")
    for b, seq in order.items():
        with open(a.out / f"timing_order_block_{b}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["index", "family", "plan", "csv"], lineterminator="\n")
            w.writeheader()
            w.writerows(seq)
    print(f"{status}: {len(plans)} physical plans; reference {ref} {t_ref:.1f} ms; timing set ({len(timing_plans)}) {timing_plans} -> {a.out}")
    for r in selected_roles:
        print(f"  {r['role']:14s} -> {r['plan']:24s} [{r['clock_pattern']}] margin {100 * r['predicted_margin']:6.3f} %  E {r['predicted_energy_vs_reference_pct']:+.2f} % vs ref  runner-up {r['runner_up']}"
              + (f"  ({r['note']})" if r["note"] else ""))
    for r in control_roles + fixed:
        print(f"  {r['role']:26s} -> {r.get('plan')}" + (f"  ({r['note']})" if r.get("note") else ""))
    for n, v in plans.items():
        print(f"  {n:34s} {v['family']:4s} {v['clock_pattern']:8s} cut {v['cut_fingerprint'][:8]} frozen {v['frozen']['time_ms']:8.1f} ms  E {v['frozen']['energy_mj'] / 1000:7.1f} J"
              + (f"  aliases {v['aliases']}" if v["aliases"] else ""))


if __name__ == "__main__":
    main()
