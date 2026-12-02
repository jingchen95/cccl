#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Five-block analysis of the Blackwell Cholesky timing against its freeze (private copy of qr_campaign_20261029/analyze_qr.py,
base hash in ../BASE_SOURCES.sha256; v2). Integrity before any number, every problem a STOP (NOT A FORMAL RESULT; --relaxed
only lists them): frozen file hash; entry snapshot still valid and the one the freeze used; per block (block_<b>/) the runner
environment (frozen binary, snapshot runner sha256, transport=staged, cholesky, repetitions 1, energy batch 1, verification
off, order=frozen:<sha256 of the frozen timing_order_block_<b>.csv>, 2 x Blackwell), started after the freeze, status PASS;
run_log.csv identical to the frozen order (index, plan, family; each plan once; exit 0; start/end non-decreasing); no other
run directory; per run the frozen plan file, the summary identity (STAGED_D2H_H2D, inline, publish none, drain, device input,
1 + 1), region_edges.csv / peer_copies.csv equal to the materialized ones, raw_runs exactly iteration 0 warm-up and 1
measured, batch 1, finite positive. Then: medians; hardware deadline (1 + s/100) x median T(reference) of the same job; each
returned role strict / within 1 % tolerance / LATE (no regret for a late role); the role against its same-cut controls
(clock effect on a fixed cut) separately from the cut's f_max plan against the reference (placement / cut effect);
per-block pairing; the reference's and the role's prediction errors separately.
  usage: analyze_chol.py TIMING_TOP FREEZE_DIR --snapshot snapshot.json [--relaxed] [--allow-synthetic]
"""
import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign  # noqa: E402
import snapshot  # noqa: E402


def classify(t, dl):
    return "strict" if t <= dl else ("within 1% tolerance" if t <= (1 + campaign.TOLERANCE) * dl else "LATE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("top", type=Path)
    ap.add_argument("freeze", type=Path)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--relaxed", action="store_true")
    ap.add_argument("--allow-synthetic", action="store_true", help="CPU self-test only")
    a = ap.parse_args()
    want = (a.freeze / "frozen.sha256").read_text().split()[0]
    if campaign.sha(a.freeze / "frozen_predictions.json") != want:
        sys.exit("STOP: frozen_predictions.json changed after freezing")
    fr = json.loads((a.freeze / "frozen_predictions.json").read_text())
    synthetic = str(fr.get("status", "")).startswith("SYNTHETIC")
    if synthetic and not a.allow_synthetic:
        sys.exit("STOP: SYNTHETIC freeze (CPU self-test), not analysable as a result")
    if fr.get("transport") != campaign.TRANSPORT or fr.get("transport_summary") != campaign.TRANSPORT_SUMMARY or fr.get("identity") != campaign.identity():
        sys.exit("STOP: the freeze does not carry this campaign's identity / staged transport")
    problems = snapshot.check(a.snapshot, a.allow_synthetic)
    if not a.snapshot.exists() or campaign.sha(a.snapshot) != fr.get("snapshot_sha256"):
        problems.append("the snapshot is not the one the freeze used")
    nb = fr["timing"]["blocks"]
    timed = fr["timing_plans"]
    samples = {p_: {} for p_ in timed}
    print("== 1. integrity")
    for b in range(1, nb + 1):
        bdir = a.top / f"block_{b}"
        tag = f"block {b}"
        order_file = a.freeze / f"timing_order_block_{b}.csv"
        frozen_order = [(r["index"], r["plan"], r["family"]) for r in csv.DictReader(open(order_file))] if order_file.exists() else []
        if frozen_order != [(str(e["index"]), e["plan"], e["family"]) for e in fr["timing_order"].get(str(b), [])] or sorted(x[1] for x in frozen_order) != sorted(timed):
            problems.append(f"{tag}: frozen order file differs from the freeze record"); continue
        if not (bdir / "environment.txt").exists():
            problems.append(f"{tag}: no environment.txt"); continue
        env = campaign.kv(bdir / "environment.txt")
        if campaign.is_synthetic(env) != synthetic:
            problems.append(f"{tag}: synthetic flag differs from the freeze")
        if env.get("binary_sha256") != fr["binary_sha256"]:
            problems.append(f"{tag}: binary {env.get('binary_sha256')}")
        if env.get("runner_sha256") != fr["runner_sha256"]:
            problems.append(f"{tag}: runner script {env.get('runner_sha256')} is not the frozen snapshot's runner")
        if env.get("date_utc", "") < fr["frozen_at_utc"]:
            problems.append(f"{tag}: started {env.get('date_utc')} before the freeze {fr['frozen_at_utc']}")
        if env.get("gpu_count") != str(campaign.GPUS) or set(env.get("gpu_names", "").split(";")) != {campaign.GPU_NAME}:
            problems.append(f"{tag}: node GPUs {env.get('gpu_count')!r} {env.get('gpu_names')!r}")
        tokens = campaign.env_tokens(env)
        for key, val in dict(campaign.ENV_TOKENS, repetitions="1", verify="", order=f"frozen:{campaign.sha(order_file)}").items():
            if tokens.get(key) != val:
                problems.append(f"{tag}: environment {key}={tokens.get(key)!r} (expected {val!r})")
        status = (bdir / "status.txt").read_text().strip() if (bdir / "status.txt").exists() else "missing"
        if status != "PASS":
            problems.append(f"{tag}: status {status}")
        log = list(csv.DictReader(open(bdir / "run_log.csv"))) if (bdir / "run_log.csv").exists() else []
        if [(r["index"], r["plan"], r["family"]) for r in log] != frozen_order:
            problems.append(f"{tag}: run_log order {[(r['index'], r['plan']) for r in log]} differs from the frozen order")
        if any(r["exit_code"] != "0" for r in log):
            problems.append(f"{tag}: non-zero exit codes {[(r['plan'], r['exit_code']) for r in log if r['exit_code'] != '0']}")
        stamps = [(r["start_utc"], r["end_utc"]) for r in log]
        if any(s0 > e0 for s0, e0 in stamps) or any(stamps[i][1] > stamps[i + 1][0] for i in range(len(stamps) - 1)):
            problems.append(f"{tag}: run_log start/end times are not sequential")
        runs = sorted(d.name for d in (bdir / "runs").glob("*") if d.is_dir()) if (bdir / "runs").exists() else []
        if runs != sorted(timed):
            problems.append(f"{tag}: run directories {runs} are not the timing set")
        for name in timed:
            run = bdir / "runs" / name
            used = bdir / "plans" / f"{name}.csv"
            if not used.exists() or campaign.sha(used) != fr["plans"][name]["plan_sha256"]:
                problems.append(f"{tag}: {name} plan file missing or not the frozen plan")
            s = campaign.kv(run / "summary.txt") if (run / "summary.txt").exists() else {}
            for k, v in dict(campaign.SUMMARY_IDENTITY, **campaign.STEPS["timing"]).items():
                if s.get(k) != v:
                    problems.append(f"{tag}: {name} summary {k}={s.get(k)!r} (expected {v!r})")
            for f, key in (("region_edges.csv", "structure_sha256"), ("peer_copies.csv", "peer_copies_sha256")):
                if not (run / f).exists() or campaign.sha(run / f) != fr["plans"][name][key]:
                    problems.append(f"{tag}: {name} {f} differs from the materialized (frozen) one")
            rows = list(csv.DictReader(open(run / "raw_runs.csv"))) if (run / "raw_runs.csv").exists() else []
            if [(r.get("iteration"), r.get("warmup"), r.get("batch_repetitions")) for r in rows] != [("0", "1", "1"), ("1", "0", "1")]:
                problems.append(f"{tag}: {name} raw_runs {[(r.get('iteration'), r.get('warmup')) for r in rows]}: expected exactly 0 warm-up, 1 measured, batch 1"); continue
            meas = rows[1]
            if not all(campaign.finite_positive(r["makespan_ms"]) and campaign.finite_positive(r["total_gpu_energy_mj"]) for r in rows):
                problems.append(f"{tag}: {name} non-finite or non-positive time/energy"); continue
            samples[name][b] = (float(meas["makespan_ms"]), float(meas["total_gpu_energy_mj"]) / 1000)
    short = {p_: len(v) for p_, v in samples.items() if len(v) != nb}
    if short:
        problems.append(f"plans without {nb} valid measurements: {short}")
    for x in problems[:60]:
        print("   ", x)
    if problems and not a.relaxed:
        sys.exit(f"STOP: NOT A FORMAL RESULT -- {len(problems)} integrity problems")
    print(f"  {nb} blocks x {len(timed)} physical plans checked in the frozen interleaved order; problems {len(problems)}{' (RELAXED)' if problems else ''}"
          + ("  [SYNTHETIC self-test, not a result]" if synthetic else ""))
    print("== 2. medians over blocks (frozen prediction error = frozen / measured - 1)")
    med, err = {}, {}
    for p_, v in samples.items():
        if not v:
            continue
        T, E = [x[0] for x in v.values()], [x[1] for x in v.values()]
        med[p_] = (st.median(T), st.median(E))
        fz = fr["plans"][p_]["frozen"]
        err[p_] = (fz["time_ms"] / med[p_][0] - 1, fz["energy_mj"] / 1000 / med[p_][1] - 1)
        print(f"  {p_:34s} n={len(v)} T {med[p_][0]:9.1f} ms (cv {100 * st.pstdev(T) / med[p_][0]:.2f}%)  E {med[p_][1]:8.1f} J | "
              f"error T {100 * err[p_][0]:+5.2f}%  E {100 * err[p_][1]:+5.2f}%  roles {fr['timing_roles'][p_]}")
    ref = fr["reference"]["plan"]
    if ref not in med:
        sys.exit("STOP: no measured reference")
    t_ref, e_ref = med[ref]
    controls_of = {}
    for r in fr["control_roles"]:
        controls_of.setdefault(r["slack_pct"], []).append(r)
    print(f"== 3. returned roles against the hardware deadline (reference {ref}: {t_ref:.1f} ms, {e_ref:.1f} J; M={campaign.MARGIN:g})")
    for role in fr["roles"]:
        p_, s_ = role["plan"], role["slack_pct"]
        dl = (1 + s_ / 100) * t_ref
        t, e = med[p_]
        cls = classify(t, dl)
        print(f"  {role['role']:14s} {p_:34s} deadline {dl:9.1f} | T {t:9.1f} ({100 * (t / t_ref - 1):+.2f}% vs ref) -> {cls:20s} | "
              f"E {e:8.1f} = {100 * (e / e_ref - 1):+.2f}% vs ref | predicted margin {100 * role['predicted_margin']:.3f}%" + (f" | {role['note']}" if role.get("note") else ""))
        if cls != "strict":
            print("      late role: no feasible-energy regret is computed for it")
        print(f"      prediction error: reference T {100 * err[ref][0]:+.2f}%, this role T {100 * err[p_][0]:+.2f}% "
              f"(difference {100 * (err[p_][0] - err[ref][0]):+.2f} points vs predicted margin {100 * role['predicted_margin']:.3f}%)")
        fmax_cut = next((c["plan"] for c in controls_of.get(s_, []) if c["role"].startswith("fmax_cut")), None)
        if fmax_cut in med:
            ft, fe = med[fmax_cut]
            print(f"      placement / cut effect: {fmax_cut} (this cut at f_max) vs reference T {100 * (ft / t_ref - 1):+.2f}% E {100 * (fe / e_ref - 1):+.2f}%;"
                  f" clock effect on the fixed cut: role vs {fmax_cut} T {100 * (t / ft - 1):+.2f}% E {100 * (e / fe - 1):+.2f}%")
        for c in controls_of.get(s_, []) + fr["fixed_controls"]:
            cp = c.get("plan")
            if not cp or cp not in med or cp == p_:
                print(f"      {c['role']:26s} {cp or '-':34s}" + (" (same physical plan)" if cp == p_ else f" {c.get('note') or 'not measured'}"))
                continue
            ct, ce = med[cp]
            print(f"      {c['role']:26s} {cp:34s} T {ct:9.1f} -> {classify(ct, dl):20s} E {ce:8.1f}; role vs control E {100 * (e / ce - 1):+.2f}%")
        paired = []
        for b in range(1, nb + 1):
            if b in samples[p_] and b in samples[ref]:
                tb, eb = samples[p_][b]
                rb, rbe = samples[ref][b]
                paired.append((b, tb / rb - 1, eb / rbe - 1, tb <= (1 + s_ / 100) * rb))
        print("      per block vs the same block's reference: " + "  ".join(f"b{b} T {100 * dt:+.2f}% E {100 * de:+.2f}%{'' if ok else ' (late in block)'}" for b, dt, de, ok in paired)
              + f"  -> within the block deadline in {sum(x[3] for x in paired)}/{len(paired)} blocks")
    errs_t = [abs(err[p_][0]) * 100 for p_ in med]
    errs_e = [abs(err[p_][1]) * 100 for p_ in med]
    print(f"== 4. frozen prediction error over the timed set: time MAPE {st.mean(errs_t):.2f}% (max {max(errs_t):.2f}%), energy MAPE {st.mean(errs_e):.2f}% (max {max(errs_e):.2f}%)")
    print("Reading: a late role is late; tolerance is reported, never used as feasibility. The comparator space is the frozen timing set on the declared "
          "10-point grid, not a complete frequency frontier: an island gain is a gain within that space. MAPE is neither a noise floor nor a bound on the measurable saving.")


if __name__ == "__main__":
    main()
