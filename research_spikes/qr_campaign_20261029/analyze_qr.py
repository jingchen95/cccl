#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Five-block analysis of a QR timing against its freeze. Integrity before any number: frozen file hash; per block and family
the runner's environment.txt (binary sha = frozen binary, factorization qr, transport direct_src, repetitions 1, shuf_seed =
block) and status PASS; per timed plan: the plan file the runner used has the frozen sha, summary.txt PASS / measurement mode /
DIRECT_P2P_SRC_STREAM / inline / publish none, region_edges.csv sha equals the materialized structure (the frozen prediction is
for THAT structure), raw_runs.csv = 1 warm-up + 1 measured row with batch_repetitions 1 and finite positive time and energy.
Anything missing -> STOP: NOT A FORMAL RESULT (--relaxed only lists the problems for dry runs). Then medians over the blocks,
hardware deadline (1 + s/100) x median T(reference), every selected role classified strict / within 1 % tolerance / late,
energy of the role plan vs the reference and vs the controls, and the frozen prediction error.
  usage: analyze_qr.py TIMING_TOP FREEZE_DIR [--relaxed]
Layout: TIMING_TOP/block_<b>/<family>/{environment.txt,status.txt,plans/,runs/<plan>/...}
"""
import argparse
import csv
import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path

TOL = 0.01


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kv(path):
    return dict(l.rstrip("\n").split("=", 1) for l in open(path) if "=" in l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("top", type=Path)
    ap.add_argument("freeze", type=Path)
    ap.add_argument("--relaxed", action="store_true")
    a = ap.parse_args()
    want = (a.freeze / "frozen.sha256").read_text().split()[0]
    if sha(a.freeze / "frozen_predictions.json") != want:
        sys.exit("STOP: frozen_predictions.json changed after freezing")
    fr = json.loads((a.freeze / "frozen_predictions.json").read_text())
    nb = fr["timing"]["blocks"]
    timed = fr["timing_plans"]
    problems = []
    samples = {p: [] for p in timed}
    print("== 1. integrity")
    for b in range(1, nb + 1):
        found = {}
        for famdir in sorted((a.top / f"block_{b}").glob("*")) if (a.top / f"block_{b}").exists() else []:
            if not (famdir / "environment.txt").exists():
                continue
            env = kv(famdir / "environment.txt")
            if env.get("binary_sha256") != fr["binary_sha256"]:
                problems.append(f"block {b}/{famdir.name}: binary {env.get('binary_sha256')}")
            tokens = dict(tok.split("=", 1) for tok in env.get("plan_dir", "").split() if "=" in tok)  # exact tokens, not substrings
            expected_tokens = [("factorization", fr.get("factorization", "qr")), ("transport", "direct_src"), ("repetitions", "1"), ("shuf_seed", str(b)), ("energy_batch_repetitions", "1")]
            if fr.get("factorization", "qr") == "qr":
                expected_tokens.append(("qr_buffers", str(fr.get("qr_buffers", "region"))))
            for key, val in expected_tokens:
                if tokens.get(key) != val:
                    problems.append(f"block {b}/{famdir.name}: environment {key}={tokens.get(key)!r} (expected {val!r})")
            if (famdir / "status.txt").read_text().strip() != "PASS" if (famdir / "status.txt").exists() else True:
                problems.append(f"block {b}/{famdir.name}: status not PASS")
            for run in sorted((famdir / "runs").glob("*/")) if (famdir / "runs").exists() else []:
                name = run.name
                if name not in timed:
                    continue
                found.setdefault(name, []).append(run)
        for name in timed:
            runs = found.get(name, [])
            if len(runs) != 1:
                problems.append(f"block {b}: {name} timed {len(runs)} times (expected 1)"); continue
            run = runs[0]
            fam = run.parent.parent
            used = fam / "plans" / f"{name}.csv"
            if not used.exists() or sha(used) != fr["plans"][name]["plan_sha256"]:
                problems.append(f"block {b}: {name} plan file missing or not the frozen plan")
            s = kv(run / "summary.txt") if (run / "summary.txt").exists() else {}
            for k, v in {"status": "PASS", "mode": "measurement", "transport": "DIRECT_P2P_SRC_STREAM", "task_capture": "inline", "publish_mode": "none",
                         "factorization": fr["factorization"], "warmup_iterations": "1", "measured_iterations": "1"}.items():
                if s.get(k) != v:
                    problems.append(f"block {b}: {name} summary {k}={s.get(k)!r}")
            if not (run / "region_edges.csv").exists() or sha(run / "region_edges.csv") != fr["plans"][name]["structure_sha256"]:
                problems.append(f"block {b}: {name} structure differs from the materialized (frozen) structure")
            rows = list(csv.DictReader(open(run / "raw_runs.csv"))) if (run / "raw_runs.csv").exists() else []
            meas = [r for r in rows if r["warmup"] == "0"]
            if len(rows) != 2 or len(meas) != 1 or any(r["batch_repetitions"] != "1" for r in rows):
                problems.append(f"block {b}: {name} raw_runs rows {len(rows)} (measured {len(meas)})"); continue
            t, e = float(meas[0]["makespan_ms"]), float(meas[0]["total_gpu_energy_mj"]) / 1000
            if not (math.isfinite(t) and t > 0 and math.isfinite(e) and e > 0):
                problems.append(f"block {b}: {name} non-finite time or energy"); continue
            samples[name].append((t, e))
    short = {p: len(v) for p, v in samples.items() if len(v) != nb}
    if short:
        problems.append(f"plans without {nb} valid measurements: {short}")
    for x in problems[:60]:
        print("   ", x)
    if problems and not a.relaxed:
        sys.exit(f"STOP: NOT A FORMAL RESULT -- {len(problems)} integrity problems")
    print(f"  {nb} blocks x {len(timed)} plans checked; problems {len(problems)}{' (RELAXED)' if problems else ''}")
    print("== 2. medians over blocks")
    med = {}
    for p_, v in samples.items():
        if not v:
            continue
        T, E = [x[0] for x in v], [x[1] for x in v]
        med[p_] = (st.median(T), st.median(E))
        fz = fr["plans"][p_]["frozen"]
        print(f"  {p_:24s} n={len(v)} T {med[p_][0]:9.1f} ms (cv {100 * st.pstdev(T) / st.median(T):.2f}%)  E {med[p_][1]:8.1f} J | frozen T {fz['time_ms']:9.1f} "
              f"({100 * (fz['time_ms'] / med[p_][0] - 1):+5.2f}%)  E {fz['energy_mj'] / 1000:8.1f} ({100 * (fz['energy_mj'] / 1000 / med[p_][1] - 1):+5.2f}%)")
    ref = fr["reference"]["plan"]
    if ref not in med:
        sys.exit("STOP: no measured reference")
    t_ref, e_ref = med[ref]
    print(f"== 3-4. selected roles against the hardware deadline (reference {ref}: {t_ref:.1f} ms, {e_ref:.1f} J)")
    for role in fr["roles"]:
        p_ = role.get("plan")
        if not p_ or p_ not in med:
            print(f"  {role['role']:14s}: no plan / not measured"); continue
        dl = (1 + role["slack_pct"] / 100) * t_ref
        t, e = med[p_]
        cls = "strict" if t <= dl else ("within 1% tolerance" if t <= (1 + TOL) * dl else "LATE")
        others = ", ".join(f"{100 * (e / med[c][1] - 1):+.1f}% vs {c}" for c in fr["controls"] if c in med and c != ref)
        print(f"  {role['role']:14s} {p_:24s} deadline {dl:9.1f} | T {t:9.1f} ({100 * (t / t_ref - 1):+.2f}% vs ref) -> {cls:20s} | E {e:8.1f} = {100 * (e / e_ref - 1):+.1f}% vs {ref}"
              + (f"; {others}" if others else "") + f" | predicted margin {100 * role.get('predicted_margin', float('nan')):.2f}%")
    errs_t = [abs(fr["plans"][p_]["frozen"]["time_ms"] / med[p_][0] - 1) * 100 for p_ in med]
    errs_e = [abs(fr["plans"][p_]["frozen"]["energy_mj"] / 1000 / med[p_][1] - 1) * 100 for p_ in med]
    print(f"== 5. frozen prediction error: time MAPE {st.mean(errs_t):.2f}% (max {max(errs_t):.2f}%), energy MAPE {st.mean(errs_e):.2f}% (max {max(errs_e):.2f}%)")
    print("Reading: a late role is late; no energy regret is computed for it. Tolerance is reported, never used as feasibility.")


if __name__ == "__main__":
    main()
