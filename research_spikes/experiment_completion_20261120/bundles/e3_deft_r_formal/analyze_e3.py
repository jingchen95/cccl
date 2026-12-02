#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""E3 analysis, DEFT-R version (declared before timing, 2026-11-28; from ../e3_deft_formal/analyze_e3.py). Per item and block:
  ours: TOP/block_<b>/<pos>_O_<plan>/runs/<plan>/{raw_runs.csv, window_stamps.csv}, monitor in .../monitor
  DEFT: TOP/block_<b>/<pos>_D_<label>/{stdout.txt, rc.txt, power_gpu*.csv}
Both systems: time = native window duration (ours: measured-replay makespan = stamped window; DEFT: event-timed
[PDPOTRF] ELAPSED); energy = tools/common_window_energy.py over the window (ours: stamped wall edges; DEFT:
[KERNEL_START, KERNEL_START + ELAPSED]) on the same external monitor, method B primary, method A reported as sensitivity.
Native counters (ours) are diagnostics. A window the monitor does not bracket on every GPU is invalid for that block
(reported, never extrapolated). r = 1: one measured window per item and block; statistics are medians over the 5 blocks.
Deadlines: D(s) = (1+s) x median_b T[b, our reference], classified on unrounded values; paired-block counts reported too.
Retrospective comparators (chosen after measurement from a declared finite set):
  - best strictly feasible DEFT: over the NATIVE DEFT-R objectives only (block_orders.json native_deft)
  - best strictly feasible configuration in the declared baseline pool: over all DEFT items incl. heft, HEFT-G, HEFT-PT
  - equal-time view: for each native DEFT-R item, our measured plan with the lowest median energy among those whose median
    time does not exceed that item's median time (retrospective; reported with both medians)
Also reported per item: median over blocks of E*T, E*T^2, E^2*T (DEFT's objectives), and the A-B sensitivity range.
Exit 3 if the order differs from the frozen one or a block directory is missing.
  usage: analyze_e3.py TOP --estimator common_window_energy.py [--out DIR]"""
import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

SLACKS = [5.0, 10.0, 15.0]


def estimate(estimator, mon, label, t0, t1, scratch):
    if {p.name for p in mon.glob("power_gpu*.csv")} != {f"power_gpu{i}.csv" for i in range(4)}:
        return {"status": "MISSING_FOUR_GPU_TRACES"}
    w = scratch / f"w_{label}.csv"
    e = scratch / f"e_{label}.csv"
    w.write_text(f"label,t0_epoch_s,t1_epoch_s\n{label},{t0!r},{t1!r}\n")
    subprocess.run([sys.executable, "-I", str(estimator), str(mon), str(w), "--out", str(e)], capture_output=True, text=True)
    rows = list(csv.DictReader(open(e))) if e.exists() else []
    if len(rows) != 1:
        return {"status": "ESTIMATOR_FAILED"}
    result = rows[0]
    if result["status"] == "OK" and not (
        result["gpus"] == "4" and all(math.isfinite(float(result[key])) and float(result[key]) > 0
                                      for key in ("energy_A_raw_samples_j", "energy_B_update_points_j"))
    ):
        return {"status": "INVALID_ENERGY_WINDOW"}
    return result


def ours_rows(d, plan, est, scratch, label):
    run = d / "runs" / plan
    rc = (d / "rc.txt").read_text().strip() if (d / "rc.txt").exists() else "missing"
    raw = list(csv.DictReader(open(run / "raw_runs.csv"))) if (run / "raw_runs.csv").exists() else []
    st = list(csv.DictReader(open(run / "window_stamps.csv"))) if (run / "window_stamps.csv").exists() else []
    m = [r for r in raw if r["warmup"] == "0"]
    s = [r for r in st if r["warmup"] == "0"]
    if rc != "0" or len(m) != 1 or len(s) != 1:
        return {"valid": False, "rc": rc, "reason": "missing measured replay or stamps"}
    e = estimate(est, d / "monitor", label, int(s[0]["wall_start_ns"]) / 1e9, int(s[0]["wall_end_ns"]) / 1e9, scratch)
    out = {"rc": rc, "valid": e.get("status") == "OK", "window_status": e.get("status"), "time_ms": float(m[0]["makespan_ms"]),
           "native_counter_energy_j": float(m[0]["total_gpu_energy_mj"]) / 1000}
    if out["valid"]:
        out["energy_j"] = float(e["energy_B_update_points_j"])
        out["energy_A_j"] = float(e["energy_A_raw_samples_j"])
    w = [r for r in raw if r["warmup"] == "1"]
    if len(w) == 1:
        out["first_replay_time_ms"] = float(w[0]["makespan_ms"])
    return out


TASKS = 816
ORACLE_CONTROLS = {"G_energy", "PT_energy"}
ELAPSED = re.compile(r"^\[PDPOTRF\] ELAPSED: ([0-9.eE+-]+) ms", re.MULTILINE)


def factorization_tasks(path):
    pattern = r'^"NODE_(\d+)"\s*\[.*?label="(DPOTRF|DTRSM|DSYRK|DGEMM)\\n'
    tasks = dict(re.findall(pattern, path.read_text(), re.MULTILINE))
    if len(tasks) != TASKS:
        raise ValueError(f"paper DOT: expected {TASKS} factorization tasks, found {len(tasks)}")
    return tasks


def verification_passed(d):
    return ((d / "rc.txt").is_file() and (d / "rc.txt").read_text().strip() == "0" and
            (d / "stdout.txt").is_file() and ELAPSED.search((d / "stdout.txt").read_text(errors="replace")) is not None and
            (d / "stderr.txt").is_file() and "[POTRS] RESIDUAL" not in (d / "stderr.txt").read_text(errors="replace"))


def scheduling_records(d, stdout, config):
    """Read the factorisation task identities from the policy's declared log."""
    f = d / "decisions.csv"
    if config.startswith("R_"):
        if not f.is_file():
            return []
        with f.open(newline="") as stream:
            return [(row.get("id"), row.get("symbol")) for row in csv.DictReader(stream)]
    return [(task_id, symbol) for symbol, task_id in re.findall(r"TASK '(\w+)' ID[=:] ?(\d+)", stdout)]


def deft_rows(d, est, scratch, label, config, expected_tasks, verified):
    """Check the completed computation and the same four-GPU energy window as in smoke 304887."""
    rc = (d / "rc.txt").read_text().strip() if (d / "rc.txt").exists() else "missing"
    so = (d / "stdout.txt").read_text(errors="replace") if (d / "stdout.txt").exists() else ""
    m1 = re.search(r"KERNEL_START_TIMESTAMP:(\d+)", so)
    m2 = re.search(r"KERNEL_END_TIMESTAMP:(\d+)", so)
    m3 = ELAPSED.search(so)
    tasks = scheduling_records(d, so, config)
    accepted_exit = rc == "0" or (rc == "139" and config in ORACLE_CONTROLS)
    if not (m1 and m2 and m3 and accepted_exit) or len(tasks) != TASKS or dict(tasks) != expected_tasks:
        return {"valid": False, "rc": rc, "scheduling_records": len(tasks),
                "reason": "missing completion markers, unaccepted exit, or task identities differ from paper DOT"}
    t0, el = int(m1.group(1)) / 1000, float(m3.group(1))
    stop = t0 + el / 1000
    try:
        started = float((d / "process_start_epoch.txt").read_text())
        exited = float((d / "process_end_epoch.txt").read_text())
    except (OSError, ValueError):
        return {"valid": False, "rc": rc, "reason": "missing process timing bounds"}
    if not all(math.isfinite(v) for v in (el, started, exited)) or not (el > 0 and started <= t0 <= int(m2.group(1)) / 1000 <= exited and stop <= exited):
        return {"valid": False, "rc": rc, "reason": "measured window falls outside the application process"}
    e = estimate(est, d, label, t0, t0 + el / 1000, scratch)
    window_complete = e.get("status") == "OK"
    out = {"rc": rc, "valid": window_complete and verified,
           "verified": verified, "window_status": e.get("status"), "time_ms": el,
           "post_window_crash": rc == "139", "scheduling_records": len(tasks),
           "native_wall_ms": (int(m2.group(1)) / 1000 - t0) * 1000}
    if not verified:
        out["reason"] = "numerical verification did not pass; diagnostic only"
    if window_complete:
        out["energy_j"] = float(e["energy_B_update_points_j"])
        out["energy_A_j"] = float(e["energy_A_raw_samples_j"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("top", type=Path)
    ap.add_argument("--estimator", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--paper-dot", type=Path, default=Path(__file__).resolve().parent / "inputs/cholesky_32768_2048.dot")
    a = ap.parse_args()
    expected_tasks = factorization_tasks(a.paper_dot)
    bo = json.loads((a.top / "block_orders.json").read_text())
    fr = json.loads((a.top / "freeze" / "frozen_predictions.json").read_text())
    out_dir = a.out or a.top / "analysis"
    out_dir.mkdir(parents=True, exist_ok=False)
    scratch = out_dir / "windows"
    scratch.mkdir()
    problems, actual = [], {}
    if (a.top / "order_actual.csv").exists():
        for r in csv.DictReader(open(a.top / "order_actual.csv")):
            actual.setdefault(r["block"], []).append(r["item"])
    for b, o in bo["block_orders"].items():
        if actual.get(b) != o:
            problems.append(f"block {b}: actual order differs from the frozen order")
    data = {it: {} for it in bo["items"]}
    verified = {it: verification_passed(a.top / "deft_verify" / it[2:]) for it in bo["items"] if it.startswith("D_")}
    for b, o in bo["block_orders"].items():
        for pos, it in enumerate(o, 1):
            d = a.top / f"block_{b}" / f"{pos}_{it}"
            if not d.exists():
                problems.append(f"block {b} {it}: missing directory")
                continue
            lab = f"b{b}_{pos}_{it}"
            data[it][int(b)] = (ours_rows(d, it[2:], a.estimator, scratch, lab) if it.startswith("O_") else
                               deft_rows(d, a.estimator, scratch, lab, it[2:], expected_tasks, verified[it]))
    if problems:
        print("INCOMPLETE: " + "; ".join(problems))
        return 3
    blocks = sorted(int(b) for b in bo["block_orders"])
    ref = "O_" + bo["our_reference"]

    def valid(it):
        return all(data[it].get(b, {}).get("valid") for b in blocks)

    if not valid(ref):
        print("INCOMPLETE: our reference has an invalid block: " + str({b: data[ref].get(b) for b in blocks}))
        return 3
    med = {it: (statistics.median(data[it][b]["time_ms"] for b in blocks), statistics.median(data[it][b]["energy_j"] for b in blocks))
           for it in bo["items"] if valid(it)}
    Tref, Eref = med[ref]
    native = set(bo.get("native_deft", []))
    required = native | {"D_heft", ref} | {"O_" + r["plan"] for r in fr["roles"] if r.get("plan")}
    missing_required = sorted(required - med.keys())
    res = {"stage": "incomplete_diagnostic" if missing_required else "prospective_formal",
           "missing_required": missing_required, "deft_verification": verified,
           "protocol": "5 blocks, r = 1 single-execution window per item and block",
           "energy": "common_window_energy.py method B (primary), A (sensitivity), same external monitor for both systems",
           "our_reference": {"item": ref, "median_time_ms": Tref, "median_energy_j": Eref},
           "items": {}, "planner_roles": [], "best_feasible_native_deft": {}, "best_feasible_baseline_pool": {}, "equal_time_view": {}}
    for it in bo["items"]:
        rec = {"valid_all_blocks": valid(it), "per_block": {b: data[it].get(b) for b in blocks},
               "invalid_blocks": [b for b in blocks if not data[it].get(b, {}).get("valid")],
               "class": "ours" if it.startswith("O_") else ("native_deft" if it in native else "control"),
               "post_window_crash_blocks": [b for b in blocks if data[it].get(b, {}).get("post_window_crash")]}
        if it in med:
            T, E = med[it]
            rec.update({"median_time_ms": T, "median_energy_j": E, "time_vs_our_ref": T / Tref,
                        "energy_change_vs_our_ref_pct_uncredited": 100 * (1 - E / Eref),
                        "median_EDP": statistics.median(data[it][b]["energy_j"] * data[it][b]["time_ms"] / 1e3 for b in blocks),
                        "median_ED2P": statistics.median(data[it][b]["energy_j"] * (data[it][b]["time_ms"] / 1e3) ** 2 for b in blocks),
                        "median_E2DP": statistics.median(data[it][b]["energy_j"] ** 2 * data[it][b]["time_ms"] / 1e3 for b in blocks),
                        "A_minus_B_pct_range": [min(100 * (data[it][b]["energy_A_j"] / data[it][b]["energy_j"] - 1) for b in blocks),
                                                max(100 * (data[it][b]["energy_A_j"] / data[it][b]["energy_j"] - 1) for b in blocks)]})
            for s in SLACKS:
                dl = (1 + s / 100) * Tref
                rec[f"strict_s{s:g}"] = T <= dl
                rec[f"paired_strict_blocks_s{s:g}"] = sum(1 for b in blocks if data[it][b]["time_ms"] <= (1 + s / 100) * data[ref][b]["time_ms"])
        res["items"][it] = rec
    if missing_required:
        (out_dir / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
        print("INCOMPLETE: required configurations without valid blocks: " + ", ".join(missing_required))
        return 3
    for r in fr["roles"]:
        if not r.get("plan"):
            res["planner_roles"].append({"role": r["role"], "plan": None, "note": r.get("note")})
            continue
        it, s = "O_" + r["plan"], r["slack_pct"]
        x = res["items"].get(it, {})
        st = x.get(f"strict_s{s:g}", False)
        res["planner_roles"].append({"role": r["role"], "plan": r["plan"], "slack_pct": s, "strict": st,
                                     "paired_strict_blocks": x.get(f"paired_strict_blocks_s{s:g}"),
                                     "deadline_margin_pct": 100 * (x["median_time_ms"] / ((1 + s / 100) * Tref) - 1) if "median_time_ms" in x else None,
                                     "energy_saving_pct": 100 * (1 - x["median_energy_j"] / Eref) if st else None})
    for s in SLACKS:
        for key, pool in (("best_feasible_native_deft", [i for i in med if i in native]),
                          ("best_feasible_baseline_pool", [i for i in med if i.startswith("D_")])):
            ok = [i for i in pool if res["items"][i].get(f"strict_s{s:g}")]
            best = min(ok, key=lambda i: med[i][1]) if ok else None
            res[key][f"{s:g}"] = {"item": best, "energy_saving_pct": 100 * (1 - med[best][1] / Eref) if best else None,
                                  "label": "retrospective comparator (best of a declared finite set, chosen after measurement)"}
    ours = [i for i in med if i.startswith("O_")]
    for i in sorted(med):
        if i in native:
            cand = [o for o in ours if med[o][0] <= med[i][0]]
            best = min(cand, key=lambda o: med[o][1]) if cand else None
            res["equal_time_view"][i] = {"deft_median_time_ms": med[i][0], "deft_median_energy_j": med[i][1], "our_plan": best,
                                         "our_median_time_ms": med[best][0] if best else None, "our_median_energy_j": med[best][1] if best else None,
                                         "label": "retrospective: our measured plans no slower (median) than this DEFT-R item"}
    (out_dir / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"our reference {ref}: T={Tref:.1f} ms E={Eref:.1f} J (estimator B)")
    for it, x in res["items"].items():
        print(f"  {it:26s} [{x['class']}] " + (f"T={x['median_time_ms']:.1f} E={x['median_energy_j']:.1f} rel={x['time_vs_our_ref']:.4f} EDP={x['median_EDP']:.1f} "
                                               if "median_time_ms" in x else "INVALID ") + f"invalid_blocks={x['invalid_blocks']} post_window_crash_blocks={x['post_window_crash_blocks']}")
    for r in res["planner_roles"]:
        print(f"  planner {r['role']}: {r['plan']} strict={r.get('strict')} ({r.get('paired_strict_blocks')}/5) saving={r.get('energy_saving_pct')}")
    for key in ("best_feasible_native_deft", "best_feasible_baseline_pool"):
        for s, v in res[key].items():
            print(f"  {key} @ {s}% (retrospective): {v['item']} saving={v['energy_saving_pct']}")
    for i, v in res["equal_time_view"].items():
        print(f"  equal-time {i}: DEFT T={v['deft_median_time_ms']:.1f} E={v['deft_median_energy_j']:.1f} | ours {v['our_plan']} E={v['our_median_energy_j']}")
    print("E3_TIMING_ANALYSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
