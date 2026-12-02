#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Analysis of the DEFT-R smoke (declared before the run, 2026-11-28). Diagnostic only: no plan selection, no formal claim.
Checks:
  S1 every DEFT process rc 0 and [PDPOTRF] ELAPSED present; CHECK_RESULT=1 items print no [POTRS] RESIDUAL failure
     (07-cholesky prints it only when the residual is >= 0.01; its assert is compiled out by -DNDEBUG)
  S2 DEFT windows [KERNEL_START, KERNEL_START + ELAPSED] and our stamped measured window are bracketed by counter-update
     points on all 4 GPUs (common_window_energy.py status OK); energies B (primary) and A (sensitivity) reported
  S3 each energy_aware item wrote a DEFT-R decision log with one row per factorisation task (816)
  S4 the DAG exported by the HEFT item equals the paper DOT used as CUDASTF_TASK_DAG (node labels and edges)
  S5 our heft_k4_fmax verify PASS and window_stamps.csv present
Reported, not judged: per objective, cap-active decisions, ready-count distribution, rejections by slack vs cap, chosen MHz
histogram (an all-max outcome is reported as measured and explained from the decision rows); oracle schedule frequencies;
DEFT-R rank-fallback uses; timed makespans/energies.
  usage: analyze_smoke.py TOP --bundle BUNDLE [--out DIR]"""
import argparse
import collections
import csv
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path


def dot_graph(path):
    nodes, edges = {}, set()
    for line in open(path):
        m = re.search(r'"NODE_(\d+)"\s*->\s*"NODE_(\d+)"', line)
        if m:
            edges.add((int(m.group(1)), int(m.group(2))))
            continue
        m = re.search(r'"NODE_(\d+)"\s*.*?label="([^"\\]+)', line)
        if m:
            nodes[int(m.group(1))] = m.group(2)
    return nodes, edges


def estimate(estimator, mon, label, t0, t1, out_dir):
    w = out_dir / f"windows_{label}.csv"
    e = out_dir / f"estimator_{label}.csv"
    w.write_text(f"label,t0_epoch_s,t1_epoch_s\n{label},{t0!r},{t1!r}\n")
    subprocess.run([sys.executable, "-I", str(estimator), str(mon), str(w), "--out", str(e)], capture_output=True, text=True)
    rows = list(csv.DictReader(open(e))) if e.exists() else []
    return rows[0] if rows else {"status": "ESTIMATOR_FAILED"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("top", type=Path)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or a.top / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    est = a.bundle / "tools" / "common_window_energy.py"
    problems = collections.defaultdict(list)
    items, decisions, oracles = [], {}, {}
    for kind in ("verify", "timed"):
        for d in sorted((a.top / kind).glob("*")) if (a.top / kind).exists() else []:
            if not d.is_dir():
                continue
            label = d.name
            rc = (d / "rc.txt").read_text().strip() if (d / "rc.txt").exists() else "missing"
            so = (d / "stdout.txt").read_text(errors="replace") if (d / "stdout.txt").exists() else ""
            se = (d / "stderr.txt").read_text(errors="replace") if (d / "stderr.txt").exists() else ""
            m1 = re.search(r"KERNEL_START_TIMESTAMP:(\d+)", so)
            m3 = re.search(r"\[PDPOTRF\] ELAPSED: ([0-9.eE+-]+) ms", so)
            residual_fail = "[POTRS] RESIDUAL" in se
            it = {"kind": kind, "label": label, "rc": rc, "elapsed_ms": float(m3.group(1)) if m3 else None,
                  "residual_failure_line": residual_fail,
                  "deft_r_stderr": [l for l in se.splitlines() if l.startswith("DEFT-R:")],
                  "tasks_scheduled": (re.search(r"Tasks scheduled: (\d+)", se) or [None, None])[1]}
            if rc != "0" or not m3 or (kind == "verify" and residual_fail):
                problems["S1"].append(f"{kind}/{label}: rc={rc} elapsed={'yes' if m3 else 'no'} residual_failure={residual_fail}")
            if m1 and m3:
                t0 = int(m1.group(1)) / 1000
                e = estimate(est, d, f"{kind}_{label}", t0, t0 + float(m3.group(1)) / 1000, out)
                it.update({"window_status": e.get("status"), "energy_B_j": e.get("energy_B_update_points_j"),
                           "energy_A_j": e.get("energy_A_raw_samples_j"), "max_update_bracket_ms": e.get("max_update_bracket_ms")})
                if e.get("status") != "OK":
                    problems["S2"].append(f"{kind}/{label}: {e.get('status')}")
            items.append(it)
            if label.startswith("R_"):
                f = d / "decisions.csv"
                if not f.exists():
                    problems["S3"].append(f"{kind}/{label}: no decisions.csv")
                    continue
                rows = list(csv.DictReader(open(f)))
                if len(rows) != 816:
                    problems["S3"].append(f"{kind}/{label}: {len(rows)} decision rows, expected 816")
                ready = [int(r["ready"]) for r in rows]
                cap = [r for r in rows if r["cap"] == "1"]
                chosen = collections.Counter(int(r["chosen_mhz"]) for r in rows)
                by_cap = {flag: collections.Counter(int(r["chosen_mhz"]) for r in rows if r["cap"] == flag) for flag in ("0", "1")}
                zero_slack = sum(1 for r in rows if float(r["slack_ms"]) <= 1e-9)
                decisions[f"{kind}/{label}"] = {
                    "rows": len(rows), "cap_active": len(cap),
                    "ready_min_median_max": [min(ready), statistics.median(ready), max(ready)] if ready else None,
                    "zero_slack_tasks": zero_slack,
                    "rejected_by_cap_total": sum(int(r["rejected_cap"]) for r in rows),
                    "rejected_by_slack_total": sum(int(r["rejected_slack"]) for r in rows),
                    "chosen_infeasible": sum(1 for r in rows if r["chosen_feasible"] != "1"),
                    "chosen_mhz": dict(sorted(chosen.items())),
                    "chosen_mhz_cap_off": dict(sorted(by_cap["0"].items())), "chosen_mhz_cap_on": dict(sorted(by_cap["1"].items())),
                    "fraction_at_2520": chosen.get(2520, 0) / len(rows) if rows else None,
                    "chosen_differs_from_previous": sum(1 for r in rows if r["chosen_mhz"] != r["previous_mhz"]),
                    "rank_fallback": list(csv.DictReader(open(str(f) + ".rank_fallback.csv"))) if Path(str(f) + ".rank_fallback.csv").exists() else None}
            if label.startswith(("G_", "PT_")):
                f = d / "schedule.csv"
                if f.exists():
                    rows = list(csv.reader(open(f)))
                    header = rows[0] if rows else []
                    cols = [i for i, h in enumerate(header) if "freq" in h.lower() and "mem" not in h.lower()]
                    hist = collections.Counter(r[cols[0]] for r in rows[1:] if cols and len(r) > cols[0])
                    oracles[f"{kind}/{label}"] = {"rows": len(rows) - 1, "header": header, "gpu_freq_histogram": dict(hist)}
                else:
                    oracles[f"{kind}/{label}"] = {"schedule_csv": "missing"}
    exported = a.top / "verify" / "heft" / "dag.dot"
    dot_check = "missing export"
    if exported.exists():
        n1, e1 = dot_graph(exported)
        n2, e2 = dot_graph(a.bundle / "inputs" / "cholesky_32768_2048.dot")
        same = n1 == n2 and e1 == e2
        dot_check = "IDENTICAL" if same else f"DIFFERENT nodes {len(n1)} vs {len(n2)}, edges {len(e1)} vs {len(e2)}, label mismatches {sum(1 for k in n2 if n1.get(k) != n2[k])}"
        if not same:
            problems["S4"].append(dot_check)
    else:
        problems["S4"].append(dot_check)
    ours = {}
    for kind in ("verify", "timed"):
        d = a.top / "ours" / kind
        run = d / "runs" / "heft_k4_fmax"
        rc = (d / "rc.txt").read_text().strip() if (d / "rc.txt").exists() else "missing"
        summ = (run / "summary.txt").read_text() if (run / "summary.txt").exists() else ""
        st = list(csv.DictReader(open(run / "window_stamps.csv"))) if (run / "window_stamps.csv").exists() else []
        raw = list(csv.DictReader(open(run / "raw_runs.csv"))) if (run / "raw_runs.csv").exists() else []
        rec = {"rc": rc, "status": (re.search(r"status=(\w+)", summ) or [None, None])[1], "stamped_windows": len(st)}
        meas = [s for s in st if s["warmup"] == "0"]
        if meas:
            s = meas[0]
            e = estimate(est, d / "monitor", f"ours_{kind}", int(s["wall_start_ns"]) / 1e9, int(s["wall_end_ns"]) / 1e9, out)
            native = [r for r in raw if r["warmup"] == "0"]
            rec.update({"makespan_ms": float(s["makespan_ms"]), "window_status": e.get("status"),
                        "energy_B_j": e.get("energy_B_update_points_j"), "energy_A_j": e.get("energy_A_raw_samples_j"),
                        "native_counter_j": float(native[0]["total_gpu_energy_mj"]) / 1000 if native else None})
            if e.get("status") != "OK":
                problems["S2"].append(f"ours/{kind}: {e.get('status')}")
        if rc != "0" or rec["status"] != "PASS" or not meas:
            problems["S5"].append(f"ours/{kind}: rc={rc} status={rec['status']} stamped={len(st)}")
        ours[kind] = rec
    verdict = "SMOKE_PASS" if not problems else "SMOKE_ISSUES"
    res = {"verdict": verdict, "problems": dict(problems), "items": items, "decisions": decisions, "oracles": oracles,
           "dag_export_vs_paper_dot": dot_check, "ours": ours}
    json.dump(res, open(out / "analysis.json", "w"), indent=1)
    print(f"verdict={verdict}")
    for k in ("S1", "S2", "S3", "S4", "S5"):
        print(f"{k} {'PASS' if not problems.get(k) else 'ISSUE'}" + "".join(f"\n  - {p}" for p in problems.get(k, [])))
    print(f"DAG export vs paper DOT: {dot_check}")
    for it in items:
        print(f"{it['kind']:6s} {it['label']:10s} rc={it['rc']} ELAPSED={it['elapsed_ms']} ms window={it.get('window_status')} "
              f"E_B={str(it.get('energy_B_j'))[:8]} J E_A={str(it.get('energy_A_j'))[:8]} J residual_fail={it['residual_failure_line']}")
    for k, v in decisions.items():
        print(f"decisions {k}: rows={v['rows']} cap_active={v['cap_active']} ready[min,med,max]={v['ready_min_median_max']} "
              f"zero_slack={v['zero_slack_tasks']} rej_cap={v['rejected_by_cap_total']} rej_slack={v['rejected_by_slack_total']} "
              f"at2520={v['fraction_at_2520']:.3f} chosen={v['chosen_mhz']}")
    for k, v in oracles.items():
        print(f"oracle {k}: {v}")
    for k, v in ours.items():
        print(f"ours {k}: {v}")
    return 0 if verdict == "SMOKE_PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
