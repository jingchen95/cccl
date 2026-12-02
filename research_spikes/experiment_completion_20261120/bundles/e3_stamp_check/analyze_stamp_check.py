#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Analysis of the bounded E3 window-stamp check (declared before the run, 2026-11-21). States F (frozen executor), N (stamp
build, flag off), S (stamp build, --window-stamps). Checks, in order:
  C1 correctness   every state x plan VERIFY item: rc 0, status=PASS, verification_failures=0
  C2 completeness  every ORDER.csv item ran with rc 0 and status=PASS (NOT_RUN and failures are listed, never dropped)
  C3 stamps        S items (timed and verify) have window_stamps.csv with one row per iteration, ordered, inside the process
                   bounds, and |wall duration - native makespan| <= STAMP_TOL_MS; F and N items have NO window_stamps.csv
  C4 coverage      every stamped window is bracketed by counter-update points on all 4 GPUs of the external monitor
                   (common_window_energy.py status OK). Native counter energy vs external estimates B and A: diagnostic only
  C5 control       per plan, the clock-transition sequence (iteration, region, gpu, old, new, synchronized_regions) of every
                   timed and verify item equals that of the first F item; per-iteration counts equal raw_runs dvfs_transitions
  C6 timing        per plan and cycle, measured-replay makespan differences S-F, N-F, S-N. FLAG (explain or reduce before
                   pinning) when all three cycle differences share a sign AND |median difference| exceeds the range of the
                   baseline state's makespan across the three cycles. Three cycles are limited perturbation evidence, not an
                   equivalence test; no flag is NOT proof of zero overhead.
  C7 energy        native counter energy per item and S-F differences: reported only. The ~100 ms counter period cannot
                   establish energy equivalence; no threshold is applied.
Verdict: FAIL if any of C1-C5 fails; EXPLAIN_BEFORE_PIN if C6 flags; otherwise READY_TO_PIN.
  usage: analyze_stamp_check.py TOP --estimator common_window_energy.py [--out DIR]"""
import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

STAMP_TOL_MS = 0.1
PLANS = ("heft_k4_fmax", "own_k4_dp_s5")
STATES = ("F", "N", "S")


def rows(path):
    return list(csv.DictReader(open(path))) if path.exists() else []


def read_kv(path):
    out = {}
    if path.exists():
        for line in open(path):
            if "=" in line:
                k, v = line.rstrip("\n").split("=", 1)
                out.setdefault(k, v)
    return out


def item(d, state, plan):
    run = d / "runs" / plan
    rc_file = d / "rc.txt"
    summary = read_kv(run / "summary.txt")
    raw = rows(run / "raw_runs.csv")
    trans = rows(run / "dvfs_transitions.csv")
    stamps = rows(run / "window_stamps.csv")
    seq = [(t["iteration"], t["region_id"], t["gpu"], t["old_mhz"], t["new_mhz"], t["synchronized_regions"]) for t in trans]
    per_iter = {}
    for t in trans:
        per_iter[t["iteration"]] = per_iter.get(t["iteration"], 0) + 1
    measured = [r for r in raw if r["warmup"] == "0"]
    warm = [r for r in raw if r["warmup"] == "1"]
    def f(p):
        try:
            return float(open(p).read().strip())
        except (OSError, ValueError):
            return None
    return {
        "dir": str(d), "state": state, "plan": plan,
        "rc": open(rc_file).read().strip() if rc_file.exists() else "missing",
        "status": summary.get("status", "missing"), "verification_failures": summary.get("verification_failures", ""),
        "raw": raw, "stamps": stamps, "seq": seq, "trans": trans,
        "counts_ok": all(per_iter.get(r["iteration"], 0) == int(r["dvfs_transitions"]) for r in raw) if raw else False,
        "makespan_ms": float(measured[0]["makespan_ms"]) if measured else None,
        "warmup_makespan_ms": float(warm[0]["makespan_ms"]) if warm else None,
        "native_energy_j": float(measured[0]["total_gpu_energy_mj"]) / 1000 if measured else None,
        "process_start": f(d / "process_start_epoch.txt"), "process_end": f(d / "process_end_epoch.txt"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("top", type=Path)
    ap.add_argument("--estimator", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out_dir = a.out or a.top / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = {k: [] for k in ("C1", "C2", "C3", "C4", "C5")}

    verify = [item(a.top / "verify" / f"{s}_{p}", s, p) for p in PLANS for s in STATES]
    for v in verify:
        if not (v["rc"] == "0" and v["status"] == "PASS" and v["verification_failures"] == "0"):
            problems["C1"].append(f"{v['state']} {v['plan']} rc={v['rc']} status={v['status']} failures={v['verification_failures']}")

    timed = []
    for r in rows(a.top / "order_actual.csv"):
        if not r["status"].startswith("rc"):
            problems["C2"].append(f"cycle {r['cycle']} pos {r['position']} {r['state']} {r['plan']}: {r['status']}")
            continue
        it = item(a.top / f"cycle_{r['cycle']}" / f"{r['position']}_{r['state']}_{r['plan']}", r["state"], r["plan"])
        it["cycle"], it["position"] = int(r["cycle"]), int(r["position"])
        timed.append(it)
        if not (it["rc"] == "0" and it["status"] == "PASS" and it["makespan_ms"] is not None):
            problems["C2"].append(f"cycle {r['cycle']} pos {r['position']} {r['state']} {r['plan']}: rc={it['rc']} status={it['status']}")
    frozen = rows(a.top / "order_frozen.csv")
    if len(frozen) != 18 or [(r["cycle"], r["position"], r["state"], r["plan"]) for r in frozen] != [
            (r["cycle"], r["position"], r["state"], r["plan"]) for r in rows(a.top / "order_actual.csv")]:
        problems["C2"].append("actual order differs from the frozen ORDER.csv (or not 18 items)")

    # C3 + C4: stamps and external-monitor coverage
    stamp_rows, windows = [], []
    for it in verify + timed:
        label = f"{'verify' if 'cycle' not in it else 'c%d_p%d' % (it['cycle'], it['position'])}_{it['state']}_{it['plan']}"
        if it["state"] != "S":
            if it["stamps"]:
                problems["C3"].append(f"{label}: window_stamps.csv written with the flag off")
            continue
        if len(it["stamps"]) != len(it["raw"]) or not it["raw"]:
            problems["C3"].append(f"{label}: {len(it['stamps'])} stamp rows for {len(it['raw'])} iterations")
            continue
        previous_end = None
        for s, r in zip(it["stamps"], it["raw"]):
            w0, w1 = int(s["wall_start_ns"]), int(s["wall_end_ns"])
            s0, s1 = int(s["steady_start_ns"]), int(s["steady_end_ns"])
            native = float(r["makespan_ms"])
            wall_ms, steady_ms = (w1 - w0) / 1e6, (s1 - s0) / 1e6
            ok = (w1 > w0 and s["iteration"] == r["iteration"] and abs(wall_ms - native) <= STAMP_TOL_MS
                  and abs(steady_ms - native) <= STAMP_TOL_MS and (previous_end is None or w0 > previous_end)
                  and it["process_start"] is not None and it["process_end"] is not None
                  and it["process_start"] < w0 / 1e9 < w1 / 1e9 < it["process_end"])
            previous_end = w1
            in_window = sum(1 for t in it["trans"] if t["iteration"] == s["iteration"] and s0 <= int(t["start_ns"]) <= s1)
            n_iter = sum(1 for t in it["trans"] if t["iteration"] == s["iteration"])
            stamp_rows.append({"label": f"{label}_it{s['iteration']}", "warmup": s["warmup"], "native_makespan_ms": native,
                               "wall_duration_ms": wall_ms, "steady_duration_ms": steady_ms,
                               "wall_minus_native_ms": wall_ms - native, "transitions_in_window": in_window,
                               "transitions_iteration": n_iter, "ok": ok})
            if not ok:
                problems["C3"].append(f"{label} iteration {s['iteration']}: stamp check failed (wall {wall_ms:.4f} ms, native {native:.4f} ms)")
            windows.append((Path(it["dir"]) / "monitor", f"{label}_it{s['iteration']}", w0 / 1e9, w1 / 1e9,
                            float(r["total_gpu_energy_mj"]) / 1000))
    est_rows = []
    for mon, label, t0, t1, native_j in windows:
        wfile = out_dir / f"windows_{label}.csv"
        efile = out_dir / f"estimator_{label}.csv"
        with open(wfile, "w") as f:
            f.write(f"label,t0_epoch_s,t1_epoch_s\n{label},{t0!r},{t1!r}\n")
        rc = subprocess.run([sys.executable, "-I", str(a.estimator), str(mon), str(wfile), "--out", str(efile)],
                            capture_output=True, text=True).returncode
        e = rows(efile)[0] if efile.exists() and rows(efile) else {"status": f"ESTIMATOR_RC_{rc}"}
        rec = {"label": label, "status": e.get("status"), "native_counter_j": native_j,
               "external_B_j": e.get("energy_B_update_points_j", ""), "external_A_j": e.get("energy_A_raw_samples_j", ""),
               "max_update_bracket_ms": e.get("max_update_bracket_ms", "")}
        if rec["status"] == "OK":
            rec["B_minus_native_pct"] = 100 * (float(rec["external_B_j"]) / native_j - 1)
            rec["A_minus_B_pct_of_B"] = float(e["A_minus_B_pct_of_B"])
        else:
            problems["C4"].append(f"{label}: {rec['status']}")
        est_rows.append(rec)

    # C5: control sequence
    control = []
    for plan in PLANS:
        ref = next((it for it in timed if it["plan"] == plan and it["state"] == "F"), None)
        for it in [v for v in verify if v["plan"] == plan] + [t for t in timed if t["plan"] == plan]:
            same = ref is not None and it["seq"] == ref["seq"]
            control.append({"plan": plan, "state": it["state"], "item": it["dir"].split("/")[-1], "transitions": len(it["seq"]),
                            "same_sequence_as_first_F": same, "per_iteration_counts_match_raw": it["counts_ok"]})
            if not same or not it["counts_ok"]:
                problems["C5"].append(f"{plan} {it['dir'].split('/')[-1]}: same_sequence={same} counts_ok={it['counts_ok']}")

    # C6 + C7
    by = {(t["plan"], t["state"], t["cycle"]): t for t in timed if t["makespan_ms"] is not None}
    timing, flags = [], []
    for plan in PLANS:
        for x, y in (("S", "F"), ("N", "F"), ("S", "N")):
            d_ms = [by[(plan, x, c)]["makespan_ms"] - by[(plan, y, c)]["makespan_ms"] for c in (1, 2, 3)
                    if (plan, x, c) in by and (plan, y, c) in by]
            d_j = [by[(plan, x, c)]["native_energy_j"] - by[(plan, y, c)]["native_energy_j"] for c in (1, 2, 3)
                   if (plan, x, c) in by and (plan, y, c) in by]
            base = [by[(plan, y, c)]["makespan_ms"] for c in (1, 2, 3) if (plan, y, c) in by]
            if len(d_ms) < 3:
                timing.append({"plan": plan, "comparison": f"{x}-{y}", "cycles": len(d_ms), "flag": "INCOMPLETE"})
                continue
            med = statistics.median(d_ms)
            base_range = max(base) - min(base)
            same_sign = all(v > 0 for v in d_ms) or all(v < 0 for v in d_ms)
            flag = same_sign and abs(med) > base_range
            ref_med = statistics.median(base)
            timing.append({"plan": plan, "comparison": f"{x}-{y}", "cycles": 3, "diff_ms": d_ms, "median_diff_ms": med,
                           "median_diff_pct": 100 * med / ref_med, "baseline_range_ms": base_range, "same_sign": same_sign,
                           "flag": "FLAG" if flag else "none", "energy_diff_j": d_j,
                           "median_energy_diff_pct": 100 * statistics.median(d_j) / statistics.median(
                               [by[(plan, y, c)]["native_energy_j"] for c in (1, 2, 3)])})
            if flag:
                flags.append(f"{plan} {x}-{y}: median {med:+.3f} ms, all cycles same sign, baseline range {base_range:.3f} ms")

    failed = [k for k, v in problems.items() if v]
    verdict = "FAIL" if failed else ("EXPLAIN_BEFORE_PIN" if flags else "READY_TO_PIN")
    if any(t.get("flag") == "INCOMPLETE" for t in timing) and not failed:
        verdict = "FAIL"
        failed.append("C6 incomplete")

    for name, data in (("stamps.csv", stamp_rows), ("estimator.csv", est_rows), ("control.csv", control)):
        if data:
            with open(out_dir / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n"); w.writeheader(); w.writerows(data)
    with open(out_dir / "items.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kind", "cycle", "position", "state", "plan", "rc", "status", "warmup_makespan_ms", "makespan_ms", "native_energy_j"])
        for it in verify:
            w.writerow(["verify", "", "", it["state"], it["plan"], it["rc"], it["status"], it["warmup_makespan_ms"], it["makespan_ms"], it["native_energy_j"]])
        for it in timed:
            w.writerow(["timed", it["cycle"], it["position"], it["state"], it["plan"], it["rc"], it["status"], it["warmup_makespan_ms"], it["makespan_ms"], it["native_energy_j"]])
    result = {"verdict": verdict, "failed_checks": failed, "problems": problems, "c6_flags": flags, "timing": timing,
              "stamp_tolerance_ms": STAMP_TOL_MS, "n_timed": len(timed), "n_verify": len(verify)}
    json.dump(result, open(out_dir / "analysis.json", "w"), indent=1)

    print(f"verdict={verdict}")
    for k, v in problems.items():
        print(f"{k} {'PASS' if not v else 'FAIL'}" + ("".join(f"\n  - {p}" for p in v)))
    if stamp_rows:
        print(f"C3 stamped windows={len(stamp_rows)} max|wall-native|={max(abs(r['wall_minus_native_ms']) for r in stamp_rows):.4f} ms")
    ok_est = [r for r in est_rows if r["status"] == "OK"]
    if ok_est:
        print(f"C4 bracketed={len(ok_est)}/{len(est_rows)} max_update_bracket_ms={max(float(r['max_update_bracket_ms']) for r in ok_est):.1f}"
              f" B-native %: [{min(r['B_minus_native_pct'] for r in ok_est):+.3f}, {max(r['B_minus_native_pct'] for r in ok_est):+.3f}]"
              f" A-B %: [{min(r['A_minus_B_pct_of_B'] for r in ok_est):+.3f}, {max(r['A_minus_B_pct_of_B'] for r in ok_est):+.3f}] (diagnostic)")
    for t in timing:
        if t.get("cycles") == 3:
            print(f"C6 {t['plan']} {t['comparison']}: diffs_ms={[round(v, 3) for v in t['diff_ms']]} median={t['median_diff_ms']:+.3f} ms"
                  f" ({t['median_diff_pct']:+.3f}%) baseline_range={t['baseline_range_ms']:.3f} ms flag={t['flag']}"
                  f" | C7 energy diffs_j={[round(v, 2) for v in t['energy_diff_j']]} median {t['median_energy_diff_pct']:+.3f}% (report only)")
        else:
            print(f"C6 {t['plan']} {t['comparison']}: INCOMPLETE ({t['cycles']} cycles)")
    return 0 if verdict != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
