#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU wiring tests for analyze_stamp_check.py on synthetic runner/monitor outputs (no GPU). Cases:
  1 clean            -> READY_TO_PIN
  2 S slower by 5 ms in every cycle (F range 2 ms)   -> EXPLAIN_BEFORE_PIN (C6 flag)
  3 N writes window_stamps.csv                       -> FAIL (C3)
  4 one S item has a different transition sequence   -> FAIL (C5)
  5 monitor stops before one stamped window ends     -> FAIL (C4 NOT_BRACKETED)"""
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
bundle = here.parent
PLANS = ("heft_k4_fmax", "own_k4_dp_s5")


def write_item(d, state, plan, t_start, makespans, s_shift=0.0, stamps_for_n=False, alt_seq=False, monitor_cut=False):
    run = d / "runs" / plan
    run.mkdir(parents=True)
    (d / "rc.txt").write_text("0\n")
    (run / "summary.txt").write_text("status=PASS\nverification_failures=0\n")
    ntrans = 0 if plan == "heft_k4_fmax" else 3
    raw, stamps, trans = [], [], []
    t = t_start + 5.0
    steady0 = 1_000_000_000_000
    for it, ms in enumerate(makespans):
        ms = ms + (s_shift if state == "S" else 0.0)
        w0 = t
        w1 = t + ms / 1000
        s0 = steady0 + int((w0 - t_start) * 1e9)
        s1 = s0 + int(round(ms * 1e6))
        raw.append([it, 1 if it == 0 else 0, 1, ms, 1200000 + 10 * it, ntrans, 300000, 300000, 300000, 300000 + 10 * it])
        stamps.append([it, 1 if it == 0 else 0, 1, s0, s1, int(round(w0 * 1e9)), int(round(w0 * 1e9)) + int(round(ms * 1e6)), ms])
        for k in range(ntrans):
            new = 2280 if (alt_seq and k == 1) else 2040 + 120 * k
            trans.append([it, k, k % 4, 2520, new, 2520, new, 0, s0 + 1000 * (k + 1), s0 + 1000 * (k + 2)])
        t = w1 + 3.0
    with open(run / "raw_runs.csv", "w") as f:
        f.write("iteration,warmup,batch_repetitions,makespan_ms,total_gpu_energy_mj,dvfs_transitions,gpu0_energy_mj,gpu1_energy_mj,gpu2_energy_mj,gpu3_energy_mj\n")
        csv.writer(f, lineterminator="\n").writerows(raw)
    with open(run / "dvfs_transitions.csv", "w") as f:
        f.write("iteration,region_id,gpu,old_mhz,new_mhz,observed_before_mhz,observed_after_mhz,synchronized_regions,start_ns,end_ns\n")
        csv.writer(f, lineterminator="\n").writerows(trans)
    if state == "S" or stamps_for_n:
        with open(run / "window_stamps.csv", "w") as f:
            f.write("iteration,warmup,batch_repetitions,steady_start_ns,steady_end_ns,wall_start_ns,wall_end_ns,makespan_ms\n")
            csv.writer(f, lineterminator="\n").writerows(stamps)
    t_end = t + 2.0
    (d / "process_start_epoch.txt").write_text(f"{t_start!r}\n")
    (d / "process_end_epoch.txt").write_text(f"{t_end!r}\n")
    mon = d / "monitor"
    mon.mkdir()
    stop = (w1 - 0.5) if monitor_cut else t_end
    for g in range(4):
        with open(mon / f"power_gpu{g}.csv", "w") as f:
            f.write("timestamp,total_energy_mj\n")
            ts, e = t_start - 2.0, 5_000_000.0
            while ts <= stop:
                f.write(f"{ts!r},{e!r}\n")
                ts += 0.01
                if int(ts * 100) % 10 == 0:
                    e += 30000.0
    return t_end + 1.0


def build(top, case):
    t = 1_790_000_000.0
    for p in PLANS:
        for s in ("F", "N", "S"):
            t = write_item(top / "verify" / f"{s}_{p}", s, p, t, [3000.0, 2990.0])
    order = list(csv.DictReader(open(bundle / "ORDER.csv")))
    shutil.copy(bundle / "ORDER.csv", top / "order_frozen.csv")
    with open(top / "order_actual.csv", "w") as f:
        f.write("cycle,position,state,plan,status\n")
        for r in order:
            c = int(r["cycle"])
            base = 2990.0 + {1: 0.0, 2: 2.0, 3: 1.0}[c]
            kw = {}
            if case == 2:
                kw["s_shift"] = 5.0
            if case == 3 and r["state"] == "N" and c == 2:
                kw["stamps_for_n"] = True
            if case == 4 and r["state"] == "S" and c == 3 and r["plan"] == "own_k4_dp_s5":
                kw["alt_seq"] = True
            if case == 5 and r["state"] == "S" and c == 1 and r["plan"] == "heft_k4_fmax":
                kw["monitor_cut"] = True
            t = write_item(top / f"cycle_{c}" / f"{r['position']}_{r['state']}_{r['plan']}", r["state"], r["plan"], t,
                           [base + 20.0, base], **kw)
            f.write(f"{r['cycle']},{r['position']},{r['state']},{r['plan']},rc0\n")


def main():
    expected = {1: "READY_TO_PIN", 2: "EXPLAIN_BEFORE_PIN", 3: "FAIL", 4: "FAIL", 5: "FAIL"}
    expected_check = {3: "C3 FAIL", 4: "C5 FAIL", 5: "C4 FAIL"}
    failures = 0
    for case, want in expected.items():
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp)
            build(top, case)
            p = subprocess.run([sys.executable, "-I", str(bundle / "analyze_stamp_check.py"), str(top), "--estimator",
                                str(bundle / "tools" / "common_window_energy.py")], capture_output=True, text=True)
            got = p.stdout.splitlines()[0] if p.stdout else f"no output: {p.stderr[-400:]}"
            ok = got == f"verdict={want}" and (case not in expected_check or expected_check[case] in p.stdout)
            failures += 0 if ok else 1
            print(f"case {case}: {'PASS' if ok else 'FAIL'} ({got})")
            if not ok or case in (1, 2):
                print("\n".join("    " + line for line in p.stdout.splitlines()[1:]))
    print(f"{5 - failures}/5 pass")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
