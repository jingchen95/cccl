#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU wiring test of analyze_smoke.py on synthetic outputs (no GPU). Case 1: complete, consistent outputs -> SMOKE_PASS.
Case 2: a residual failure line, a short decision log and an unbracketed window -> SMOKE_ISSUES with S1, S2, S3."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

bundle = Path(__file__).resolve().parent.parent
T0 = 1_796_000_000.0


def monitor(d, start, stop):
    d.mkdir(parents=True, exist_ok=True)
    for g in range(4):
        with open(d / f"power_gpu{g}.csv", "w") as f:
            f.write("timestamp,total_energy_mj\n")
            t, e, k = start, 1e6, 0
            while t <= stop:
                f.write(f"{t!r},{e!r}\n")
                t += 0.01; k += 1
                if k % 10 == 0:
                    e += 30000.0


def deft_item(d, label, t, check, bad=False):
    d.mkdir(parents=True)
    (d / "rc.txt").write_text("0\n")
    (d / "stdout.txt").write_text(f"KERNEL_START_TIMESTAMP:{int(t * 1000)}\nKERNEL_END_TIMESTAMP:{int(t * 1000) + 2970}\n"
                                  f"[PDPOTRF] ELAPSED: 3000.5 ms, GFLOPS: 1\n")
    (d / "stderr.txt").write_text("Tasks scheduled: 816\nDEFT-R: 816 decisions\n" + ("[POTRS] RESIDUAL (||AX - B||/||B||) : 0.5\n" if bad else ""))
    monitor(d, t - 2, t + 5 if not (bad and label == "R_energy") else t + 1)
    if label.startswith("R_"):
        n = 700 if bad else 816
        with open(d / "decisions.csv", "w") as f:
            f.write("id,symbol,device,decision_ms,ready,cap,slack_ms,baseline_ms,effective_slack_ms,candidates,feasible,"
                    "rejected_slack,rejected_cap,previous_mhz,chosen_mhz,chosen_feasible,start_ms,finish_ms\n")
            for i in range(n):
                cap = 1 if i % 3 else 0
                f.write(f"{i},DGEMM,{i % 4},{i},{6 if cap else 3},{cap},{0 if i % 5 == 0 else 20},15.2,{0.3 if cap else 20},155,4,26,125,2520,"
                        f"{2475 if cap else 2100},1,{i},{i + 15}\n")
        (d / "decisions.csv.rank_fallback.csv").write_text("task_type,uses\nINIT,136\n")
    if label.startswith(("G_", "PT_")):
        (d / "schedule.csv").write_text("task_id,device,gpu_freq_mhz,mem_freq_mhz\n1,0,2100,9001\n2,1,2100,9001\n")
    if label == "heft" and check:
        shutil.copy(bundle / "inputs" / "cholesky_32768_2048.dot", d / "dag.dot")
    return t + 20


def ours(top, t):
    for kind in ("verify", "timed"):
        d = top / "ours" / kind
        run = d / "runs" / "heft_k4_fmax"
        run.mkdir(parents=True)
        (d / "rc.txt").write_text("0\n")
        (run / "summary.txt").write_text("status=PASS\n")
        w0 = int((t + 5) * 1e9)
        (run / "window_stamps.csv").write_text("iteration,warmup,batch_repetitions,steady_start_ns,steady_end_ns,wall_start_ns,wall_end_ns,makespan_ms\n"
                                               f"0,1,1,0,1,{w0 - int(4e9)},{w0 - int(1e9)},3000\n1,0,1,0,1,{w0},{w0 + int(3e9)},3000\n")
        (run / "raw_runs.csv").write_text("iteration,warmup,batch_repetitions,makespan_ms,total_gpu_energy_mj\n0,1,1,3000,1200000\n1,0,1,3000,1200000\n")
        monitor(d / "monitor", t, t + 10)
        t += 15


def build(top, bad):
    t = T0
    for label in ("heft", "R_time", "R_energy", "R_edp", "R_ed2p", "R_e2dp", "G_energy", "PT_energy"):
        t = deft_item(top / "verify" / label, label, t, 1, bad=bad and label == "R_energy")
    for label in ("heft", "R_energy", "R_edp", "G_energy", "PT_energy"):
        t = deft_item(top / "timed" / label, label, t, 0)
    ours(top, t)


def main():
    fails = 0
    for case, bad, want in ((1, False, "SMOKE_PASS"), (2, True, "SMOKE_ISSUES")):
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp)
            build(top, bad)
            p = subprocess.run([sys.executable, "-I", str(bundle / "analyze_smoke.py"), str(top), "--bundle", str(bundle)],
                               capture_output=True, text=True)
            first = p.stdout.splitlines()[0] if p.stdout else p.stderr[-600:]
            ok = first == f"verdict={want}" and (not bad or all(f"{k} ISSUE" in p.stdout for k in ("S1", "S2", "S3")))
            fails += 0 if ok else 1
            print(f"case {case}: {'PASS' if ok else 'FAIL'} ({first})")
            if not ok or case == 1:
                print("\n".join("    " + l for l in p.stdout.splitlines()[1:12]))
    print(f"{2 - fails}/2 pass")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
