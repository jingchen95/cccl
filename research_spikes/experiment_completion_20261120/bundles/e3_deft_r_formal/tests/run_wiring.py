#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU wiring test of make_block_orders.py + analyze_e3.py (DEFT-R formal) on a synthetic campaign, no GPU.
Case 1: complete -> E3_TIMING_ANALYSED, native-only best excludes the controls, equal-time view filled.
Case 2: a native DEFT window lacks bracketing so the primary comparison is incomplete. HEFT-G fails numerical verification
and is diagnostic despite completed timing and a flagged teardown crash. HEFT-PT has the wrong task identity in one block."""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

bundle = Path(__file__).resolve().parent.parent
OURS = {"heft_k4_fmax": (3000.0, 1500.0), "heft_k4_uniform_s5": (3140.0, 1420.0)}
DEFT = {"D_heft": (3010.0, 1490.0), "D_R_time": (3020.0, 1495.0), "D_R_energy": (3030.0, 1440.0), "D_R_edp": (3025.0, 1460.0),
        "D_R_ed2p": (3022.0, 1470.0), "D_R_e2dp": (3028.0, 1450.0), "D_G_energy": (3600.0, 1300.0), "D_PT_energy": (3100.0, 1380.0)}


def monitor(d, t_start, t_stop, power_w):
    d.mkdir(parents=True, exist_ok=True)
    for g in range(4):
        with open(d / f"power_gpu{g}.csv", "w") as f:
            f.write("timestamp,total_energy_mj\n")
            t, e, k = t_start, 5e6, 0
            while t <= t_stop:
                f.write(f"{t!r},{e!r}\n")
                t += 0.01; k += 1
                if k % 10 == 0:
                    e += power_w / 4 * 100.0  # mJ per 100 ms per GPU


def main():
    fails = 0
    dot = (bundle / "inputs/cholesky_32768_2048.dot").read_text()
    tasks = re.findall(r'^"NODE_(\d+)"\s*\[.*?label="(DPOTRF|DTRSM|DSYRK|DGEMM)\\n', dot, re.MULTILINE)
    assert len(tasks) == 816
    for case in (1, 2):
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp)
            (top / "freeze").mkdir()
            fr = {"timing_plans_by_family": {"heft": sorted(OURS)}, "reference": {"plan": "heft_k4_fmax"},
                  "roles": [{"role": "L_s5", "plan": "heft_k4_uniform_s5", "slack_pct": 5.0}]}
            (top / "freeze" / "frozen_predictions.json").write_text(json.dumps(fr))
            subprocess.run([sys.executable, "-I", str(bundle / "make_block_orders.py"), str(top / "freeze"), str(top / "block_orders.json")], check=True,
                           capture_output=True)
            bo = json.loads((top / "block_orders.json").read_text())
            for it in DEFT:
                verification = top / "deft_verify" / it[2:]
                verification.mkdir(parents=True)
                ok = case == 1 or it != "D_G_energy"
                (verification / "rc.txt").write_text("0\n" if ok else "139\n")
                (verification / "stdout.txt").write_text("[PDPOTRF] ELAPSED: 3000 ms, GFLOPS: 1\n")
                (verification / "stderr.txt").write_text("")
            t = 1_796_000_000.0
            with open(top / "order_actual.csv", "w") as oa:
                oa.write("block,position,item\n")
                for b, order in bo["block_orders"].items():
                    for pos, it in enumerate(order, 1):
                        oa.write(f"{b},{pos},{it}\n")
                        d = top / f"block_{b}" / f"{pos}_{it}"
                        d.mkdir(parents=True)
                        (d / "rc.txt").write_text("0\n")
                        if it.startswith("O_"):
                            T, E = OURS[it[2:]]
                            run = d / "runs" / it[2:]
                            run.mkdir(parents=True)
                            w0 = t + 5
                            (run / "raw_runs.csv").write_text("iteration,warmup,batch_repetitions,makespan_ms,total_gpu_energy_mj\n"
                                                              f"0,1,1,{T + 100},{E * 1000}\n1,0,1,{T},{E * 1000}\n")
                            (run / "window_stamps.csv").write_text("iteration,warmup,batch_repetitions,steady_start_ns,steady_end_ns,wall_start_ns,wall_end_ns,makespan_ms\n"
                                                                   f"0,1,1,0,0,{int((w0 - 4) * 1e9)},{int((w0 - 1) * 1e9)},{T + 100}\n"
                                                                   f"1,0,1,0,0,{int(w0 * 1e9)},{int(w0 * 1e9 + T * 1e6)},{T}\n")
                            monitor(d / "monitor", t, t + 12, E / (T / 1000))
                        else:
                            T, E = DEFT[it]
                            current_tasks = tasks
                            if case == 2 and it == "D_PT_energy" and b == "2":
                                current_tasks = tasks[:-1] + [("999999", "DGEMM")]
                            lines = "".join(f"TASK '{symbol}' ID={task_id} -> Dev 0, Oracle Freq GPU=2100 MHz\n" for task_id, symbol in current_tasks) if not it.startswith("D_R_") else ""
                            if it.startswith("D_R_"):
                                (d / "decisions.csv").write_text("id,symbol\n" + "".join(f"{task_id},{symbol}\n" for task_id, symbol in tasks))
                            (d / "process_start_epoch.txt").write_text(f"{t}\n")
                            (d / "process_end_epoch.txt").write_text(f"{t + 10}\n")
                            (d / "stdout.txt").write_text(lines + f"KERNEL_START_TIMESTAMP:{int((t + 5) * 1000)}\nKERNEL_END_TIMESTAMP:{int((t + 5) * 1000 + T - 25)}\n"
                                                          f"[PDPOTRF] ELAPSED: {T} ms, GFLOPS: 1\n")
                            if case == 2 and it == "D_G_energy":
                                (d / "rc.txt").write_text("139\n")
                            stop = t + 6 if (case == 2 and it == "D_R_energy" and b == "3") else t + 12
                            monitor(d, t, stop, E / (T / 1000))
                            if case == 2 and it == "D_G_energy" and b == "4":
                                (d / "power_gpu3.csv").unlink()
                        t += 20
            p = subprocess.run([sys.executable, "-I", str(bundle / "analyze_e3.py"), str(top), "--estimator", str(bundle / "tools" / "common_window_energy.py")],
                               capture_output=True, text=True)
            res = json.loads((top / "analysis" / "analysis.json").read_text()) if (top / "analysis" / "analysis.json").exists() else {}
            if case == 1:
                nat = res.get("best_feasible_native_deft", {}).get("5", {}).get("item")
                pool = res.get("best_feasible_baseline_pool", {}).get("5", {}).get("item")
                ok = ("E3_TIMING_ANALYSED" in p.stdout and nat == "D_R_energy" and pool == "D_PT_energy"
                      and res["equal_time_view"]["D_R_energy"]["our_plan"] == "O_heft_k4_fmax")
                print(f"case 1: {'PASS' if ok else 'FAIL'} native_best@5={nat} pool_best@5={pool}")
            else:
                x = res.get("items", {}).get("D_R_energy", {})
                g = res.get("items", {}).get("D_G_energy", {})
                pt = res.get("items", {}).get("D_PT_energy", {})
                ok = (p.returncode == 3 and res.get("missing_required") == ["D_R_energy"]
                      and x.get("invalid_blocks") == [3] and "median_time_ms" not in x
                      and g.get("invalid_blocks") == [1, 2, 3, 4, 5] and g.get("post_window_crash_blocks") == [1, 2, 3, 4, 5]
                      and g.get("per_block", {}).get("4", {}).get("window_status") == "MISSING_FOUR_GPU_TRACES"
                      and pt.get("invalid_blocks") == [2])
                print(f"case 2: {'PASS' if ok else 'FAIL'} D_R_energy invalid_blocks={x.get('invalid_blocks')}")
            if not ok:
                print(p.stdout[-2000:], p.stderr[-2000:])
            fails += 0 if ok else 1
    print(f"{2 - fails}/2 pass")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
