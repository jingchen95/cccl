#!/usr/bin/env python3
"""CPU wiring tests of analyze_e1_l40s.py (no GPU ELF). Fixtures under a temporary directory are SYNTHETIC except test 2,
which reads the real 281794 block layout with a role set restricted to plans 281794 timed (F_cal roles only)."""
import csv, json, subprocess, sys, tempfile
from pathlib import Path
H = Path(__file__).resolve().parents[1]
R = H.parents[2] / "cholesky_l40s_chain_20261102/results/chain_281794"
D = json.loads((H / "PREDECLARED.json").read_text())
def run(top, decl=None):
    cmd = [sys.executable, "-I", str(H / "analyze_e1_l40s.py"), str(top)] + (["--declared", str(decl)] if decl else [])
    p = subprocess.run(cmd, capture_output=True, text=True); return p.returncode, p.stdout + p.stderr
ok = True
def check(name, cond, out):
    global ok; ok &= cond; print(f"{'PASS' if cond else 'FAIL'} {name}\n" + "\n".join("    " + l for l in out.strip().splitlines()[:14]))
rc, out = run(R); check("1 real 281794 with the declared set -> INCOMPLETE (logical picks untimed there)", rc == 3 and "INCOMPLETE" in out, out)
with tempfile.TemporaryDirectory() as t:
    t = Path(t); w = dict(D); w["roles"] = [r for r in D["roles"] if r["variant"] == "F_cal"]
    w["physical_plans"] = ["heft_k4_fmax", "own_k4_dp_s10", "own_k4_dp_s15"]; (t / "w.json").write_text(json.dumps(w))
    rc, out = run(R, t / "w.json")
    check("2 real 281794 layout, F_cal roles only -> reproduces paper_data (5/10% late 0/5, 15% strict 6.487%)",
          rc == 0 and "F_cal_s15  own_k4_dp_s15" in out and "saving=6.487" in out and "(0/5)" in out, out)
    # 3 SYNTHETIC complete fixture in the frozen order
    top = t / "syn"; base = {"heft_k4_fmax": 21500.0, "heft_k4_uniform_s5": 22500.0, "heft_k4_uniform_s10": 23500.0, "own_k4_dp_s10": 22800.0, "own_k4_dp_s15": 24000.0}
    rows = []
    for b, order in D["block_orders"].items():
        for i, p in enumerate(order):
            d = top / f"block_{b}" / f"{i+1}_{p}" / "runs" / p; d.mkdir(parents=True)
            with open(d / "raw_runs.csv", "w") as f:
                f.write("iteration,warmup,batch_repetitions,makespan_ms,total_gpu_energy_mj,dvfs_transitions\n")
                f.write(f"0,1,1,{base[p]+50},{base[p]*500},0\n1,0,1,{base[p]+int(b)},{base[p]*480},0\n")
            rows.append({"block": b, "position": i + 1, "plan": p})
    with open(top / "order_actual.csv", "w", newline="") as f:
        x = csv.DictWriter(f, fieldnames=["block", "position", "plan"]); x.writeheader(); x.writerows(rows)
    rc, out = run(top); check("3 SYNTHETIC complete 5 blocks, frozen order -> analysed; late roles stay late, energy compared only where both strict; "
                              "all 5 plans x 4 variants prediction errors reported",
                              rc == 0 and "TIMING_COMPLETE_ANALYSED" in out and "both strict=False" in out and out.count("pred_err ") == 20, out)
    # 4 SYNTHETIC wrong order
    o = list(csv.DictReader(open(top / "order_actual.csv"))); o[0]["plan"], o[1]["plan"] = o[1]["plan"], o[0]["plan"]
    with open(top / "order_actual.csv", "w", newline="") as f:
        x = csv.DictWriter(f, fieldnames=["block", "position", "plan"]); x.writeheader(); x.writerows(o)
    rc, out = run(top); check("4 SYNTHETIC swapped order in block 1 -> INCOMPLETE", rc == 3 and "frozen" in out, out)
    # 5 SYNTHETIC missing block
    import shutil; shutil.rmtree(top / "block_5"); (top / "order_actual.csv").unlink()
    rc, out = run(top); check("5 SYNTHETIC block 5 missing -> INCOMPLETE", rc == 3, out)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
