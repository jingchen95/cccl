#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU negative controls for analyze_qr.py: a synthetic two-block timing that passes, then one tampered copy per control must
STOP (wrong binary, tampered plan file, changed structure, failed family status, missing block, warm-up row only, batch 2).
  usage: python3 test_analyze_qr.py"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLANS = ["heft_k4_fmax", "heft_k4_uniform_s10"]
BIN = "d5ac498e" + "0" * 56


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def build(root, blocks=2):
    plan_bytes = {p: f"# plan={p}\ntask_id,symbol,region_id,gpu,frequency_mhz\n0,GEQRT_0,0,0,{1410 if 'fmax' in p else 1005}\n".encode() for p in PLANS}
    edges = b"from_region,to_region,copy_order,release,producer_tasks\n0,1,0,completion,0\n"
    freeze = root / "freeze"
    freeze.mkdir(parents=True)
    fr = {"binary_sha256": BIN, "factorization": "qr", "qr_buffers": "region", "timing": {"blocks": blocks}, "timing_plans": PLANS,
          "reference": {"plan": "heft_k4_fmax"}, "controls": ["heft_k4_fmax"],
          "plans": {p: {"plan_sha256": sha_bytes(plan_bytes[p]), "structure_sha256": sha_bytes(edges), "frozen": {"time_ms": 6400.0 if "fmax" in p else 6900.0, "energy_mj": 7.8e6 if "fmax" in p else 6.6e6}} for p in PLANS},
          "roles": [{"role": "selected_s10", "slack_pct": 10.0, "plan": "heft_k4_uniform_s10", "predicted_margin": 0.02}]}
    (freeze / "frozen_predictions.json").write_text(json.dumps(fr))
    (freeze / "frozen.sha256").write_text(sha_bytes((freeze / "frozen_predictions.json").read_bytes()) + "  frozen_predictions.json\n")
    for b in range(1, blocks + 1):
        fam = root / f"block_{b}" / "heft"
        (fam / "plans").mkdir(parents=True)
        (fam / "environment.txt").write_text(f"binary_sha256={BIN}\nplan_dir=x ntiles=12 tile=4096 repetitions=1 energy_batch_repetitions=1 switch_mode=drain verify= factorization=qr qr_buffers=region transport=direct_src shuf_seed={b}\n")
        (fam / "status.txt").write_text("PASS\n")
        for p in PLANS:
            (fam / "plans" / f"{p}.csv").write_bytes(plan_bytes[p])
            run = fam / "runs" / p
            run.mkdir(parents=True)
            (run / "summary.txt").write_text("status=PASS\nmode=measurement\nfactorization=qr\ntransport=DIRECT_P2P_SRC_STREAM\ntask_capture=inline\npublish_mode=none\nwarmup_iterations=1\nmeasured_iterations=1\n")
            (run / "region_edges.csv").write_bytes(edges)
            t = 6450.0 if "fmax" in p else 6950.0 + 10 * b
            (run / "raw_runs.csv").write_text(f"iteration,warmup,batch_repetitions,makespan_ms,total_gpu_energy_mj,dvfs_transitions\n0,1,1,{t + 50},7900000,0\n1,0,1,{t},{7700000 if 'fmax' in p else 6500000},0\n")
    return root


def run(root):
    r = subprocess.run([sys.executable, str(HERE / "analyze_qr.py"), str(root), str(root / "freeze")], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def main():
    with tempfile.TemporaryDirectory() as td:
        base = build(Path(td) / "good")
        rc, out = run(base)
        assert rc == 0 and "strict" in out and "problems 0" in out, out
        print("good synthetic timing: PASS as expected")
        controls = {
            "wrong binary": lambda r: (r / "block_1" / "heft" / "environment.txt").write_text((r / "block_1" / "heft" / "environment.txt").read_text().replace(BIN, "f" * 64)),
            "tampered plan": lambda r: (r / "block_2" / "heft" / "plans" / "heft_k4_uniform_s10.csv").write_bytes(b"# tampered\ntask_id,symbol,region_id,gpu,frequency_mhz\n0,GEQRT_0,0,0,870\n"),
            "changed structure": lambda r: (r / "block_1" / "heft" / "runs" / "heft_k4_fmax" / "region_edges.csv").write_bytes(b"from_region,to_region,copy_order,release,producer_tasks\n0,1,1,completion,0\n"),
            "failed family": lambda r: (r / "block_2" / "heft" / "status.txt").write_text("FAIL\n"),
            "missing block": lambda r: shutil.rmtree(r / "block_2"),
            "warm-up only": lambda r: (r / "block_1" / "heft" / "runs" / "heft_k4_fmax" / "raw_runs.csv").write_text("iteration,warmup,batch_repetitions,makespan_ms,total_gpu_energy_mj,dvfs_transitions\n0,1,1,6500,7900000,0\n"),
            "batch 2": lambda r: (r / "block_1" / "heft" / "runs" / "heft_k4_fmax" / "raw_runs.csv").write_text("iteration,warmup,batch_repetitions,makespan_ms,total_gpu_energy_mj,dvfs_transitions\n0,1,2,6500,7900000,0\n1,0,2,6450,7700000,0\n"),
            "wrong seed": lambda r: (r / "block_2" / "heft" / "environment.txt").write_text((r / "block_2" / "heft" / "environment.txt").read_text().replace("shuf_seed=2", "shuf_seed=1")),
            "wrong buffer mode": lambda r: (r / "block_1" / "heft" / "environment.txt").write_text((r / "block_1" / "heft" / "environment.txt").read_text().replace("qr_buffers=region", "qr_buffers=task")),
        }
        for name, tamper in controls.items():
            r = Path(td) / name.replace(" ", "_")
            shutil.copytree(base, r)
            tamper(r)
            rc, out = run(r)
            assert rc != 0 and "NOT A FORMAL RESULT" in out, f"{name}: expected STOP, got rc {rc}\n{out}"
            print(f"negative control '{name}': STOP as expected")
    print("all analyzer tests passed")


if __name__ == "__main__":
    main()
