#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""SYNTHETIC stand-in for planned_cholesky, CPU self-tests only: writes the files the private tools read, derived from the
shared simulator (times = model prediction x FAKE_TIME_FACTOR with a small deterministic per-plan offset; copies = the model's
copy log; region edges = data edges only), in planned_cholesky's file formats (verification_<i>.txt fields, region_runs.csv of
the measured iterations only, region_handles.csv). Nothing it writes is a measurement. Fault injection (regex on the plan name):
FAKE_FAIL, FAKE_NAN, FAKE_NO_PEER_COPIES, FAKE_COPY_MISMATCH; FAKE_SUMMARY_TRANSPORT overrides the summary's transport name."""
import argparse
import csv
import os
import re
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import campaign  # noqa: E402
import model  # noqa: E402
import workloads  # noqa: E402
from executor_structure import plan_from_executor_csv  # noqa: E402
from simulator import simulate  # noqa: E402

TRANSPORTS = {"direct": "DIRECT_P2P", "direct_src": "DIRECT_P2P_SRC_STREAM", "staged": "STAGED_D2H_H2D"}


def hit(var, name):
    return bool(os.environ.get(var)) and re.search(os.environ[var], name) is not None


def main():
    ap = argparse.ArgumentParser()
    for opt in ("--plan", "--results-dir", "--tile-size", "--ntiles", "--factorization", "--inline-capture", "--publish", "--transport",
                "--switch-mode", "--warmup", "--repetitions", "--energy-batch-repetitions"):
        ap.add_argument(opt, required=True)
    ap.add_argument("--skip-graph-dot", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    name = Path(a.plan).stem
    out = Path(a.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    if hit("FAKE_FAIL", name):
        print("SYNTHETIC failure injected", file=sys.stderr)
        return 1
    model.DEFAULT_REGION_DEPS = True
    p = campaign.platform()
    dag = workloads.cholesky(campaign.SPIKES / "cost_calibration" / "inputs" / campaign.INPUT)
    plan = plan_from_executor_csv(a.plan)
    log = []
    res = simulate(plan, dag, p, copies_log=log)
    factor = float(os.environ.get("FAKE_TIME_FACTOR", "1.01"))
    offset = 1 + (zlib.crc32(name.encode()) % 100) / 10000.0
    t, e = res.time_ms * factor * offset, res.energy_mj * factor
    warm, reps = int(a.warmup), int(a.repetitions)
    with open(out / "raw_runs.csv", "w") as f:
        f.write("iteration,warmup,batch_repetitions,makespan_ms,total_gpu_energy_mj,dvfs_transitions,gpu0_energy_mj,gpu1_energy_mj\n")
        for i in range(warm + reps):
            tt = "nan" if hit("FAKE_NAN", name) and i == warm else f"{t * (1 + 0.001 * i):.3f}"
            f.write(f"{i},{1 if i < warm else 0},1,{tt},{e:.0f},{res.switches},{e / 2:.0f},{e / 2:.0f}\n")
    region_of = {tid: r.id for r in plan.regions for tid in r.tasks}
    edges = {}
    for task in dag.tasks:
        for q in dag.preds[task.id]:
            if region_of[q] != region_of[task.id]:
                edges.setdefault((region_of[q], region_of[task.id]), []).append(q)
    with open(out / "region_edges.csv", "w") as f:
        f.write("from_region,to_region,copy_order,release,producer_tasks\n")
        for (x, y), prod in sorted(edges.items()):
            f.write(f"{x},{y},0,completion,{';'.join(str(v) for v in sorted(set(prod)))}\n")
    copies = list(log)
    if hit("FAKE_COPY_MISMATCH", name) and copies:
        r0 = copies[0]
        copies[0] = (r0[0], r0[2], r0[2], r0[3])  # source = destination: a different replica than the model charges
    if not hit("FAKE_NO_PEER_COPIES", name):
        with open(out / "peer_copies.csv", "w") as f:
            f.write("region_id,region_gpu,src_device,dst_device,bytes\n")
            for rid, s, d, nb in copies:
                f.write(f"{rid},{d},{s},{d},{nb}\n")
    # planned_cholesky's format; with --verify one VERIFY_COPYOUT task per lower-triangle tile joins a region (SYNTHETIC placement)
    extra = []
    if a.verify:
        tiles = [(i, j) for i in range(campaign.NTILES) for j in range(i + 1)]
        regions = sorted(region_of.values())
        extra = [(len(dag.tasks) + n, f"VERIFY_COPYOUT_{i}_{j}", regions[n % len(regions)]) for n, (i, j) in enumerate(tiles)]
    with open(out / "logical_tasks.csv", "w") as f:
        f.write("task_id,symbol,predecessor_count,successor_count\n" + "".join(f"{task.id},{task.label},0,0\n" for task in dag.tasks)
                + "".join(f"{t},{s_},1,0\n" for t, s_, _ in extra))
    with open(out / "task_regions.csv", "w") as f:
        f.write("task_id,region_id\n" + "".join(f"{task.id},{region_of[task.id]}\n" for task in dag.tasks) + "".join(f"{t},{r}\n" for t, _, r in extra))
    with open(out / "region_runs.csv", "w") as f:  # planned_cholesky's format: measured iterations only, one row per region and replay
        f.write("iteration,replay,region_id,gpu,execution_ms,peer_copy_ms,end_ms\n")
        for i in range(warm, warm + reps):
            for r in plan.regions:
                ms = sum(p.curve(dag.by_id[tid].kind).time_ms(r.mhz or p.f_max) for tid in r.tasks) * factor
                f.write(f"{i},0,{r.id},{r.gpu},{ms:.6f},0,{ms:.6f}\n")
    with open(out / "region_handles.csv", "w") as f:
        f.write("region_id,gpu,graph,executable,resource_owner,target_core_clock_mhz,deferred_peer_copies,deferred_peer_copy_bytes\n")
        for r in plan.regions:
            f.write(f"{r.id},{r.gpu},0,0,0,{r.mhz},0,0\n")
    if a.verify:
        for i in range(warm + reps):
            (out / f"verification_{i}.txt").write_text("sampled_scaled_residual=1.1485237369176279e-19\nbackward_error=1.0957864151021984e-15\n"
                                                       "threshold=7.2760686365388296e-12\npositions=1056\ndiagonal_ok=true\nworst_row=49151\n"
                                                       "worst_column=16383\nworst_tile=11,3\nskipped_tasks=0\nstatus=PASS\n")
    transport = os.environ.get("FAKE_SUMMARY_TRANSPORT", TRANSPORTS[a.transport])
    s = {"status": "PASS", "verification_failures": "0", "skipped_tasks": "", "mode": "verification" if a.verify else "measurement",
         "factorization": a.factorization, "tile_size": a.tile_size, "ntiles": a.ntiles, "transport": transport, "transport_pairs": "none",
         "switch_mode": a.switch_mode, "computation_tasks": str(len(dag.tasks)), "computation_regions": str(len(plan.regions)),
         "materialized_regions": str(len(plan.regions)), "region_edges": str(len(edges)), "copy_order_edges": "0", "publish_mode": a.publish,
         "task_capture": "inline" if a.inline_capture == "1" else "child", "published_tasks": "0", "trsm_rows_per_call": a.tile_size,
         "qr_buffers": "n/a", "input_residency": "device", "restore_source": "device", "deferred_peer_copies": str(len(copies)),
         "deferred_peer_copy_bytes": str(sum(c[3] for c in copies)), "warmup_iterations": a.warmup, "measured_iterations": a.repetitions,
         "energy_batch_repetitions": a.energy_batch_repetitions, "clocks_reset": "true", "synthetic": "1"}
    (out / "summary.txt").write_text("".join(f"{k}={v}\n" for k, v in s.items()))
    print(f"PLANNED_CHOLESKY_PASS SYNTHETIC transport={transport} regions={len(plan.regions)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
