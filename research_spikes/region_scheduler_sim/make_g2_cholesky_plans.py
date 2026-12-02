#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""G2 plan set for tiled Cholesky: the planner's candidates (stock placement, HEFT at f_max, HEFT +
uniform / per-GPU static / offline-DP islands per slack, 1-4 GPUs) written in the planned_cholesky
executor's plan format (task_id,symbol,region_id,gpu,frequency_mhz) plus manifest.csv with the
simulator's prediction for each.

usage: make_g2_cholesky_plans.py --platform L40S --input larger_6x6_tile1024 --out ../planned_gcn_stf/plans/l40s_cholesky
"""

from __future__ import annotations

import argparse
import sys
import csv
from pathlib import Path

import model  # noqa: E402
import platforms
import policies
import workloads
from simulator import simulate

HERE = Path(__file__).resolve().parent


def write_executor_plan(path, plan, dag, comments=()):
    """planned_cholesky format: one row per task, task ids dense and zero-based, symbol = the task label."""
    region_of = plan.region_of()
    regions = {r.id: r for r in plan.regions}
    with open(path, "w", newline="") as f:
        for c in comments:
            pass  # the executor rejects comment lines: comments go to the manifest only
        w = csv.writer(f, lineterminator="\n")
        if plan.published:
            # early publish: sixth column, replayed with `planned_cholesky --publish plan`
            w.writerow(["task_id", "symbol", "region_id", "gpu", "frequency_mhz", "publish"])
        else:
            w.writerow(["task_id", "symbol", "region_id", "gpu", "frequency_mhz"])
        for t in sorted(dag.tasks, key=lambda t: t.id):
            r = regions[region_of[t.id]]
            row = [t.id, t.label, r.id, r.gpu, r.mhz]
            if plan.published:
                row.append(1 if t.id in plan.published else 0)
            w.writerow(row)


def signature(plan, dag):
    region_of = plan.region_of()
    regions = {r.id: r for r in plan.regions}
    return tuple((regions[region_of[t.id]].gpu, regions[region_of[t.id]].mhz, region_of[t.id]) for t in dag.tasks)


def shortest_dwell_ms(plan, dag, p):
    """Shortest clock segment of the plan on any GPU in the simulator: consecutive regions of one GPU (launch order) at
    the same clock form a segment, from the start of its first task to the end of its last; the final segment of each
    GPU has no switch after it and is not counted. A daemon applies one clock change per NVML call, so a segment shorter
    than the call leaves the queue growing and the regions running at stale clocks (Slurm 277013, 277710)."""
    res = simulate(plan, dag, p)
    shortest = float("inf")
    for g in range(plan.k):
        segs, cur_mhz, a, b = [], None, None, None
        for rid in plan.orders[g]:
            r = plan.regions[rid]
            win = [res.task_windows[t] for t in r.tasks if t in res.task_windows]
            if not win:
                continue
            ra, rb = min(w[2] for w in win), max(w[3] for w in win)
            if r.mhz != cur_mhz:
                if cur_mhz is not None:
                    segs.append(b - a)
                cur_mhz, a, b = r.mhz, ra, rb
            else:
                b = max(b, rb)
        if segs:
            shortest = min(shortest, min(segs))
    return shortest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="L40S")
    ap.add_argument("--input", default="larger_6x6_tile1024", help="cost_calibration/inputs/<name>")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--placement", choices=["heft", "owner-balanced", "owner-cyclic2d"], default="heft",
                    help="task-level HEFT, or owner-computes placement with (GPU, column, kind) regions")
    ap.add_argument("--switch-mode", choices=["drain", "daemon"], default="drain", help="executor clock-switch mode the plans are made for")
    ap.add_argument("--switch-latency", type=float, default=15.0, help="daemon mode: ms until the new clock lands")
    ap.add_argument("--slacks", type=float, nargs="+", default=[0, 1, 2, 3, 5, 8, 10, 15, 20])
    ap.add_argument("--trsm-factor", type=float, default=1.0, help="execution-context correction: factor on the TRSM time and energy (two 1024-row calls under cuBLAS 12.9: 1.588 on the A100, C3)")
    ap.add_argument("--h2d-gb-s", type=float, default=0.0, help="execution-context correction: host staging of input tiles inside the first region touching them, overlapped with its kernels, at this rate per GPU (A100 C3: 12.2); 0 = not modelled")
    ap.add_argument("--copy-gb-s", type=float, default=0.0, help="execution-context correction: deferred peer copy bandwidth override (A100 C3: 45.8); 0 = the platform's raw fit")
    ap.add_argument("--owner-boundaries", action="store_true", help="region-cut variant: the owner builder also ends a region after a task with a remote consumer and starts one at a task with a remote input (plan prefix ownb)")
    ap.add_argument("--one-task-regions", action="store_true", help="region-cut variant: one task per region for the chosen placement (prefix own1 / heft1): the fine-grained dependency-release baseline")
    ap.add_argument("--max-region-tasks", type=int, default=0, help="size-capped cut variant of the owner builder: at most N tasks per region (prefix own<N>); 0 = no cap")
    ap.add_argument("--qr-owner", choices=["trailing", "row", "column"], default="trailing", help="tiled QR owner rule for the owner-computes placement (prefix suffix r / c for row / column)")
    ap.add_argument("--publish", action="store_true", help="early-publish variant (prefix +p): every safe task with a remote consumer gets a publish flag; consumer regions wait for those tasks, not for the producer region; replay with --publish plan")
    ap.add_argument("--ref-ms", type=float, default=0.0, help="campaign-wide reference time (predicted) shared by all placement families; 0 = this family's fastest plan")
    ap.add_argument("--min-dwell-ms", type=float, default=None,
                    help="emit an island plan only if every clock segment of every GPU (consecutive regions at one clock, "
                         "start of the first to end of the last, the final segment excepted) lasts at least this long; default: "
                         "the measured busy NVML call (12 ms on the L40S; the drain switch cost elsewhere until the probes land). "
                         "Rule fixed on 2026-10-18 after Slurm 277710, for later campaigns; 0 disables it")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--pair-aware", action="store_true", help="heterogeneous interconnect (H100 NVL): relabel the placement's logical GPUs to the physical GPUs that minimise the modelled copy time under the platform's per-pair transfer table (prefix suffix a); identity on a homogeneous platform")
    args = ap.parse_args()
    p = platforms.platform(args.platform, args.switch_mode, args.switch_latency)
    if args.trsm_factor != 1.0:
        p.kind_time_factor = {k: args.trsm_factor for k in p.curves if k.startswith("TRSM_")}
    if args.h2d_gb_s > 0:
        p.h2d_gb_s_per_gpu, p.h2d_overlap, p.h2d_mj_per_gb = args.h2d_gb_s, True, p.transfer.mj_per_gb
    if args.copy_gb_s > 0:
        import dataclasses
        if p.transfer.is_heterogeneous():
            sys.exit("--copy-gb-s is a single-figure override; this platform's transfer is a per-pair table (calibrate per pair instead)")
        p.transfer = dataclasses.replace(p.transfer, gb_per_s=args.copy_gb_s, source=p.transfer.source + f"; override {args.copy_gb_s} GB/s (C3 A100 fit)")
    pairs_note = ""
    if p.transfer.is_heterogeneous():
        rates = sorted({round(t.gb_per_s, 1) for t in p.transfer.pairs.values()})
        pairs_note = f" (per-pair table: {rates} GB/s; {p.transfer.source})"
    print(f"platform {p.name}: trsm factor {args.trsm_factor}, staging {args.h2d_gb_s} GB/s, copies {p.transfer.gb_per_s:.1f} GB/s{pairs_note}")
    # planned_cholesky is a graph backend: a region is one graph launch, consumers wait for producer regions,
    # a GPU launches its ready regions in id order, unlocked GPUs idle in the active P-state (round 4 model)
    model.DEFAULT_REGION_DEPS = True
    dag = workloads.cholesky(HERE.parent / "cost_calibration" / "inputs" / args.input)
    kmax = max(args.ks)
    cands = []

    def add(name, policy, k, slack, plan):
        if plan is not None:
            if args.publish:
                plan.published = policies.publishable_tasks(plan, dag)
            cands.append((name, policy, k, slack, plan))

    policies.OWNER_BOUNDARIES = args.owner_boundaries
    policies.QR_OWNER = args.qr_owner
    policies.MAX_REGION_TASKS = args.max_region_tasks
    policies.MERGE_SAME_CLOCK = not args.one_task_regions
    for k in args.ks:
        add(f"default_k{k}", "default", k, None, policies.default_plan(dag, k, p))
    prefix = "heft"
    if args.placement == "heft":
        heft = {k: policies.heft(dag, k, p) for k in args.ks}
    else:
        # owner-computes placement: every task on the GPU that owns the tile it writes; regions are
        # (GPU, column, kind class) graphs built by phase_region_builder for every clock family below
        rule = {"owner-balanced": "balanced", "owner-cyclic2d": f"cyclic2d:1x{{k}}"}[args.placement]
        weights = {t.kind: p.curve(t.kind).time_ms(p.f_max) for t in dag.tasks}
        heft = {}
        for k in args.ks:
            gpu_of, orders, gorder = policies.owner_placement(dag, k, rule.format(k=k), weights)
            heft[k] = (gpu_of, orders, None, gorder)
        policies.REGION_BUILDER = policies.phase_region_builder(dag)
        prefix = "own" if args.placement == "owner-balanced" else "cyc"
        if args.owner_boundaries:
            prefix += "b"  # region-cut variant: boundary rules applied to the owner cut
        if args.max_region_tasks:
            prefix += str(args.max_region_tasks)  # size-capped cut variant: own4 = at most 4 tasks per region
        if args.qr_owner != "trailing":
            prefix += args.qr_owner[0]  # QR owner rule variant: ownr (row) / ownc (column)
    if args.pair_aware:
        prefix += "a"  # pair-aware variant: logical GPUs relabelled onto the interconnect's pairs
        for k in args.ks:
            gpu_of, orders, _, gorder = heft[k]
            gpu_of, orders, perm = policies.pair_aware_relabel(dag, gpu_of, orders, k, p)
            heft[k] = (gpu_of, orders, None, gorder)
            print(f"pair-aware relabelling k={k}: logical -> physical {perm}")
    if args.one_task_regions:
        prefix += "1"  # region-cut variant: one task per region
    if args.publish:
        prefix += "p"  # early-publish variant
    for k in args.ks:
        gpu_of, orders, _, gorder = heft[k]
        add(f"{prefix}_k{k}_fmax", f"{prefix}_fmax", k, None, policies.plan_with_clocks(f"{prefix}_k{k}_fmax", dag, k, gpu_of, orders, [p.f_max] * k, gorder))
    d_res = simulate(policies.default_plan(dag, kmax, p), dag, p)
    gpu_of, orders, _, gorder = heft[kmax]
    fast = simulate(policies.plan_with_clocks("fast", dag, kmax, gpu_of, orders, [p.f_max] * kmax, gorder), dag, p)
    if args.placement != "heft":
        # the deadline reference is the fastest plan of the HEFT family too, so that the two families share deadlines
        saved = policies.REGION_BUILDER
        policies.REGION_BUILDER = None
        hg, ho, _, hgo = policies.heft(dag, kmax, p)
        fast_heft = simulate(policies.plan_with_clocks("fast_heft", dag, kmax, hg, ho, [p.f_max] * kmax, hgo), dag, p)
        policies.REGION_BUILDER = saved
        fast = fast if fast.time_ms < fast_heft.time_ms else fast_heft
    ref_time = min(fast.time_ms, d_res.time_ms)
    if args.ref_ms:
        # one reference time for every placement family of a campaign (paper 4.3: r* = the fastest reference plan over all
        # families); before 2026-10-20 each family's run used its own fastest plan, so their candidate pools covered
        # slightly different deadlines (A100 2048: 272.5 vs 267.2 ms; found in review)
        print(f"reference time {ref_time:.2f} ms of this family replaced by the campaign-wide {args.ref_ms:.2f} ms")
        ref_time = args.ref_ms
    min_dwell = args.min_dwell_ms if args.min_dwell_ms is not None else (12.0 if p.name == "L40S" else p.switch_ms)
    dropped = []
    for slack in args.slacks:
        deadline = ref_time * (1 + slack / 100)
        for k in args.ks:
            gpu_of, orders, _, gorder = heft[k]
            uni, _ = policies.search_uniform(dag, k, p, gpu_of, orders, deadline, global_order=gorder)
            if not uni:
                continue
            add(f"{prefix}_k{k}_uniform_s{slack:g}", f"{prefix}+uniform", k, slack, uni[0])
            f0 = uni[0].regions[uni[0].orders[0][0]].mhz if uni[0].orders[0] else p.f_max
            stat = policies.search_static(dag, k, p, gpu_of, orders, deadline, [f0] * k, global_order=gorder)
            if stat:
                add(f"{prefix}_k{k}_static_s{slack:g}", f"{prefix}+static", k, slack, stat[0])
            dp = policies.offline_dp(dag, k, p, gpu_of, orders, deadline, global_order=gorder)
            if dp:
                short = shortest_dwell_ms(dp[0], dag, p)
                if short >= min_dwell:
                    add(f"{prefix}_k{k}_dp_s{slack:g}", f"{prefix}+dp", k, slack, dp[0])
                else:
                    dropped.append((f"{prefix}_k{k}_dp_s{slack:g}", round(short, 2)))
                # the island plan's region cut and launch order with each GPU locked at the time-weighted mean of its
                # island clocks: measured on Cholesky-1024 (Slurm 277013/277014) to be faster and cheaper than both the
                # island plan and the greedy static plan, so it is a candidate in its own right ("dpmean")
                add(f"{prefix}_k{k}_dpmean_s{slack:g}", f"{prefix}+dpmean", k, slack, policies.mean_clock_static(dp[0], dag, p))

    if dropped:
        print(f"min dwell {min_dwell} ms: island plans not emitted (shortest clock segment, ms): {dropped}")
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.csv"):
        old.unlink()
    seen, manifest = {}, []
    for name, policy, k, slack, plan in cands:
        sig = signature(plan, dag)
        res = simulate(plan, dag, p)
        row = {"plan": seen.get(sig, name), "alias": name if sig in seen else "", "policy": policy, "k": k,
               "slack_pct": "" if slack is None else slack, "pred_time_ms": round(res.time_ms, 2), "pred_energy_mj": round(res.energy_mj),
               "pred_switches": res.switches, "regions": len(plan.regions), "published": len(plan.published), "splits": "", "deadline_ms": "" if slack is None else round(ref_time * (1 + slack / 100), 2),
               "file": "" if sig in seen else f"{name}.csv"}
        manifest.append(row)
        if sig in seen:
            continue
        seen[sig] = name
        write_executor_plan(args.out / f"{name}.csv", plan, dag)
    with (args.out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(manifest)
    ntiles = args.input.split("x")[0].split("_")[-1]
    tile = args.input.split("tile")[-1]
    (args.out / "workload.txt").write_text(f"input={args.input}\nntiles={ntiles}\ntile={tile}\nplatform={p.name}\ntasks={len(dag)}\n")
    distinct = sum(1 for m in manifest if m["file"])
    print(f"{p.name} cholesky {args.input}: {len(cands)} candidates, {distinct} distinct plans -> {args.out} "
          f"(default k{kmax}: {d_res.time_ms:.1f} ms, {d_res.energy_mj / 1000:.2f} J; deadline reference {ref_time:.1f} ms)")
    for m in manifest:
        if m["file"]:
            print(f"  {m['plan']:28s} k={m['k']} slack={m['slack_pct'] or '-':>4} regions={m['regions']:3d} T={m['pred_time_ms']:8.1f} E={m['pred_energy_mj'] / 1000:6.2f} J sw={m['pred_switches']}")


if __name__ == "__main__":
    main()
