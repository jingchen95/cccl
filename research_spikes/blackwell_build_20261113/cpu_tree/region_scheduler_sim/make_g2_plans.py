#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""G2 plan set: the planner's candidate plans for the multi-batch GCN on one platform, written for
planned_gcn_stf, plus manifest.csv with the simulator's prediction for each (time, energy, switches),
so that the replays can be compared one-to-one with the model and with each other.

usage: make_g2_plans.py --platform A100 --out ../planned_gcn_stf/plans/a100 [--slacks 0 3 5 10] [--inflight 4]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import platforms
import policies
import workloads
from export_plan import plan_signature, write_plan
from gcn_preparation import audit_batch_static, file_identity, preparation_metadata
from simulator import simulate

def batch_eft(dag, k, platform, slots_per_gpu):
    """Earliest-finish placement of whole batches (HEFT at batch granularity) with `slots_per_gpu`
    buffer slots per GPU: a batch starts on GPU g when the GPU is free and the batch that last used
    the slot it takes has finished. A batch's chain stays on one GPU (splitting it only adds
    transfers). Returns (gpu_of, orders, None, global_order) like policies.heft."""
    by_batch = {}
    for t in dag.tasks:
        by_batch.setdefault(t.group[0], []).append(t)
    gpu_avail = [0.0] * k
    slot_free = [[0.0] * slots_per_gpu for _ in range(k)]
    next_slot = [0] * k
    gpu_of, starts, orders = {}, {}, [[] for _ in range(k)]
    f = platform.f_max
    for b in sorted(by_batch):
        tasks = sorted(by_batch[b], key=lambda t: (t.group[1], 0 if t.kind.startswith("spmm") else 1))
        total = sum(platform.curve(t.kind).time_ms(f) for t in tasks)
        best = None
        for g in range(k):
            start = max(gpu_avail[g], slot_free[g][next_slot[g]])
            if best is None or start + total < best[0]:
                best = (start + total, g, start)
        finish, g, start = best
        t0 = start
        for t in tasks:
            gpu_of[t.id] = g
            starts[t.id] = t0
            orders[g].append(t.id)
            t0 += platform.curve(t.kind).time_ms(f)
        gpu_avail[g] = finish
        slot_free[g][next_slot[g]] = finish
        next_slot[g] = (next_slot[g] + 1) % slots_per_gpu
    gorder = sorted(gpu_of, key=lambda t: (starts[t], t))
    return gpu_of, orders, None, gorder


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="A100")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--switch-mode", choices=["drain", "daemon"], default="drain", help="executor clock-switch mode the plans are made for")
    ap.add_argument("--switch-latency", type=float, default=15.0, help="daemon mode: ms until the new clock lands")
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--inflight", type=int, default=2, help="buffer slots per GPU")
    ap.add_argument("--slacks", type=float, nargs="+", default=[0, 1, 2, 3, 5, 8, 10, 15, 20])
    ap.add_argument("--ks", type=int, nargs="+")
    ap.add_argument("--workload", choices=["gcn", "gcn_mixed"], default="gcn",
                    help="gcn: 64 equal 2M/16 graphs; gcn_mixed: 1M/16, 2M/16, 2M/32 graphs mixed (the slack case)")
    ap.add_argument("--rows", type=int, help="fixed-width GCN rows (default 2097152)")
    ap.add_argument("--nnz-per-row", type=int, help="GCN degree (legacy default 16, large default 64)")
    ap.add_argument("--features", type=int, help="fixed input/output width; executor --features must match")
    ap.add_argument("--profile-set", choices=["legacy", "large"], default="legacy")
    ap.add_argument("--candidate-set", choices=["full", "batch-static"], default="full",
                    help="large: batch-local default/fmax/uniform/per-GPU-static preparation only")
    ap.add_argument("--ref-ms", type=float, help="one external reference for all candidates; absent = exploratory model reference")
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error(f"output directory already exists; choose a NEW directory: {args.out}")
    if args.platform not in platforms.PLATFORMS:
        ap.error(f"unknown platform: {args.platform}")
    if min(args.batches, args.layers, args.inflight) <= 0:
        ap.error("batches, layers and inflight must be positive")
    if any(not math.isfinite(slack) or slack < 0 for slack in args.slacks):
        ap.error("slacks must be finite and non-negative")
    if args.ref_ms is not None and (not math.isfinite(args.ref_ms) or args.ref_ms <= 0):
        ap.error("--ref-ms must be finite and positive")
    explicit_shape = any(value is not None for value in (args.rows, args.nnz_per_row, args.features))
    if args.workload == "gcn_mixed" and (explicit_shape or args.profile_set != "legacy"):
        ap.error("explicit fixed shape/large profiles are incompatible with gcn_mixed")
    if (args.profile_set == "large") != (args.candidate_set == "batch-static"):
        ap.error("--profile-set large and --candidate-set batch-static must be selected together")
    args.rows = args.rows if args.rows is not None else 2097152
    args.nnz_per_row = args.nnz_per_row if args.nnz_per_row is not None else (64 if args.profile_set == "large" else 16)
    args.features = args.features if args.features is not None else (512 if args.profile_set == "large" else 256)
    shape = (args.rows, args.nnz_per_row, args.features)
    expected = (2097152, 64, 512) if args.profile_set == "large" else (2097152, 16, 256)
    if shape != expected:
        ap.error(f"profile set {args.profile_set} supports only rows/nnz/features={expected}")
    args.explicit_shape = explicit_shape or args.profile_set == "large"
    max_gpus = platforms.LARGE_GCN_PROFILE_DIRS[args.platform][2] if args.profile_set == "large" else 4
    args.ks = args.ks if args.ks is not None else [k for k in (1, 2, 4) if k <= max_gpus]
    if not args.ks or len(set(args.ks)) != len(args.ks) or min(args.ks) <= 0 or max(args.ks) > max_gpus:
        ap.error(f"ks must be distinct positive GPU counts <= {max_gpus}")
    if args.batches < max(args.ks):
        ap.error("at least one batch per requested GPU is required")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.profile_set == "large":
        p = platforms.large_gcn_platform(args.platform, args.rows, args.nnz_per_row, args.features,
                                         args.switch_mode, args.switch_latency)
    else:
        p = platforms.platform(args.platform, args.switch_mode, args.switch_latency)
    grid = p.grid if args.candidate_set == "batch-static" else None
    kmax = max(args.ks)
    if args.workload == "gcn_mixed":
        plain = workloads.gcn_mixed(args.batches, args.layers)
    elif args.explicit_shape:
        plain = workloads.gcn_for_shape(args.batches, args.layers, args.rows, args.nnz_per_row, args.features)
    else:
        plain = workloads.gcn(args.batches, args.layers)
    cands = []  # (name, policy, k, slack, plan, dag)

    # buffer slots are per GPU (args.inflight per GPU), so the slot (write-after-read) edges depend on the
    # placement: one DAG per (k, placement); the executor reads the slot of each batch from the plan
    def with_slots(gpu_of, k):
        return workloads.gcn_with_slots(plain, workloads.slot_assignment(plain, gpu_of, args.inflight), args.layers)

    def add(name, policy, k, slack, plan, dag):
        if plan is not None:
            cands.append((name, policy, k, slack, plan, dag))

    dag_default = {}
    for k in args.ks:
        gpu_of_rr, _ = policies.user_placement(plain, k)
        dag_default[k] = with_slots(gpu_of_rr, k)
        add(f"default_k{k}", "default", k, None, policies.default_plan(dag_default[k], k, p), dag_default[k])
    heft, dag_heft = {}, {}
    for k in args.ks:
        # placement = HEFT at batch granularity, slot-aware (batch_eft): task-level HEFT orders all
        # layer-0 SpMMs first (highest rank), which two buffer slots per GPU cannot honour
        heft[k] = batch_eft(plain, k, p, args.inflight)
        dag_heft[k] = with_slots(heft[k][0], k)
    for k in args.ks:
        gpu_of, orders, _, gorder = heft[k]
        add(f"heft_k{k}_fmax", "heft_fmax", k, None, policies.plan_with_clocks(f"heft_k{k}_fmax", dag_heft[k], k, gpu_of, orders, [p.f_max] * k, gorder), dag_heft[k])
    gpu_of, orders, _, gorder = heft[kmax]
    dag = dag_heft[kmax]
    fixed_uniform = sorted({c for c in (1005, 1200) if c in p.grid} | {min(p.grid)}) if args.candidate_set == "full" else []
    for mhz in fixed_uniform:
        add(f"heft_k{kmax}_uniform_{mhz}", "heft_uniform_fixed", kmax, None,
            policies.plan_with_clocks(f"heft_k{kmax}_uniform_{mhz}", dag, kmax, gpu_of, orders, [mhz] * kmax, gorder), dag)
    if p.cosched is not None:
        measured = sorted({sa for rows in p.cosched.pairs.values() for sa, *_ in rows})
        for split in measured or [p.cosched.total_sms // 2]:
            add(f"heft_k{kmax}_cosched_{split}_default", "cosched_default_clock", kmax, None,
                policies.coschedule_plan(f"cosched_{split}_default", dag, kmax, p, gpu_of, orders, [0] * kmax, split, gorder), dag)
    d_res = simulate(policies.default_plan(dag_default[kmax], kmax, p), dag_default[kmax], p)
    fast = simulate(policies.plan_with_clocks("fast", dag, kmax, gpu_of, orders, [p.f_max] * kmax, gorder), dag, p)
    ref_time = args.ref_ms if args.ref_ms is not None else min(fast.time_ms, d_res.time_ms)
    for slack in args.slacks:
        deadline = ref_time * (1 + slack / 100)
        for k in args.ks:
            gpu_of, orders, _, gorder = heft[k]
            dag = dag_heft[k]
            uni, _ = policies.search_uniform(dag, k, p, gpu_of, orders, deadline, grid=grid, global_order=gorder)
            # uni is None when even f_max misses the deadline with k GPUs (k < kmax at tight slack, or
            # slack 0 against the default plan): the unsplit candidates are infeasible, co-scheduling may not be
            if uni:
                add(f"heft_k{k}_uniform_s{slack:g}", "heft+uniform", k, slack, uni[0], dag)
                f0 = uni[0].regions[uni[0].orders[0][0]].mhz if uni[0].orders[0] else p.f_max
                stat = policies.search_static(dag, k, p, gpu_of, orders, deadline, [f0] * k, grid=grid, global_order=gorder)
                if stat:
                    add(f"heft_k{k}_static_s{slack:g}", "heft+static", k, slack, stat[0], dag)
                dp = policies.offline_dp(dag, k, p, gpu_of, orders, deadline, global_order=gorder) if args.candidate_set == "full" else None
                if dp:
                    add(f"heft_k{k}_dp_s{slack:g}", "heft+dp", k, slack, dp[0], dag)
                    # per-GPU static at the island plan's time-weighted mean clock (see policies.mean_clock_static)
                    add(f"heft_k{k}_dpmean_s{slack:g}", "heft+dpmean", k, slack, policies.mean_clock_static(dp[0], dag, p), dag)
            co = policies.search_coschedule(dag, k, p, gpu_of, orders, deadline, global_order=gorder) if args.candidate_set == "full" else None
            if co:
                add(f"heft_k{k}_cosched_s{slack:g}", "heft+cosched", k, slack, co[0], dag)
            # the online heuristic is left out of this round: its batch-group partition serializes under
            # the 4-slot reuse edges (group g+1 waits for group g), see CRITERIA.md

    args.out.mkdir(parents=True, exist_ok=False)
    metadata = preparation_metadata(args, p, plain.gcn_shape, ref_time) if args.profile_set == "large" else None
    seen = {}
    manifest = []
    for name, policy, k, slack, plan, dag in cands:
        sig = plan_signature(plan, dag)
        res = simulate(plan, dag, p)
        audit = audit_batch_static(plan, dag, res, p, args.inflight) if metadata else None
        if sig in seen:
            manifest.append({"plan": seen[sig], "alias": name, "policy": policy, "k": k, "slack_pct": "" if slack is None else slack,
                             "pred_time_ms": round(res.time_ms, 1), "pred_energy_mj": round(res.energy_mj), "pred_switches": res.switches,
                             "splits": ";".join(str(s) for s in (plan.splits or [0] * k)),
                             "deadline_ms": round(ref_time * (1 + slack / 100), 1) if metadata and slack is not None else "", "file": ""})
            continue
        seen[sig] = name
        write_plan(args.out / f"{name}.csv", plan, dag, res,
                   comments=[f"plan={name} policy={policy} platform={p.name} workload={args.workload} k={k} slack={slack} slots_per_gpu={args.inflight}",
                             f"pred_time_ms={res.time_ms:.1f} pred_energy_mj={res.energy_mj:.0f} pred_switches={res.switches}"]
                   + ([f"rows={args.rows} nnz_per_row={args.nnz_per_row} REQUIRED_executor_features={args.features}"] if args.explicit_shape else [])
                   + ([metadata["status"]] if metadata else []))
        if metadata:
            metadata["plans"].append({"name": name, "policy": policy, "k": k, "slack_pct": slack,
                                      "prediction": {"time_ms": res.time_ms, "energy_mj": res.energy_mj, "switches": res.switches},
                                      "file": file_identity(args.out / f"{name}.csv", args.out), "audit": audit})
        manifest.append({"plan": name, "alias": "", "policy": policy, "k": k, "slack_pct": "" if slack is None else slack,
                         "pred_time_ms": round(res.time_ms, 1), "pred_energy_mj": round(res.energy_mj), "pred_switches": res.switches,
                         "splits": ";".join(str(s) for s in (plan.splits or [0] * k)),
                         "deadline_ms": "" if slack is None else round(ref_time * (1 + slack / 100), 1), "file": f"{name}.csv"})
    with (args.out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(manifest)
    if metadata:
        metadata["manifest"] = file_identity(args.out / "manifest.csv", args.out)
        (args.out / "preparation.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    distinct = sum(1 for m in manifest if m["file"])
    print(f"{p.name} {args.workload}: {len(cands)} candidates, {distinct} distinct plans -> {args.out}  (default k{kmax}: {d_res.time_ms:.0f} ms, {d_res.energy_mj / 1000:.0f} J; "
          f"deadline reference {ref_time:.0f} ms, {args.inflight} slots per GPU)")
    for m in manifest:
        if m["file"]:
            print(f"  {m['plan']:34s} k={m['k']} slack={m['slack_pct'] or '-':>4} split={m['splits']:12s} T={m['pred_time_ms']:8.1f} E={m['pred_energy_mj'] / 1000:7.1f} J sw={m['pred_switches']}")
    for m in manifest:
        if not m["file"]:
            print(f"  (alias) {m['alias']} = {m['plan']}")


if __name__ == "__main__":
    main()
