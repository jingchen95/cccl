#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Multi-GPU study: default CUDASTF vs HEFT+uniform vs HEFT+static vs offline DP vs online region
scheduler, per platform, GPU count and deadline. Headline = energy vs default; decomposition shows
what each decision adds.

usage: run_study.py [--platforms A100 L40S] [--batches 64] [--layers 3] [--report REPORT.md]
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import platforms
import policies
import report as report_mod
from simulator import simulate
from workloads import cholesky, deft, gcn, gcn_mixed

HERE = Path(__file__).resolve().parent
SLACKS = (2, 3, 5, 8, 10, 15, 20)
GROUPS = (1, 4, 16)
LAMBDAS = [0.0] + [10 ** (x / 2) for x in range(-2, 11)]  # mJ per ms: 0, 0.1 .. 1e5 (1e5 forces f_max)


def pct(a, b):
    return 100 * (1 - a / b)


def study(platform, dag, slacks, ks, groups, log, args_batches=64, dag_desc="", deadline_ref="default", placement="heft"):
    default = policies.default_plan(dag, platform.max_gpus, platform)
    d_res = simulate(default, dag, platform)
    log(f"[{platform.name}] default (k={platform.max_gpus}, user placement, boost): {d_res}")
    heft_cache = {}
    for k in ks:
        if placement == "rr":
            gpu_of, orders = policies.user_placement(dag, k)
            heft_cache[k] = (gpu_of, orders, None, sorted(gpu_of))
        else:
            heft_cache[k] = policies.heft(dag, k, platform)
    if deadline_ref == "heft":
        # deadline relative to the fastest schedule (HEFT at f_max on all GPUs), so that a tight slack
        # really is tight even when the user's placement is poor
        gpu_of, orders, _, gorder = heft_cache[platform.max_gpus]
        fastest = simulate(policies.plan_with_clocks("fast", dag, platform.max_gpus, gpu_of, orders,
                                                     [platform.f_max] * platform.max_gpus, gorder), dag, platform)
        ref_time = min(fastest.time_ms, d_res.time_ms)  # fastest known plan
        log(f"[{platform.name}] deadline reference = min(HEFT k{platform.max_gpus} @ f_max {fastest.time_ms:.0f} ms, default): {ref_time:.0f} ms "
            f"(busy per GPU {[round(x) for x in fastest.gpu_busy_ms]})")
    else:
        ref_time = d_res.time_ms
    rows = []
    for slack in slacks:
        deadline = ref_time * (1 + slack / 100)
        entries = {}
        for k in ks:
            gpu_of, orders, _, gorder = heft_cache[k]
            uni, _ = policies.search_uniform(dag, k, platform, gpu_of, orders, deadline, global_order=gorder)
            if uni is None:
                continue  # even f_max misses the deadline with k GPUs
            if uni:
                entries[("heft+uniform", k)] = uni
                f0 = uni[0].regions[uni[0].orders[0][0]].mhz if uni[0].orders[0] else platform.f_max
                stat = policies.search_static(dag, k, platform, gpu_of, orders, deadline, [f0] * k, global_order=gorder)
                if stat:
                    entries[("heft+static", k)] = stat
            dp = policies.offline_dp(dag, k, platform, gpu_of, orders, deadline, global_order=gorder)
            if dp:
                entries[("heft+dp", k)] = dp
            co = policies.search_coschedule(dag, k, platform, gpu_of, orders, deadline, global_order=gorder)
            if co:
                entries[("heft+cosched", k)] = co
            # power cap instead of a locked clock: a cap behaves like the uniform clock measured to be its
            # equivalent (gcn_e2e_dvfs cap job), so the candidate is the best uniform plan on those clocks
            cap_map = getattr(platform, "cap_map", None)
            if cap_map:
                cap_grid = sorted({v[0] for v in cap_map.values()})
                capped, _ = policies.search_uniform(dag, k, platform, gpu_of, orders, deadline, grid=cap_grid, global_order=gorder)
                if capped:
                    entries[("heft+cap", k)] = capped
            for G in groups:
                if G * k > args_batches:
                    continue  # fewer regions than GPUs per layer: no parallelism by construction
                best = None
                for lam in LAMBDAS:
                    for scale in (1.0, 0.995, 0.99, 0.98, 0.97):  # the proportional LFT can be slightly optimistic
                        plan = policies.online(dag, k, platform, deadline, group_batches=G, lam=lam, lft_scale=scale)
                        res = simulate(plan, dag, platform)
                        if res.time_ms <= deadline and (best is None or res.energy_mj < best[1].energy_mj):
                            best = (plan, res)
                        if res.time_ms <= deadline:
                            break
                if best:
                    entries[(f"online_G{G}", k)] = best
        for (policy, k), (plan, res) in entries.items():
            rows.append({"platform": platform.name, "workload": dag_desc, "transfer": platform.transfer.source,
                         "default_time_ms": d_res.time_ms, "default_energy_mj": d_res.energy_mj,
                         "slack_pct": slack, "deadline_ms": deadline, "policy": policy, "k": k,
                         "time_ms": res.time_ms, "energy_mj": res.energy_mj, "switches": res.switches,
                         "transfer_gb": res.transfer_bytes / 1e9, "gain_vs_default_pct": pct(res.energy_mj, d_res.energy_mj),
                         "plan": plan.describe(), "mix": policies.kind_mix(plan, dag)})
    return d_res, rows


def best_of(rows, policy_prefix, slack):
    cands = [r for r in rows if r["slack_pct"] == slack and r["policy"].startswith(policy_prefix)]
    return min(cands, key=lambda r: r["energy_mj"]) if cands else None


def report(platform, d_res, rows, dag_desc):
    lines = [f"## {platform.name}: {dag_desc}", "",
             f"Default CUDASTF (k={platform.max_gpus}, batch round-robin, one graph, boost clocks): "
             f"{d_res.time_ms:.0f} ms, {d_res.energy_mj / 1000:.1f} J. Transfer model: {platform.transfer.source}.", "",
             "### Energy vs default (best k for each policy; k in parentheses)", "",
             "| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler (best G) | online − uniform |",
             "|---|---|---|---|---|---|"]
    for slack in sorted({r["slack_pct"] for r in rows}):
        u = best_of(rows, "heft+uniform", slack)
        s = best_of(rows, "heft+static", slack)
        d = best_of(rows, "heft+dp", slack)
        o = best_of(rows, "online", slack)
        cell = lambda r: "-" if r is None else f"{r['gain_vs_default_pct']:+.1f}% (k{r['k']})"
        delta = "-" if (u is None or o is None) else f"{pct(o['energy_mj'], u['energy_mj']):+.1f}%"
        ocell = "-" if o is None else f"{o['gain_vs_default_pct']:+.1f}% (k{o['k']}, {o['policy'][7:]}, {o['switches']} sw)"
        lines.append(f"| {slack}% | {cell(u)} | {cell(s)} | {cell(d)} | {ocell} | {delta} |")
    lines += ["", "### Online scheduler by region granularity (energy vs default, best k)", "",
              "| slack | " + " | ".join(f"G={G}" for G in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for slack in sorted({r["slack_pct"] for r in rows}):
        cells = []
        for G in GROUPS:
            r = best_of(rows, f"online_G{G}", slack)
            cells.append("-" if r is None else f"{r['gain_vs_default_pct']:+.1f}% (k{r['k']}, {r['switches']} sw)")
        lines.append(f"| {slack}% | " + " | ".join(cells) + " |")
    lines += ["", "### Plans chosen by the online scheduler (best G and k)", ""]
    for slack in sorted({r["slack_pct"] for r in rows}):
        o = best_of(rows, "online", slack)
        if o:
            mix = "; ".join(f"gpu{g}: " + ", ".join(f"{k} {v:.0%}" for k, v in m.items()) for g, m in enumerate(o["mix"]) if m)
            lines.append(f"- {slack}%: {o['plan']}  \n  kind mix {mix}")
    lines += ["", "### Same-k comparison (k = 4): online vs HEFT+uniform vs DP", "",
              "| slack | uniform | static | DP | online (best G) |", "|---|---|---|---|---|"]
    for slack in sorted({r["slack_pct"] for r in rows}):
        cells = []
        for pol in ("heft+uniform", "heft+static", "heft+dp", "online"):
            c = [r for r in rows if r["slack_pct"] == slack and r["policy"].startswith(pol) and r["k"] == platform.max_gpus]
            r = min(c, key=lambda r: r["energy_mj"]) if c else None
            cells.append("-" if r is None else f"{r['gain_vs_default_pct']:+.1f}%")
        lines.append(f"| {slack}% | " + " | ".join(cells) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platforms", nargs="+", default=["A100", "L40S"])
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--workload", default="gcn", help="gcn | cholesky:<cost_calibration/inputs name>")
    ap.add_argument("--deadline-ref", choices=["default", "heft"], default="default",
                    help="deadline = (1+slack) x time of the default plan, or of HEFT at f_max on all GPUs")
    ap.add_argument("--placement", choices=["heft", "rr"], default="heft",
                    help="placement under the clock policies: HEFT, or the user's batch round-robin")
    ap.add_argument("--report", type=Path, default=HERE / "STUDY_REPORT.md")
    ap.add_argument("--switch-mode", choices=["drain", "daemon"], default="drain", help="executor clock-switch mode (see platforms.platform)")
    ap.add_argument("--switch-latency", type=float, default=15.0, help="daemon mode: ms until the new clock lands")
    args = ap.parse_args()
    all_rows, sections = [], []
    for name in args.platforms:
        platform = platforms.platform(name, args.switch_mode, args.switch_latency)
        if args.workload == "gcn":
            dag = gcn(args.batches, args.layers)
            desc = f"GCN {args.layers} layers x {args.batches} batches (spmm_n2m_d16_f256 + gemm_m2m_k256_n256)"
            groups_cap = args.batches
        elif args.workload.startswith("deft:"):
            from pathlib import Path as _P
            deft_root = _P.home() / "Documents" / "DEFT_Code" / "cudax" / "examples" / "stf"
            which = args.workload.split(":", 1)[1]
            dots = {"miniweather": deft_root / "miniweather.dot", "cg_csr": deft_root / "linear_algebra" / "cg_csr.dot"}
            # task profiles: DEFT's own L40S files, or the ones measured with deft_curves_g5k for the other
            # platforms (to_deft_profile.py writes profiles/<PLATFORM>_<name>_profile.csv)
            ours = HERE / "profiles" / f"{platform.name}_{which}_profile.csv"
            theirs = {"miniweather": deft_root / "L40S_miniweather_profile.csv", "cg_csr": deft_root / "linear_algebra" / "L40S_cg_csr_profile.csv"}[which]
            if ours.exists():
                profile, source = ours, f"deft_curves_g5k profile ({platform.name}, 10 clocks)"
            elif platform.name == "L40S":
                profile, source = theirs, "DEFT L40S task profiles, 155 clocks"
            else:
                raise SystemExit(f"no DEFT {which} profile for {platform.name}: run deft_curves_g5k and to_deft_profile.py first")
            dag = deft(dots[which], profile, platform)
            desc = f"DEFT {which} ({len(dag)} tasks, {source})"
            groups_cap = 1
        elif args.workload == "gcn_mixed":
            dag = gcn_mixed(args.batches, args.layers)
            desc = f"GCN {args.layers} layers x {args.batches} batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test)"
            groups_cap = args.batches
        else:
            wl = args.workload.split(":", 1)[1]
            import model
            model.DEFAULT_REGION_DEPS = True  # planned_cholesky is a graph backend (see make_g2_cholesky_plans.py)
            dag = cholesky(HERE.parent / "cost_calibration" / "inputs" / wl)
            desc = f"Cholesky {wl} ({len(dag)} tasks; regions = one kind of one iteration)"
            groups_cap = 1  # grouping iterations together closes cycles (POTRF_k+1 <- SYRK_k <- TRSM_k <- POTRF_k)
        t0 = time.time()
        if args.deadline_ref == "heft":
            desc += " [deadline relative to HEFT@f_max]"
        if args.placement == "rr":
            desc += " [clock policies on the round-robin placement]"
        d_res, rows = study(platform, dag, SLACKS, args.ks, GROUPS, print, groups_cap, desc, args.deadline_ref, args.placement)
        print(f"[{name}] {len(rows)} plan evaluations in {time.time() - t0:.0f} s", flush=True)
        all_rows += rows
        sections += report_mod.render(platform.name, platform.transfer.source, platform.max_gpus, d_res.time_ms,
                                      d_res.energy_mj, rows, desc) + [""]
    header = ["# Region scheduler study (simulated, calibrated model)", "",
              "Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, "
              "one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy "
              "accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU "
              "A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see "
              "validation_A100.csv).", ""]
    args.report.write_text("\n".join(header + sections))
    with (args.report.with_suffix(".csv")).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=[k for k in all_rows[0] if k != "mix"])
        w.writeheader()
        for r in all_rows:
            w.writerow({k: v for k, v in r.items() if k != "mix"})
    print("\n".join(sections))


if __name__ == "__main__":
    main()
