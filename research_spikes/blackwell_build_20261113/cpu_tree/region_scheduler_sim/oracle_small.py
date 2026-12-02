#!/usr/bin/env python3
"""Small executor-semantics oracle (review work item, 2026-10-20): on a DAG small enough to enumerate, compare the
planner's candidate pool with an exhaustive search over placement x per-GPU static clock x region cut, all scored by
the same simulator (graph-backend semantics), against the same deadlines. Cholesky 3x3 (10 tasks), k = 2: 512 placements
(task 0 on GPU 0 breaks the symmetry) x clock pairs from a coarse grid x {merged regions, one task per region}.

Scope (second review, 2026-10-20): the enumeration fixes the task order (task ids) and uses per-GPU STATIC clocks on a
subgrid and two cuts; it does not enumerate region partitions, task orders or per-region clocks. Its optimum is the best
plan of that restricted space, not the joint optimum. The functions are shared with joint_search.py (calibration)."""
import argparse, itertools, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model, platforms, policies, workloads
from simulator import simulate


def setup(platform_name, input_name, k, n_levels):
    """Platform, DAG, clock levels, pool plans and the shared deadline reference of one instance."""
    model.DEFAULT_REGION_DEPS = True
    p = platforms.platform(platform_name, "drain", 15.0)
    dag = workloads.cholesky(HERE.parent / "cost_calibration" / "inputs" / input_name)
    grid = sorted(p.fine_grid())
    step = max(1, (len(grid) - 1) // (n_levels - 1))
    levels = sorted(set(grid[::step] + [p.f_max]))
    pool = {}
    for kk in (1, k):
        pool[f"default_k{kk}"] = policies.default_plan(dag, kk, p)
    heft = policies.heft(dag, k, p)
    weights = {t.kind: p.curve(t.kind).time_ms(p.f_max) for t in dag.tasks}
    own = policies.owner_placement(dag, k, "balanced", weights)
    fams = {"heft": (heft[0], heft[1], heft[3], None), "own": (own[0], own[1], own[2], policies.phase_region_builder(dag))}
    for fam, (gpu_of, orders, gorder, builder) in fams.items():
        policies.REGION_BUILDER = builder
        pool[f"{fam}_k{k}_fmax"] = policies.plan_with_clocks(f"{fam}_fmax", dag, k, gpu_of, orders, [p.f_max] * k, gorder)
    policies.REGION_BUILDER = None
    res = {name: simulate(pl, dag, p) for name, pl in pool.items()}
    ref = min(res[n_].time_ms for n_ in (f"default_k{k}", f"heft_k{k}_fmax", f"own_k{k}_fmax"))
    return {"p": p, "dag": dag, "k": k, "levels": levels, "pool": pool, "fams": fams, "ref": ref,
            "stock": res[f"default_k{k}"], "ids": [t.id for t in dag.tasks], "name": f"{p.name} {input_name} k={k}"}


def pool_best(ctx, slacks):
    """Best feasible plan of the planner's pool per slack: {slack: (SimResult, name)} (None if nothing feasible)."""
    p, dag, k, ref = ctx["p"], ctx["dag"], ctx["k"], ctx["ref"]
    out = {}
    for s in slacks:
        D = ref * (1 + s / 100)
        cands = dict(ctx["pool"])
        for fam, (gpu_of, orders, gorder, builder) in ctx["fams"].items():
            policies.REGION_BUILDER = builder
            uni = policies.search_uniform(dag, k, p, gpu_of, orders, D, global_order=gorder)[0]
            if uni:
                cands[f"{fam}_uniform"] = uni[0]
                f0 = uni[0].regions[uni[0].orders[0][0]].mhz if uni[0].orders[0] else p.f_max
                st = policies.search_static(dag, k, p, gpu_of, orders, D, [f0] * k, global_order=gorder)
                if st:
                    cands[f"{fam}_static"] = st[0]
                dp = policies.offline_dp(dag, k, p, gpu_of, orders, D, global_order=gorder)
                if dp:
                    cands[f"{fam}_dp"] = dp[0]
            policies.REGION_BUILDER = None
        feas = [(simulate(pl, dag, p), nm) for nm, pl in cands.items()]
        feas = [(r, nm) for r, nm in feas if r.time_ms <= D + 1e-9]
        out[s] = min(feas, key=lambda x: x[0].energy_mj) if feas else None
    return out


def oracle_best(ctx, slacks, cuts=(True, False)):
    """Exhaustive restricted search: {slack: (SimResult, gpu_of, clocks, merge)}; also returns the simulation count."""
    p, dag, k, ref, ids, levels = ctx["p"], ctx["dag"], ctx["k"], ctx["ref"], ctx["ids"], ctx["levels"]
    n = len(ids)
    best = {s: None for s in slacks}
    count = 0
    for bits in itertools.product(range(k), repeat=n - 1):
        gpu_of = {ids[0]: 0}
        gpu_of.update({ids[i + 1]: bits[i] for i in range(n - 1)})
        orders = [[t for t in ids if gpu_of[t] == g] for g in range(k)]
        for clocks in itertools.product(levels, repeat=k):
            mhz_of = {t: clocks[g] for t, g in gpu_of.items()}
            for merge in cuts:
                plan = model.plan_from_assignment("o", k, dag, gpu_of, mhz_of, orders, merge_same_clock=merge)
                r = simulate(plan, dag, p)
                count += 1
                for s in slacks:
                    if r.time_ms <= ref * (1 + s / 100) + 1e-9 and (best[s] is None or r.energy_mj < best[s][0].energy_mj):
                        best[s] = (r, dict(gpu_of), clocks, merge)
    return best, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="L40S")
    ap.add_argument("--input", default="dft_3x3_tile2048")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--levels", type=int, default=6, help="clock levels per GPU taken evenly from the fine grid")
    ap.add_argument("--slacks", type=float, nargs="+", default=[0, 2, 5, 10, 15, 20])
    args = ap.parse_args()
    ctx = setup(args.platform, args.input, args.k, args.levels)
    dag, ids, stock = ctx["dag"], ctx["ids"], ctx["stock"]
    print(f"{ctx['name']}: stock {stock.time_ms:.2f} ms / {stock.energy_mj/1000:.3f} J; reference {ctx['ref']:.2f} ms; "
          f"levels {ctx['levels']}; oracle size {args.k ** (len(ids) - 1)} placements x {len(ctx['levels']) ** args.k} clock vectors x 2 cuts")
    per_slack_pool = pool_best(ctx, args.slacks)
    t0 = time.time()
    best, count = oracle_best(ctx, args.slacks)
    print(f"oracle: {count} simulations in {time.time() - t0:.0f} s")
    print("slack  pool best (name, ms, J)                     oracle best (ms, J, clocks, cut, GPU0 tasks)       gap pts of stock")
    for s in args.slacks:
        pb, ob = per_slack_pool[s], best[s]
        if pb is None or ob is None:
            print(f"{s:5g}  pool {'none' if pb is None else 'ok'} oracle {'none' if ob is None else 'ok'}"); continue
        r, g, c, m = ob
        gap = 100 * (pb[0].energy_mj - r.energy_mj) / stock.energy_mj
        g0 = [dag.by_id[t].label for t in ids if g[t] == 0]
        print(f"{s:5g}  {pb[1]:14s} {pb[0].time_ms:8.2f} {pb[0].energy_mj/1000:7.3f}   {r.time_ms:8.2f} {r.energy_mj/1000:7.3f} {c} {'merged' if m else '1-task'} {len(g0)}:{','.join(g0)}   {gap:+.2f}")


if __name__ == "__main__":
    main()
