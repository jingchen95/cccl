#!/usr/bin/env python3
"""Joint vs sequential placement + per-GPU DVFS (review work item, 2026-10-20).

Sequential (the planner today): HEFT placement at f_max, then the per-GPU static clock search on that placement.
Joint (one round of alternation): start from the sequential static clock vector v; re-run HEFT with the per-GPU
clocks v (a slower GPU gets less work), re-run the static clock search from v on the new placement; repeat while the
feasible energy improves (at most `--rounds`). Both are scored by the same simulator against the same deadline
D = (1 + s) T_pred(r*), r* = fastest of {stock k4, heft_k4_fmax} (same reference for both). Output: per slack, the
energy of the sequential and the joint plan, the difference in points of the stock energy, and how much work moved.
"""
import argparse, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model, platforms, policies, workloads
from simulator import simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="L40S")
    ap.add_argument("--input", default="dft_16x16_tile2048")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--slacks", type=float, nargs="+", default=[0, 2, 5, 10, 15, 20])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--asymmetric", action="store_true",
                    help="also start the alternation from asymmetric clock vectors (one GPU low, two low two high), "
                         "keeping the sequential plan as the incumbent (2026-10-20 review: a start on the uniform "
                         "sequential vector cannot reach 'deliberately unbalanced placement + asymmetric clocks')")
    args = ap.parse_args()
    model.DEFAULT_REGION_DEPS = True
    p = platforms.platform(args.platform, "drain", 15.0)
    dag = workloads.cholesky(HERE.parent / "cost_calibration" / "inputs" / args.input)
    k = args.k
    stock = simulate(policies.default_plan(dag, k, p), dag, p)
    gpu_of, orders, _, gorder = policies.heft(dag, k, p)
    fast = simulate(policies.plan_with_clocks("fast", dag, k, gpu_of, orders, [p.f_max] * k, gorder), dag, p)
    ref = min(stock.time_ms, fast.time_ms)
    print(f"{p.name} {args.input} k={k}: stock {stock.time_ms:.1f} ms / {stock.energy_mj/1000:.1f} J, heft fmax {fast.time_ms:.1f} ms / {fast.energy_mj/1000:.1f} J, reference {ref:.1f} ms")
    print("slack  deadline   sequential(static)            joint(re-placed)               dE(pts of stock)  moved tasks  rounds")
    for s in args.slacks:
        deadline = ref * (1 + s / 100)
        uni, _ = policies.search_uniform(dag, k, p, gpu_of, orders, deadline, global_order=gorder)
        if not uni:
            print(f"{s:5g}  {deadline:8.1f}   infeasible"); continue
        f0 = uni[0].regions[uni[0].orders[0][0]].mhz
        seq = policies.search_static(dag, k, p, gpu_of, orders, deadline, [f0] * k, global_order=gorder)
        if not seq:
            print(f"{s:5g}  {deadline:8.1f}   static infeasible"); continue
        seq_plan, seq_res = seq
        seq_clocks = [seq_plan.regions[o[0]].mhz if o else p.f_max for o in seq_plan.orders]
        best_plan, best_res, best_gpu_of, rounds = seq_plan, seq_res, gpu_of, 0
        starts = [("seq", seq_clocks)]
        if args.asymmetric:
            grid = sorted(p.fine_grid())
            hi = max(seq_clocks)
            lows = [f for f in grid if f < hi]
            picks = sorted({lows[len(lows) * q // 4] for q in (1, 2, 3)}) if lows else []
            for lo in picks:
                starts.append((f"one-low{lo}", [lo] + [hi] * (k - 1)))
                if k >= 4:
                    starts.append((f"two-low{lo}", [lo, lo] + [hi] * (k - 2)))
        evaluations = 0
        best_start = "seq"
        for start_name, start in starts:
            clocks = list(start)
            for r in range(args.rounds):
                g2, o2, _, go2 = policies.heft(dag, k, p, mhz=clocks)
                cand = policies.search_static(dag, k, p, g2, o2, deadline, clocks, global_order=go2)
                evaluations += 1
                if not cand:
                    # the re-placed DAG may be slower at these clocks: retry from f_max
                    cand = policies.search_static(dag, k, p, g2, o2, deadline, [p.f_max] * k, global_order=go2)
                    evaluations += 1
                if not cand:
                    break
                rounds = max(rounds, r + 1)
                new_clocks = [cand[0].regions[o[0]].mhz if o else p.f_max for o in cand[0].orders]
                if cand[1].energy_mj < best_res.energy_mj - 1e-6:
                    best_plan, best_res, best_gpu_of, best_start = cand[0], cand[1], g2, start_name
                if new_clocks == clocks:
                    break
                clocks = new_clocks
        moved = sum(1 for t in gpu_of if best_gpu_of[t] != gpu_of[t])
        d = 100 * (best_res.energy_mj - seq_res.energy_mj) / stock.energy_mj
        sc = "/".join(str(seq_plan.regions[o[0]].mhz) for o in seq_plan.orders if o)
        jc = "/".join(str(best_plan.regions[o[0]].mhz) for o in best_plan.orders if o)
        print(f"{s:5g}  {deadline:8.1f}   {seq_res.time_ms:7.1f} ms {seq_res.energy_mj/1000:7.1f} J [{sc}]   {best_res.time_ms:7.1f} ms {best_res.energy_mj/1000:7.1f} J [{jc}]   {d:+6.2f}   {moved:4d}   {rounds}  starts={len(starts)} static-searches={evaluations} best-from={best_start}")


if __name__ == "__main__":
    main()
