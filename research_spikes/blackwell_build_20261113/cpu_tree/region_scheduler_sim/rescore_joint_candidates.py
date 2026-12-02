#!/usr/bin/env python3
"""Re-score archived joint-search candidates with a corrected model (2026-10-21; review: re-score SEVERAL candidates, not only
the old winner, and re-check feasibility against the corrected deadlines).

The candidates in joint_candidates/*.json were found with the pre-correction A100 model (TRSM_4096 = the 1024-row chunked
curve, 12.98 ms). The executor declared for the frozen campaign is now the inline-capture executor with one TRSM call per tile
(verified, OAR 2235807/2236243), whose curve is the one-call TRSM (6.09 ms; current platforms.py). This script
  - rebuilds each candidate exactly (same task -> GPU map, same per-GPU clocks, same cut rule, same priority order: HEFT's
    start-time order under the OLD model, recomputed deterministically),
  - simulates it with the CURRENT model, and recomputes the reference r*, the deadline and the pool best with the current model,
  - reports, per slack: how many candidates stay feasible, the best feasible candidate vs the current pool best, and the rank
    correlation between old and new energies.
No GPU materialization is involved (copy-order edges per candidate are a later, declared step for the finalists).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oracle_small  # noqa: E402
import platforms  # noqa: E402
import policies  # noqa: E402
from joint_search import Evaluator  # noqa: E402


def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0] * len(x)
        for k, i in enumerate(order):
            r[i] = k
        return r
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1)) if n > 2 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="A100")
    ap.add_argument("--input", default="dft_16x16_tile4096")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--levels", type=int, default=12)
    ap.add_argument("--old-trsm-profile", default="profiles_chuc_tile4096_trsm1024_2235485",
                    help="the TRSM curve the search used, to recompute its priority order")
    ap.add_argument("--dir", type=Path, default=HERE / "joint_candidates")
    args = ap.parse_args()

    ctx = oracle_small.setup(args.platform, args.input, args.k, args.levels)  # CURRENT model
    p_new, dag, k, levels = ctx["p"], ctx["dag"], args.k, ctx["levels"]
    stock = ctx["stock"].energy_mj
    # old priority order: HEFT under the pre-correction TRSM curve
    p_old = platforms.platform(args.platform, "drain", 15.0)
    old = platforms.load_cholesky_curves(HERE.parent / "cholesky_phase3b" / "extended" / args.old_trsm_profile /
                                         "task_frequency_summary.csv")
    tile = args.input.split("tile")[-1]
    p_old.curves[f"TRSM_{tile}"] = old[f"TRSM_{tile}"]
    for attr in [a for a in vars(p_old) if "cache" in a]:
        getattr(p_old, attr).clear()
    prio_old = policies.heft(dag, k, p_old)[3]
    print(f"{ctx['name']}: CURRENT model TRSM_{tile} {p_new.curve(f'TRSM_{tile}').time_ms(p_new.f_max):.2f} ms (search used "
          f"{p_old.curve(f'TRSM_{tile}').time_ms(p_old.f_max):.2f} ms); current reference {ctx['ref']:.1f} ms, stock {stock/1000:.1f} J")

    files = sorted(args.dir.glob(f"{args.platform}_{args.input}_k{k}_s*_*.json"))
    by_slack = defaultdict(list)
    for f in files:
        d = json.loads(f.read_text())
        by_slack[float(d["slack"])].append(d)
    for s in sorted(by_slack):
        D = ctx["ref"] * (1 + s / 100)
        pool = oracle_small.pool_best(ctx, [s])[s]
        pool_e = pool[0].energy_mj if pool else float("nan")
        rows = []
        for d in by_slack[s]:
            ev = Evaluator(dag, p_new, k, prio_old, levels, d["cut"])
            for c in d["candidates"]:
                lv = tuple(levels.index(m) for m in c["clocks_mhz"])
                t, e = ev(tuple(c["assign"]), lv)
                rows.append((d["cut"], d["seed"], c["start"], c["energy_mj"], c["time_ms"], e, t))
        feas = [r for r in rows if r[6] <= D + 1e-9]
        best = min(feas, key=lambda r: r[5]) if feas else None
        rho = spearman([r[3] for r in rows], [r[5] for r in rows])
        print(f"slack {s:g}: current deadline {D:.1f} ms, current pool best {pool[1] if pool else None} {pool_e/1000:.1f} J | "
              f"{len(rows)} candidates, {len(feas)} feasible under the current model, rank correlation old vs new energy {rho:.2f}")
        if best:
            print(f"   best feasible: {best[5]/1000:.1f} J at {best[6]:.1f} ms = {100*(best[5]-pool_e)/stock:+.2f} pts vs current pool "
                  f"(cut {best[0]}, seed {best[1]}, from {best[2]}; old model said {best[3]/1000:.1f} J at {best[4]:.1f} ms)")
        old_best = min(rows, key=lambda r: r[3])
        print(f"   old model's winner now: {old_best[5]/1000:.1f} J at {old_best[6]:.1f} ms "
              f"({'feasible' if old_best[6] <= D + 1e-9 else 'LATE'}), {100*(old_best[5]-pool_e)/stock:+.2f} pts vs current pool")


if __name__ == "__main__":
    main()
