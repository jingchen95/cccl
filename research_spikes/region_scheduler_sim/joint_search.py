#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Joint placement + per-GPU static clock search (review work item, 2026-10-20).

Search space (stated scope): fixed GPU count k, one fixed task priority order, per-GPU STATIC clocks on a level grid; the
search changes the task -> GPU mapping and the clock vector TOGETHER. The region cut is a fixed rule re-applied after every
change (merged = consecutive same-clock tasks of a GPU while acyclic, single = one task per region, cap4 = merged regions
split into pieces of <= 4 tasks, phase = the owner builder). Every candidate is scored by the full simulation (makespan,
total energy); no HEFT re-placement is applied to candidates, so deliberately unbalanced structures survive.

Neighbourhood: move one task, swap two tasks, one GPU clock +-1 level, a move evaluated together with a +-1 clock change of
its source or destination GPU, and a group move of a chain segment (a task and up to two of its same-GPU successors along
the DAG). Search: multi-start; all starts are evaluated, the best few (by penalised score) are improved by sampled
best-of-S descent with random kicks on stagnation. Score = E if T <= D, else E * (1 + 20 (T - D) / D), so a step may pass
through a slightly late plan; only feasible plans are reported.

Starts: 'seq' (the planner's HEFT placement and per-GPU static clocks), random placements at f_max, and chain
constructions (heuristic starts only, the search may move away from them): the longest path of the task DAG, or a prefix
of it (1, 2/3, 1/2, 1/3), fixed on GPU 0, the other tasks placed by earliest-finish list scheduling at the start clocks,
with GPU 0 slow / the others fast and the reverse.

Budget: simulator calls (cache misses) in Evaluator, counted across start evaluation and descent. Constructing the
starts uses additional uniform/static-clock simulations outside this budget, as does the comparison pool. This is a
refinement budget, not an end-to-end planning budget. Usage:
  joint_search.py calibrate --platform L40S --input dft_3x3_tile2048 --k 2 --levels 12 --seeds 10 --budget 3000
  joint_search.py search    --platform A100 --input dft_16x16_tile4096 --k 4 --budget 20000 --order heft --cuts merged
"""
import argparse
import hashlib
import json
import math
import random
import statistics as st
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model  # noqa: E402
import oracle_small  # noqa: E402
import policies  # noqa: E402
from model import Plan, Region  # noqa: E402
from simulator import simulate  # noqa: E402

PENALTY = 20.0


def split_cap(plan, cap):
    """Split every region into consecutive pieces of <= cap tasks (keeps the region graph acyclic)."""
    regions, orders, rid_map = [], [[] for _ in range(plan.k)], {}
    for r in plan.regions:
        pieces = [r.tasks[i:i + cap] for i in range(0, len(r.tasks), cap)]
        rid_map[r.id] = []
        for piece in pieces:
            nr = Region(len(regions), list(piece), r.gpu, r.mhz, r.lane)
            regions.append(nr)
            rid_map[r.id].append(nr.id)
    for g, order in enumerate(plan.orders):
        for rid in order:
            orders[g].extend(rid_map[rid])
    return Plan(plan.name, plan.k, regions, orders)


class EvaluationBudgetExceeded(Exception):
    """The next uncached simulation would exceed the refinement budget."""


class Evaluator:
    def __init__(self, dag, p, k, prio, levels, cut, budget=None, evaluation_fn=None):
        self.dag, self.p, self.k, self.prio, self.levels, self.cut = dag, p, k, prio, levels, cut
        self.ids = [t.id for t in dag.tasks]
        self.cache, self.calls = {}, 0
        self.budget = budget
        self.evaluation_fn = evaluation_fn
        self.phase = policies.phase_region_builder(dag) if cut == "phase" else None

    def build(self, assign, clocks):
        k, ids = self.k, self.ids
        gpu_of = {t: assign[i] for i, t in enumerate(ids)}
        orders = [[t for t in self.prio if gpu_of[t] == g] for g in range(k)]
        mhz_of = {t: self.levels[clocks[gpu_of[t]]] for t in ids}
        if self.cut == "phase":
            return self.phase("s", self.dag, k, gpu_of, mhz_of, orders, self.prio)
        plan = model.plan_from_assignment("s", k, self.dag, gpu_of, mhz_of, orders,
                                          merge_same_clock=(self.cut != "single"), global_order=self.prio)
        return split_cap(plan, 4) if self.cut == "cap4" else plan

    def __call__(self, assign, clocks):
        key = (assign, clocks)
        hit = self.cache.get(key)
        if hit is None:
            if self.budget is not None and self.calls >= self.budget:
                raise EvaluationBudgetExceeded
            def run():
                r = simulate(self.build(assign, clocks), self.dag, self.p)
                return r.time_ms, r.energy_mj

            hit = run() if self.evaluation_fn is None else self.evaluation_fn(assign, clocks, run)
            self.cache[key] = hit
            self.calls += 1
        return hit


def score(te, D):
    t, e = te
    return e if t <= D + 1e-9 else e * (1.0 + PENALTY * (t - D) / D)


def longest_path(dag, p):
    w = {t.id: p.curve(t.kind).time_ms(p.f_max) for t in dag.tasks}
    best, prev = {}, {}
    for t in dag.topological():
        cand = [(best[q], q) for q in dag.preds[t]]
        b, q = max(cand) if cand else (0.0, None)
        best[t], prev[t] = b + w[t], q
    end = max(best, key=best.get)
    chain = []
    while end is not None:
        chain.append(end)
        end = prev[end]
    return chain[::-1]


def eft_assign(dag, p, k, prio, clocks_mhz, fixed):
    """Earliest-finish list scheduling in priority order; `fixed` maps task -> GPU."""
    gpu_of, finish, avail = {}, {}, [0.0] * k
    for t in prio:
        task = dag.by_id[t]
        best = None
        for g in ([fixed[t]] if t in fixed else range(k)):
            ready = 0.0
            for q in dag.preds[t]:
                c = 0.0 if gpu_of[q] == g else p.transfer.time_ms(dag.out_bytes(q))
                ready = max(ready, finish[q] + c)
            f = max(ready, avail[g]) + p.curve(task.kind).time_ms(clocks_mhz[g])
            if best is None or f < best[0]:
                best = (f, g)
        finish[t], gpu_of[t] = best
        avail[best[1]] = best[0]
    return gpu_of


def neighbour(assign, clocks, rng, k, nlev, succ_same_gpu, fixed_clocks=None):
    a, c = list(assign), list(clocks)
    n = len(a)
    kind = rng.random()
    if kind < 0.30:                                   # move one task
        i = rng.randrange(n); a[i] = rng.choice([g for g in range(k) if g != a[i]])
    elif kind < 0.45:                                 # swap two tasks on different GPUs
        i = rng.randrange(n); js = [j for j in range(n) if a[j] != a[i]]
        if not js:
            return None
        j = rng.choice(js); a[i], a[j] = a[j], a[i]
    elif kind < 0.60:                                 # one GPU clock +-1 level
        g = rng.randrange(k); c[g] += rng.choice((-1, 1))
    elif kind < 0.85:                                 # move evaluated together with a clock change at source or target
        i = rng.randrange(n); src = a[i]; dst = rng.choice([g for g in range(k) if g != src])
        a[i] = dst; c[rng.choice((src, dst))] += rng.choice((-1, 1))
    else:                                             # group move of a chain segment (task + <= 2 same-GPU successors)
        i = rng.randrange(n); group = [i]
        for _ in range(2):
            nxt = succ_same_gpu(a, group[-1])
            if nxt is None:
                break
            group.append(nxt)
        dst = rng.choice([g for g in range(k) if g != a[i]])
        for j in group:
            a[j] = dst
        if rng.random() < 0.5:
            c[rng.choice((a[i], dst))] += rng.choice((-1, 1))
    if fixed_clocks is not None:
        # Placement-only search keeps all mapping move/swap/group opportunities even when its fmax clock is a boundary.
        c = list(fixed_clocks)
    if any(x < 0 or x >= nlev for x in c):
        return None
    return tuple(a), tuple(c)


def make_starts(ctx, ev, D, rng, kinds, n_random=8):
    """Start (assign, clocks) tuples by family; `kinds` subset of {'seq', 'random', 'chain'}."""
    dag, p, k, levels = ctx["dag"], ctx["p"], ctx["k"], ctx["levels"]
    ids, prio = ev.ids, ev.prio
    pos = {t: i for i, t in enumerate(ids)}
    top = len(levels) - 1

    def level_up(mhz):
        mhz = p.f_max if not mhz else mhz
        for i, f in enumerate(levels):
            if f >= mhz - 1e-9:
                return i
        return top

    starts = []
    hg, ho, _, hgo = policies.heft(dag, k, p)
    seq_lvl = [top] * k
    uni = policies.search_uniform(dag, k, p, hg, ho, D, global_order=hgo)[0]
    if uni:
        f0 = uni[0].regions[uni[0].orders[0][0]].mhz if uni[0].orders[0] else p.f_max
        stc = policies.search_static(dag, k, p, hg, ho, D, [f0] * k, global_order=hgo)
        plan = stc[0] if stc else uni[0]
        seq_lvl = [level_up(plan.regions[o[0]].mhz) if o else top for o in plan.orders]
    if "seq" in kinds:
        starts.append(("seq", tuple(hg[t] for t in ids), tuple(seq_lvl)))
    if "own" in kinds:
        weights = {t.kind: p.curve(t.kind).time_ms(p.f_max) for t in dag.tasks}
        og, _, _ = policies.owner_placement(dag, k, "balanced", weights)
        starts.append(("own", tuple(og[t] for t in ids), tuple(seq_lvl)))
    if "random" in kinds:
        for r in range(n_random):
            starts.append((f"random{r}", tuple(rng.randrange(k) for _ in ids), tuple([top] * k)))
    if "chain" in kinds:
        chain = longest_path(dag, p)
        base = min(seq_lvl)
        for q in (1.0, 2 / 3, 1 / 2, 1 / 3):
            fixed = {t: 0 for t in chain[:max(1, math.ceil(q * len(chain)))]}
            for d in (1, 2, 3):
                slow = max(0, base - d)
                for orient, cl in (("slow0", [slow] + [top] * (k - 1)), ("fast0", [top] + [slow] * (k - 1))):
                    g = eft_assign(dag, p, k, prio, [levels[x] for x in cl], fixed)
                    starts.append((f"chain{q:.2f}-{orient}-d{d}", tuple(g[t] for t in ids), tuple(cl)))
    return starts


def search(ctx, cut, D, budget, rng, kinds, prio=None, keep=4, sample=32, patience=6, trace=None, archive=None,
           initial_starts=None, objective="energy", fixed_clocks=None, evaluation_fn=None):
    if budget < 0:
        raise ValueError("budget must be non-negative")
    dag, p, k, levels = ctx["dag"], ctx["p"], ctx["k"], ctx["levels"]
    if objective not in ("energy", "time"):
        raise ValueError("objective must be energy or time")
    if fixed_clocks is not None:
        fixed_clocks = tuple(fixed_clocks)
        if len(fixed_clocks) != k or any(not 0 <= x < len(levels) for x in fixed_clocks):
            raise ValueError("fixed_clocks must be a supported clock-index vector")
    prio = prio or ctx["ids"]
    ev = Evaluator(dag, p, k, prio, levels, cut, budget=budget, evaluation_fn=evaluation_fn)
    ids = ev.ids
    pos = {t: i for i, t in enumerate(ids)}
    w = {t.id: p.curve(t.kind).time_ms(p.f_max) for t in dag.tasks}

    def succ_same_gpu(a, i):
        t = ids[i]
        cands = [s for s in dag.succs[t] if a[pos[s]] == a[i]]
        return pos[max(cands, key=lambda s: w[s])] if cands else None

    best_feas = None  # (E, T, assign, clocks, start)

    def evaluate(a, c, start):
        nonlocal best_feas
        if fixed_clocks is not None and c != fixed_clocks:
            raise ValueError("a start or proposal changed the frozen clock vector")
        t, e = ev(a, c)
        if archive is not None and t <= D + 1e-9:
            archive[(a, c)] = (e, t, start)  # every feasible plan seen; the caller keeps a diverse top set
        better = best_feas is None or ((t, e) < (best_feas[1], best_feas[0]) if objective == "time"
                                      else e < best_feas[0] - 1e-9)
        if t <= D + 1e-9 and better:
            best_feas = (e, t, a, c, start)
            if trace is not None:
                trace.append((ev.calls, t if objective == "time" else e))
        return t if objective == "time" else score((t, e), D)

    def propose(state):
        proposal = neighbour(state[0], state[1], rng, k, len(levels), succ_same_gpu, fixed_clocks) if fixed_clocks is not None \
            else neighbour(state[0], state[1], rng, k, len(levels), succ_same_gpu)
        if proposal is not None and fixed_clocks is not None:
            # Use the same mapping proposals as joint search; clock-only proposals become cached self-proposals.
            proposal = (proposal[0], fixed_clocks)
        return proposal

    if budget == 0:
        return None, 0
    # Explicit starts let controlled comparisons reuse their portfolio's optimised clocks and fixed priority/grid.
    # Otherwise the historical seed construction remains outside ev.calls; evaluating its candidates is charged here.
    starts = make_starts(ctx, ev, D, rng, kinds) if initial_starts is None else list(initial_starts)
    scored = []
    for name, a, c in starts:
        try:
            scored.append((evaluate(a, c, name), name, a, c))
        except EvaluationBudgetExceeded:
            break
    scored.sort(key=lambda x: x[0])
    # elites: the incumbent 'seq' (if present) and the best start of every family, then the rest by score; without this
    # the many chain starts crowded 'seq' out of the elites (smoke test, 2026-10-20)
    family = lambda name: name if name in ("seq", "own") else "random" if name.startswith("random") else "chain"
    elites, seen = [], set()
    for item in scored:
        if family(item[1]) not in seen:
            elites.append(item); seen.add(family(item[1]))
    elites.sort(key=lambda x: (x[1] != "seq", x[0]))
    for item in scored:
        if len(elites) >= keep:
            break
        if item not in elites:
            elites.append(item)
    share = max(1, (budget - ev.calls) // max(1, len(elites)))
    for _, name, a, c in elites:
        stop = min(budget, ev.calls + share)
        cur, cur_s, stall, guard = (a, c), evaluate(a, c, name), 0, 0
        best_local = (cur_s, cur)
        while ev.calls < stop and guard < 50 * share:
            guard += 1
            cands = [nb for nb in (propose(cur) for _ in range(sample)) if nb]
            if not cands:
                continue
            evaluated = []
            for nb in cands:
                if ev.calls >= stop:
                    break
                try:
                    evaluated.append((evaluate(nb[0], nb[1], name), nb))
                except EvaluationBudgetExceeded:
                    break
            if not evaluated:
                break
            # Every evaluated feasible neighbour has already updated the incumbent/archive, even when an infeasible
            # neighbour has the lowest penalised score and becomes the next search state.
            nb_s, nb = min(evaluated, key=lambda x: x[0])
            if nb_s < cur_s - 1e-9:
                cur, cur_s, stall = nb, nb_s, 0
                if cur_s < best_local[0]:
                    best_local = (cur_s, cur)
            else:
                stall += 1
                if stall >= patience and ev.calls < stop:  # kick from the best local point: 2-3 random neighbour steps
                    kicked = best_local[1]
                    for _ in range(rng.randint(2, 3)):
                        nb = propose(kicked)
                        if nb:
                            kicked = nb
                    try:
                        cur, cur_s, stall = kicked, evaluate(kicked[0], kicked[1], name), 0
                    except EvaluationBudgetExceeded:
                        break
    return best_feas, ev.calls


def model_identity(platform, dag=None):
    """Fingerprint effective curve/calibration data, relevant policy settings, and the simulation implementation."""
    platform_state = json.dumps(asdict(platform), sort_keys=True, separators=(",", ":"))
    identity = {
        "platform_sha256": hashlib.sha256(platform_state.encode()).hexdigest(),
        "source_sha256": {
            name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            for name in ("joint_search.py", "model.py", "policies.py", "simulator.py", "platforms.py", "workloads.py")
        },
        "region_deps": model.DEFAULT_REGION_DEPS,
        "policy_options": {name: getattr(policies, name) for name in
                           ("OWNER_BOUNDARIES", "MAX_REGION_TASKS", "QR_OWNER", "MERGE_SAME_CLOCK")},
    }
    if dag is not None:
        dag_state = {
            "tasks": [asdict(task) for task in dag.tasks],
            "initial_bytes": sorted(dag.initial_bytes.items()),
            "edge_objects": None if dag.edge_objects is None else
                            [[list(edge), sorted(objects)] for edge, objects in sorted(dag.edge_objects.items())],
            "object_bytes": sorted(dag.object_bytes.items()),
            "task_writes": [[task, sorted(objects)] for task, objects in sorted(dag.task_writes.items())],
        }
        identity["dag_sha256"] = hashlib.sha256(
            json.dumps(dag_state, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    return identity


def save_candidates(args, ctx, slack, cut, seed, archive, top=20, prio=None):
    """Keep diverse feasible plans with the actual priority/grid and model fingerprints for later re-scoring.

    At most 5 per start family are retained; this is a shortlist, not an exhaustive record of the search space.
    """
    if not args.save_dir:
        return 0
    fam = lambda name: name if name in ("seq", "own") else "random" if name.startswith("random") else "chain"
    per_family, keep = {}, []
    for (a, c), (e, t, start) in sorted(archive.items(), key=lambda kv: kv[1][0]):
        f = fam(start)
        if per_family.get(f, 0) >= 5:
            continue
        per_family[f] = per_family.get(f, 0) + 1
        keep.append({"energy_mj": e, "time_ms": t, "start": start, "assign": list(a),
                     "clocks_mhz": [ctx["levels"][x] for x in c]})
        if len(keep) >= top:
            break
    out = Path(args.save_dir) / f"{args.platform}_{args.input}_k{args.k}_s{slack:g}_{cut}_seed{seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"platform": args.platform, "input": args.input, "k": args.k, "slack": slack, "cut": cut,
                               "seed": seed, "task_ids": ctx["ids"], "order": "explicit_priority" if prio is not None else "task_ids",
                               "priority": list(prio if prio is not None else ctx["ids"]),
                               "clock_levels_mhz": list(ctx["levels"]), "model_identity": model_identity(ctx["p"], ctx["dag"]),
                               "budget_scope": "Evaluator cache misses only; seed construction and comparison pool excluded",
                               "model_status": "exploratory: pre-correction model (TRSM curve != executor chunking, no "
                                               "intra-region concurrency, no per-candidate copy-order edges)",
                               "candidates": keep}, indent=1))
    return len(keep)


def large(args):
    """Joint search on a large DAG: best feasible energy vs budget (checkpoints), per slack, cut and seed, against the
    planner's pool best; priority order = HEFT's start-time order so that the 'seq' start is the HEFT plan itself."""
    ctx = oracle_small.setup(args.platform, args.input, args.k, args.levels)
    stock = ctx["stock"].energy_mj
    pool = oracle_small.pool_best(ctx, args.slacks)
    hg, ho, _, hgo = policies.heft(ctx["dag"], args.k, ctx["p"])
    checkpoints = sorted({c for c in (1000, 2000, 5000, 10000, 20000, 50000) if c <= args.budget} | {args.budget})
    print(f"{ctx['name']}: stock {stock/1000:.1f} J, reference {ctx['ref']:.1f} ms, {len(ctx['levels'])} clock levels, "
          f"refinement budget {args.budget} Evaluator cache misses per (slack, cut, seed), starts seq+own+chain, "
          f"cuts {args.cuts}; seed construction and comparison pool are outside this budget", flush=True)
    for s in args.slacks:
        D = ctx["ref"] * (1 + s / 100)
        pb = pool[s]
        pool_e = pb[0].energy_mj if pb else float("nan")
        print(f"slack {s:g}: deadline {D:.1f} ms, pool best {pb[1] if pb else None} {pool_e/1000:.1f} J", flush=True)
        for cut in args.cuts:
            for seed in range(args.seeds):
                rng = random.Random(7919 * seed + int(10 * s))
                trace, archive = [], {}
                t0 = time.time()
                bf, used = search(ctx, cut, D, args.budget, rng, ("seq", "own", "chain"), prio=hgo, trace=trace, archive=archive)
                saved = save_candidates(args, ctx, s, cut, seed, archive, prio=hgo)
                curve = []
                for c in checkpoints:
                    es = [e for calls, e in trace if calls <= c]
                    curve.append(f"{c}:{(100 * (min(es) - pool_e) / stock) if es else float('nan'):+.2f}")
                if bf:
                    e, t, a, cl, start = bf
                    moved = sum(1 for i, tid in enumerate(ctx["ids"]) if a[i] != hg[tid])
                    per_gpu = [sum(1 for x in a if x == g) for g in range(args.k)]
                    clocks = "/".join(str(ctx["levels"][x]) for x in cl)
                    print(f"  cut {cut:6s} seed {seed}: best {e/1000:.1f} J at {t:.1f} ms = {100*(e-pool_e)/stock:+.2f} pts vs pool | "
                          f"from {start}, tasks per GPU {per_gpu}, {moved} moved vs HEFT, clocks {clocks} | curve (calls:pts vs pool) "
                          f"{' '.join(curve)} | {used} calls {time.time()-t0:.0f} s | {saved} candidates saved", flush=True)
                else:
                    print(f"  cut {cut:6s} seed {seed}: no feasible plan ({used} calls)", flush=True)


def calibrate(args):
    ctx = oracle_small.setup(args.platform, args.input, args.k, args.levels)
    cache = Path(args.oracle_cache) / f"{args.platform}_{args.input}_k{args.k}_l{args.levels}.json"
    stock = ctx["stock"].energy_mj
    pool = oracle_small.pool_best(ctx, args.slacks)
    if cache.exists():
        oracle = {float(s): v for s, v in json.loads(cache.read_text()).items()}
    else:
        t0 = time.time()
        ob, count = oracle_small.oracle_best(ctx, args.slacks)
        oracle = {s: (v[0].energy_mj, v[0].time_ms, v[2], v[3]) if v else None for s, v in ob.items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({str(s): v for s, v in oracle.items()}))
        print(f"oracle: {count} simulations in {time.time() - t0:.0f} s (cached to {cache})")
    print(f"{ctx['name']}: stock {stock/1000:.3f} J, reference {ctx['ref']:.2f} ms, levels {ctx['levels']}, budget {args.budget} "
          f"Evaluator cache misses per (slack, start set, seed), cuts merged+single (best of the two), {args.seeds} seeds; "
          f"seed construction and comparison pool are outside this budget")
    print("slack  pool-oracle  | start set: search-oracle gap pts (median [min, max]), recovered fraction of the pool gap (median)")
    summary = {}
    for s in args.slacks:
        D = ctx["ref"] * (1 + s / 100)
        if pool[s] is None or oracle[s] is None:
            print(f"{s:5g}  no feasible pool/oracle plan"); continue
        pool_e, orc_e = pool[s][0].energy_mj, oracle[s][0]
        gap = 100 * (pool_e - orc_e) / stock
        line = f"{s:5g}  {gap:+6.2f}     "
        for label, kinds in (("plain", ("seq", "random")), ("chain", ("chain",)), ("both", ("seq", "chain"))):
            gaps, recs, calls = [], [], []
            for seed in range(args.seeds):
                rng = random.Random(1000 * seed + int(10 * s))
                bests = []
                for cut in ("merged", "single"):
                    bf, used = search(ctx, cut, D, args.budget // 2, rng, kinds)
                    calls.append(used)
                    if bf:
                        bests.append(bf[0])
                e = min(bests) if bests else float("inf")
                g = 100 * (e - orc_e) / stock
                gaps.append(g)
                recs.append((gap - g) / gap if gap > 1e-6 else float("nan"))
            summary[(s, label)] = (gaps, recs)
            rec = st.median(recs) if not all(math.isnan(x) for x in recs) else float("nan")
            line += f"| {label}: {st.median(gaps):+5.2f} [{min(gaps):+5.2f},{max(gaps):+5.2f}] rec {rec:4.0%} "
        print(line, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["calibrate", "search"])
    ap.add_argument("--platform", default="L40S")
    ap.add_argument("--input", default="dft_3x3_tile2048")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--levels", type=int, default=12)
    ap.add_argument("--slacks", type=float, nargs="+", default=[0, 2, 5, 10, 15, 20])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--oracle-cache", default=str(HERE / "oracle_cache"))
    ap.add_argument("--cuts", nargs="+", default=["merged", "phase"])
    ap.add_argument("--save-dir", default=str(HERE / "joint_candidates"))
    args = ap.parse_args()
    if args.mode == "calibrate":
        calibrate(args)
    else:
        large(args)


if __name__ == "__main__":
    main()
