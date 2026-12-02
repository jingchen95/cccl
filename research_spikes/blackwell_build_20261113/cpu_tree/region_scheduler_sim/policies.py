# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Scheduling policies compared in the study. Every policy returns a `Plan` that `simulator.simulate`
evaluates, so all numbers come from the same cost model.

- default_plan:   stock CUDASTF behaviour: user placement (batch round-robin), one graph, no DVFS.
- heft:           task-level HEFT placement at a reference clock (non-insertion, copies on the
                  destination stream, like granularity_headroom/candidates.py).
- search_uniform: HEFT order + one clock for all GPUs, chosen under the deadline.
- search_static:  HEFT order + one clock per GPU (coordinate descent from the uniform optimum).
- offline_dp:     HEFT order + per-GPU dynamic program over the task sequence with the switch cost
                  (region boundary = clock change), Lagrangian time weight swept, feasibility by simulation.
- online:         the region scheduler discussed with the user: regions partitioned offline, then an
                  event loop where the free GPU picks (region, clock) among ready regions by
                  extra energy (switch + copy + off-optimum clock) under a per-region latest finish
                  time derived from the deadline (proportional slack).
"""

from __future__ import annotations

import math
from collections import defaultdict

from model import DEFAULT_CLOCK, Plan, Region, plan_from_assignment
from simulator import effective_mhz, region_cost, simulate


# ----------------------------------------------------------------------------- placement

def user_placement(dag, k):
    """What a user would write: batch b on GPU b % k, program order."""
    gpu_of = {t.id: (t.group[0] % k) for t in dag.tasks}
    orders = [[t.id for t in dag.tasks if gpu_of[t.id] == g] for g in range(k)]
    return gpu_of, orders


def default_plan(dag, k, platform):
    gpu_of, orders = user_placement(dag, k)
    mhz_of = {t.id: DEFAULT_CLOCK for t in dag.tasks}
    return plan_from_assignment(f"default_k{k}", k, dag, gpu_of, mhz_of, orders, single_graph=True)


def heft(dag, k, platform, mhz=None, insertion=True):
    """HEFT on the task DAG (upward rank, earliest finish time); copies of remote inputs are charged
    on the destination GPU right before the task. `insertion=True` lets a task take the earliest gap
    in a GPU's schedule that fits it (insertion-based HEFT); the per-GPU orders are by start time,
    which is what the in-order streams then execute."""
    # mhz: None (f_max), one clock, or one clock per GPU (clock-aware placement for the joint placement+DVFS study:
    # a GPU at a lower clock is slower in the EFT computation, so HEFT shifts work away from it)
    per_gpu = isinstance(mhz, (list, tuple))
    fs = [effective_mhz(platform, m) for m in mhz] if per_gpu else [platform.f_max if mhz is None else effective_mhz(platform, mhz)] * k
    time_g = [{t.id: platform.task_overhead_ms + platform.curve(t.kind).time_ms(fg) for t in dag.tasks} for fg in fs]
    time = {t.id: min(time_g[g][t.id] for g in range(k)) for t in dag.tasks}  # ranks use the fastest GPU
    copy = {t.id: platform.transfer.time_ms(t.out_bytes) for t in dag.tasks}  # default (pair-average) cost for the ranks
    rank = {}
    for t in reversed(dag.tasks):
        rank[t.id] = time[t.id] + max([rank[s] + copy[t.id] * (k - 1) / k for s in dag.succs[t.id]], default=0.0)
    order = sorted((t.id for t in dag.tasks), key=lambda i: (-rank[i], i))
    busy = [[] for _ in range(k)]  # per GPU: sorted (start, end)
    finish, gpu_of, resident = {}, {}, defaultdict(set)
    for i in order:
        best = None
        for g in range(k):
            ready = 0.0
            dur = time_g[g][i]
            for q in sorted(dag.preds[i]):
                ready = max(ready, finish[q])
                if g not in resident[q]:
                    # per-pair cost from the producer's GPU to g when the platform's interconnect is heterogeneous
                    dur += platform.transfer.time_ms(dag.by_id[q].out_bytes, src=gpu_of[q], dst=g)
            # earliest slot >= ready of length dur
            start = ready
            if insertion:
                for s, e in busy[g]:
                    if start + dur <= s + 1e-9:
                        break
                    start = max(start, e)
            else:
                start = max(ready, busy[g][-1][1] if busy[g] else 0.0)
            eft = start + dur
            if best is None or eft < best[0] - 1e-9:
                best = (eft, g, start)
        eft, g, start = best
        for q in dag.preds[i]:
            resident[q].add(g)
        resident[i].add(g)
        busy[g].append((start, eft))
        busy[g].sort()
        finish[i] = eft
        gpu_of[i] = g
    # global order must respect the per-GPU orders and dependencies: sort by start time instead
    starts = {i: next(s for s, e in busy[gpu_of[i]] if abs(e - finish[i]) < 1e-9) for i in gpu_of}
    orders = [[i for i in sorted(gpu_of, key=lambda i: (starts[i], i)) if gpu_of[i] == g] for g in range(k)]
    global_order = sorted(gpu_of, key=lambda i: (starts[i], i))
    return gpu_of, orders, finish, global_order


# ----------------------------------------------------------------------------- clock searches

MERGE_SAME_CLOCK = True  # False = one task per region whatever the builder (the fine-grained dependency-release cut)
REGION_BUILDER = None  # None = plan_from_assignment (consecutive same-clock tasks, boundary at every cross-GPU
# input); set to phase_region_builder(...) for owner-computes plans whose regions are (GPU, phase, kind class)


def build_plan(name, dag, k, gpu_of, mhz_of, orders, global_order=None):
    if not MERGE_SAME_CLOCK:
        return plan_from_assignment(name, k, dag, gpu_of, mhz_of, orders, merge_same_clock=False, global_order=global_order)
    if REGION_BUILDER is None:
        return plan_from_assignment(name, k, dag, gpu_of, mhz_of, orders, global_order=global_order)
    return REGION_BUILDER(name, dag, k, gpu_of, mhz_of, orders, global_order)


def plan_with_clocks(name, dag, k, gpu_of, orders, mhz_by_gpu, global_order=None):
    mhz_of = {t: mhz_by_gpu[g] for t, g in gpu_of.items()}
    return build_plan(name, dag, k, gpu_of, mhz_of, orders, global_order=global_order)


def search_uniform(dag, k, platform, gpu_of, orders, deadline, grid=None, global_order=None):
    grid = list(grid or platform.fine_grid())
    best = None
    rows = []
    for f in [DEFAULT_CLOCK] + grid:
        plan = plan_with_clocks(f"uniform_k{k}_{f}", dag, k, gpu_of, orders, [f] * k, global_order)
        res = simulate(plan, dag, platform)
        rows.append((f, res))
        if res.time_ms <= deadline and (best is None or res.energy_mj < best[1].energy_mj):
            best = (plan, res)
    return best, rows


def search_static(dag, k, platform, gpu_of, orders, deadline, start_mhz, grid=None, global_order=None):
    grid = list(grid or platform.fine_grid())
    clocks = list(start_mhz)
    plan = plan_with_clocks(f"static_k{k}", dag, k, gpu_of, orders, clocks, global_order)
    best = simulate(plan, dag, platform)
    if best.time_ms > deadline:
        return None
    improved = True
    while improved:
        improved = False
        for g in range(k):
            for f in grid:
                if f == clocks[g]:
                    continue
                trial = clocks[:]
                trial[g] = f
                p = plan_with_clocks(f"static_k{k}", dag, k, gpu_of, orders, trial, global_order)
                r = simulate(p, dag, platform)
                if r.time_ms <= deadline and r.energy_mj < best.energy_mj - 1e-6:
                    clocks, plan, best, improved = trial, p, r, True
    plan.name = f"static_k{k}_" + "/".join(str(c) for c in clocks)
    return plan, best


def offline_dp(dag, k, platform, gpu_of, orders, deadline, grid=None, lambdas=None, global_order=None):
    """Per-GPU DP: minimise sum E_task(f) + lambda_g * T_task(f) + switch cost at clock changes along
    each GPU's task sequence. lambda_g is per GPU (a GPU with slack gets a higher time price): a
    global sweep seeds it, then coordinate descent over lambda_g; the simulator checks the deadline
    with cross-GPU effects. A final repair moves single tasks towards the next lower-energy solution
    while the plan stays feasible (discrete clocks make the Lagrangian jump over the deadline)."""
    grid = list(grid or platform.fine_grid())
    if lambdas is None:
        lambdas = [0.0] + [10 ** (x / 8) for x in range(-16, 41)]  # mJ per ms, 0.01 .. 1e5 (forces f_max)
    switch_e = platform.switch_mj + platform.switch_ms * platform.idle_locked_w / 1000 + platform.launch_ms * platform.idle_locked_w / 1000
    switch_t = platform.switch_ms + platform.launch_ms
    cache = {}

    # DP units: tasks, or the regions of the active region builder at f_max (owner-computes plans), so that
    # a clock is chosen per region and a switch is paid once per region boundary
    if REGION_BUILDER is not None:
        base = build_plan("dp_units", dag, k, gpu_of, {t: platform.f_max for t in gpu_of}, orders, global_order)
        units = [[list(base.regions[rid].tasks) for rid in base.orders[g]] for g in range(k)]
    else:
        units = [[[t] for t in orders[g]] for g in range(k)]

    def unit_cost(tasks, f):
        # the DP's local objective uses the replay-calibrated operator energy, like the simulator (before 2026-10-20 it used
        # the raw profile energy, so its optimum was not the final model's optimum; found in review)
        e = t_ = 0.0
        for t in tasks:
            c = platform.curve(dag.by_id[t].kind)
            e += c.energy_mj(f) * platform.energy_factor(f)
            t_ += c.time_ms(f)
        return e, t_

    def gpu_solution(g, lam):
        key = (g, lam)
        if key in cache:
            return cache[key]
        seq = units[g]
        mhz_of = {}
        if seq:
            cost = [{} for _ in seq]
            back = [{} for _ in seq]
            for i, tasks in enumerate(seq):
                for f in grid:
                    e_u, t_u = unit_cost(tasks, f)
                    own = e_u + lam * t_u
                    if i == 0:
                        cost[i][f], back[i][f] = own, None
                    else:
                        prev = min(((cost[i - 1][f2] + (0.0 if f2 == f else switch_e + lam * switch_t), f2) for f2 in grid),
                                   key=lambda x: x[0])
                        cost[i][f], back[i][f] = own + prev[0], prev[1]
            f = min(grid, key=lambda f: cost[-1][f])
            for i in range(len(seq) - 1, -1, -1):
                for t in seq[i]:
                    mhz_of[t] = f
                f = back[i][f]
        cache[key] = mhz_of
        return mhz_of

    def evaluate(lams, name):
        mhz_of = {}
        for g in range(k):
            mhz_of.update(gpu_solution(g, lams[g]))
        plan = build_plan(name, dag, k, gpu_of, mhz_of, orders, global_order=global_order)
        return plan, simulate(plan, dag, platform), mhz_of

    best = None
    solutions = []
    for lam in lambdas:
        plan, res, mhz_of = evaluate([lam] * k, f"dp_k{k}_lam{lam:.3g}")
        solutions.append((lam, mhz_of, res))
        if res.time_ms <= deadline and (best is None or res.energy_mj < best[1].energy_mj):
            best = (plan, res, [lam] * k)
    if best is None:
        return None
    # coordinate descent on per-GPU lambdas (a GPU with slack can afford a lower time price)
    lams = list(best[2])
    improved = True
    while improved:
        improved = False
        for g in range(k):
            for lam in lambdas:
                if lam == lams[g]:
                    continue
                trial = list(lams)
                trial[g] = lam
                plan, res, mhz_of = evaluate(trial, f"dp_k{k}_pergpu")
                if res.time_ms <= deadline and res.energy_mj < best[1].energy_mj - 1e-6:
                    best, lams, improved = (plan, res, trial), trial, True
                    solutions.append((lam, mhz_of, res))
    # repair towards the lowest-energy infeasible solution
    feasible_mhz = {}
    for g in range(k):
        feasible_mhz.update(gpu_solution(g, lams[g]))
    infeasible = [(lam, m, r) for lam, m, r in solutions if r.time_ms > deadline]
    if infeasible:
        _, target_mhz, _ = min(infeasible, key=lambda x: x[2].energy_mj)
        current = dict(feasible_mhz)
        moves = []
        for unit in (u for g in range(k) for u in units[g]):  # a move changes a whole DP unit (task or region)
            f_new, f_old = target_mhz[unit[0]], current[unit[0]]
            if f_new == f_old:
                continue
            e_old, t_old = unit_cost(unit, f_old)
            e_new, t_new = unit_cost(unit, f_new)
            if e_old - e_new > 0:
                moves.append(((e_old - e_new) / max(t_new - t_old, 1e-6), unit, f_new))
        moves.sort(reverse=True, key=lambda m: m[0])
        for _, unit, f_new in moves:
            trial = dict(current)
            for t in unit:
                trial[t] = f_new
            plan = build_plan(f"dp_k{k}_repaired", dag, k, gpu_of, trial, orders, global_order=global_order)
            res = simulate(plan, dag, platform)
            if res.time_ms <= deadline and res.energy_mj < best[1].energy_mj:
                current, best = trial, (plan, res, lams)
    plan, res, _ = best
    plan.name = f"dp_k{k}_lam" + "/".join(f"{x:.3g}" for x in lams)
    return plan, res


# ----------------------------------------------------------------------------- online region scheduler

def partition_by_kind_and_batch_group(dag, group_batches):
    """Regions = tasks of one kind, one layer, and `group_batches` consecutive batches (for a batch
    workload: group key (kind, layer, batch // G)); program order inside the region."""
    groups = defaultdict(list)
    for t in dag.tasks:
        groups[(t.kind, t.group[1], t.group[0] // group_batches)].append(t.id)
    return [sorted(v) for _, v in sorted(groups.items(), key=lambda kv: min(kv[1]))]


def heft_regions(dag, k, platform, regions_tasks, rpreds):
    """HEFT over regions as macro tasks at f_max (copies of external inputs on the destination)."""
    n = len(regions_tasks)
    time = [region_cost(platform, dag, tasks, platform.f_max)[0] for tasks in regions_tasks]
    ext_bytes = [sum(dag.out_bytes(p) for t in tasks for p in dag.preds[t] if p not in tasks) for tasks in regions_tasks]
    rsuccs = [[] for _ in range(n)]
    for r, preds in enumerate(rpreds):
        for p in preds:
            rsuccs[p].append(r)
    # upward rank in reverse topological order of the region graph (region ids need not be topological)
    indeg = [len(p) for p in rpreds]
    topo, stack = [], [r for r in range(n) if indeg[r] == 0]
    while stack:
        r = stack.pop()
        topo.append(r)
        for s in rsuccs[r]:
            indeg[s] -= 1
            if indeg[s] == 0:
                stack.append(s)
    assert len(topo) == n, "region graph has a cycle"
    rank = {}
    for r in reversed(topo):
        rank[r] = time[r] + max([rank[s] + platform.transfer.time_ms(ext_bytes[s]) * (k - 1) / k for s in rsuccs[r]],
                                default=0.0)
    order = sorted(range(n), key=lambda r: (-rank[r], r))
    avail = [0.0] * k
    finish, gpu_of = {}, {}
    for r in order:
        best = None
        for g in range(k):
            t = avail[g]
            for p in rpreds[r]:
                if gpu_of[p] != g:
                    t = max(t, finish[p]) + platform.transfer.time_ms(ext_bytes[r])
            eft = t + time[r]
            if best is None or eft < best[0] - 1e-9:
                best = (eft, g)
        finish[r], gpu_of[r] = best
        avail[best[1]] = best[0]
    return finish, gpu_of


def proportional_lft(dag, k, platform, regions_tasks, rpreds, deadline):
    """Latest finish time per region: region-level HEFT finish at f_max on k GPUs, scaled by
    deadline / makespan (proportional slack, as in DEFT)."""
    finish, _ = heft_regions(dag, k, platform, regions_tasks, rpreds)
    makespan = max(finish.values())
    scale = deadline / makespan
    return [finish[r] * scale for r in range(len(regions_tasks))], makespan


def online(dag, k, platform, deadline, group_batches=4, grid=None, partition=None, lft_scale=1.0, name=None, lam=0.0, trace=None):
    """`lam` (mJ per ms) is the global price of GPU time the free GPU uses when ranking its options:
    cost = extra energy (switch + copies + off-optimum clock) + lam * GPU time consumed (waits
    included). The per-region latest finish time is the deadline guard; lam coordinates how the
    slack is spent across regions (the same Lagrangian signal as the offline DP). lam = 0 is the
    purely greedy energy rule."""
    grid = list(grid or platform.fine_grid())
    regions_tasks = partition(dag) if partition else partition_by_kind_and_batch_group(dag, group_batches)
    region_of = {t: i for i, tasks in enumerate(regions_tasks) for t in tasks}
    rpreds = [sorted({region_of[p] for t in tasks for p in dag.preds[t] if region_of[p] != i})
              for i, tasks in enumerate(regions_tasks)]
    lft, _ = proportional_lft(dag, k, platform, regions_tasks, rpreds, deadline)
    lft = [x * lft_scale for x in lft]
    urgency_window = 0.01 * deadline  # earliest-deadline-first; ties (same wave) decided by extra energy
    best_e = {i: min(region_cost(platform, dag, tasks, f)[1] for f in grid) for i, tasks in enumerate(regions_tasks)}

    avail = [0.0] * k
    mhz = [None] * k
    resident = [set() for _ in range(k)]
    finish = {}  # task -> finish time
    region_done = {}  # region -> finish time
    assigned = {}  # region -> (gpu, mhz)
    orders = [[] for _ in range(k)]
    pending = set(range(len(regions_tasks)))
    while pending:
        g = min(range(k), key=lambda i: (avail[i], i))
        ready = [r for r in pending if all(p in region_done for p in rpreds[r])]
        if not ready:
            raise RuntimeError("no ready region")
        options = []
        for r in ready:
            tasks = regions_tasks[r]
            needed = sorted({p for t in tasks for p in dag.preds[t] if p not in tasks})
            for f in grid:
                t = avail[g]
                e = 0.0
                if mhz[g] is not None and f != mhz[g]:
                    t += platform.switch_ms
                    e += platform.switch_mj + platform.switch_ms * platform.idle_locked_w / 1000
                for p in needed:
                    if p in resident[g]:
                        continue
                    nbytes = dag.out_bytes(p)
                    dur = platform.transfer.time_ms(nbytes)
                    start = max(t, finish[p])
                    e += (start - t + dur) * platform.idle_locked_w / 1000 + platform.transfer.energy_mj(nbytes)
                    t = start + dur
                dur, er = region_cost(platform, dag, tasks, f)
                fin = t + dur
                extra = e + er - best_e[r] + lam * (fin - avail[g])
                options.append((fin <= lft[r], extra, fin, r, f, (f != mhz[g]) if mhz[g] is not None else False))
        # Urgency first (earliest latest-finish), energy second: the free GPU considers the ready
        # regions whose LFT lies within 1% of the deadline of the most urgent one (same "wave"), and
        # among their feasible (region, clock) options takes the lowest extra energy + time price.
        # If the most urgent region cannot be made feasible here, it is rescued at its fastest option.
        min_lft = min(lft[r] for r in ready)
        window = min_lft + urgency_window
        urgent = [o for o in options if lft[o[3]] <= window]
        feasible = [o for o in urgent if o[0]]
        if feasible:
            _, _, fin, r, f, _ = min(feasible, key=lambda o: (o[1], o[2]))
        else:
            _, _, fin, r, f, _ = min(urgent, key=lambda o: (o[2] - lft[o[3]], o[1]))
        if trace is not None and len(assigned) < trace:
            urgent_regions = sorted({o[3] for o in urgent})
            print(f"[online] gpu{g} t={avail[g]:.0f} ready={len(ready)} min_lft={min_lft:.0f} urgent={urgent_regions[:6]} "
                  f"feasible={len(feasible)} -> r{r} f={f} fin={fin:.0f} lft={lft[r]:.0f}")
        # commit
        tasks = regions_tasks[r]
        needed = sorted({p for t in tasks for p in dag.preds[t] if p not in tasks})
        t = avail[g]
        if mhz[g] is not None and f != mhz[g]:
            t += platform.switch_ms
        mhz[g] = f
        for p in needed:
            if p not in resident[g]:
                t = max(t, finish[p]) + platform.transfer.time_ms(dag.out_bytes(p))
                resident[g].add(p)
        t += platform.launch_ms
        f_eff = effective_mhz(platform, f)
        for task in tasks:
            t += platform.task_overhead_ms + platform.curve(dag.by_id[task].kind).time_ms(f_eff)
            finish[task] = t
            resident[g].add(task)
        avail[g] = t
        region_done[r] = t
        assigned[r] = (g, f)
        orders[g].append(r)
        pending.remove(r)
    regions = [Region(i, regions_tasks[i], assigned[i][0], assigned[i][1]) for i in range(len(regions_tasks))]
    return Plan(name or f"online_k{k}_G{group_batches}_lam{lam:.3g}", k, regions, orders)


def kind_mix(plan, dag):
    """Per GPU: fraction of task time-weighted kinds, to see whether GPUs specialise."""
    out = []
    for g, order in enumerate(plan.orders):
        counts = defaultdict(int)
        for rid in order:
            for t in plan.regions[rid].tasks:
                counts[dag.by_id[t].kind.split("_")[0]] += 1
        total = sum(counts.values())
        out.append({k: v / total for k, v in counts.items()} if total else {})
    return out


# ----------------------------------------------------------------------------- SM-partition co-scheduling

def lane_of_kind(platform, kind, mhz=0):
    """Lane 0 (S SMs) for kinds that keep their speed on fewer SMs (memory-bound), lane 1 otherwise."""
    model = getattr(platform, "cosched", None)
    if model is None:
        return 1
    half = max(model.total_sms // 2, 1)
    return 0 if model.time_factor(kind, mhz, half, platform.f_max) < 1.3 else 1


def coschedule_plan(name, dag, k, platform, gpu_of, orders, mhz_by_gpu, split, global_order=None):
    """HEFT placement across GPUs, each GPU split into two lanes; a task goes to the lane of its kind
    class; consecutive same-lane tasks merge into regions (split at cross-lane / cross-GPU inputs)."""
    lane_of = {t: lane_of_kind(platform, dag.by_id[t].kind) for t in gpu_of}
    vgpu_of = {t: 2 * gpu_of[t] + lane_of[t] for t in gpu_of}
    vorders = [[] for _ in range(2 * k)]
    for g in range(k):
        for t in orders[g]:
            vorders[vgpu_of[t]].append(t)
    mhz_of = {t: mhz_by_gpu[gpu_of[t]] for t in gpu_of}
    vplan = plan_from_assignment(name, 2 * k, dag, vgpu_of, mhz_of, vorders, global_order=global_order)
    regions = []
    for r in vplan.regions:
        regions.append(Region(r.id, r.tasks, r.gpu // 2, r.mhz, r.gpu % 2))
    # per-GPU order: regions of both lanes by the position of their first task in the global order
    pos = {t: i for i, t in enumerate(global_order or sorted(gpu_of))}
    orders_out = [sorted([r.id for r in regions if r.gpu == g], key=lambda rid: pos[regions[rid].tasks[0]]) for g in range(k)]
    return Plan(name, k, regions, orders_out, splits=[split] * k)


def search_coschedule(dag, k, platform, gpu_of, orders, deadline, grid=None, global_order=None, splits=None):
    """Best (split, uniform clock) co-scheduled plan under the deadline; None without a model."""
    model = getattr(platform, "cosched", None)
    if model is None:
        return None
    grid = list(grid or platform.fine_grid())
    if splits is None:
        measured = sorted({r[0] for rows in model.pairs.values() for r in rows})
        splits = measured or [model.total_sms // 2]
    lanes = {lane_of_kind(platform, dag.by_id[t].kind) for t in gpu_of}
    if len(lanes) < 2:
        return None  # one kind class: nothing to pair
    best = None
    for split in splits:
        for f in [DEFAULT_CLOCK] + grid:
            plan = coschedule_plan(f"cosched_k{k}_s{split}_{f}", dag, k, platform, gpu_of, orders, [f] * k, split, global_order)
            res = simulate(plan, dag, platform)
            if res.time_ms <= deadline and (best is None or res.energy_mj < best[1].energy_mj):
                best = (plan, res)
    return best


# ----------------------------------------------------------------------------- owner-computes placement
# Every task carries a tag (owner, phase): the data object it writes and the DAG phase it belongs to
# (Cholesky: tile row i and column k from the symbol; GCN: batch and layer; DEFT chains: chain and step).
# Placement rules read the tag; the region builder cuts (GPU, phase, kind class) regions.

# kind classes: the look-ahead split of right-looking Cholesky puts the updates of the NEXT panel (GEMM_i_{k+1}_k
# and SYRK_{k+1}_k) in their own class ahead of the trailing updates, so that column k+1's POTRF and TRSMs
# depend on small regions instead of on the whole trailing update of column k
KIND_RANK = {"POTRF": 0, "TRSM": 1, "GEMMp": 2, "SYRKp": 2, "GEMM": 3, "SYRK": 4, "spmm": 0, "gemm": 1}


TAG_MODE = "right"  # Cholesky phase of an update: "right" = its source column k (right-looking regions),
# "left" = the column it updates (left-looking regions: all updates of column j on a GPU form one region)


def task_tag(task):
    """(owner, phase, kind class) of a task from its label / group."""
    label = task.label or task.kind
    head = label.split("_")[0].split("[")[0]
    if head in ("GEQRT", "UNMQR", "TSQRT", "TSMQR"):
        # tiled QR: owner = row of the written tile (UNMQR_j_k writes row k), phase = panel k (last index)
        idx = [int(x) for x in label.split("_")[1:]]
        return (idx[0] if head in ("GEQRT", "TSQRT", "TSMQR") else idx[-1]), idx[-1], head
    if head in ("POTRF", "TRSM", "SYRK", "GEMM"):
        idx = [int(x) for x in label.split("_")[1:]]
        row, col = idx[0], idx[-1]
        if TAG_MODE == "left" and head in ("GEMM", "SYRK"):
            target = idx[1] if head == "GEMM" else row  # tile (i, j) of column j, or (i, i)
            return row, target, "UPD"
        if head == "GEMM" and idx[1] == col + 1:
            head = "GEMMp"  # updates tile (i, k+1): the next panel
        if head == "SYRK" and row == col + 1:
            head = "SYRKp"  # updates tile (k+1, k+1): the next POTRF
        return row, col, head
    if task.group:
        return task.group[0], task.group[1], head  # GCN (batch, layer); DEFT (chain, step)
    return task.id, 0, head


def owner_placement(dag, k, rule="cyclic", weights=None):
    """owner-computes: a task runs on the GPU that owns the data it writes. rule 'cyclic': owner o -> o mod k;
    'blocked': contiguous owner ranges. Per-GPU order and global order follow (phase, kind rank, owner, id),
    which is topological for right-looking Cholesky and for layered pipelines (asserted)."""
    tags = {t.id: task_tag(t) for t in dag.tasks}
    owners = sorted({o for o, _, _ in tags.values()})
    if rule == "cyclic":
        gpu_of_owner = {o: i % k for i, o in enumerate(owners)}
    elif rule == "blocked":
        per = -(-len(owners) // k)
        gpu_of_owner = {o: min(i // per, k - 1) for i, o in enumerate(owners)}
    elif rule.startswith("cyclic2d") or rule == "balanced":
        gpu_of_owner = None
    else:
        raise ValueError(rule)
    if gpu_of_owner is None:
        # tile ownership: the tile a task writes
        def tile_of(t):
            label = dag.by_id[t].label or ""
            head, *idx = label.split("_")
            idx = [int(x) for x in idx]
            if head in ("GEQRT", "UNMQR", "TSQRT", "TSMQR") and QR_OWNER == "column":
                # 1-D column ownership: GEQRT_k/TSQRT_i_k -> column k, UNMQR_j_k/TSMQR_i_j_k -> column j. The panel
                # chain (TSQRT down column k) and every trailing chain (TSMQR down column j) stay on one GPU; the
                # only cross-GPU traffic is V_ik/tau from the panel owner (2026-10-20: the per-tile owners cut every
                # row chain into regions of one task and simulated 2.6x slower than HEFT on QR 12x12 x 4096)
                return 0, idx[-1] if head in ("GEQRT", "TSQRT") else idx[1] if head == "TSMQR" else idx[0]
            if head in ("POTRF", "SYRK", "GEQRT"):
                return idx[0], idx[0]
            if head == "TSMQR" and QR_OWNER == "row":
                return idx[2], idx[1]  # TSMQR_i_j_k also writes (k, j): the row-k variant keeps A_kj's updates local
            if head in ("TRSM", "GEMM", "TSQRT", "TSMQR"):
                return idx[0], idx[1]
            if head == "UNMQR":  # UNMQR_j_k writes (k, j)
                return idx[1], idx[0]
            return tags[t][0], 0
        tiles = {t: tile_of(t) for t in tags}
        if rule.startswith("cyclic2d"):
            # 2-D block-cyclic: GPU = (i mod p) * q + (j mod q); 'cyclic2d' = squarest grid, 'cyclic2d:PxQ' explicit
            if ":" in rule:
                p_, q_ = (int(x) for x in rule.split(":")[1].split("x"))
            else:
                p_ = max(d for d in range(1, int(k ** 0.5) + 1) if k % d == 0)
                q_ = k // p_
            assert p_ * q_ == k
            gpu_of = {t: (tiles[t][0] % p_) * q_ + (tiles[t][1] % q_) for t in tags}
        else:
            # greedy balance of tile work (sum of its tasks' f_max times) over the GPUs, largest tiles first;
            # every task of a tile stays on the tile's GPU (owner-computes), the regularity of a grid is lost
            work = defaultdict(float)
            for t in tags:
                work[tiles[t]] += (weights or {}).get(dag.by_id[t].kind, 1.0)  # f_max time per kind when given
            load = [0.0] * k
            owner_gpu = {}
            for tile in sorted(work, key=lambda x: -work[x]):
                g = min(range(k), key=lambda g: (load[g], g))
                owner_gpu[tile] = g
                load[g] += work[tile]
            gpu_of = {t: owner_gpu[tiles[t]] for t in tags}
    else:
        gpu_of = {t: gpu_of_owner[tags[t][0]] for t in tags}

    def key(t):
        owner, phase, kind = tags[t]
        if kind == "UPD":
            # left-looking: updates of column `phase` (from every earlier column) go right before that column's
            # POTRF and TRSMs, in source-column order
            src = int((task_by_id[t].label or "").split("_")[-1])
            return (phase - 1, 2.1 + src / 10000.0, owner, t)
        # right-looking with depth-1 look-ahead: the next column's POTRF and TRSMs are ordered right after this
        # column's panel updates and before its trailing updates
        if kind in ("POTRF", "TRSM"):
            return (phase - 1, 2.2 if kind == "POTRF" else 2.3, owner, t)
        return (phase, KIND_RANK.get(kind, 9), owner, t)

    task_by_id = dag.by_id

    global_order = sorted(gpu_of, key=key)
    pos = {t: i for i, t in enumerate(global_order)}
    for t in global_order:
        for p in dag.preds[t]:
            if p >= 0 and pos[p] > pos[t]:
                raise ValueError(f"(phase, kind, owner) order is not topological: {p} -> {t}")
    orders = [[t for t in global_order if gpu_of[t] == g] for g in range(k)]
    return gpu_of, orders, global_order


def pair_aware_relabel(dag, gpu_of, orders, k, platform):
    """Heterogeneous interconnect (H100 NVL abacus27: NVLink inside the pairs (0,1)/(2,3), host-staged across, 2026-10-30):
    keep a placement's cut, balance and per-GPU orders and only choose WHICH physical GPU each logical GPU is, the
    relabelling (one of k! for k <= 6) that minimises the modelled copy time of every cross-GPU edge under the platform's
    per-pair transfer table. Identity when the platform's transfer is not pairwise. Returns (gpu_of, orders, permutation)."""
    import itertools
    if not platform.transfer.is_heterogeneous() or k > 6:
        return gpu_of, orders, list(range(k))
    consumers = defaultdict(set)  # (producer, consumer GPU) -> consumers there
    for t in dag.tasks:
        for q in dag.preds[t.id]:
            if q >= 0 and gpu_of[q] != gpu_of[t.id]:
                consumers[(q, gpu_of[t.id])].add(t.id)
    copies = defaultdict(list)  # (src logical, dst logical) -> bytes of each copy
    for (q, g), cs in consumers.items():
        n = dag.transfer_bytes(q, cs)
        if n:
            copies[(gpu_of[q], g)].append(n)
    best, best_cost = None, None
    for perm in itertools.permutations(range(k)):  # identity first: ties keep the historical labels
        cost = sum(platform.transfer.time_ms(n, src=perm[a], dst=perm[b]) for (a, b), ns in copies.items() for n in ns)
        if best_cost is None or cost < best_cost - 1e-9:
            best, best_cost = perm, cost
    new_gpu_of = {t: best[g] for t, g in gpu_of.items()}
    new_orders = [None] * k
    for g in range(k):
        new_orders[best[g]] = orders[g]
    return new_gpu_of, new_orders, list(best)


QR_OWNER = "trailing"  # tiled QR: TSMQR_i_j_k writes two tiles, (i, j) and (k, j); "trailing" places it on the owner of
# (i, j) (A_kj then migrates along the i chain), "row" on the owner of (k, j) (A_ij fetched and written back); both
# variants are generated, the simulator decides (review of 2026-10-20: the owner rule is ambiguous for QR)

MAX_REGION_TASKS = 0  # 2026-10-20 (review): size-capped cut variant of the owner builder, 0 = no cap. The cap is fixed before any
# measurement (4: the intermediate point between one task per region and the (GPU, phase, kind) regions of up to 24 tasks);
# placement, task order and clocks are those of the uncapped plan, the acyclicity check still applies.

OWNER_BOUNDARIES = False  # 2026-10-20 (review): True makes the owner builder apply the same two cross-GPU boundary
# rules as plan_from_assignment (a task fed from another GPU starts a region; a task whose output another GPU consumes
# ends one). On the 16x16 Cholesky at k = 4 that turns the 220 owner regions into 775 (nearly one per task: almost
# every TRSM/GEMM output has a remote consumer) at a predicted 265.7 vs 267.2 ms, i.e. the model, with no launch cost
# and serial in-graph execution, is indifferent. The rules are therefore a region-cut VARIANT the generator emits
# (make_g2_cholesky_plans.py --owner-boundaries, prefix ownb), not a property of every region; the historical cut is
# the default. Which cut is worth it is a measured question (fixed-placement granularity ablation).


def phase_region_builder(dag, alone=("POTRF",)):
    """Region builder for owner-computes plans: consecutive tasks of one GPU with the same (phase, kind
    class, clock) form one region (a kind in `alone` is always its own region); a region waits for all its
    external inputs at its start, so the merge keeps the region graph acyclic (checked like
    plan_from_assignment); with OWNER_BOUNDARIES it also applies that builder's two cross-GPU boundary rules."""
    tags = {t.id: task_tag(t) for t in dag.tasks}

    def build(name, dag_, k, gpu_of, mhz_of, orders, global_order):
        if global_order is None:
            global_order = sorted(mhz_of)
        regions, orders_out = [], [[] for _ in range(k)]
        open_region, open_key = [None] * k, [None] * k
        region_of, rdeps = {}, []

        def reaches(sources, target):
            seen, stack = set(), list(sources)
            while stack:
                r = stack.pop()
                if r == target:
                    return True
                if r in seen:
                    continue
                seen.add(r)
                stack.extend(rdeps[r])
            return False

        for t in global_order:
            g, f = gpu_of[t], mhz_of[t]
            owner, phase, kind = tags[t]
            key = (phase, kind, f)
            current = open_region[g]
            can_merge = current is not None and open_key[g] == key and kind not in alone
            if can_merge and MAX_REGION_TASKS:
                can_merge = len(current.tasks) < MAX_REGION_TASKS  # size-capped cut variant (prefix own<N>)
            if can_merge and OWNER_BOUNDARIES:
                # a region waits for all its inputs: a task fed from another GPU starts a new region
                can_merge = not any(gpu_of[p] != g for p in dag_.preds[t] if p >= 0)
            if can_merge and OWNER_BOUNDARIES:
                # a consumer waits for the whole producer region: a task whose output another GPU consumes ends it
                last = current.tasks[-1]
                can_merge = not any(gpu_of[s_] != g for s_ in dag_.succs.get(last, ()))
            if can_merge:
                ext = {region_of[p] for p in dag_.preds[t] if p >= 0 and region_of[p] != current.id}
                can_merge = not reaches(ext, current.id)
            if can_merge:
                current.tasks.append(t)
            else:
                current = Region(len(regions), [t], g, f)
                regions.append(current)
                rdeps.append(set())
                orders_out[g].append(current.id)
                open_region[g], open_key[g] = current, key
            region_of[t] = current.id
            rdeps[current.id] |= {region_of[p] for p in dag_.preds[t] if p >= 0 and region_of[p] != current.id}
        return Plan(name, k, regions, orders_out)

    return build


def mean_clock_static(plan, dag, platform, step=None):
    """The plan's regions and launch order with every GPU locked at the time-weighted mean of the clocks its regions
    run at (weights: the regions' predicted task times at their own clock), rounded to the supported-clock step. On
    Cholesky-1024 this static plan beat both the island plan it comes from and the greedy per-GPU static plan in time
    and energy (controls of 2026-10-16); the island generator's gain there was this operating point, not the switches."""
    import copy
    step = step or platform.fine_step
    wsum, tsum = {}, {}
    for r in plan.regions:
        dur = sum(platform.curve(dag.by_id[t].kind).time_ms(r.mhz or platform.f_max) for t in r.tasks)
        wsum[r.gpu] = wsum.get(r.gpu, 0.0) + dur * (r.mhz or platform.f_max)
        tsum[r.gpu] = tsum.get(r.gpu, 0.0) + dur
    mean = {g: min(platform.f_max, max(platform.grid[0], int(round(wsum[g] / tsum[g] / step)) * step)) for g in wsum if tsum[g] > 0}
    q = copy.deepcopy(plan)
    q.name = plan.name.replace("dp", "dpmean") if "dp" in plan.name else plan.name + "_mean"
    for r in q.regions:
        if r.gpu in mean:
            r.mhz = mean[r.gpu]
    return q


def publishable_tasks(plan, dag):
    """Early publish (executor --publish plan): the tasks of `plan` with a consumer in another region whose outputs no
    later task of the same region rewrites (the executor's safety rule, planned_graph_ctx __rewrite_after). Returns
    the set of task ids; the generator stores it in plan.published and writes the plan's `publish` column."""
    region_of = plan.region_of()
    out = set()
    for r in plan.regions:
        order = sorted(r.tasks)  # the executor materializes a region's tasks in task-id order
        for i, t in enumerate(order):
            if not any(region_of[s] != r.id for s in dag.succs[t]):
                continue
            mine = dag.task_writes.get(t, set())
            if any(mine & dag.task_writes.get(u, set()) for u in order[i + 1:]):
                continue
            out.add(t)
    return out
