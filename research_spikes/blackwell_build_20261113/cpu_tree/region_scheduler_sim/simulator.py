# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Event-driven execution model of a region plan on k GPUs, following the calibrated executor:

- one stream per GPU lane, regions in the given order; a region starts when its lane is free, the
  GPU's clock is set, and every input object is resident (peer copies are enqueued on the
  DESTINATION lane right before the consumer, as in planned_graph_ctx);
- a clock change is synchronous for the whole GPU (both lanes drain; switch_ms + switch_mj);
- a GPU may be split into two lanes (green contexts, S and N-S SMs): a task on a lane takes
  T(f) x time_factor(kind, S) x interference(kind, other lane's kind); the lanes' dynamic powers add
  on top of the GPU idle power and the sum is clamped at the board cap (coschedule.py);
- energy is integrated over time per GPU from the recorded intervals, so an unsplit GPU reproduces
  sum(task energy) + idle during gaps exactly;
- makespan = last finish over the GPUs used; allocated accounting (only used GPUs), `charge_unused`
  adds the default-clock idle energy of the node's other GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import model as _model
from model import DEFAULT_CLOCK, Plan


@dataclass
class LaneState:
    avail_ms: float = 0.0
    busy_ms: float = 0.0


@dataclass
class GPUState:
    lanes: list
    mhz: int = DEFAULT_CLOCK
    resident: set = field(default_factory=set)
    pending_old_f: object = None  # daemon mode: clock in force until the last request lands ...
    pending_applied: object = None  # ... at this time (carried across region boundaries)
    switches: int = 0
    intervals: list = field(default_factory=list)  # (start, end, w[, absolute]) compute / copy / switch intervals
    extra_mj: float = 0.0  # switch energy and transfer energy (not power x time)
    clock_segments: list = field(default_factory=list)  # (start, mhz) clock history

    @property
    def avail_ms(self):
        return max(l.avail_ms for l in self.lanes)

    @property
    def busy_ms(self):
        return sum(l.busy_ms for l in self.lanes)


@dataclass
class Result:
    time_ms: float
    energy_mj: float
    switches: int
    transfer_bytes: int
    transfer_ms: float
    finish: dict  # task id -> finish time
    gpu_busy_ms: list
    region_start: dict = field(default_factory=dict)
    gpu_of: dict = field(default_factory=dict)
    capped_ms: float = 0.0  # time during which the additive lane power hit the cap
    task_windows: dict = field(default_factory=dict)  # task -> (gpu, lane, start, end)

    def __repr__(self):
        return f"Result(T={self.time_ms:.1f} ms, E={self.energy_mj / 1000:.1f} J, switches={self.switches})"


def effective_mhz(platform, mhz):
    return platform.f_max if mhz == DEFAULT_CLOCK else mhz


def region_cost(platform, dag, tasks, mhz, single_graph=False):
    """(time_ms, energy_mj) of executing `tasks` back to back at `mhz` on a whole GPU."""
    f = effective_mhz(platform, mhz)
    graph_backend = _model.DEFAULT_REGION_DEPS  # graph backend: no launch gap, no per-task overhead, active-state idle
    idle_w = platform.idle_locked_w if graph_backend and mhz == DEFAULT_CLOCK else platform.idle_w(mhz)
    t = 0.0 if single_graph or graph_backend else platform.launch_ms
    e = t * idle_w / 1000
    overhead = 0.0 if graph_backend else platform.task_overhead_ms
    for task in tasks:
        curve = platform.curve(dag.by_id[task].kind)
        t += overhead + curve.time_ms(f)
        e += overhead * idle_w / 1000 + curve.energy_mj(f)
    return t, e


def lane_sms(plan, platform, g, lane):
    s = plan.split_of(g)
    if not s:
        return 0
    total = getattr(platform, "total_sms", 0) or (platform.cosched.total_sms if getattr(platform, "cosched", None) else 0)
    return s if lane == 0 else max(total - s, 1)


def dominant_kind(plan, dag, g, lane):
    counts = {}
    for rid in plan.orders[g]:
        r = plan.regions[rid]
        if r.lane == lane:
            for t in r.tasks:
                counts[dag.by_id[t].kind] = counts.get(dag.by_id[t].kind, 0) + 1
    return max(counts, key=counts.get) if counts else None


def simulate(plan: Plan, dag, platform, charge_unused=False, initial_mhz=None, start_resident=None, _overlap=None, copies_log=None):
    """Simulate a plan. `initial_mhz` (per GPU) is the clock before the first region (steady-state
    replay: the last clock of the previous replay); default is each GPU's first region clock.
    On split GPUs the measured pair slowdown applies only while the other lane computes: a first pass
    without interference gives the lane timelines, the per-task overlap fraction scales the slowdown
    in the second pass."""
    k = plan.k
    model = getattr(platform, "cosched", None)
    if _overlap is None and plan.splits and any(plan.splits) and model is not None:
        first = simulate(plan, dag, platform, charge_unused, initial_mhz, start_resident, _overlap={})
        busy = {}
        for t, (g, lane, a, b) in first.task_windows.items():
            busy.setdefault((g, lane), []).append((a, b))
        overlap = {}
        for t, (g, lane, a, b) in first.task_windows.items():
            covered = 0.0
            for oa, ob in busy.get((g, 1 - lane), []):
                lo, hi = max(a, oa), min(b, ob)
                if hi > lo:
                    covered += hi - lo
            overlap[t] = min(1.0, covered / (b - a)) if b > a else 0.0
        return simulate(plan, dag, platform, charge_unused, initial_mhz, start_resident, _overlap=overlap)
    overlap_of = _overlap or {}

    def idle_of(mhz):
        # graph backend: back-to-back graph launches with sub-ms gaps never leave the active P-state, so an
        # unlocked GPU idles at the locked idle power (measured: Cholesky L40S replays at default and at a
        # locked f_max clock draw the same energy); the stream backend's idle gaps are long enough to downclock
        if plan.region_deps and mhz == DEFAULT_CLOCK:
            return platform.idle_locked_w
        return platform.idle_w(mhz)

    gpus = [GPUState(lanes=[LaneState(), LaneState()]) for _ in range(k)]
    for g in range(k):
        first = plan.orders[g][0] if plan.orders[g] else None
        gpus[g].mhz = initial_mhz[g] if initial_mhz else (plan.regions[first].mhz if first is not None else DEFAULT_CLOCK)
        gpus[g].clock_segments.append((0.0, gpus[g].mhz))
        if start_resident:
            gpus[g].resident |= set(start_resident[g])
    # per-lane region queues
    queues = [[[rid for rid in plan.orders[g] if plan.regions[rid].lane == lane] for lane in (0, 1)] for g in range(k)]
    cursors = [[0, 0] for _ in range(k)]
    pending = [[list(q) for q in gq] for gq in queues]  # pool lanes: not-yet-run regions, queue order
    other_kind = {}
    for g in range(k):
        if plan.split_of(g):
            other_kind[(g, 0)] = dominant_kind(plan, dag, g, 1)
            other_kind[(g, 1)] = dominant_kind(plan, dag, g, 0)
    finish, gpu_of, region_start, task_windows = {}, {}, {}, {}
    region_end = {}  # region id -> end of its last task (graph-backend dependency granularity)
    region_of = plan.region_of() if plan.region_deps else None

    def ready_time(p):
        """When the data produced by task p can be consumed: the task's end, or its whole region's end (graph backend,
        unless the task is published: an event node right after it releases its consumers early)."""
        return region_end[region_of[p]] if plan.region_deps and p not in plan.published else finish[p]
    transfer_bytes, transfer_ms = 0, 0.0
    remaining = sum(len(o) for o in plan.orders)
    # graph backend: ONE host thread launches every region of every GPU in region-id order (planned_graph_ctx
    # replays `__order_`); a drain switch blocks that thread (it waits for the switching GPU's in-flight regions,
    # then calls NVML synchronously), so the launches of all later regions, on every GPU, are delayed by it.
    # Measured 2026-10-16: 18 host gaps of ~11 ms per replay in drain mode (Cholesky-1024, Slurm 276235) and
    # none in daemon mode (iterations >= 1), see planned_gcn_stf/CRITERIA.md. Region ids must be topological
    # for the strict id-order pass (they are: plans number regions in launch order); otherwise fall back.
    host_order = bool(plan.region_deps) and all(
        all(region_of[p] < r.id for t in r.tasks for p in dag.preds[t] if region_of[p] != r.id) for r in plan.regions)
    next_id, host_t = 0, 0.0
    while remaining:
        progressed = False
        for g in range(k):
            for lane in (0, 1):
                q = queues[g][lane]
                if cursors[g][lane] >= len(q):
                    continue
                if plan.pool_lanes:
                    # stream pool: among the lane's regions whose inputs are all scheduled, the one that
                    # can start earliest (queue order breaks ties); graph backend (region_deps): the executor
                    # launches a GPU's ready regions in id order, so the lowest ready id goes first
                    chosen, best_est = None, None
                    lane_avail = gpus[g].lanes[lane].avail_ms
                    for rid in pending[g][lane]:
                        cand = plan.regions[rid]
                        if host_order and rid != next_id:
                            continue  # the host thread has not reached this region yet
                        needed = sorted({p for t in cand.tasks for p in dag.preds[t] if p not in cand.tasks})
                        if not all(p in finish for p in needed):
                            continue
                        if not all(q in region_end for q in plan.extra_region_preds.get(rid, ())):
                            continue
                        if plan.region_deps:
                            chosen = (rid, needed)
                            break
                        est = max([lane_avail] + [ready_time(p) for p in needed])
                        if best_est is None or est < best_est - 1e-9:
                            chosen, best_est = (rid, needed), est
                    if chosen is None:
                        continue
                    region = plan.regions[chosen[0]]
                    needed = chosen[1]
                    pending[g][lane].remove(chosen[0])
                else:
                    region = plan.regions[q[cursors[g][lane]]]
                    needed = sorted({p for t in region.tasks for p in dag.preds[t] if p not in region.tasks})
                    if not all(p in finish for p in needed):
                        continue
                    if not all(r in region_end for r in plan.extra_region_preds.get(region.id, ())):
                        continue
                st = gpus[g]
                ls = st.lanes[lane]
                t = ls.avail_ms
                if host_order:
                    next_id += 1
                    t = max(t, host_t)  # a region cannot start before the host thread has launched it
                old_f, t_applied = None, None  # daemon switch: old clock in force until t_applied
                if region.mhz == st.mhz and st.pending_applied is not None and t < st.pending_applied:
                    # the previous region's clock request has not landed yet: this region keeps running at the old
                    # clock until it does (before 2026-10-20 the model forgot the pending request at the region
                    # boundary; review example: 40 ms predicted against 35 under the persistent clock state)
                    old_f, t_applied = st.pending_old_f, st.pending_applied
                if region.mhz != st.mhz:
                    # clock change: the whole GPU drains (the switch host task holds both lane tokens)
                    t = max(l.avail_ms for l in st.lanes)
                    if platform.switch_ms > 0:
                        # drain mode: NVML runs in the host task, the GPU idles for switch_ms; all-in
                        # measured switch energy as an absolute power over the switch window. Graph backend:
                        # the launch thread itself waits for the drain and the call (host_t), so every later
                        # launch on every GPU is pushed behind it
                        if host_order:
                            t = max(t, host_t)
                        st.intervals.append((t, t + platform.switch_ms, platform.switch_mj / platform.switch_ms, True))
                        for l in st.lanes:
                            l.avail_ms = t + platform.switch_ms
                            l.busy_ms += platform.switch_ms
                        t += platform.switch_ms
                        t_applied = t
                        if host_order:
                            host_t = t
                    else:
                        # daemon mode: the host task only posts the request; the next tasks start at once
                        # and run at the old clock until NVML lands (switch_latency_ms)
                        old_f = effective_mhz(platform, st.mhz)
                        t_applied = t + platform.switch_latency_ms
                    st.mhz = region.mhz
                    st.clock_segments.append((t_applied, st.mhz))
                    st.switches += 1
                    st.pending_old_f, st.pending_applied = old_f, (t_applied if old_f is not None else None)
                f = effective_mhz(platform, region.mhz)
                idle_w = idle_of(region.mhz)
                if plan.region_deps:
                    # The graph executor enqueues every predecessor event wait before launching any deferred copy.
                    # One early input's transfer cannot overlap a later input's release or a copy-order predecessor.
                    for p in needed:
                        t = max(t, ready_time(p))
                    for r in plan.extra_region_preds.get(region.id, ()):
                        t = max(t, region_end[r])
                for p in needed:
                    if p in st.resident:
                        continue
                    nbytes = dag.transfer_bytes(p, region.tasks)
                    if nbytes == 0:
                        continue  # ordering-only dependency (WAR): nothing to copy, the wait below still applies
                    dur = platform.transfer.time_ms(nbytes, src=gpu_of.get(p), dst=g)  # per-pair cost when the platform has one
                    start = max(t, ready_time(p))
                    # graph backend: peer copies are memcpy nodes (direct DMA) whose energy above idle is the
                    # platform's direct-copy figure, the stream backend's staged transfers cost mj_per_gb
                    e_copy = platform.transfer.energy_mj(nbytes, direct=plan.region_deps, src=gpu_of.get(p), dst=g)
                    st.intervals.append((start, start + dur, e_copy / dur if dur > 0 else 0.0))  # mJ/ms = W
                    if copies_log is not None:  # (region, model source GPU = producer's, destination GPU, bytes): copy_source_check.py
                        copies_log.append((region.id, gpu_of.get(p), g, nbytes))
                    ls.busy_ms += dur
                    t = start + dur
                    transfer_bytes += nbytes
                    transfer_ms += dur
                    st.resident.add(p)
                # inputs already resident on this GPU may come from the other lane (or an earlier
                # transfer): the region cannot start before they are finished
                for p in needed:
                    t = max(t, ready_time(p))
                for r in plan.extra_region_preds.get(region.id, ()):
                    t = max(t, region_end[r])  # copy-order edge: the producer region must have completed
                # graph backend: the executor stages every initial input tile from pinned host memory by a memcpy node
                # inside the first region that touches it (once per replay); measured on the A100 (C3) as the whole
                # excess of the regions that carry such nodes, at 12-24 GB/s depending on how many GPUs share the host
                h2d_end = 0.0
                if plan.region_deps and platform.h2d_gb_s_per_gpu > 0:
                    h2d_bytes = sum(dag.initial_bytes.get(task, 0) for task in region.tasks)
                    if h2d_bytes:
                        rate = platform.h2d_gb_s_per_gpu
                        if platform.h2d_aggregate_gb_s > 0:
                            rate = min(rate, platform.h2d_aggregate_gb_s / k)
                        dur = h2d_bytes / (rate * 1e6)  # bytes / (GB/s) -> ms
                        e_h2d = platform.h2d_mj_per_gb * h2d_bytes / 1e9
                        st.intervals.append((t, t + dur, e_h2d / dur if dur > 0 else 0.0))
                        transfer_bytes += h2d_bytes
                        transfer_ms += dur
                        if platform.h2d_overlap:
                            h2d_end = t + dur
                        else:
                            ls.busy_ms += dur
                            t += dur
                region_start[region.id] = t
                sms = lane_sms(plan, platform, g, lane)
                # graph backend: graph launches are asynchronous and overlap the previous graph's execution
                # (measured: a region's GPU time equals the sum of its kernels, no launch gap), stock CUDASTF
                # (single_graph) has no per-region launch either
                no_launch = plan.single_graph or plan.region_deps
                tt = t + (0.0 if no_launch else platform.launch_ms)
                if not no_launch:
                    st.intervals.append((t, tt, 0.0))
                for task in region.tasks:
                    kind = dag.by_id[task].kind
                    curve = platform.curve(kind)
                    base_t = curve.time_ms(f)
                    e_task = curve.energy_mj(f) * platform.energy_factor(region.mhz)  # replay-calibrated operator energy
                    dyn_w = max(e_task / base_t - idle_w, 0.0) if base_t > 0 else 0.0  # mJ/ms = W
                    dur = base_t
                    if sms and model is not None:
                        dur = base_t * model.time_factor(kind, region.mhz, sms, platform.f_max)
                        slow, _ = model.interference(kind, other_kind.get((g, lane)) or kind, region.mhz, sms,
                                                     max(model.total_sms - sms, 1), platform.f_max)
                        dur *= 1.0 + (slow - 1.0) * overlap_of.get(task, 0.0)
                        dyn_w *= model.dyn_power_share(kind, region.mhz, sms, platform.f_max, platform.idle_locked_w)
                    # graph backend: tasks are nodes of one captured graph, no per-task launch overhead
                    overhead = 0.0 if plan.region_deps else platform.task_overhead_ms
                    st.intervals.append((tt, tt + overhead, 0.0))
                    tt += overhead
                    if old_f is not None and tt < t_applied:
                        # daemon switch tail: the part of the task before t_applied runs at the old clock
                        # (its speed and dynamic power), the rest at the region's clock
                        base_old = curve.time_ms(old_f)
                        e_old = curve.energy_mj(old_f) * platform.energy_factor(st.clock_segments[-2][1] if len(st.clock_segments) > 1 else region.mhz)
                        dyn_old = max(e_old / base_old - idle_w, 0.0) if base_old > 0 else 0.0
                        dur_old = base_old * (dur / base_t if base_t > 0 else 1.0)  # same lane/SM factors
                        done = (t_applied - tt) / dur_old if dur_old > 0 else 1.0
                        if done >= 1.0:
                            st.intervals.append((tt, tt + dur_old, dyn_old, False, lane, kind, sms))
                            task_windows[task] = (g, lane, tt, tt + dur_old)
                            tt += dur_old
                        else:
                            st.intervals.append((tt, t_applied, dyn_old, False, lane, kind, sms))
                            rest = (1.0 - done) * dur
                            st.intervals.append((t_applied, t_applied + rest, dyn_w, False, lane, kind, sms))
                            task_windows[task] = (g, lane, tt, t_applied + rest)
                            tt = t_applied + rest
                        finish[task] = tt
                        gpu_of[task] = g
                        st.resident.add(task)
                        continue
                    st.intervals.append((tt, tt + dur, dyn_w, False, lane, kind, sms))
                    task_windows[task] = (g, lane, tt, tt + dur)
                    tt += dur
                    finish[task] = tt
                    gpu_of[task] = g
                    st.resident.add(task)
                tt = max(tt, h2d_end)  # overlapped staging: the region ends no earlier than its last staged tile
                ls.busy_ms += tt - t
                ls.avail_ms = tt
                region_end[region.id] = tt
                cursors[g][lane] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise RuntimeError("deadlock: region orders are inconsistent with the DAG")
    makespan = max((s.avail_ms for s in gpus), default=0.0)
    energy = 0.0
    capped_ms = 0.0
    cap = model.cap_w if model is not None else float("inf")
    for s in gpus:
        # sweep the GPU's intervals: power = idle(clock) + sum of overlapping dynamic powers, clamped at the cap
        normalised = [(iv[0], iv[1], iv[2], len(iv) > 3 and iv[3], iv[4] if len(iv) > 4 else None, iv[5] if len(iv) > 5 else None,
                       iv[6] if len(iv) > 6 else 0) for iv in s.intervals]
        split = plan.split_of(gpus.index(s)) if plan.splits else 0
        points = sorted({0.0, makespan} | {iv[0] for iv in normalised} | {iv[1] for iv in normalised} | {c for c, _ in s.clock_segments})
        clocks = sorted(s.clock_segments)
        active = sorted(normalised)
        j = 0
        import bisect
        starts = [iv[0] for iv in active]
        for i in range(len(points) - 1):
            a, b = points[i], points[i + 1]
            if b <= a:
                continue
            mid = (a + b) / 2
            # clock in force
            mhz = clocks[0][1]
            for c, m in clocks:
                if c <= mid:
                    mhz = m
            dyn = 0.0
            absolute = None
            lanes_active = {}
            hi = bisect.bisect_right(starts, mid)
            for x in range(hi):
                sa, sb, w, is_abs, lane, kind, sms = active[x]
                if sa <= mid < sb:
                    if is_abs:
                        absolute = w
                    else:
                        dyn += w
                        if kind is not None:
                            lanes_active[lane] = (kind, sms)
            if absolute is not None:
                power = absolute
            elif split and model is not None and lanes_active:
                # split GPU: measured powers (standalone at the lane's SM count, or the concurrent pair)
                if len(lanes_active) == 2:
                    (ka, sa_), (kb, sb_) = lanes_active[0], lanes_active[1]
                    power = model.pair_power(ka, kb, mhz, sa_, sb_, platform.f_max, platform)
                else:
                    (kind, sms), = lanes_active.values()
                    power = model.standalone_power(kind, mhz, sms, platform.f_max, platform)
                if power is None:
                    power = idle_of(mhz) + dyn
                else:
                    # the SM-sweep pair/standalone powers are isolated profiles like the operator curves:
                    # the replay calibration factor applies to their dynamic part too
                    idle = idle_of(mhz)
                    power = idle + max(power - idle, 0.0) * platform.energy_factor(mhz)
            else:
                power = idle_of(mhz) + dyn
            if power > cap:
                power = cap
                capped_ms += b - a
            energy += power * (b - a)  # W x ms = mJ
        energy += s.extra_mj
    if charge_unused:
        energy += (platform.max_gpus - k) * makespan * platform.idle_default_w  # W x ms = mJ (the /1000 of before 2026-10-20 was a unit error, found in review)
    result = Result(makespan, energy, sum(s.switches for s in gpus), transfer_bytes, transfer_ms, finish,
                    [s.busy_ms for s in gpus], region_start, gpu_of, capped_ms)
    result.task_windows = task_windows
    return result
