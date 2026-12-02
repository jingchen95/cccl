# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Data model for the region scheduler simulator: operator curves, platform constants, task DAGs, plans.

Units: milliseconds, millijoules, MHz, bytes. Pure standard library.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field


@dataclass
class Curve:
    """Measured operator at requested MHz -> (time_ms, energy_mj); linear interpolation in between."""

    name: str
    points: dict  # mhz -> (time_ms, energy_mj)

    def __post_init__(self):
        self._freqs = sorted(self.points)

    def freqs(self):
        return list(self._freqs)

    def _interp(self, mhz, index):
        fs = self._freqs
        if mhz <= fs[0]:
            return self.points[fs[0]][index]
        if mhz >= fs[-1]:
            return self.points[fs[-1]][index]
        j = bisect.bisect_left(fs, mhz)
        if fs[j] == mhz:
            return self.points[mhz][index]
        lo, hi = fs[j - 1], fs[j]
        w = (mhz - lo) / (hi - lo)
        return self.points[lo][index] * (1 - w) + self.points[hi][index] * w

    def time_ms(self, mhz):
        return self._interp(mhz, 0)

    def energy_mj(self, mhz):
        return self._interp(mhz, 1)

    def power_w(self, mhz):
        return self.energy_mj(mhz) / self.time_ms(mhz)

    def best_mhz(self):
        return min(self._freqs, key=lambda f: self.points[f][1])


@dataclass
class Transfer:
    """Peer copy model: time = latency + bytes / bandwidth; energy = bytes * energy_per_byte.
    `pairs` (2026-10-30, heterogeneous interconnect): optional {(src_gpu, dst_gpu): Transfer} overrides; a copy whose
    (src, dst) is in the table uses that entry, every other copy the default fields. Callers that know the endpoints pass
    src/dst (simulator copy site, HEFT placement); callers that do not get the default, i.e. the historical behaviour."""

    latency_ms: float
    gb_per_s: float
    mj_per_gb: float
    source: str = "assumed"
    direct_mj_per_gb: float = None  # energy above idle of a direct peer DMA copy (graph memcpy node); None = mj_per_gb
    pairs: dict = None  # (src, dst) -> Transfer (without its own pairs)

    def for_pair(self, src=None, dst=None):
        if self.pairs and src is not None and dst is not None and (src, dst) in self.pairs:
            return self.pairs[(src, dst)]
        return self

    def time_ms(self, nbytes, src=None, dst=None):
        t = self.for_pair(src, dst)
        return t.latency_ms + nbytes / (t.gb_per_s * 1e6)

    def energy_mj(self, nbytes, direct=False, src=None, dst=None):
        t = self.for_pair(src, dst)
        per_gb = t.direct_mj_per_gb if direct and t.direct_mj_per_gb is not None else t.mj_per_gb
        return nbytes / 1e9 * per_gb

    def is_heterogeneous(self):
        return bool(self.pairs)


@dataclass
class Platform:
    name: str
    grid: tuple  # measured clocks (MHz), ascending
    idle_default_w: float  # board power idle, clocks not locked
    idle_locked_w: float  # board power idle, clock locked (measured at max; assumed flat)
    switch_ms: float  # synchronous clock change: drain + NVML call (0 under the daemon switch mode)
    switch_mj: float  # energy of the change itself (beyond idle during switch_ms)
    launch_ms: float  # per region (cudaGraphLaunch + host dispatch)
    task_overhead_ms: float  # per task inside a graph (kernel node gap)
    transfer: Transfer
    curves: dict = field(default_factory=dict)  # kind -> Curve
    energy_scale: dict = field(default_factory=dict)  # clock -> measured/profiled energy factor (replay calibration)
    max_gpus: int = 4
    fine_step: int = 15  # supported-clock step (A100 and L40S: 15 MHz)
    fine_floor: int = 0  # planners never go below this clock (where no operator optimum lies)
    switch_latency_ms: float = 0.0  # daemon switch mode: the new clock lands this long after the region
    # starts (NVML latency on a CPU thread); the region's first tasks run at the old clock until then
    # Execution-context corrections (A100 C3 diagnosis, 2026-10-19; all default to "off" so that the historical
    # predictions are reproduced exactly):
    kind_time_factor: dict = field(default_factory=dict)  # kind -> factor on the operator's time AND energy (same
    # power), e.g. a TRSM solved in two 1024-row calls instead of one (cuBLAS 12.9 capture, 1.36x on the A100)
    h2d_gb_s_per_gpu: float = 0.0  # graph backend: input tiles are staged host -> device by memcpy nodes inside the
    # first region that touches them, once per replay; 0 = not modelled (the historical behaviour)
    h2d_aggregate_gb_s: float = 0.0  # host-side limit shared by the k GPUs: per-GPU rate = min(per_gpu, aggregate / k)
    h2d_mj_per_gb: float = 0.0  # DMA energy above idle during the staging copy
    h2d_overlap: bool = False  # staging memcpy nodes run on the copy engine concurrently with the region's kernels
    # (the region ends no earlier than its staging); False = serialised before the region

    @property
    def f_max(self):
        return self.grid[-1]

    def fine_grid(self, step=None, floor=None):
        """Clocks the planners may choose: the supported-clock step between the measured points
        (curves are interpolated), cut below `floor` where no operator has its optimum."""
        step = step or self.fine_step
        lo = floor if floor is not None else max(self.fine_floor, self.grid[0])
        return tuple(sorted(set(range(lo, self.f_max + 1, step)) | {self.f_max}))

    def idle_w(self, mhz):
        return self.idle_default_w if mhz == 0 else self.idle_locked_w

    def daemon_switch(self, latency_ms, stall_ms=None):
        """Clock switches requested by the stream's host task (or a host-function node on the graph
        backend) and applied by a CPU thread (executor --switch-mode daemon / daemon-pergpu). MEASURED
        2026-10-16 (NVML microbenchmark research_spikes/nvml_switch_probe + device-side spans of Slurm
        276234/276918): the locked-clock call does not stall the GPU nor the launch path, and calls on
        different devices run in parallel; what remains is the LATENCY until the new clock lands (one
        call is 7-12 ms, and one thread serving all GPUs queues up: median 67 ms, with one thread per
        GPU 25 ms), during which the region runs at the old clock. Default stall 0; `latency_ms` is the
        queue lag to assume. (The earlier 0.7 x drain stall came from a measurement window that included
        the daemon's backlog, see planned_gcn_stf/CRITERIA.md.)"""
        # Known limit (2026-10-17, planned_gcn_stf/CRITERIA.md): there is no per-switch device cost to add.
        # Microbenchmarks exclude NVML stalls, host-function-node latency (0.4 ms, independent of graph
        # length), clock ramp and kernel slowdown at low clocks; yet the Cholesky-2048 island plans (42-76
        # switches, regions at 2040/2520 MHz) finish 4-7% later than simulated while their regions run 5-7%
        # faster than the curves. The error is in the waiting between regions of clock-heterogeneous plans,
        # not in the switch; default stall 0, the island predictions on long graphs are optimistic.
        self.switch_ms = float(stall_ms) if stall_ms is not None else 0.0
        if stall_ms:
            self.switch_mj = self.switch_ms * self.idle_locked_w  # mJ = ms x W: no measurable energy beyond idle
        self.switch_latency_ms = float(latency_ms)
        return self

    def energy_factor(self, mhz):
        """Replay calibration: operator energy at a locked clock is scaled by the factor measured for
        that clock on end-to-end replays (piecewise linear between calibrated clocks, 1 without data)."""
        if not self.energy_scale:
            return 1.0
        f = self.f_max if mhz == 0 else mhz
        fs = sorted(self.energy_scale)
        if f <= fs[0]:
            return self.energy_scale[fs[0]]
        if f >= fs[-1]:
            return self.energy_scale[fs[-1]]
        j = bisect.bisect_left(fs, f)
        if fs[j] == f:
            return self.energy_scale[f]
        lo, hi = fs[j - 1], fs[j]
        w = (f - lo) / (hi - lo)
        return self.energy_scale[lo] * (1 - w) + self.energy_scale[hi] * w

    def curve(self, kind):
        factor = self.kind_time_factor.get(kind)
        if not factor:
            return self.curves[kind]
        cache = self.__dict__.setdefault("_scaled_curves", {})
        key = (kind, factor)
        if key not in cache:
            base = self.curves[kind]
            cache[key] = Curve(base.name, {f: (t * factor, e * factor) for f, (t, e) in base.points.items()})
        return cache[key]


DEFAULT_CLOCK = 0  # "not locked": executes like f_max, idles like default


@dataclass(frozen=True)
class Task:
    id: int
    kind: str  # curve name
    inputs: tuple  # producer task ids (objects are identified by their producing task); -1 = initial input
    out_bytes: int
    group: tuple = ()  # grouping key for region partitioning, e.g. (batch, layer)
    label: str = ""


class DAG:
    def __init__(self, tasks, initial_bytes=None, edge_objects=None, object_bytes=None, task_writes=None):
        """edge_objects: (producer, consumer) -> set of data objects the consumer reads from the producer; an edge
        without objects is an ordering-only dependency (WAR), along which nothing is copied. object_bytes: object -> bytes.
        Without them every edge carries the producer's single output of out_bytes (the Cholesky convention)."""
        self.tasks = list(tasks)
        self.by_id = {t.id: t for t in self.tasks}
        self.preds = {t.id: [p for p in t.inputs if p >= 0] for t in self.tasks}
        self.succs = {t.id: [] for t in self.tasks}
        for t in self.tasks:
            for p in self.preds[t.id]:
                self.succs[p].append(t.id)
        self.initial_bytes = initial_bytes or {}
        self.edge_objects = edge_objects
        self.object_bytes = object_bytes or {}
        self.task_writes = task_writes or {}  # task -> set of data objects it writes (early-publish safety check)

    def transfer_bytes(self, producer, consumers):
        """Bytes a GPU running `consumers` must fetch from `producer`'s GPU: the union of the objects those consumers read
        from it (per-object accounting), else the producer's single output (every consumer needs all of it)."""
        if self.edge_objects is None:
            return self.out_bytes(producer)
        objects = set()
        for t in consumers:
            objects |= self.edge_objects.get((producer, t), set())
        return sum(self.object_bytes.get(o, 0) for o in objects)

    def __len__(self):
        return len(self.tasks)

    def topological(self):
        """Program order: task ids ascending are required to be a topological order."""
        for t in self.tasks:
            assert all(p < t.id for p in self.preds[t.id]), "task ids must be topological"
        return [t.id for t in self.tasks]

    def out_bytes(self, task_id):
        return self.by_id[task_id].out_bytes


@dataclass
class Region:
    id: int
    tasks: list  # task ids in execution order
    gpu: int
    mhz: int  # 0 = default clocks
    lane: int = 0  # 0 = whole GPU, or lane 0 (S SMs) / 1 (the rest) of a split GPU

    def kinds(self, dag):
        return [dag.by_id[t].kind for t in self.tasks]


DEFAULT_REGION_DEPS = False  # executor semantics every new Plan starts with: False = stream backend
# (planned_gcn_stf), True = graph backend (planned_cholesky); plan generators set it once for their executor


def _default_region_deps():
    return DEFAULT_REGION_DEPS


@dataclass
class Plan:
    name: str
    k: int
    regions: list  # Region, ids 0..n-1
    orders: list  # per GPU: region ids in stream order (lanes interleaved; each lane keeps its own order)
    single_graph: bool = False  # stock CUDASTF: one launch for everything, no per-region launch cost
    splits: list = None  # per GPU: SMs of lane 0 (0 = GPU not split; lane 1 gets the rest)
    pool_lanes: bool = True  # a lane is a CUDASTF stream pool: the first READY region of the lane's queue
    # runs next (independent tasks overlap dependency stalls); False = strict queue order
    region_deps: bool = field(default_factory=_default_region_deps)  # graph-backend semantics (planned_graph_ctx): a region is one graph launch whose
    # outputs exist only when the whole region has completed, so a consumer region waits for its producer
    # REGIONS to end, not for the producer tasks; False = stream-backend task-level dependencies
    extra_region_preds: dict = field(default_factory=dict)  # region id -> region ids it must wait for to COMPLETE beyond
    # its data dependencies: the executor's copy-order edges, imported from a materialized run (region_edges.csv)
    published: set = field(default_factory=set)  # early publish (executor --publish plan): tasks after which the region
    # graph records an event; a consumer region waits for these tasks' events instead of the whole producer region

    def split_of(self, g):
        return self.splits[g] if self.splits else 0

    def region_of(self):
        out = {}
        for r in self.regions:
            for t in r.tasks:
                out[t] = r.id
        return out

    def switches(self):
        n = 0
        for order in self.orders:
            cur = None
            for rid in order:
                f = self.regions[rid].mhz
                if cur is not None and f != cur:
                    n += 1
                cur = f
        return n

    def describe(self):
        parts = []
        for g, order in enumerate(self.orders):
            if not order:
                continue
            runs = []
            for rid in order:
                r = self.regions[rid]
                if runs and runs[-1][0] == (r.mhz, r.lane):
                    runs[-1][1] += len(r.tasks)
                    runs[-1][2] += 1
                else:
                    runs.append([(r.mhz, r.lane), len(r.tasks), 1])
            split = f"[split {self.split_of(g)}] " if self.split_of(g) else ""
            parts.append(f"gpu{g}: {split}" + " | ".join(f"{m[0] or 'def'}MHz{'/L' + str(m[1]) if self.split_of(g) else ''} x{n}t/{c}r" for m, n, c in runs))
        return "; ".join(parts)


SPLIT_AFTER_REMOTE_OUTPUT = True  # region builder rule for the graph backend, see plan_from_assignment


def _succs(dag):
    cache = getattr(dag, "_succs_cache", None)
    if cache is None:
        cache = {}
        for t, ps in dag.preds.items():
            for p in ps:
                cache.setdefault(p, []).append(t)
        try:
            dag._succs_cache = cache
        except AttributeError:
            pass
    return cache


def plan_from_assignment(name, k, dag, gpu_of, mhz_of, orders_tasks, merge_same_clock=True, single_graph=False,
                         global_order=None):
    """Build a plan from per-task gpu/clock and per-GPU task orders; consecutive same-clock tasks on
    a GPU become one region when merge_same_clock (regions are the units launched and clocked).

    A region waits for all its external inputs before it starts, so merging must keep the region
    graph acyclic: task t joins the open region R of its GPU only if no external predecessor of t
    depends (transitively) on R. Tasks are processed in `global_order` (a topological order
    consistent with the per-GPU orders; default: task ids)."""
    if global_order is None:
        global_order = sorted(mhz_of)
    position = {t: i for g in range(k) for i, t in enumerate(orders_tasks[g])}
    regions, orders = [], [[] for _ in range(k)]
    open_region = [None] * k
    region_of = {}
    rdeps = []  # region id -> set of region ids it directly depends on (grows while the region is open)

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
        g = gpu_of[t]
        f = mhz_of[t]
        current = open_region[g]
        if current is not None:
            expected = position[t] == position[current.tasks[-1]] + 1
        else:
            expected = position[t] == 0
        assert expected, "global_order must be consistent with the per-GPU orders"
        can_merge = merge_same_clock and current is not None and current.mhz == f
        if can_merge:
            # a region launch waits for all its external inputs, so a task fed from another GPU starts
            # a new region (otherwise the whole merged region would wait for that producer)
            can_merge = not any(gpu_of[p] != g for p in dag.preds[t])
        if can_merge and SPLIT_AFTER_REMOTE_OUTPUT and DEFAULT_REGION_DEPS:
            # graph backend: a consumer region waits for the WHOLE producer region, so a task whose output another
            # GPU consumes must end its region, or that GPU waits for the rest of the region as well (measured
            # 2026-10-17: merging POTRF_0 with its three same-GPU successors delayed the other GPUs by 7 ms = 14%
            # of the Cholesky-1024 makespan, Slurm 277654)
            last = current.tasks[-1]
            can_merge = not any(gpu_of[s] != g for s in _succs(dag).get(last, ()))
        if can_merge:
            ext = {region_of[p] for p in dag.preds[t] if region_of[p] != current.id}
            # an external predecessor region that (transitively) depends on the open region closes a cycle
            can_merge = not reaches(ext, current.id)
        if can_merge:
            current.tasks.append(t)
        else:
            current = Region(len(regions), [t], g, f)
            regions.append(current)
            rdeps.append(set())
            orders[g].append(current.id)
            open_region[g] = current
        region_of[t] = current.id
        rdeps[current.id] |= {region_of[p] for p in dag.preds[t] if region_of[p] != current.id}
    return Plan(name, k, regions, orders, single_graph)


def is_nan(x):
    return isinstance(x, float) and math.isnan(x)
