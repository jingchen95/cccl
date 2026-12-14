# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Build a finite four-device panel without a CUDA runtime or private imports."""

import csv
import hashlib
import io
import json
import math
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = (
    HERE.parent
    / "experiment_completion_20261120/e4_instrumentation/src_stream/planned_gcn_stf.base.cu"
)
SIM = HERE.parent / "region_scheduler_sim"
CONTRACT = HERE.parent / "planned_gcn_stf"
sys.path[:0] = [str(SIM), str(CONTRACT)]
import gcn_run_contract as contract  # noqa: E402
from model import Curve  # noqa: E402

D = json.loads((HERE / "design.json").read_text())
GPUS = range(D["k"])
GRID = range(D["grid_start_mhz"], D["high_mhz"] + 1, D["step_mhz"])
HIGH = (max(GRID),) * len(GPUS)
SHAPES = [tuple(s) for s in D["shapes"]]
POINTS = (480, 615, 750, 870, 1005, 1140, 1275, 1410)
NAMES = [
    "spmm_n1m_d16_f256",
    "spmm_n2m_d16_f256",
    "spmm_n2m_d32_f256",
    "gemm_m1m_k256_n256",
    "gemm_m2m_k256_n256",
]


def encode(data):
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.write_bytes(encode(data) + b"\n")


def bundle():
    files = [
        HERE / name
        for name in (
            "design.json",
            "panel.py",
            "reference.py",
            "campaign.py",
            "build.py",
            "driver.patch",
        )
    ]
    files += [BASE, CONTRACT / "gcn_run_contract.py", SIM / "model.py"]
    return {f.name: digest(f.read_bytes()) for f in files}


def extract(directory):
    """Only these five shapes from the prior A100 worker schema. No host paths or UUIDs exported."""
    if (
        "oar_job_id=2230680"
        not in (directory / "environment.txt").read_text().splitlines()
    ):
        raise ValueError("wrong prior")
    cells = {}
    files = {}
    for kind in NAMES:
        cells[kind] = []
        for f in POINTS:
            (path,) = directory.glob(f"{kind}_f{f}_gpu*.csv")
            files[path.name] = digest(path.read_bytes())
            rows = contract.read_csv(path)
            n = int(kind.split("_")[1][1]) * 1048576
            conf = (
                f"cublasSgemm:FP32:m={n};n=256;k=256"
                if kind.startswith("gemm")
                else f"cusparseSpMM:FP32:rows={n};columns={n};features=256;nnz_per_row={kind.split('_')[2][1:]}"
            )
            if any(
                r["configuration"] != conf
                or int(r["requested_clock_mhz"]) != f
                or r["gpu_name"] != D["target"]
                for r in rows
            ):
                raise ValueError("operator identity mismatch")
            pair = []
            for typ, key in [
                ("latency", "latency_ms"),
                ("energy", "per_operation_energy_mj"),
            ]:
                vals = [float(r[key]) for r in rows if r["record_kind"] == typ]
                if not vals or not all(math.isfinite(x) and x > 0 for x in vals):
                    raise ValueError("invalid operator observations")
                pair.append(round(statistics.median(vals), 6))
            cells[kind].append(pair)
    return dict(
        source="MEASURED_PRIOR",
        job=2230680,
        raw_digest=digest(encode(files)),
        mhz=POINTS,
        cells_ms_mj=cells,
    )


def fixture():
    # Dimensionless test law scaled to arbitrary ms and mJ. Never eligible for execution.
    cells = {}
    for i, name in enumerate(NAMES):
        base = (10, 20, 40, 9, 18)[i]
        cells[name] = [
            [
                round(base * (1 + (1410 / f - 1) * (0.1 if i < 3 else 1)), 6),
                round(base * (110 + f / 10 + 30000 / f), 6),
            ]
            for f in POINTS
        ]
    return dict(source="SIMULATED", mhz=POINTS, cells_ms_mj=cells)


def curves(data):
    if (
        data["source"] not in ("MEASURED_PRIOR", "SIMULATED")
        or tuple(data["mhz"]) != POINTS
    ):
        raise ValueError("unknown grid or provenance")
    if data["source"] == "MEASURED_PRIOR" and (
        data["job"] != 2230680 or len(data["raw_digest"]) != 64
    ):
        raise ValueError("prior identity")
    result = {}
    for name in NAMES:
        vals = data["cells_ms_mj"][name]
        if len(vals) != len(POINTS) or any(
            len(p) != 2 or not all(math.isfinite(x) and x > 0 for x in p) for p in vals
        ):
            raise ValueError("bad profile")
        result[name] = Curve(name, dict(zip(POINTS, vals)))
    return result


def workload(cohort, tiny=False):
    rng = random.Random(D["shape_seed"])
    shapes = [(8, 2), (16, 2), (16, 4)] if tiny else SHAPES
    sizes = [
        shapes[rng.randrange(3) if cohort == "mixed" else D["equal_shape_index"]]
        for _ in range(D["batches"])
    ]
    f = 4 if tiny else D["features"]
    layers = D["layers"]
    dense = sum(n * f * 4 for n, _ in sizes)

    def csr(n, d):
        return 4 * (n + 1) + 8 * n * d

    shared = 4 * f * f + sum(csr(*s) for s in sorted(set(sizes)))
    # Logical operands counted once per task, including reset writes and repeated CSR/W reads.
    traffic = dense + layers * (4 * dense + sum(csr(*s) + 4 * f * f for s in sizes))
    return dict(
        source="SIMULATED",
        cohort=cohort,
        features=f,
        layers=layers,
        shapes=sizes,
        flops=layers * sum(2 * n * f * (d + f) for n, d in sizes),
        operator_tasks=len(sizes) * layers * 2,
        reset_tasks=len(sizes),
        logical_bytes=traffic,
        shared_bytes=shared,
        array_bytes_per_gpu=shared
        + 3 * D["slots_per_gpu"] * max(n for n, _ in sizes) * f * 4,
        input_spec={
            "version": "row-major-v1",
            "precision": "FP32",
            "csr": "col=(131*r+8191*j)%n, value=1/(1+j)",
            "H0": "0.01*((17*i+11+7919*b)%251)/251",
            "W": "0.002*((17*i+11)%251)/251",
        },
        shapes_sha256=digest(encode(sizes)),
        physical_traffic="UNKNOWN",
    )


def canonical(mapping):
    labels = list(dict.fromkeys(mapping))
    if (
        sorted(labels) != list(GPUS)
        or min(mapping.count(g) for g in GPUS) < D["slots_per_gpu"]
    ):
        raise ValueError("requires four populated GPUs with both slots")
    return tuple(labels.index(g) for g in mapping), labels


def placements(cost):
    """cost[b][clock] = (ms, mJ). Assignment only, issue order remains batch-major."""
    batches = range(len(cost))

    def assign(order, clocks, improve):
        load = [0.0] * 4
        m = [-1] * len(cost)

        def dt(b, g):
            return cost[b][clocks[g]][0]

        for b in order:
            g = min(GPUS, key=lambda j: (load[j] + dt(b, j), j))
            load[g] += dt(b, g)
            m[b] = g

        # Best-improving moves/swaps by descending load tuple, integer ns for deterministic ties.
        def key(xs):
            return tuple(sorted((round(x * 1e6) for x in xs), reverse=True))

        for _ in range(32 if improve else 0):
            best = key(load)
            move = None
            counts = [m.count(g) for g in GPUS]
            for b, g in enumerate(m):
                for j in list(range(b)) + [-1, -2, -3, -4]:
                    h = m[j] if j >= 0 else -1 - j
                    if h == g or (j < 0 and counts[g] <= 2):
                        continue
                    alt = load.copy()
                    alt[g] -= dt(b, g)
                    alt[h] += dt(b, h)
                    if j >= 0:
                        alt[h] -= dt(j, h)
                        alt[g] += dt(j, g)
                    if key(alt) < best:
                        best = key(alt)
                        move = (b, j, g, h, alt)
            if move is None:
                break
            b, j, g, h, load = move
            m[b] = h
            if j >= 0:
                m[j] = g
        return m

    lpt = sorted(batches, key=lambda b: -cost[b][max(GRID)][0])
    # Consecutive IDs grouped by shape, contiguous stripes. The prologue still pulls ALL graphs.
    grouped = sorted(batches, key=lambda b: cost[b][max(GRID)][0])
    local = [0] * len(cost)
    for rank, b in enumerate(grouped):
        local[b] = rank * 4 // len(cost)
    families = [
        ("rr", [b % 4 for b in batches], HIGH),
        ("eft", assign(batches, HIGH, False), HIGH),
        ("balanced", assign(lpt, HIGH, True), HIGH),
        ("grouped", local, HIGH),
    ]
    for i, v in enumerate(D["condition_mhz"]):
        families.append((f"clock_first_{i}", assign(lpt, v, True), v))
    maps = {}
    for label, m, v in families:
        key, order = canonical(m)
        maps.setdefault(key, {})[label] = tuple(v[g] for g in order)
    return maps


def vectors(maps):
    menu = {(f,) * 4 for f in GRID}
    for base, low in D["one_low_pairs_mhz"]:
        for gpu in GPUS:
            menu.add(tuple(low if j == gpu else base for j in GPUS))
    for labels in maps.values():
        menu.update(labels.values())
    if any(f not in GRID for v in menu for f in v):
        raise ValueError("off grid")
    return sorted(menu)


def plan_bytes(work, mapping, clocks):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "task_id",
            "batch",
            "layer",
            "kind",
            "region_id",
            "gpu",
            "lane",
            "lane_sms",
            "frequency_mhz",
            "slot",
            "rows",
            "nnz",
            "features",
        ]
    )
    slots = [0] * 4
    for b, (n, d) in enumerate(work["shapes"]):
        g = mapping[b]
        slot = 2 * g + slots[g] % 2
        slots[g] += 1
        for layer in range(work["layers"]):
            for op, kind in enumerate(("spmm", "gemm")):
                w.writerow(
                    [
                        (b * work["layers"] + layer) * 2 + op,
                        b,
                        layer,
                        kind,
                        b,
                        g,
                        0,
                        0,
                        clocks[g],
                        slot,
                        n,
                        d,
                        work["features"],
                    ]
                )
    return out.getvalue().encode()


def score(cost, m, v):
    times = [0.0] * 4
    energy = 0.0
    for b, g in enumerate(m):
        t, e = cost[b][v[g]]
        times[g] += t
        energy += e
    total = max(times)
    energy += D["assumptions"]["idle_locked_w"] * (4 * total - math.fsum(times))
    return round(total, 6), round(energy / 1000, 6)


def in_arm(row, arm):
    if arm == "expanded":
        return True
    if "sensitivity" in row["arms"]:
        return False
    return (
        arm == "rich"
        or (arm == "uniform" and row["uniform"])
        or (arm == "nonuniform" and not row["uniform"])
        or arm in row["arms"]
    )


def best(rows, deadline):
    return min(
        (r for r in rows if r["ms"] <= deadline),
        key=lambda r: (r["J"], r["ms"], r["id"]),
        default=None,
    )


def static_sensitivity(cost, mapping, limits, grid=GRID):
    """Sweep possible maximum times, minimizing active mJ minus idle credit per GPU.

    This decomposition is specific to independent batches with a constant idle
    rate. The resulting vectors get scored again using the ordinary scorer.
    """
    options = []
    idle = D["assumptions"]["idle_locked_w"]
    for g in GPUS:
        owned = [cost[b] for b, device in enumerate(mapping) if device == g]
        local = []
        for f in grid:
            t = math.fsum(b[f][0] for b in owned)
            e = math.fsum(b[f][1] for b in owned)
            local.append((round(t, 6), e - idle * t, f))
        options.append(local)
    candidates = set()
    for cap in sorted({t for local in options for t, _, _ in local}):
        if cap > max(limits.values()):
            break
        chosen = [
            min(((adj, f) for t, adj, f in local if t <= cap), default=None)
            for local in options
        ]
        if all(chosen):
            candidates.add(tuple(item[1] for item in chosen))
    scored = [(*score(cost, mapping, v), v) for v in sorted(candidates)]
    result = set()
    for cutoff in limits.values():
        feasible = [(e, t, v) for t, e, v in scored if t <= cutoff]
        if feasible:
            result.add(min(feasible)[2])
    return result


def cohort_panel(cohort, profiles):
    work = workload(cohort)
    overhead = 2 * D["layers"] * D["assumptions"]["task_overhead_ms"]

    def op(shape, f):
        sp = profiles[NAMES[SHAPES.index(shape)]]
        gem = profiles[NAMES[3 if shape[0] == 1048576 else 4]]
        return (
            D["layers"] * (sp.time_ms(f) + gem.time_ms(f)) + overhead,
            D["layers"] * (sp.energy_mj(f) + gem.energy_mj(f))
            + overhead * D["assumptions"]["idle_locked_w"],
        )

    cost = [{f: op(s, f) for f in GRID} for s in work["shapes"]]
    maps = placements(cost)
    primary = vectors(maps)
    ref = next(m for m, labels in maps.items() if "eft" in labels)
    ref_ms = score(cost, ref, HIGH)[0]
    limits = {str(s): ref_ms * (100 + s) / 100 for s in D["slacks_percent"]}
    supplemental = {v for m in maps for v in static_sensitivity(cost, m, limits)}
    menu = sorted(set(primary) | supplemental)
    rows = []
    for m, labels in maps.items():
        local = []
        for v in menu:
            t, e = score(cost, m, v)
            key = digest(plan_bytes(work, m, v))
            arms = ["sensitivity"] if v not in primary else []
            if v in primary and any(
                label in labels for label in ("rr", "eft", "balanced", "grouped")
            ):
                arms.append("placement_first")
            if any(
                label.startswith("clock_first") and v == vec
                for label, vec in labels.items()
            ):
                arms.append("clock_first")
            row = dict(
                source="CPU_MODEL",
                id=cohort + "_" + key[:16],
                sha256=key,
                mapping=m,
                mapping_sha256=digest(encode(m)),
                families=list(labels),
                arms=arms,
                mhz=v,
                uniform=len(set(v)) == 1,
                ms=t,
                J=e,
                feasible={s: t <= d for s, d in limits.items()},
            )
            local.append(row)
        sample = set(D["anchors_mhz"])
        for d in limits.values():
            pick = best([r for r in local if r["uniform"]], d)
            if pick:
                f = pick["mhz"][0]
                sample.update([f - 15, f, f + 15])
        for r in local:
            r["sampled"] = not r["uniform"] or r["mhz"][0] in sample
        rows += local
    ref_id = next(r["id"] for r in rows if r["mapping"] == ref and r["mhz"] == HIGH)
    picks = {}
    for s, d in limits.items():
        picks[s] = {}
        for name in (
            "uniform",
            "rich",
            "nonuniform",
            "placement_first",
            "clock_first",
            "expanded",
        ):
            eligible = [r for r in rows if in_arm(r, name)]
            pick = best(eligible, d)
            if pick and not pick["sampled"]:  # include staged picks too
                pick["sampled"] = True
            picks[s][name] = pick["id"] if pick else None
    return dict(
        work=work,
        reference=ref_id,
        limits_ms=limits,
        source="CPU_MODEL",
        picks=picks,
        rows=rows,
    )


def freeze(data):
    profiles = curves(data)
    panels = {key: cohort_panel(key, profiles) for key in ("mixed", "equal")}
    ids = [r["id"] for p in panels.values() for r in p["rows"] if r["sampled"]]
    if len(set(ids)) != len(ids):
        raise ValueError("plan collision")
    rng = random.Random(D["order_seed"])
    orders = [rng.sample(ids, len(ids)) for _ in range(D["blocks"])]
    return dict(
        design=D,
        identity=bundle(),
        profiles=data,
        panels=panels,
        orders=orders,
        acquisition={"source": "UNKNOWN"},
        hardware="NOT RUN",
        order_source="SIMULATED",
    )


def prepare(data, path):
    frozen = freeze(data)
    path.mkdir(parents=True)
    (path / "plans").mkdir()
    for cohort, p in frozen["panels"].items():
        for r in p["rows"]:
            if r["sampled"]:
                file = path / "plans" / (r["id"] + ".csv")
                file.write_bytes(plan_bytes(p["work"], r["mapping"], r["mhz"]))
                info = contract.inspect_plan(file)
                if (
                    info["sha256"] != r["sha256"]
                    or info["slots"] != 8
                    or info["gpus"] != list(GPUS)
                ):
                    raise ValueError("materialization failed")
                if r["id"] == p["reference"]:
                    (path / "plans" / (cohort + "_tiny.csv")).write_bytes(
                        plan_bytes(workload(cohort, True), r["mapping"], HIGH)
                    )
    write(path / "freeze.json", frozen)
    return digest(encode(frozen) + b"\n")
