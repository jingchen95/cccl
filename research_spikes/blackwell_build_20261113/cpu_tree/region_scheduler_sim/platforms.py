# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Measured platform constants and operator curves (A100 from Grid'5000 Lille chuc, L40S from Minerva).

Sources: gnn_shape_headroom (operator curves, idle power), gcn_e2e_dvfs (A100 switch cost),
region_dvfs_headroom calibration (L40S switch cost), cost_calibration (launch/task overheads, L40S),
gnn_dlrm_full_dag/p2p_curve (L40S peer transfers). A100 peer transfers are an assumption until
operator_curves_g5k job 2231139 returns.
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
import sys
import statistics as st
from collections import defaultdict
from pathlib import Path

from model import Curve, Platform, Transfer

SPIKES = Path(__file__).resolve().parent.parent


def load_operator_curves(workers_dir: Path):
    grouped = defaultdict(list)
    for path in Path(workers_dir).glob("*.csv"):
        m = re.match(r"(.+)_f(\d+)_gpu\d+\.csv$", path.name)
        if not m:
            continue
        with path.open(newline="") as stream:
            grouped[(m.group(1), int(m.group(2)))] += list(csv.DictReader(stream))
    curves = defaultdict(dict)
    for (name, f), rows in grouped.items():
        lat = [float(r["latency_ms"]) for r in rows if r["record_kind"] == "latency"]
        en = [float(r["per_operation_energy_mj"]) for r in rows if r["record_kind"] == "energy"]
        if lat and en and min(en) > 0:
            curves[name][f] = (st.median(lat), st.median(en))
    return {name: Curve(name, pts) for name, pts in curves.items()}


def fit_transfer(summary_csv: Path, source: str):
    """Fit latency + bytes/bandwidth and energy per byte from a transfer_summary.csv (all pairs)."""
    with Path(summary_csv).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    big = [r for r in rows if int(r["bytes"]) >= 16 * 1024 * 1024]
    small = [r for r in rows if int(r["bytes"]) <= 65536]
    gb_per_s = st.median(int(r["bytes"]) / (float(r["latency_median_ms"]) * 1e6) for r in big)
    latency = st.median(float(r["latency_median_ms"]) for r in small) if small else 0.02
    mj_per_gb = st.median(float(r["whole_pair_energy_median_mj"]) / (int(r["bytes"]) / 1e9) for r in big)
    return Transfer(latency, gb_per_s, mj_per_gb, source)


def fit_transfer_raw(p2p_dir: Path, source: str, prefix: str = "direct", pairs=None):
    """Fit the transfer model from the raw transfer_profiler CSVs (operator_curves_g5k P2P stage); prefix 'staged' for
    nodes whose direct peer copies are unusable (granite, 2026-10-20). `pairs`: restrict to these (src, dst) device pairs
    (abacus27 H100 NVL: direct copies are valid only inside the NVLink pairs (0,1) and (2,3), 2026-10-26)."""
    lat_by_bytes, mj_by_bytes = defaultdict(list), defaultdict(list)
    for path in Path(p2p_dir).glob(f"{prefix}_*.csv"):
        if pairs is not None:
            m = re.match(rf"{prefix}_(\d+)_(\d+)_\d+\.csv$", path.name)
            if not m or (int(m.group(1)), int(m.group(2))) not in pairs:
                continue
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                b = int(r["bytes"])
                if r["record_kind"] == "latency":
                    lat_by_bytes[b].append(float(r["latency_ms"]))
                elif r["record_kind"] == "energy" and r.get("per_transfer_energy_mj"):
                    mj_by_bytes[b].append(float(r["per_transfer_energy_mj"]))
    big = [b for b in lat_by_bytes if b >= 128 * 1024 * 1024]
    small = [b for b in lat_by_bytes if b <= 1024 * 1024]
    gb_per_s = st.median(b / (st.median(lat_by_bytes[b]) * 1e6) for b in big)
    latency = st.median(st.median(lat_by_bytes[b]) for b in small) if small else 0.02
    mj_per_gb = st.median(st.median(mj_by_bytes[b]) / (b / 1e9) for b in big if mj_by_bytes[b])
    return Transfer(latency, gb_per_s, mj_per_gb, source)


def a100():
    curves = load_operator_curves(SPIKES / "gnn_shape_headroom" / "a100_2230680")
    ops = SPIKES / "operator_curves_g5k" / "results" / "lille" / "ops_2231139" / "workers"
    if ops.exists():
        curves.update(load_operator_curves(ops))  # DLRM / Transformer / GNN-default operators
    # Transformer block-path operators at the proposed size (T 4096 tokens, d 4096, 32 heads, S 1024, TF32 compute, FP32
    # storage; OAR 2240772 on chuc-6, 10 clocks): kinds TF_{LAYERNORM,QKV_GEMM,QK,SOFTMAX,PV,OUT_GEMM,FFN1_GEMM,FFN2_GEMM}_tf32.
    # Known gap: the driver's qkv task includes the head-packing kernel and its pv task the unpacking kernel; neither is in
    # the profiled operator (workloads.transformer records the gap per task; the driver's --task-trace measures it).
    tf = SPIKES / "operator_curves_g5k" / "results" / "lille" / "tf_2240772" / "workers"
    if tf.exists():
        curves.update(load_operator_curves(tf))
    grid = tuple(sorted(curves["spmm_n2m_d16_f256"].points))
    if (ops / "p2p").exists():
        transfer = fit_transfer_raw(ops / "p2p", "measured chuc NVLink (operator_curves_g5k job 2231139)")
    else:
        transfer = Transfer(0.02, 100.0, 2000.0, "ASSUMED NVLink 100 GB/s, 2 J/GB")
    # 2048-wide Cholesky tiles measured on the same node type (Lille chuc, cholesky_phase3b/site_profile.oar)
    curves.update(load_cholesky_profiles("chuc"))
    p = Platform("A100", grid, idle_default_w=58.8, idle_locked_w=112.0, switch_ms=9.1, switch_mj=544.0,
                 launch_ms=0.3, task_overhead_ms=0.2, transfer=transfer, curves=curves,
                 fine_step=45, fine_floor=480)
    attach_cosched(p)
    cap_dir = SPIKES / "gcn_e2e_dvfs" / "results" / "lille" / "cap_2231278"
    p.cap_map = cap_table(cap_dir) if cap_dir.exists() else {}
    return p



# TRSM rows per cuBLAS call the planned executor runs, per (node, tile), as reported by its summary (trsm_rows_per_call);
# absent = one call per tile (inline capture, or a capture without memory nodes). Must match the executor that a frozen
# campaign declares; check with planned_gcn_stf/check_execution_consistency.py before freezing.
EXECUTOR_TRSM_ROWS = {
    ("chuc", 2048): 1024,   # C3 / C3b, chunked child-graph executor (CUDA 12.9)
    ("chuc", 4096): 512,    # OAR 2235557 summaries (child-graph executor); no 512-row profile yet
}


def load_cholesky_profiles(node):
    """Dense-factorisation operator curves of every tile size profiled on a node, from
    cholesky_phase3b/extended/profiles_<node>_tile<T>_<variant>[_<job>]: variant 'full' = POTRF/TRSM/SYRK/GEMM as one
    call each, 'qr' = GEQRT/UNMQR/TSQRT/TSMQR, 'trsm1024' = the four Cholesky kinds with the TRSM in 1024-row calls
    (what planned_cholesky runs where a 2048-row capture has memory nodes: CUDA 12.9 nodes chuc, abacus27, granite),
    which overrides 'full' for TRSM on those nodes. Unsuffixed directory first, else the newest job-suffixed copy."""
    out = {}
    ext = SPIKES / "cholesky_phase3b" / "extended"
    chosen = {}  # (tile, variant) -> (dir, job)
    for d in sorted(ext.glob(f"profiles_{node}_tile*")):
        m = re.match(rf"profiles_{node}_tile(\d+)_(full|qr|trsm\d+)(?:_(\d+))?$", d.name)
        if not m or not (d / "task_frequency_summary.csv").exists():
            continue
        tile, variant, job = int(m.group(1)), m.group(2), m.group(3)
        key = (tile, variant)
        if key not in chosen or job is None or (chosen[key][1] is not None and job > chosen[key][1]):
            chosen[key] = (d, job)
    for (tile, variant), (d, _) in sorted(chosen.items(), key=lambda kv: (kv[0][0], 2 if kv[0][1].startswith("trsm") else {"full": 0, "qr": 1}[kv[0][1]])):
        curves = {k: c for k, c in load_cholesky_curves(d / "task_frequency_summary.csv").items() if k.endswith(f"_{tile}")}
        if variant.startswith("trsm"):
            # a chunked-TRSM curve replaces the one-call curve ONLY where the executor is declared to run exactly that
            # chunk size at that tile size (EXECUTOR_TRSM_ROWS, from measured trsm_rows_per_call); otherwise it is
            # ignored with a warning (2026-10-20: the 1024-row curve had been applied to a 4096 executor running 512 rows)
            rows = int(variant[4:])
            declared = EXECUTOR_TRSM_ROWS.get((node, tile))
            if declared != rows:
                print(f"platforms: {d.name} ignored: executor declared {declared} TRSM rows at tile {tile} on {node}",
                      file=sys.stderr)
                continue
            curves = {k: c for k, c in curves.items() if k.startswith("TRSM_")}
        elif variant == "qr":
            # the QR profile runs include single-point Cholesky spot checks (GEMM/POTRF at one clock): keep the QR kinds only
            curves = {k: c for k, c in curves.items() if k.split("_")[0] in ("GEQRT", "UNMQR", "TSQRT", "TSMQR")}
        out.update(curves)
    return out

def load_cholesky_curves(summary_csv: Path):
    """cholesky_phase3b/profiles/task_frequency_summary.csv -> curves named f"{type}_{tile}"."""
    pts = defaultdict(dict)
    with Path(summary_csv).open(newline="") as stream:
        for r in csv.DictReader(stream):
            pts[f"{r['task_type']}_{r['tile_size']}"][int(r["frequency_mhz"])] = (
                float(r["latency_median_ms"]), float(r["energy_median_mj"]))
    return {name: Curve(name, p) for name, p in pts.items()}


def l40s():
    curves = load_operator_curves(SPIKES / "gnn_shape_headroom" / "raw_275344")
    curves.update(load_cholesky_curves(SPIKES / "cholesky_phase3b" / "profiles" / "task_frequency_summary.csv"))
    # 2048-wide tiles: the full frequency sweep of cholesky_phase3b/extended (uranus, same node type)
    curves.update(load_cholesky_profiles("uranus"))
    grid = tuple(sorted(next(iter(curves.values())).points))
    transfer = fit_transfer(SPIKES / "gnn_dlrm_full_dag" / "p2p_curve" / "transfer_summary.csv",
                            "measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve)")
    # direct peer DMA copies of the graph backend (8 MB tiles, ~0.4 ms each): no energy above idle in the
    # planned_cholesky replays (cholesky_276029: least-squares transfer factor -0.02 with the idle part
    # charged over the measured makespan); the staged-transfer figure above stays for the stream backend
    transfer.direct_mj_per_gb = 0.0
    p = Platform("L40S", grid, idle_default_w=32.0, idle_locked_w=80.0, switch_ms=11.3, switch_mj=1300.0,
                 launch_ms=0.3, task_overhead_ms=0.2, transfer=transfer, curves=curves,
                 fine_step=60, fine_floor=720)
    attach_cosched(p)
    return p


def idle_from_samples(path: Path):
    """Median board power from an nvidia-smi -lms sample file (power.draw column)."""
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    key = next((k for k in rows[0] if k.strip().startswith("power.draw")), None)
    vals = [float(re.sub(r"[^0-9.]", "", r[key])) for r in rows if key and re.search(r"[0-9]", r[key])]
    return st.median(vals)


def h200():
    """H200 NVL (Grid'5000 Lille chicoree). GNN shape curves from gnn_shape_headroom job 2231454 (14 shapes
    x 10 clocks), DLRM/Transformer curves, idle power and NVLink P2P from operator_curves_g5k job 2231140.
    Switch cost is NOT measured on H200: the A100/L40S value (~10 ms, 0.5 J) is assumed."""
    shapes = SPIKES / "gnn_shape_headroom" / "results" / "lille" / "shapes_2231454" / "workers"
    ops = SPIKES / "operator_curves_g5k" / "results" / "lille" / "ops_2231140"
    if not shapes.exists():
        raise FileNotFoundError(f"H200 GNN shape curves not fetched yet: {shapes}")
    curves = load_operator_curves(shapes)
    curves.update(load_operator_curves(ops / "workers"))
    grid = tuple(sorted(curves["spmm_n2m_d16_f256"].points))
    transfer = fit_transfer_raw(ops / "workers" / "p2p", "measured chicoree NVLink (operator_curves_g5k job 2231140)")
    idle_default = idle_from_samples(ops / "idle_default_clocks.csv")
    idle_locked = idle_from_samples(ops / "idle_locked_max.csv")
    curves.update(load_cholesky_profiles("chicoree"))
    p = Platform("H200", grid, idle_default_w=idle_default, idle_locked_w=idle_locked, switch_ms=10.0, switch_mj=500.0,
                 launch_ms=0.3, task_overhead_ms=0.2, transfer=transfer, curves=curves, fine_step=45, fine_floor=660)
    attach_cosched(p)
    return p


def blackwell():
    """RTX PRO 6000 Blackwell Server Edition, 2 GPUs per node (Grid'5000 Nancy granite, driver 580, 600 W, 2430 MHz).
    Large GCN shapes from gnn_shape_headroom job 6981635, DLRM/Transformer/GNN-default operators, idle power and
    STAGED transfers (direct peer copies fail content verification on this node) from operator_curves_g5k jobs
    6981636 / 6981700, Cholesky 4096/8192 curves from cholesky_phase3b jobs 6981528/6981529, switch time 4.4 ms from the
    NVML probe 6981299 (switch energy ASSUMED 4.4 ms x ~90 W locked idle). No SM-partition data: no co-scheduling."""
    shapes = SPIKES / "gnn_shape_headroom" / "results" / "nancy" / "shapes_6981635" / "workers"
    ops = SPIKES / "operator_curves_g5k" / "results" / "nancy" / "ops_6981636"
    transfers = SPIKES / "operator_curves_g5k" / "results" / "nancy" / "transfers_6981700" / "p2p"
    if not shapes.exists():
        raise FileNotFoundError(f"Blackwell GNN shape curves not fetched yet: {shapes}")
    curves = load_operator_curves(shapes)
    curves.update(load_operator_curves(ops / "workers"))
    grid = tuple(sorted(curves["spmm_n2m_d64_f512"].points))
    transfer = fit_transfer_raw(transfers, "measured granite PCIe, staged D2H/H2D (operator_curves_g5k job 6981700)", prefix="staged")
    idle_default = idle_from_samples(ops / "idle_default_clocks.csv")
    idle_locked = idle_from_samples(ops / "idle_locked_max.csv")
    curves.update(load_cholesky_profiles("granite"))
    return Platform("Blackwell", grid, idle_default_w=idle_default, idle_locked_w=idle_locked, switch_ms=4.4, switch_mj=400.0,
                    launch_ms=0.3, task_overhead_ms=0.2, transfer=transfer, curves=curves, fine_step=45, fine_floor=930)


def h100():
    """H100 NVL, 4 GPUs in two NVLink-bridged pairs (Grid'5000 Rennes abacus27-1, driver CUDA 12.9 node, 1785 MHz max).
    Large GCN shapes from gnn_shape_headroom job 4214797 (spmm/gemm d64 f256/f512, 10 clocks 345..1785), DLRM / Transformer /
    GNN-default operators, idle power and P2P from operator_curves_g5k job 4214798, Cholesky 4096/8192 curves from
    cholesky_phase3b jobs 4214487/4214488, switch time 9.5 ms (median, NVML probe 4214520; switch energy ASSUMED 9.5 ms x
    locked idle). Transfer model = DIRECT NVLink copies of the bridged pairs (0,1) and (2,3) only: the cross-root-complex
    pairs fail content verification (40 FAILED lines) and have NO staged measurement yet, so this platform object is valid
    for workloads whose cross-GPU traffic stays inside a pair or goes through host memory (GCN with --shared-home host);
    Cholesky/QR on this node need the per-pair transfer table (direct inside a pair, staged across) once staged copies are
    profiled there (2026-10-30 plan)."""
    shapes = SPIKES / "gnn_shape_headroom" / "results" / "rennes" / "shapes_4214797" / "workers"
    ops = SPIKES / "operator_curves_g5k" / "results" / "rennes" / "ops_4214798"
    if not shapes.exists():
        raise FileNotFoundError(f"H100 GNN shape curves not fetched yet: {shapes}")
    curves = load_operator_curves(shapes)
    curves.update(load_operator_curves(ops / "workers"))
    grid = tuple(sorted(curves["spmm_n2m_d64_f512"].points))
    nvlink = fit_transfer_raw(ops / "workers" / "p2p", "measured abacus27 NVLink pairs (0,1)/(2,3) direct (operator_curves_g5k job 4214798)",
                              pairs={(0, 1), (1, 0), (2, 3), (3, 2)})
    # cross-pair copies must go through host memory; abacus27's staged path is NOT profiled yet: PLACEHOLDER from granite's
    # staged measurement (operator_curves_g5k 6981700, PCIe D2H+H2D), to be replaced by the abacus27 staged profile
    # abacus27 staged profile (rennes_transfers_staged_abacus27.oar, OAR 4233962) replaces the placeholder as soon as its
    # per-item acceptance holds (every staged item exit 0 + PASS + content_verified; ingest_transfers_abacus27.py prints it)
    abacus_staged = SPIKES / "operator_curves_g5k" / "results" / "rennes" / "transfers_4233962"
    from transfer_acceptance import accept  # the one gate, shared with ingest_transfers_abacus27.py
    accepted, _problems, _tally, fits = accept(abacus_staged) if abacus_staged.exists() else (False, ["not fetched"], {}, {})
    if accepted:
        staged_table = {pr: fits[("staged", pr)] for pr in ((a_, b_) for a_ in range(4) for b_ in range(4) if a_ != b_)}
        staged = staged_table[(0, 2)]
    else:
        staged_src = SPIKES / "operator_curves_g5k" / "results" / "nancy" / "transfers_6981700" / "p2p"
        staged = fit_transfer_raw(staged_src, "PLACEHOLDER: granite staged D2H/H2D (job 6981700) standing in for abacus27 cross-pair copies until profiled there", prefix="staged")
        staged_table = None
    pair_table = {}
    for a_ in range(4):
        for b_ in range(4):
            if a_ != b_:
                pair_table[(a_, b_)] = nvlink if {a_, b_} in ({0, 1}, {2, 3}) else (staged_table[(a_, b_)] if staged_table else staged)
    # default (no endpoints known) = the staged figure: conservative for any caller that cannot name the pair
    transfer = Transfer(staged.latency_ms, staged.gb_per_s, staged.mj_per_gb,
                        "abacus27 per-pair table: NVLink inside (0,1)/(2,3), staged across (" + ("measured abacus27 4233962" if staged_table else "granite PLACEHOLDER") + ")", pairs=pair_table)
    idle_default = idle_from_samples(ops / "idle_default_clocks.csv")
    idle_locked = idle_from_samples(ops / "idle_locked_max.csv")
    curves.update(load_cholesky_profiles("abacus27"))
    p = Platform("H100", grid, idle_default_w=idle_default, idle_locked_w=idle_locked, switch_ms=9.5, switch_mj=9.5 * idle_locked,
                 launch_ms=0.3, task_overhead_ms=0.2, transfer=transfer, curves=curves, fine_step=45, fine_floor=660)
    p.nvlink_pairs = {(0, 1), (2, 3)}
    return p


def cap_table(result_dir: Path):
    """Power cap -> equivalent locked clock, from a gcn_e2e_dvfs cap job: for each cap, the uniform clock
    of the same job whose median replay time is closest. Returns {cap_w: (mhz, time_ms, energy_mj)}."""
    caps, uniform = defaultdict(list), defaultdict(list)
    for path in sorted(Path(result_dir).glob("workers/*.csv")):
        m = re.match(r"cap(\d+)_gpu\d+\.csv$", path.name)
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                if m:
                    caps[int(m.group(1))].append((float(r["time_ms"]), float(r["energy_mj"])))
                elif r["mode"] == "uniform":
                    uniform[int(r["uniform_mhz"])].append((float(r["time_ms"]), float(r["energy_mj"])))
    if not caps or not uniform:
        return {}
    umed = {f: st.median(v[0] for v in vals) for f, vals in uniform.items()}
    out = {}
    for w, vals in caps.items():
        t = st.median(v[0] for v in vals)
        e = st.median(v[1] for v in vals)
        out[w] = (min(umed, key=lambda f: abs(umed[f] - t)), t, e)
    return out


def cap_equivalent(platform, mhz):
    """Nearest measured cap for a locked clock (None if the platform has no cap table)."""
    table = getattr(platform, "cap_map", None)
    if not table:
        return None
    return min(table, key=lambda w: abs(table[w][0] - (platform.f_max if mhz == 0 else mhz)))


def attach_cosched(platform):
    """SM-partition co-scheduling model (coschedule.py) when the sm_partition_energy sweeps exist."""
    try:
        import coschedule
        platform.cosched = coschedule.MODELS[platform.name]()
        platform.cosched.fit_exact_pairs(platform)
        platform.total_sms = platform.cosched.total_sms
    except Exception as error:  # noqa: BLE001 - optional data
        platform.cosched = None
        platform.total_sms = 0
        print(f"note: no co-scheduling model for {platform.name}: {error}")


def load_energy_calibration(platform):
    """calibration/<platform>.csv (mhz,factor), written by calibrate_energy.py from planned_gcn_stf replays."""
    import csv
    path = Path(__file__).resolve().parent / "calibration" / f"{platform.name}.csv"
    if path.exists():
        with path.open(newline="") as f:
            platform.energy_scale = {int(r["mhz"]): float(r["factor"]) for r in csv.DictReader(f)}
    return platform


PLATFORMS = {"A100": lambda: load_energy_calibration(a100()), "L40S": lambda: load_energy_calibration(l40s()),
             "H200": lambda: load_energy_calibration(h200()), "Blackwell": blackwell, "H100": h100}


def platform(name, switch_mode="drain", switch_latency_ms=15.0, daemon_stall_ms=None):
    """PLATFORMS[name]() with the executor's clock-switch mode: 'drain' (the GPU idles for the NVML call,
    measured switch_ms / switch_mj) or 'daemon' (--switch-mode daemon: the stall shrinks to the NVML call
    itself, which blocks the CUDA launch path (measured, see Platform.daemon_switch); the clock lands
    switch_latency_ms into the region)."""
    p = PLATFORMS[name]()
    if switch_mode == "daemon":
        p.daemon_switch(switch_latency_ms, daemon_stall_ms)
    elif switch_mode != "drain":
        raise ValueError(f"switch mode {switch_mode!r}: drain | daemon")
    return p


# Opt-in only: these isolated large-shape measurements do not replace any legacy or Cholesky curve.
LARGE_GCN_PROFILE_DIRS = {
    "A100": ("lille/shapes_2235593", "NVIDIA A100", 4),
    "L40S": ("minerva/shapes_278225", "NVIDIA L40S", 4),
    "H200": ("lille/shapes_2235594", "NVIDIA H200", 4),
    "Blackwell": ("nancy/shapes_6981635", "NVIDIA RTX PRO 6000 Blackwell", 2),
    "H100": ("rennes/shapes_4214797", "NVIDIA H100 NVL", 4),
}


def large_gcn_platform(name, rows=2097152, nnz_per_row=64, features=512, switch_mode="drain", switch_latency_ms=15.0):
    """Exact large-GCN curves with source checks; no inherited small-shape energy/SM calibration.

    Validation here is of profile files and their declared configuration, not GPU verification of
    the multi-batch executor. The common measured clock grid avoids silently clamping a curve.
    """
    if (rows, nnz_per_row, features) != (2097152, 64, 512):
        raise ValueError("large GCN profiles currently support only rows=2097152, nnz_per_row=64, features=512")
    relative, gpu_name, max_gpus = LARGE_GCN_PROFILE_DIRS[name]
    source = SPIKES / "gnn_shape_headroom" / "results" / relative
    status = source / "status.txt"
    environment = source / "environment.txt"
    if status.read_text().strip() != "PASS":
        raise ValueError(f"large GCN profile run did not pass: {source}")
    if gpu_name not in environment.read_text():
        raise ValueError(f"large GCN profile has the wrong GPU type: {source}")
    expected = {
        "spmm_n2m_d64_f512": "cusparseSpMM:FP32:rows=2097152;columns=2097152;features=512;nnz_per_row=64",
        "gemm_m2m_k512_n512": "cublasSgemm:FP32:m=2097152;n=512;k=512",
    }
    sources = [status, environment]
    for kind, configuration in expected.items():
        files = sorted((source / "workers").glob(f"{kind}_f*_gpu*.csv"))
        if not files:
            raise ValueError(f"missing large GCN curve {kind} in {source}")
        for path in files:
            requested = int(re.search(r"_f(\d+)_gpu\d+\.csv$", path.name).group(1))
            with path.open(newline="") as stream:
                samples = list(csv.DictReader(stream))
            if not samples or {r["record_kind"] for r in samples} != {"latency", "energy"}:
                raise ValueError(f"large GCN profile must contain latency and energy samples: {path}")
            for sample in samples:
                if sample["configuration"] != configuration or int(sample["requested_clock_mhz"]) != requested:
                    raise ValueError(f"large GCN profile configuration/clock mismatch: {path}")
                if gpu_name not in sample["gpu_name"]:
                    raise ValueError(f"large GCN sample has the wrong GPU type: {path}")
                column = "latency_ms" if sample["record_kind"] == "latency" else "per_operation_energy_mj"
                value = float(sample[column])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"large GCN profile has non-positive/non-finite {column}: {path}")
        sources.extend(files)
    loaded = load_operator_curves(source / "workers")
    grid = tuple(sorted(set.intersection(*(set(loaded[kind].points) for kind in expected))))
    if len(grid) < 2:
        raise ValueError(f"large GCN curves lack a common measured clock grid: {source}")
    p = platform(name, switch_mode, switch_latency_ms)
    p.curves.update({kind: loaded[kind] for kind in expected})
    p.grid = grid
    p.fine_floor = grid[0]
    p.max_gpus = max_gpus
    p.energy_scale = {}
    p.cosched = None
    p.total_sms = 0
    p.gcn_profile_provenance = {
        "profile_set": "large", "directory": str(source.relative_to(SPIKES)),
        "validation": "PASS/configuration/clock/device/finite-positive-samples; not executor verification",
        "clock_grid": list(grid), "curve_kinds": list(expected),
        "old_energy_calibration": "disabled", "sm_partition_model": "disabled: no matching large-shape profiles",
        "gpu_pooling": "per-frequency medians across available GPU samples; identical-GPU assumption",
        "files": [{"path": str(path.relative_to(SPIKES)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                  for path in sources],
    }
    return p
