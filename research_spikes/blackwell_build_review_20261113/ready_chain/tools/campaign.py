# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Fixed identity of the Blackwell Cholesky campaign (blackwell_cholesky_20261110_review/PROTOCOL.md), shared by every private
tool of this directory so that generation, admission, calibration, freeze, analysis and the runner agree on one declaration.
Changing a value here is a new protocol revision, not a tuning step. The transport is bound end to end: the runner passes
--transport staged and writes transport=staged; every summary must say STAGED_D2H_H2D; the freeze records it and the analyser
rejects anything else (the shared freeze_qr/analyze_qr hard-code DIRECT_P2P_SRC_STREAM).
v2 (2026-11-12, Codex review of v1): every cost file platforms.blackwell reads is bound (cost_input_hashes), together with
the platform's derived values (platform_fingerprint); BW_CPU_TREE selects the CPU tree (on the node: the shipped
research_spikes copy), whose simulator / cost / input hashes the generation records and the snapshot gate compare."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
VERSION = "v2"
# research_spikes holding the shared simulator, inputs and profiles (read only); default: the tree around this directory
SPIKES = Path(os.environ["BW_CPU_TREE"]).resolve() if os.environ.get("BW_CPU_TREE") else HERE.parent.parent
SIM = SPIKES / "region_scheduler_sim"
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

PLATFORM = "Blackwell"
GPU_NAME = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
GPUS = 2
INPUT = "dft_16x16_tile4096"
TILE = 4096
NTILES = 16
TASKS = 816
KS = (1, 2)
FAMILIES = ("heft", "own")  # HEFT main family, owner-balanced control family
CONTROL_FAMILY = "ctl"  # v2: per-cut clock controls generated after calibration, before materialization (gen_controls.py)
CALIBRATION_FAMILY = "heft1"
CALIBRATION_PLAN = "heft1_k2_fmax"
REFERENCE = "heft_k2_fmax"
F_MAX = 2430
GRID = (180, 427, 682, 930, 1177, 1432, 1680, 1927, 2182, 2430)  # profiled granite clocks (6981528)
SLACKS = (5.0, 10.0, 15.0)
MARGIN = 0.0  # primary rule M=0
TOLERANCE = 0.01  # reported separately, never feasibility
BLOCKS = 5
TRANSPORT = "staged"
TRANSPORT_SUMMARY = "STAGED_D2H_H2D"
SWITCH_MODE = "drain"
CAPTURE = "inline"
PUBLISH = "none"
TRSM_ROWS_PER_CALL = str(TILE)  # inline capture: one TRSM call per tile, matching the 'full' granite profile
MEMORY = {"margin_gib": 2.0, "workspace_mib": 128.0, "region_buffers": True}  # the declared estimator of the L40S chain
PROFILE_DIR = SPIKES / "cholesky_phase3b" / "extended" / "profiles_granite_tile4096_full_6981528"
TRANSFER_DIR = SPIKES / "operator_curves_g5k" / "results" / "nancy" / "transfers_6981700" / "p2p"
SHAPES_DIR = SPIKES / "gnn_shape_headroom" / "results" / "nancy" / "shapes_6981635" / "workers"
OPS_DIR = SPIKES / "operator_curves_g5k" / "results" / "nancy" / "ops_6981636"
# every file platforms.blackwell() reads (directory globs as the loaders apply them): GCN shape / operator workers (the grid
# comes from spmm_n2m_d64_f512), idle power at default and locked clocks, staged transfers, and every granite Cholesky
# profile directory (load_cholesky_profiles scans them all and keeps the newest job per tile and variant)
COST_INPUT_GLOBS = ((SHAPES_DIR, "*.csv"), (OPS_DIR / "workers", "*.csv"), (OPS_DIR, "idle_default_clocks.csv"),
                    (OPS_DIR, "idle_locked_max.csv"), (TRANSFER_DIR, "staged_*.csv"),
                    (SPIKES / "cholesky_phase3b" / "extended", "profiles_granite_tile*/task_frequency_summary.csv"))
SIM_SOURCES = ("model.py", "simulator.py", "policies.py", "platforms.py", "workloads.py", "executor_structure.py")

# per-step replay identity the runner must declare (summary.txt and raw_runs.csv)
STEPS = {"verify": {"mode": "verification", "warmup_iterations": "1", "measured_iterations": "2"},
         "calibration": {"mode": "measurement", "warmup_iterations": "1", "measured_iterations": "2"},
         "timing": {"mode": "measurement", "warmup_iterations": "1", "measured_iterations": "1"}}

# summary.txt fields every run of this campaign must carry (step fields above are added per step)
SUMMARY_IDENTITY = {"status": "PASS", "verification_failures": "0", "skipped_tasks": "", "factorization": "cholesky",
                    "tile_size": str(TILE), "ntiles": str(NTILES), "computation_tasks": str(TASKS), "transport": TRANSPORT_SUMMARY,
                    "transport_pairs": "none", "switch_mode": SWITCH_MODE, "publish_mode": PUBLISH, "task_capture": CAPTURE,
                    "published_tasks": "0", "trsm_rows_per_call": TRSM_ROWS_PER_CALL, "qr_buffers": "n/a", "input_residency": "device",
                    "restore_source": "device", "energy_batch_repetitions": "1", "clocks_reset": "true"}

# runner environment.txt plan_dir tokens (exact tokens, not substrings)
ENV_TOKENS = {"factorization": "cholesky", "transport": TRANSPORT, "switch_mode": SWITCH_MODE, "energy_batch_repetitions": "1",
              "capture": CAPTURE, "publish": PUBLISH}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kv(path):
    return dict(l.rstrip("\n").split("=", 1) for l in open(path) if "=" in l)


def env_tokens(env):
    return dict(tok.split("=", 1) for tok in env.get("plan_dir", "").split() if "=" in tok)


def finite_positive(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0


def is_synthetic(env):
    return env.get("synthetic", "0") != "0"


def sim_source_hashes():
    return {name: sha(SIM / name) for name in SIM_SOURCES}


def cost_input_hashes():
    """Every cost file the Blackwell platform object reads (COST_INPUT_GLOBS); a missing group is recorded as missing."""
    out = {}
    for d, pattern in COST_INPUT_GLOBS:
        files = sorted(d.glob(pattern))
        if not files:
            out[f"{d.relative_to(SPIKES)}/{pattern}"] = "MISSING"
        for f in files:
            out[str(f.relative_to(SPIKES))] = sha(f)
    return out


def platform_fingerprint(p):
    """Values derived from the cost files that the selection depends on (a changed file shows up here even if a loader
    change hid it from the hashes): idle / switch / launch constants, the transfer fit and every curve point."""
    curves = {k: sorted((f, list(v)) for f, v in c.points.items()) for k, c in sorted(p.curves.items())}
    return {"grid": list(p.grid), "idle_default_w": p.idle_default_w, "idle_locked_w": p.idle_locked_w, "switch_ms": p.switch_ms,
            "switch_mj": p.switch_mj, "launch_ms": p.launch_ms, "task_overhead_ms": p.task_overhead_ms,
            "transfer": [p.transfer.latency_ms, p.transfer.gb_per_s, p.transfer.mj_per_gb, p.transfer.source],
            "curves_sha256": hashlib.sha256(json.dumps(curves, sort_keys=True).encode()).hexdigest()}


def tree_identity(p=None):
    """The CPU-tree identity a generation record carries and every later step re-derives (STOP on any difference)."""
    p = p or platform()
    return {"simulator_sha256": sim_source_hashes(), "cost_inputs_sha256": cost_input_hashes(), "input_sha256": input_hashes(),
            "platform_fingerprint": platform_fingerprint(p)}


def tree_differences(record, p=None):
    now = tree_identity(p)
    return [k for k in now if record.get(k) != now[k]]


def cut_fingerprint(plan_csv):
    """Placement / order / region membership of an executor plan without its clocks: (task, symbol, region, gpu) rows.
    Per-GPU launch order is the region-id order in planned_cholesky, so equal fingerprints mean the same tasks, regions,
    lanes and order; only frequencies may differ."""
    import csv
    rows = sorted((int(r["task_id"]), r["symbol"], int(r["region_id"]), int(r["gpu"])) for r in csv.DictReader(open(plan_csv)))
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def clock_pattern(plan_csv):
    """'uniform' (one clock), 'static' (one clock per GPU), 'island' (otherwise), 'unlocked' (clock 0 anywhere)."""
    import csv
    by_gpu = {}
    for r in csv.DictReader(open(plan_csv)):
        by_gpu.setdefault(int(r["gpu"]), set()).add(int(r["frequency_mhz"]))
    allc = set().union(*by_gpu.values())
    if 0 in allc:
        return "unlocked"
    if len(allc) == 1:
        return "uniform"
    return "static" if all(len(v) == 1 for v in by_gpu.values()) else "island"


def input_hashes():
    d = SPIKES / "cost_calibration" / "inputs" / INPUT
    return {f.name: sha(f) for f in sorted(d.glob("*.csv"))}


def platform():
    """The Blackwell platform under the drain switch, with the declared grid and transport checked (STOP on a difference)."""
    import platforms
    p = platforms.platform(PLATFORM, SWITCH_MODE, 15.0)
    problems = []
    if tuple(p.grid) != GRID:
        problems.append(f"platform grid {p.grid} != declared {GRID}")
    for kind in ("POTRF", "TRSM", "SYRK", "GEMM"):
        c = p.curves.get(f"{kind}_{TILE}")
        if c is None or tuple(sorted(c.points)) != GRID:
            problems.append(f"{kind}_{TILE} curve points differ from the declared grid")
    profiled = platforms.load_cholesky_curves(PROFILE_DIR / "task_frequency_summary.csv")
    for kind in ("POTRF", "TRSM", "SYRK", "GEMM"):
        name = f"{kind}_{TILE}"
        if name in p.curves and p.curves[name].points != profiled[name].points:
            problems.append(f"{name} is not the curve of {PROFILE_DIR.name}")
    if "staged" not in p.transfer.source or p.transfer.is_heterogeneous():
        problems.append(f"transfer model is not the single granite staged fit: {p.transfer.source}")
    if problems:
        sys.exit("STOP: platform differs from the protocol: " + "; ".join(problems))
    return p


def identity():
    return {"platform": PLATFORM, "gpu_name": GPU_NAME, "gpus": GPUS, "input": INPUT, "tile": TILE, "ntiles": NTILES, "tasks": TASKS,
            "ks": list(KS), "families": list(FAMILIES), "calibration_plan": CALIBRATION_PLAN, "reference": REFERENCE, "f_max": F_MAX,
            "grid": list(GRID), "slacks": list(SLACKS), "margin": MARGIN, "tolerance": TOLERANCE, "blocks": BLOCKS,
            "transport": TRANSPORT, "transport_summary": TRANSPORT_SUMMARY, "switch_mode": SWITCH_MODE, "capture": CAPTURE,
            "publish": PUBLISH, "memory_estimator": MEMORY, "version": VERSION}


def dump(path, doc):
    Path(path).write_text(json.dumps(doc, indent=1, sort_keys=False) + "\n")
