#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Per-GPU device-memory upper bound of a tiled-QR plan under planned_cholesky's allocation rules, before any submission.

Rules (planned_cholesky.cu, planned_graph_ctx persistent allocator): every tile (all rows for QR) lives on the GPU of the first
task that touches it (working copy) with a pristine copy for --verify restores on the same GPU; a task that reads or
reads-writes a tile on another GPU gets a replica there, filled by a deferred peer copy, and replicas are persistent across
replays (never freed); V_ik (2n x n) and tau_ik are context allocations on the GPU of TSQRT_i_k with replicas on every GPU that
runs a TSMQR_i_*_k; task workspaces and the TSMQR 2n x n scratch are graph allocations of the REGION's graph: within one region
they cannot be assumed to be reused task by task (review 2026-10-29: an owner region with 33 TSMQR holds 33 scratches = 8.25
GiB), so the bound adds, per GPU, the largest sum over one of its regions of (workspace + scratch) of the region's tasks
(--workspace-mib per task, --scratch-mib per TSMQR). The bound counts every distinct object a GPU ever touches once, plus the
pristine copies of its home tiles, plus that transient maximum; the fixed margin then covers contexts and libraries only.
  usage: qr_memory_estimate.py PLAN_DIR [PLAN_DIR ...] --tile 4096 --capacity-gib 40 [--margin-gib 3] [--write-fit SUFFIX]
With --write-fit, a filtered copy of each plan directory (manifest rows and CSVs of the plans that fit, workload.txt) is written
next to it as <dir>_<SUFFIX>; aliases of excluded plans are dropped too.
"""
import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path


def objects_of(symbol):
    """(reads/writes) data objects touched by a QR task, as (kind, index) with sizes in tiles: tile = 1, V = 2, tau ~ 0."""
    head, *idx = symbol.split("_")
    idx = [int(x) for x in idx]
    if head == "GEQRT":
        k, = idx
        return [("A", (k, k)), ("tau", (k, k))], None
    if head == "UNMQR":
        j, k = idx
        return [("A", (k, k)), ("tau", (k, k)), ("A", (k, j))], None
    if head == "TSQRT":
        i, k = idx
        return [("A", (k, k)), ("A", (i, k)), ("V", (i, k)), ("tau", (i, k))], ("V", (i, k))
    if head == "TSMQR":
        i, j, k = idx
        return [("V", (i, k)), ("tau", (i, k)), ("A", (k, j)), ("A", (i, j))], None
    # Cholesky (2026-11-02, L40S chain): lower-triangle tiles only, no V / tau; POTRF_k, TRSM_i_k, SYRK_i_k, GEMM_i_j_k
    if head == "POTRF":
        k, = idx
        return [("A", (k, k))], None
    if head == "TRSM":
        i, k = idx
        return [("A", (k, k)), ("A", (i, k))], None
    if head == "SYRK":
        i, k = idx
        return [("A", (i, k)), ("A", (i, i))], None
    if head == "GEMM":
        i, j, k = idx
        return [("A", (i, k)), ("A", (j, k)), ("A", (i, j))], None
    raise ValueError(symbol)


def estimate(plan_csv, tile_bytes, workspace_bytes, scratch_bytes, pool_slots=0, region_buffers=False):
    rows = [r for r in csv.DictReader(l for l in open(plan_csv) if not l.startswith("#"))]
    touched = defaultdict(set)  # gpu -> objects
    home = {}
    region_transient = defaultdict(float)  # (gpu, region) -> bytes of workspaces + scratches live in that region's graph
    region_tasks = defaultdict(int)
    for r in rows:
        g = int(r["gpu"])
        head = r["symbol"].split("_")[0]
        # workspace: every QR task (geqrf/ormqr lwork) but only POTRF for Cholesky (potrf lwork; TRSM/SYRK/GEMM need none)
        region_transient[(g, int(r["region_id"]))] += (workspace_bytes if head in ("GEQRT", "UNMQR", "TSQRT", "TSMQR", "POTRF") else 0) + (scratch_bytes if head == "TSMQR" else 0)
        region_tasks[(g, int(r["region_id"]))] += 1
        objs, _ = objects_of(r["symbol"])
        for o in objs:
            touched[g].add(o)
            if o[0] == "A" and o not in home:
                home[o] = g  # first toucher = home (working + pristine)
            if o[0] in ("V", "tau") and o not in home:
                home[o] = g  # produced here (TSQRT runs before any TSMQR of the same V)
    size = {"A": tile_bytes, "V": 2 * tile_bytes, "tau": 0}
    per_gpu = {}
    for g, objs in touched.items():
        replicas = sum(size[o[0]] for o in objs)
        pristine = sum(size["A"] for o in home if o[0] == "A" and home[o] == g)
        worst_region = max(((v, k) for k, v in region_transient.items() if k[0] == g), default=(0.0, (g, -1)))
        if region_buffers:
            transient = worst_region[0]  # raw buffers for the largest region of this GPU, reused by every region
        elif pool_slots > 0:
            transient = pool_slots * (workspace_bytes + scratch_bytes)  # persistent pools, nothing per task
        else:
            # per-task graph allocations are auto-freed only at the region's NEXT launch (second review): within one replay
            # every region's workspaces and scratches of this GPU are live together
            transient = sum(v for k, v in region_transient.items() if k[0] == g)
        per_gpu[g] = {"objects": replicas, "pristine": pristine, "transient": transient, "total": replicas + pristine + transient,
                      "tiles_touched": sum(1 for o in objs if o[0] == "A"), "v_touched": sum(1 for o in objs if o[0] == "V"),
                      "home_tiles": sum(1 for o in home if o[0] == "A" and home[o] == g),
                      "largest_region_tasks": region_tasks[worst_region[1]] if worst_region[1][1] >= 0 else 0}
    return per_gpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--tile", type=int, default=4096)
    ap.add_argument("--capacity-gib", type=float, default=40.0, help="GPU memory as nvidia-smi reports it, in GiB: A100-40GB 40960 MiB = 40.0; L40S 46068 MiB = 45.0 (NOT 48: the 48 GiB figure admitted two plans that OOMed on Minerva 279862, 2026-10-31)")
    ap.add_argument("--margin-gib", type=float, default=2.0, help="CUDA context, cuSOLVER/cuBLAS handles and library pools (transient task memory is counted per region)")
    ap.add_argument("--workspace-mib", type=float, default=128.0, help="per-task cuSOLVER workspace allocated in the region graph (geqrf/ormqr lwork at 4096 is ~100 MB)")
    ap.add_argument("--scratch-mib", type=float, default=None, help="per-TSMQR 2n x n scratch (default 2 x tile bytes)")
    ap.add_argument("--pool-slots", type=int, default=0, help="(historical) logical-data pools of S slots per GPU; 0 = per-task allocations (whole replay accumulates)")
    ap.add_argument("--region-buffers", action="store_true", help="executor --qr-buffers region (2026-10-30): raw per-GPU buffers sized by the largest region on that GPU "
                    "(one workspace + info per task position, one scratch per TSMQR position)")
    ap.add_argument("--write-fit", default=None, help="suffix of the filtered plan directories to write")
    a = ap.parse_args()
    tile_bytes = a.tile * a.tile * 8
    gib = 1 << 30
    ws = a.workspace_mib * (1 << 20)
    scratch = a.scratch_mib * (1 << 20) if a.scratch_mib is not None else 2 * tile_bytes
    usable = (a.capacity_gib - a.margin_gib) * gib
    print(f"tile {a.tile}: {tile_bytes / gib:.3f} GiB per tile; capacity {a.capacity_gib} GiB, usable after {a.margin_gib} GiB margin: {usable / gib:.1f} GiB; "
          f"per task workspace {ws / gib:.3f} GiB, per TSMQR scratch {scratch / gib:.3f} GiB, {'raw buffers of the largest region per GPU' if a.region_buffers else 'pooled: ' + str(a.pool_slots) + ' slots per GPU' if a.pool_slots else 'per task, live for the whole replay'}")
    for d in a.dirs:
        manifest = list(csv.DictReader(open(d / "manifest.csv")))
        fit = {}
        print(f"== {d.name}")
        for m in manifest:
            if not m["file"]:
                continue
            per_gpu = estimate(d / m["file"], tile_bytes, ws, scratch, a.pool_slots, a.region_buffers)
            worst = max(per_gpu.values(), key=lambda v: v["total"])
            ok = worst["total"] <= usable
            fit[m["plan"]] = ok
            detail = " ".join(f"g{g}:{v['total'] / gib:.1f}" for g, v in sorted(per_gpu.items()))
            print(f"   {m['plan']:26s} k={m['k']} worst GPU {worst['total'] / gib:5.1f} GiB (objects {worst['objects'] / gib:.1f} = {worst['tiles_touched']} tiles + {worst['v_touched']} V; "
                  f"pristine {worst['pristine'] / gib:.1f} for {worst['home_tiles']} home tiles; transient {worst['transient'] / gib:.2f}{' = largest region (raw buffers)' if a.region_buffers else ' pooled' if a.pool_slots else ' (all regions of the replay)'}) [{detail}] -> {'fits' if ok else 'EXCLUDED'}")
        if a.write_fit:
            out = d.parent / f"{d.name}_{a.write_fit}"
            if out.exists():
                sys.exit(f"{out} exists")
            out.mkdir()
            kept = [m for m in manifest if fit.get(m["plan"], False)]
            with (out / "manifest.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()), lineterminator="\n")
                w.writeheader()
                w.writerows(kept)
            for m in kept:
                if m["file"]:
                    shutil.copy(d / m["file"], out / m["file"])
            shutil.copy(d / "workload.txt", out / "workload.txt")
            (out / "MEMORY_FILTER.txt").write_text(f"source={d.name}\ncapacity_gib={a.capacity_gib}\nmargin_gib={a.margin_gib}\nworkspace_mib={a.workspace_mib}\nscratch_bytes={scratch}\npool_slots={a.pool_slots}\nregion_buffers={a.region_buffers}\nexcluded={[p for p, ok in fit.items() if not ok]}\n")
            print(f"   -> {out.name}: {sum(1 for m in kept if m['file'])} plans kept, excluded {[p for p, ok in fit.items() if not ok]}")


if __name__ == "__main__":
    main()
