#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Capacity admission of the Blackwell Cholesky plan sets from the node's ACTUAL memory totals, before any numerical replay.

The capacity comes only from the runner's gpu_memory.csv, i.e. `nvidia-smi --query-gpu=index,name,memory.total --format=csv`
on the allocated node: the header must name the unit as [MiB] and every value must carry MiB; bytes = MiB x 2^20. Any other
unit, a row count other than campaign.GPUS or another GPU name is a STOP (a marketed GB class is never a capacity). The
estimator is the declared one (memory_estimate.py = qr_memory_estimate.py verbatim; region buffers, 128 MiB per POTRF
workspace, 2 GiB reserve); the conservative variant without region buffers is reported next to it. The smallest GPU's
capacity is used for every GPU (independent of CUDA/NVML ordering). Without --gpu-memory nothing is admitted: the output is
the estimate table with status PENDING_ACTUAL_CAPACITY and no admitted plan directory.
  usage: admit_memory.py PLAN_DIR [PLAN_DIR ...] --out DIR [--gpu-memory gpu_memory.csv]
Exit 0 admitted (or pending), 4 when the reference or the calibration plan is excluded, 2 on a malformed capacity record.
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign  # noqa: E402
from memory_estimate import estimate  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20


def read_capacity(path):
    """-> (per-GPU bytes, problems) from an nvidia-smi CSV with an explicit [MiB] unit."""
    rows = [r for r in csv.reader(open(path)) if r]
    problems = []
    if not rows:
        return {}, ["empty capacity record"]
    header = [h.strip() for h in rows[0]]
    if header != ["index", "name", "memory.total [MiB]"]:
        return {}, [f"capacity header {header}: expected ['index', 'name', 'memory.total [MiB]']"]
    out = {}
    for r in rows[1:]:
        if len(r) != 3:
            problems.append(f"malformed row {r}"); continue
        idx, name, total = (x.strip() for x in r)
        parts = total.split()
        if len(parts) != 2 or parts[1] != "MiB" or not parts[0].isdigit():
            problems.append(f"GPU {idx}: memory.total {total!r} is not an integer MiB value"); continue
        if name != campaign.GPU_NAME:
            problems.append(f"GPU {idx}: {name!r} is not {campaign.GPU_NAME!r}")
        out[int(idx)] = int(parts[0]) * MIB
    if len(out) != campaign.GPUS or sorted(out) != list(range(campaign.GPUS)):
        problems.append(f"{len(out)} GPUs {sorted(out)} recorded, the campaign declares {campaign.GPUS}")
    return out, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu-memory", type=Path, default=None, help="runner's gpu_memory.csv from the allocated node")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"STOP: {a.out} exists: admission records are immutable")
    tile_bytes = campaign.TILE * campaign.TILE * 8
    ws = campaign.MEMORY["workspace_mib"] * MIB
    reserve = campaign.MEMORY["margin_gib"] * GIB
    capacity, problems = (read_capacity(a.gpu_memory) if a.gpu_memory else ({}, []))
    if problems:
        print("\n".join(f"   {x}" for x in problems))
        sys.exit(2)
    usable = (min(capacity.values()) - reserve) if capacity else None
    status = "ADMITTED from the node's memory.total" if capacity else "PENDING_ACTUAL_CAPACITY: estimates only, nothing admitted"
    doc = {"status": status, "estimator": campaign.MEMORY, "tile_bytes": tile_bytes,
           "capacity_bytes": {str(g): b for g, b in sorted(capacity.items())}, "capacity_source": str(a.gpu_memory) if a.gpu_memory else None,
           "capacity_sha256": campaign.sha(a.gpu_memory) if a.gpu_memory else None, "usable_bytes_per_gpu": usable, "families": {}}
    excluded_required = []
    for d in a.dirs:
        manifest = list(csv.DictReader(open(d / "manifest.csv")))
        fam = {}
        print(f"== {d.name}" + (f" (usable {usable / GIB:.2f} GiB per GPU)" if usable else " (no capacity: PENDING)"))
        for m in manifest:
            if not m["file"]:
                continue
            declared = estimate(d / m["file"], tile_bytes, ws, 2 * tile_bytes, 0, campaign.MEMORY["region_buffers"])
            conservative = estimate(d / m["file"], tile_bytes, ws, 2 * tile_bytes, 0, False)
            worst = max(v["total"] for v in declared.values())
            worst_c = max(v["total"] for v in conservative.values())
            fits = None if usable is None else worst <= usable
            fam[m["plan"]] = {"k": int(m["k"]), "per_gpu_bytes": {str(g): int(v["total"]) for g, v in sorted(declared.items())},
                              "worst_bytes": int(worst), "conservative_worst_bytes": int(worst_c), "fits": fits}
            print(f"   {m['plan']:24s} k={m['k']} worst GPU {worst / GIB:6.2f} GiB (conservative {worst_c / GIB:6.2f})"
                  + ("" if fits is None else " -> fits" if fits else " -> EXCLUDED"))
            if fits is False and m["plan"] in (campaign.REFERENCE, campaign.CALIBRATION_PLAN):
                excluded_required.append(m["plan"])
        doc["families"][d.name] = fam
    a.out.mkdir(parents=True)
    if usable is not None:
        for d in a.dirs:
            fam = doc["families"][d.name]
            kept_plans = {p for p, v in fam.items() if v["fits"]}
            out = a.out / d.name
            out.mkdir()
            reader = csv.DictReader(open(d / "manifest.csv"))
            manifest = list(reader)
            kept = [m for m in manifest if m["plan"] in kept_plans]
            with (out / "manifest.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=reader.fieldnames, lineterminator="\n")
                w.writeheader()
                w.writerows(kept)
            for m in kept:
                if m["file"]:
                    shutil.copy(d / m["file"], out / m["file"])
            for extra in ("workload.txt", "generation_record.json"):
                shutil.copy(d / extra, out / extra)
            shutil.copy(d / "manifest.csv", out / "manifest_generated.txt")  # the freeze checks admitted = generated - exclusions
            excl = sorted(set(fam) - kept_plans)
            (out / "MEMORY_FILTER.txt").write_text(f"source={d.name}\ncapacity_bytes={doc['capacity_bytes']}\nreserve_bytes={int(reserve)}\n"
                                                    f"usable_bytes_per_gpu={int(usable)}\nworkspace_mib={campaign.MEMORY['workspace_mib']}\n"
                                                    f"region_buffers={campaign.MEMORY['region_buffers']}\nexcluded={excl}\n")
            print(f"   -> {out}: {len(kept_plans)} plans admitted, excluded {excl}")
    campaign.dump(a.out / "admission.json", doc)
    if excluded_required:
        print(f"STOP: the reference / calibration plan does not fit: {excluded_required}")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
