#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""E3 (DEFT-R version, 2026-11-28; from ../e3_deft_formal/make_block_orders.py with the DEFT set replaced): freeze the per-block run order AFTER our freeze and BEFORE block 1 (written into the job's output, sha logged).

Items = our frozen timing plans (freeze timing_plans_<family>.txt, each timed from the family that materialized it) plus the
declared DEFT configurations (DEFT_CONFIGS below, fixed in advance). Each block is an independent random permutation of all
items, random.Random(seed + block); seed is fixed here. Writes block_orders.json; refuses to overwrite.
  usage: make_block_orders.py FREEZE_DIR OUT_JSON [--blocks 5]
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

SEED = 20261128
# DEFT-R formal (2026-11-28): label -> configs.sh name; the environment of each name is in configs.sh (sha in the manifest).
# Native DEFT-R policies (eligible for "best feasible DEFT"): D_R_*. Separate controls: D_heft, D_G_energy (HEFT-G),
# D_PT_energy (HEFT-PT); a union with them is "best feasible configuration in the declared baseline pool".
DEFT_CONFIGS = {
    "D_heft": "heft",
    "D_R_time": "R_time",
    "D_R_energy": "R_energy",
    "D_R_edp": "R_edp",
    "D_R_ed2p": "R_ed2p",
    "D_R_e2dp": "R_e2dp",
    "D_G_energy": "G_energy",
    "D_PT_energy": "PT_energy",
}
NATIVE_DEFT = sorted(k for k in DEFT_CONFIGS if k.startswith("D_R_"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("freeze", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--blocks", type=int, default=5)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit("block_orders.json exists: immutable")
    fr_path = a.freeze / "frozen_predictions.json"
    fr = json.loads(fr_path.read_text())
    ours = {}
    for fam, names in fr["timing_plans_by_family"].items():
        for n in names:
            if n in ours:
                sys.exit(f"{n} timed from two families")
            ours[n] = fam
    if fr["reference"]["plan"] not in ours:
        sys.exit("our reference is not in the timing set")
    items = [f"O_{n}" for n in sorted(ours)] + sorted(DEFT_CONFIGS)
    orders = {}
    for b in range(1, a.blocks + 1):
        o = items[:]
        random.Random(SEED + b).shuffle(o)
        orders[str(b)] = o
    doc = {"seed": SEED, "rule": "independent random permutation per block, random.Random(seed + block)",
           "freeze_sha256": hashlib.sha256(fr_path.read_bytes()).hexdigest(), "our_plans": ours,
           "our_reference": fr["reference"]["plan"], "deft_configs": DEFT_CONFIGS, "native_deft": NATIVE_DEFT, "items": items, "block_orders": orders}
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{len(items)} items x {a.blocks} blocks; sha256 {hashlib.sha256(a.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
