#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Matched frequency islands. Logical work/region boundaries never vary by policy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

STEPS = (1, 2, 4, 8, 16, 32)
POLICIES = ("uniform_low", "uniform_mid", "uniform_high", "heterogeneous")
FIELDS = ("task_id", "symbol", "region_id", "gpu", "frequency_mhz")


def rows(steps, gpus, tail, policy, verification=False):
    result = []
    uniform = {"uniform_low": 720, "uniform_mid": 1500, "uniform_high": 2520}
    def add(symbol, region, gpu, stage):
        frequency = 0 if stage == "validation" else uniform.get(policy, 720 if stage == "low" else 2520)
        result.append(dict(zip(FIELDS, (len(result), symbol, region, gpu, frequency))))
    # Two independent real partitions in BOTH the one- and two-GPU cases.
    # Global logical work is unchanged when placement changes.
    for partition in range(2):
        gpu = partition % gpus
        # The existing executor's fixed ready order is RegionID order. Stage-
        # major IDs keep one island per state without adding logical edges.
        add(f"GNN_SPMM_P{partition}", partition, gpu, "low")
        for step in range(steps):
            symbol = f"GNN_GEMM_P{partition}" + (f"_S{step}" if steps > 1 else "")
            add(symbol, 2 + partition, gpu, "high")
        if tail:
            add(f"GNN_SPMM_TAIL_P{partition}", 4 + partition, gpu, "low")
        if verification:
            add(f"GNN_OUTPUT_P{partition}", 6 + partition, gpu, "validation")
    if verification:
        add("GNN_READOUT_L0_P0", 8, 0, "validation")
    return result


def fingerprint(plan):
    work = [{k: r[k] for k in FIELDS if k != "frequency_mhz"} for r in plan]
    return hashlib.sha256(json.dumps(work, sort_keys=True).encode()).hexdigest()


def generate(output, gpus, selected_steps=STEPS):
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for tail in (False, True):
        for index, steps in enumerate(selected_steps):
            reference = None
            offset = (index + int(tail)) % len(POLICIES)
            for policy in POLICIES[offset:] + POLICIES[:offset]:
                plan_id = f"gnn_g{gpus}_{'low_high_low' if tail else 'low_high'}_gemms{steps}_{policy}"
                plan = rows(steps, gpus, tail, policy)
                digest = fingerprint(plan)
                assert reference is None or reference == digest
                reference = digest
                for mode, data in (("measurement", plan), ("verification", rows(steps, gpus, tail, policy, True))):
                    with (output / f"{plan_id}_{mode}.csv").open("x", newline="") as stream:
                        writer = csv.DictWriter(stream, FIELDS)
                        writer.writeheader(); writer.writerows(data)
                manifest.append(dict(plan_id=plan_id, gpu_count=gpus, partitions=2, gemm_tasks=steps, low_tail=int(tail),
                                     policy=policy, rows=131072, features=512, nnz=32, application_fingerprint=digest))
    with (output / "manifest.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, manifest[0].keys()); writer.writeheader(); writer.writerows(manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, choices=(1, 2), required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=STEPS)
    args = parser.parse_args()
    print(f"Generated {len(generate(args.output, args.gpus, args.steps))} matched cases")
