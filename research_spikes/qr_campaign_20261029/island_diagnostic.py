#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Independent diagnostic of the island (dp) plans' clock requests (PROTOCOL_NEXT_ROUND_20261101 §3): were the requested
clocks applied, when, and at what cost -- read from the materialisation runs' dvfs_transitions.csv (drain mode: every
request is synchronous, the next region graph is launched only after the NVML call returns), separately from the formal
timing. Per plan and replay it reports: requests, planned requests (clock changes along each GPU's region order, plus
the first region's request when it differs from the GPU's clock at the end of the previous replay; replay 0 starts from
an unlocked GPU, so every GPU requests once), median / p90 / total request duration, and how many requests are CONFIRMED
applied: the next request on the same GPU records observed_before_mhz, which is the clock that was in effect during the
regions in between; it must equal the previous request's new_mhz. The last request of a GPU in a replay has no successor
and is 'unconfirmed', not failed. (observed_after_mhz is sampled right after the call and lags the hardware: not used.)
  usage: island_diagnostic.py RUNS_DIR PLAN_DIR [plan ...]     (RUNS_DIR/<plan>/dvfs_transitions.csv, PLAN_DIR/<plan>.csv)
Exit 0 always; the reading is in the printout and in RUNS_DIR/island_diagnostic.json.
"""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def plan_clock_sequences(plan_csv):
    per_gpu = defaultdict(dict)
    with open(plan_csv, newline="") as f:
        for r in csv.DictReader(l for l in f if not l.startswith("#")):
            per_gpu[int(r["gpu"])][int(r["region_id"])] = int(r["frequency_mhz"])
    return {g: [regs[k] for k in sorted(regs)] for g, regs in per_gpu.items()}


def planned_requests(seqs, replay):
    n = 0
    for g, seq in seqs.items():
        n += sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        n += 1 if replay == 0 else (1 if seq[0] != seq[-1] else 0)  # first region: from unlocked (replay 0) or from the previous replay's last clock
    return n


def main():
    runs, plan_dir = Path(sys.argv[1]), Path(sys.argv[2])
    plans = sys.argv[3:] or sorted(p.name for p in runs.iterdir() if (p / "dvfs_transitions.csv").exists())
    report = {}
    for plan in plans:
        d = runs / plan
        rows = list(csv.DictReader(open(d / "dvfs_transitions.csv"))) if (d / "dvfs_transitions.csv").exists() else []
        seqs = plan_clock_sequences(plan_dir / f"{plan}.csv") if (plan_dir / f"{plan}.csv").exists() else {}
        by_iter = defaultdict(list)
        for r in rows:
            by_iter[int(r["iteration"])].append(r)
        entry = {"distinct_clocks_per_gpu": {g: len(set(s)) for g, s in seqs.items()}, "replays": {}}
        flags = []
        for it, trs in sorted(by_iter.items()):
            dur = [(int(r["end_ns"]) - int(r["start_ns"])) / 1e6 for r in trs]
            per_gpu = defaultdict(list)
            for r in sorted(trs, key=lambda r: int(r["start_ns"])):
                per_gpu[r["gpu"]].append(r)
            confirmed = unconfirmed = contradicted = 0
            for g, seq in per_gpu.items():
                for a, b in zip(seq, seq[1:]):
                    if b["observed_before_mhz"] == a["new_mhz"]:
                        confirmed += 1
                    else:
                        contradicted += 1
                unconfirmed += 1
            planned = planned_requests(seqs, it) if seqs else None
            entry["replays"][it] = {"requests": len(trs), "planned_requests": planned, "median_ms": round(st.median(dur), 2) if dur else None,
                                    "p90_ms": round(sorted(dur)[int(0.9 * (len(dur) - 1))], 2) if dur else None, "total_ms": round(sum(dur), 1),
                                    "confirmed_applied": confirmed, "contradicted": contradicted, "unconfirmed_last_per_gpu": unconfirmed}
            if planned is not None and len(trs) != planned:
                flags.append(f"replay {it}: {len(trs)} requests vs {planned} planned")
            if contradicted:
                flags.append(f"replay {it}: {contradicted} requests whose successor observed another clock")
        report[plan] = entry
        reps = entry["replays"]
        print(f"{plan:24s} requests/replay {[v['requests'] for v in reps.values()]} planned {[v['planned_requests'] for v in reps.values()]} | "
              f"median {next(iter(reps.values()), {}).get('median_ms')} ms, total per replay {[v['total_ms'] for v in reps.values()]} ms | "
              f"confirmed applied {[v['confirmed_applied'] for v in reps.values()]} contradicted {[v['contradicted'] for v in reps.values()]} unconfirmed(last per GPU) {[v['unconfirmed_last_per_gpu'] for v in reps.values()]}")
        for fl in flags:
            print(f"   FLAG {fl}")
    (runs / "island_diagnostic.json").write_text(json.dumps(report, indent=1) + "\n")
    print("Reading (drain mode): requests are synchronous and applied before the next region launch; their total duration per replay is the "
          "switching cost inside the measured window. A contradicted request means the hardware ran the following regions at another clock.")


if __name__ == "__main__":
    main()
