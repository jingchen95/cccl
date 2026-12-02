#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Actual copy-source check of materialized plans (the comparison of region_scheduler_sim/copy_source_check.py, as a function
the freeze cannot skip). The model charges every cross-GPU input from the producer task's GPU to the consuming region's GPU;
the executor's peer_copies.csv lists the copies it will issue with the replica it actually reads. Per region the multisets of
(src, dst, bytes) must be equal, and the file must agree with the executor's own summary (deferred_peer_copies and
deferred_peer_copy_bytes). A missing or unreadable file is MISSING, any difference is MISMATCH; both stop the freeze (the
simulator cannot re-score on the executor's sources). Exporting peer_copies.csv is not itself a check.
  usage: copy_source.py --materialize DIR --campaign DIR --families heft own   (prints one line per plan; exit 3 on any non-MATCH)
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign  # noqa: E402
import model  # noqa: E402
import workloads  # noqa: E402
from executor_structure import plan_from_executor_csv  # noqa: E402
from simulator import simulate  # noqa: E402


def check(plan_csv, run_dir, dag, p):
    """-> dict(status MATCH|MISMATCH|MISSING, model/executor copy counts and bytes, regions that differ)."""
    model.DEFAULT_REGION_DEPS = True
    log = []
    simulate(plan_from_executor_csv(plan_csv), dag, p, copies_log=log)
    out = {"model_copies": len(log), "model_bytes": sum(x[3] for x in log)}
    path = Path(run_dir) / "peer_copies.csv"
    try:
        rows = list(csv.DictReader(open(path)))
        ex = [(int(r["region_id"]), int(r["src_device"]), int(r["dst_device"]), int(r["bytes"])) for r in rows]
    except (OSError, KeyError, ValueError, TypeError) as error:
        return dict(out, status="MISSING", detail=f"peer_copies.csv unreadable: {error}")
    out.update(executor_copies=len(ex), executor_bytes=sum(x[3] for x in ex), peer_copies_sha256=campaign.sha(path))
    by_m, by_e = defaultdict(Counter), defaultdict(Counter)
    for r, s, d, nb in log:
        by_m[r][(s, d, nb)] += 1
    for r, s, d, nb in ex:
        by_e[r][(s, d, nb)] += 1
    bad = [r for r in sorted(set(by_m) | set(by_e)) if by_m[r] != by_e[r]]
    summary = campaign.kv(Path(run_dir) / "summary.txt") if (Path(run_dir) / "summary.txt").exists() else {}
    own = (summary.get("deferred_peer_copies"), summary.get("deferred_peer_copy_bytes"))
    if own != (str(len(ex)), str(out["executor_bytes"])):
        return dict(out, status="MISMATCH", detail=f"peer_copies.csv ({len(ex)} copies, {out['executor_bytes']} B) disagrees with the summary {own}")
    if bad:
        return dict(out, status="MISMATCH", regions_differing=len(bad), regions_with_copies=len(set(by_m) | set(by_e)),
                    detail="; ".join(f"region {r}: model {dict(by_m[r])} executor {dict(by_e[r])}" for r in bad[:5]))
    return dict(out, status="MATCH", regions_with_copies=len(set(by_m)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--materialize", type=Path, required=True)
    ap.add_argument("--campaign", type=Path, required=True, help="directory holding plans_blackwell_<family>")
    ap.add_argument("--families", nargs="+", required=True)
    a = ap.parse_args()
    p = campaign.platform()
    dag = workloads.cholesky(campaign.SPIKES / "cost_calibration" / "inputs" / campaign.INPUT)
    bad = 0
    for fam in a.families:
        pdir = a.campaign / f"plans_{campaign.PLATFORM.lower()}_{fam}"
        for m in csv.DictReader(open(pdir / "manifest.csv")):
            if not m["file"]:
                continue
            r = check(pdir / m["file"], a.materialize / fam / "runs" / m["plan"], dag, p)
            bad += r["status"] != "MATCH"
            print(f"  {fam}/{m['plan']:24s} {r['status']:8s} model {r['model_copies']} copies {r['model_bytes'] / 1e9:.2f} GB"
                  + (f", executor {r['executor_copies']} {r['executor_bytes'] / 1e9:.2f} GB" if "executor_copies" in r else "") + (f" -- {r['detail']}" if r.get("detail") else ""))
    if bad:
        print(f"STOP: {bad} plans without a matching copy-source check")
        return 3
    print("copy sources MATCH for every materialized plan")
    return 0


if __name__ == "__main__":
    sys.exit(main())
