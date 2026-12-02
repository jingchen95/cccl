#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Check the model's copy endpoints against the executor's (review 2026-10-30, per-pair transfer costs on the H100 NVL).

The model charges every cross-GPU input from the PRODUCER task's GPU to the consuming region's GPU. The executor
(planned_graph_ctx) copies from the replica it reads, which can be another GPU that already holds the tile; on a node
whose links differ by pair that is a different cost. planned_cholesky now writes peer_copies.csv
(region_id,region_gpu,src_device,dst_device,bytes) at materialization; this tool simulates the same plan with a copy log
and compares, per region and per ordered pair, the number of copies and the bytes.

  usage: copy_source_check.py --platform H100 --input dft_16x16_tile4096 --plan PLAN.csv [--executor RUN_DIR/graphs]
Without --executor it prints the model's per-pair copy table only (what the executor is expected to report).
Exit 0 when every region's (src, dst, bytes) multiset matches, 3 otherwise. A MISMATCH STOPS the freeze: re-scoring on the
executor's actual sources is NOT implemented (the simulator still charges the producer's GPU), so a mismatching plan has no
valid per-pair prediction and must not be frozen or timed (review 2026-10-30).
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model  # noqa: E402
import platforms  # noqa: E402
import workloads  # noqa: E402
from executor_structure import plan_from_executor_csv  # noqa: E402
from simulator import simulate  # noqa: E402


def pair_table(copies):
    n, b = Counter(), Counter()
    for _, s, d, nbytes in copies:
        n[(s, d)] += 1
        b[(s, d)] += nbytes
    return n, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--input", required=True, help="cost_calibration/inputs/<name>")
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--executor", type=Path, default=None, help="directory holding the executor's peer_copies.csv")
    a = ap.parse_args()
    model.DEFAULT_REGION_DEPS = True
    p = platforms.platform(a.platform, "drain", 15.0)
    dag = workloads.cholesky(HERE.parent / "cost_calibration" / "inputs" / a.input)
    plan = plan_from_executor_csv(a.plan)
    log = []
    res = simulate(plan, dag, p, copies_log=log)
    n_m, b_m = pair_table(log)
    print(f"model: {len(log)} copies, {sum(b_m.values()) / 1e9:.2f} GB, predicted {res.time_ms:.1f} ms")
    print("  (src,dst): copies / GB " + " ".join(f"{s}{d}:{n_m[(s, d)]}/{b_m[(s, d)] / 1e9:.2f}" for (s, d) in sorted(n_m)))
    if a.executor is None:
        return 0
    rows = list(csv.DictReader(open(a.executor / "peer_copies.csv")))
    ex = [(int(r["region_id"]), int(r["src_device"]), int(r["dst_device"]), int(r["bytes"])) for r in rows]
    n_e, b_e = pair_table(ex)
    print(f"executor: {len(ex)} copies, {sum(b_e.values()) / 1e9:.2f} GB")
    print("  (src,dst): copies / GB " + " ".join(f"{s}{d}:{n_e[(s, d)]}/{b_e[(s, d)] / 1e9:.2f}" for (s, d) in sorted(n_e)))
    by_region_m, by_region_e = defaultdict(Counter), defaultdict(Counter)
    for r, s, d, nb in log:
        by_region_m[r][(s, d, nb)] += 1
    for r, s, d, nb in ex:
        by_region_e[r][(s, d, nb)] += 1
    bad = [r for r in sorted(set(by_region_m) | set(by_region_e)) if by_region_m[r] != by_region_e[r]]
    diff_pairs = {k for k in set(n_m) | set(n_e) if n_m[k] != n_e[k] or b_m[k] != b_e[k]}
    print(f"regions with different copies: {len(bad)} of {len(set(by_region_m) | set(by_region_e))}; pairs that differ: {sorted(diff_pairs)}")
    for r in bad[:20]:
        print(f"  region {r}: model {dict(by_region_m[r])} executor {dict(by_region_e[r])}")
    if bad:
        print("STOP: MISMATCH -- the executor reads from other replicas than the model charges; re-scoring on actual sources is not implemented, "
              "so this plan has no valid per-pair prediction: do not freeze or time it")
        return 3
    print("MATCH: model copy sources equal the executor's")
    return 0


if __name__ == "__main__":
    sys.exit(main())
