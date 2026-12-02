#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Budget composition of one operator_profiler run (no measurement; NOT a walltime commitment).

Counts are exact from the declared configuration: points x operators units, each with one lock + declared settle wait,
warmup_ops calls, a doubling pilot that stops at the first window >= pilot_ms, and `windows` measured windows of
ceil(target / pilot per-op) calls. The per-op time t is unknown until the profiler runs; it is therefore a parameter, and
the table shows the per-unit occupied time as a function of t for illustrative values only. Process start-up (CUDA /
NVML init, allocation and generation of the CSR, weights and five N x F buffers, the workspace query) and the separate
tiny --verify-only runs are listed as components without a time figure.
  usage: budget.py [--points 63] [--unlocked] [--operators 3] [--windows 3] [--target-ms 2500] [--pilot-ms 300]
                   [--settle-ms 100] [--warmup-ops 3]"""
import argparse
import math


def unit_seconds(t_ms, a):
    """Upper-bound composition of one unit's occupied time for per-op time t_ms."""
    pilot_last = max(a.pilot_ms, t_ms)  # the last pilot window is the first >= pilot_ms
    pilot_total = 2 * pilot_last + t_ms   # doubling: all earlier pilots sum to less than the last one
    ops = max(1, math.ceil(a.target_ms / t_ms))
    measured = a.windows * ops * t_ms
    return (a.settle_ms + a.warmup_ops * t_ms + pilot_total + measured) / 1000.0, ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=63)
    ap.add_argument("--unlocked", action="store_true")
    ap.add_argument("--operators", type=int, default=3)
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--target-ms", type=float, default=2500)
    ap.add_argument("--pilot-ms", type=float, default=300)
    ap.add_argument("--settle-ms", type=float, default=100)
    ap.add_argument("--warmup-ops", type=int, default=3)
    a = ap.parse_args()
    units = (a.points + int(a.unlocked)) * a.operators
    print(f"units = ({a.points} points{' + unlocked' if a.unlocked else ''}) x {a.operators} operators = {units}")
    print(f"per unit: 1 NVML lock/reset + {a.settle_ms:g} ms declared settle (outside windows), {a.warmup_ops} warm-up calls, "
          f"doubling pilot to >= {a.pilot_ms:g} ms, {a.windows} measured windows of ceil({a.target_ms:g} ms / t) calls")
    print(f"measured windows in total: {units * a.windows}; pilot windows: ~log2(pilot_ms / t) + 1 per unit")
    print(f"{'illustrative t (ms/op)':>24s} {'ops/window':>10s} {'unit s (upper)':>14s} {'all units min':>14s}")
    for t in (0.5, 1.5, 5, 15, 45):
        sec, ops = unit_seconds(t, a)
        print(f"{t:>24g} {ops:>10d} {sec:>14.2f} {units * sec / 60:>14.1f}")
    print("not included: process start-up (CUDA/NVML init, ~10 GiB allocation and generator kernels, workspace query), clock "
          "lock call latency, the tiny --verify-only runs, file I/O; t differs by operator and frequency and is only known after the run.")


if __name__ == "__main__":
    main()
