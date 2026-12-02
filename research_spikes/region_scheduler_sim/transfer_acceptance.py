# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""The ONE acceptance gate for an abacus27 transfer-profile directory (rennes_transfers_staged_abacus27.oar), shared by
ingest_transfers_abacus27.py (report) and platforms.h100() (model loading): a directory enters the model only through
this function (review 2026-10-30: class totals can be offset by duplicates, a failed fit must fail the acceptance, and an
arbitrary cross-pair direct error is not a passed negative control).

Checks, in order:
  1. status.csv exists and its items are EXACTLY the expected set, each once: {staged, direct} x 12 ordered pairs x 5 sizes.
  2. staged (all pairs) and direct inside (0,1)/(2,3): exit 0, PASS token, content_verified, and the item's CSV present.
  3. direct across the pairs: exit != 0 AND the reason is the content-verification failure (the negative control of job
     4214798); an unexpected pass, or any other error (CUDA error, missing binary, timeout), is a problem to read, not a pass.
  4. a valid fit (finite, positive bandwidth and energy, non-negative latency) for every staged ordered pair and every
     in-pair direct pair, from all five sizes.
accept(dir) -> (ok, problems, tally, fits) with fits[(prefix, (src, dst))] = Transfer.
"""
import csv
import math
from pathlib import Path

GPUS = range(4)
SIZES = (1048576, 16777216, 134217728, 536870912, 1073741824)
IN_PAIR = {(0, 1), (1, 0), (2, 3), (3, 2)}
PAIRS = [(a, b) for a in GPUS for b in GPUS if a != b]
NEGATIVE_CONTROL_REASON = "content verification failed"


def classify(transport, src, dst):
    if transport == "staged":
        return "staged"
    return "direct_in_pair" if (src, dst) in IN_PAIR else "direct_cross_pair"


def accept(directory):
    directory = Path(directory)
    problems, tally = [], {"staged": [0, 0], "direct_in_pair": [0, 0], "direct_cross_pair": [0, 0]}
    status = directory / "status.csv"
    if not status.exists():
        return False, [f"{status} missing"], tally, {}
    rows = list(csv.DictReader(open(status)))
    seen = {}
    for r in rows:
        try:
            key = (r["transport"], int(r["src"]), int(r["dst"]), int(r["bytes"]))
        except (KeyError, ValueError):
            problems.append(f"malformed row {r}")
            continue
        if key in seen:
            problems.append(f"duplicate item {key}")
        seen[key] = r
    expected = {(t, a, b, n) for t in ("staged", "direct") for (a, b) in PAIRS for n in SIZES}
    for key in sorted(expected - set(seen)):
        problems.append(f"missing item {key}")
    for key in sorted(set(seen) - expected):
        problems.append(f"unexpected item {key}")
    for key in sorted(expected & set(seen)):
        t, a, b, n = key
        r = seen[key]
        c = classify(t, a, b)
        good = r.get("exit_code") == "0" and r.get("pass_token") == "1" and r.get("content_verified") == "1"
        tally[c][1] += 1
        if c in ("staged", "direct_in_pair"):
            if not good:
                problems.append(f"{c} {t} {a}->{b} {n}: rc {r.get('exit_code')} pass {r.get('pass_token')} verified {r.get('content_verified')} ({r.get('reason', '')})")
            elif not (directory / "p2p" / f"{t}_{a}_{b}_{n}.csv").exists():
                problems.append(f"{c} {t} {a}->{b} {n}: passed but its CSV is missing")
            else:
                tally[c][0] += 1
        else:
            if good or r.get("exit_code") == "0":
                problems.append(f"UNEXPECTED cross-pair direct pass {a}->{b} {n}: contradicts job 4214798, read before any use")
            elif NEGATIVE_CONTROL_REASON not in r.get("reason", ""):
                problems.append(f"cross-pair direct {a}->{b} {n} failed for another reason than the negative control: {r.get('reason', '')!r}")
            else:
                tally[c][0] += 1
    fits = {}
    if not problems:
        from platforms import fit_transfer_raw  # lazy: platforms imports this module
        for prefix, pairs in (("staged", PAIRS), ("direct", sorted(IN_PAIR))):
            for pr in pairs:
                try:
                    t = fit_transfer_raw(directory / "p2p", f"measured abacus27 {prefix} {pr[0]}->{pr[1]} ({directory.name})", prefix=prefix, pairs={pr})
                except Exception as e:  # noqa: BLE001
                    problems.append(f"fit {prefix} {pr[0]}->{pr[1]} failed: {type(e).__name__}: {e}")
                    continue
                if not (math.isfinite(t.gb_per_s) and t.gb_per_s > 0 and math.isfinite(t.mj_per_gb) and t.mj_per_gb > 0 and math.isfinite(t.latency_ms) and t.latency_ms >= 0):
                    problems.append(f"fit {prefix} {pr[0]}->{pr[1]} invalid: {t}")
                    continue
                fits[(prefix, pr)] = t
    return not problems, problems, tally, fits
