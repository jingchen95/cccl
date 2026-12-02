#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Validate one operator_profiler output directory and export an independent per-(operator, frequency) table.

Integrity first; any problem is a STOP (exit 3) and nothing is exported:
- execution.txt EXECUTION_COMPLETE / profile mode, with the declared units and per-op rule;
- identity.txt: the exact call / math / layout / initializer identity (reference_ops.IDENTITY), the expected shape,
  the executor source hash and, when given, the profiler source hash and binary hash of the build receipt;
- schedule.csv equals the schedule recomputed from command.txt (points, operators, seed; splitmix64 Fisher-Yates);
- units.csv: exactly one row per scheduled unit, in order; UNSUPPORTED_FREQUENCY only for a clock absent from the
  device's supported list (and then no window); a supported request is never replaced by another clock;
- windows.csv: the exact header (units in the column names); per measured unit one warm-up, pilot windows 0..p-1 with
  op counts 1, 2, 4, ..., measured windows exactly 0..W-1 once each with the same op count as units.csv; finite positive
  times and energies; the energy counter never decreases and energy_mj = end - start; per-op values recomputed;
  SHORT_WINDOW exactly when a measured window is shorter than min_window_ms;
- clock_samples.csv: as many samples per measured window as windows.csv declares; output_samples.csv: 64 finite
  samples per measured unit, not all zero.
Export (a NEW directory; never a platform/model file): profile_table.csv with one row per (operator, expected point):
VALID / SHORT_WINDOW / UNSUPPORTED_FREQUENCY / MISSING, the median and every window's per-op time and energy, the sampled
clock fraction within +/-15 MHz of the request (reported, not a PASS), temperatures; profile_receipt.json binding the raw
file hashes, identities and the optional numerical receipt. `model_loadable` is always false: Codex's calibration step
decides whether and how a validated table is used.
  usage: parse_profile.py RAW_DIR --out NEW_DIR [--binary-sha SHA] [--source-sha SHA] [--numerical-receipt FILE]
                          [--expect-shape 2097152,16,256] [--expect-grid 480:1410:15] [--expect-unlocked]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shlex
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_ops  # noqa: E402

OPERATORS = ("spmm", "gemm", "init")
SAMPLE_COUNT = 64
CLOCK_TOLERANCE_MHZ = 15
WINDOW_HEADER = ["unit", "point", "requested_mhz", "operator", "role", "window", "ops", "event_ms", "host_ms", "energy_start_mj",
                 "energy_end_mj", "energy_mj", "per_op_ms", "per_op_mj", "temperature_start_c", "temperature_end_c",
                 "throttle_reasons_end", "clock_samples"]
UNIT_HEADER = ["unit", "point", "requested_mhz", "operator", "status", "lock_return_ms", "settle_ms", "pilot_per_op_ms",
               "ops_per_window", "detail"]
EXECUTION = {"status": "EXECUTION_COMPLETE", "exit_code": "0", "mode": "profile",
             "units": "time_ms(CUDA events),energy_mj(NVML total energy counter, whole card),clock_mhz(NVML)",
             "per_op_rule": "per_op_ms=event_ms/ops;per_op_mj=window_energy_mj/ops (whole-card energy during the window)"}
MASK = (1 << 64) - 1


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & MASK
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return state, z ^ (z >> 31)


def grid(spec):
    lo, hi, step = (int(x) for x in spec.split(":"))
    if lo < 1 or hi < lo or step < 1 or (hi - lo) % step:
        raise ValueError(f"invalid grid {spec}")
    return list(range(lo, hi + 1, step))


def declared(command):
    """(points [(label, mhz)], operators, seed, windows) from the recorded command line, with the profiler's defaults."""
    args = shlex.split(command)[1:]
    opts = {}
    flags = set()
    i = 0
    while i < len(args):
        if args[i] in ("--unlocked", "--verify-only"):
            flags.add(args[i]); i += 1
        else:
            opts[args[i]] = args[i + 1]; i += 2
    spec = opts.get("--frequencies")
    if spec is None:
        freqs = list(range(480, 1411, 15))
    elif ":" in spec:
        freqs = grid(spec)
    else:
        freqs = [int(x) for x in spec.split(",")]
    points = [(f"mhz_{f}", f) for f in freqs] + ([("unlocked", 0)] if "--unlocked" in flags else [])
    ops = opts.get("--operators", "spmm,gemm,init").split(",")
    numbers = {"seed": int(opts.get("--seed", "20261112")), "windows": int(opts.get("--windows", "3")),
               "min_window_ms": float(opts.get("--min-window-ms", "1000")), "target_ms": float(opts.get("--target-window-ms", "2500")),
               "pilot_ms": float(opts.get("--pilot-ms", "300")), "max_ops": int(opts.get("--max-ops", "1000000")),
               "warmup_ops": int(opts.get("--warmup-ops", "3"))}
    return points, ops, numbers


def schedule(points, ops, seed):
    units = [(label, mhz, op) for label, mhz in points for op in ops]
    state = seed & MASK
    for i in range(len(units), 1, -1):
        state, r = splitmix64(state)
        j = r % i
        units[i - 1], units[j] = units[j], units[i - 1]
    return units


def finite_positive(text):
    try:
        v = float(text)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0


def validate(raw, a):
    """-> (problems, parsed). parsed is None when the directory cannot be read far enough."""
    problems = []
    try:
        execution = reference_ops.key_values(raw / "execution.txt")
        identity = reference_ops.key_values(raw / "identity.txt")
        environment = reference_ops.key_values(raw / "environment.txt")
        command = (raw / "command.txt").read_text().strip()
    except (OSError, ValueError) as error:
        return [f"unreadable run metadata: {error}"], None
    problems += [f"execution {k}={execution.get(k)!r} (expected {v!r})" for k, v in EXECUTION.items() if execution.get(k) != v]
    problems += reference_ops.identity_problems(identity)
    rows, nnz, features = (int(x) for x in a.expect_shape.split(","))
    for key, want in (("rows", rows), ("nnz_per_row", nnz), ("features", features)):
        if identity.get(key) != str(want):
            problems.append(f"identity {key}={identity.get(key)!r} (expected {want})")
    if a.source_sha and identity.get("profiler_source_sha256") != a.source_sha:
        problems.append(f"profiler source {identity.get('profiler_source_sha256')} is not the build's {a.source_sha}")
    points, ops, numbers = declared(command)
    seed, n_windows, min_window = numbers["seed"], numbers["windows"], numbers["min_window_ms"]
    want_schedule = [(str(i), label, str(mhz), op) for i, (label, mhz, op) in enumerate(schedule(points, ops, seed))]
    try:
        got_schedule = [tuple(r) for r in reference_ops.read_csv(raw / "schedule.csv", False)[1:]]
        unit_rows = reference_ops.read_csv(raw / "units.csv", False)
        window_rows = reference_ops.read_csv(raw / "windows.csv", False)
        clock_rows = reference_ops.read_csv(raw / "clock_samples.csv")
        output_rows = reference_ops.read_csv(raw / "output_samples.csv")
    except OSError as error:
        return problems + [f"missing raw file: {error}"], None
    if got_schedule != want_schedule:
        problems.append("schedule.csv differs from the schedule declared by the command line and seed")
    if not unit_rows or unit_rows[0] != UNIT_HEADER:
        problems.append(f"units.csv header {unit_rows[:1]}")
    if not window_rows or window_rows[0] != WINDOW_HEADER:
        problems.append(f"windows.csv header {window_rows[:1]} (units / columns differ)")
    if problems:
        return problems, None
    supported = {int(x) for x in environment.get("supported_graphics_clocks_mhz", "").split(";") if x}
    units = [dict(zip(UNIT_HEADER, r)) for r in unit_rows[1:]]
    windows = [dict(zip(WINDOW_HEADER, r)) for r in window_rows[1:]]
    if [(u["unit"], u["point"], u["requested_mhz"], u["operator"]) for u in units] != want_schedule:
        problems.append("units.csv is not exactly one row per scheduled unit in schedule order")
    by_unit = {}
    for w in windows:
        by_unit.setdefault(w["unit"], []).append(w)
    samples_by = {}
    for c in clock_rows:
        samples_by.setdefault((c["unit"], c["role"], c["window"]), []).append(c)
    outputs_by = {}
    for o in output_rows:
        outputs_by.setdefault(o["unit"], []).append(o)
    parsed = {}
    for u in units:
        tag = f"unit {u['unit']} ({u['operator']} @ {u['point']})"
        req = int(u["requested_mhz"])
        ws = by_unit.get(u["unit"], [])
        if any((w["point"], w["requested_mhz"], w["operator"]) != (u["point"], u["requested_mhz"], u["operator"]) for w in ws):
            problems.append(f"{tag}: windows carry another point / requested clock / operator (snapping or mix-up)")
        if u["status"] == "UNSUPPORTED_FREQUENCY":
            if req == 0 or req in supported:
                problems.append(f"{tag}: reported unsupported although {req} MHz is in the supported list")
            if ws:
                problems.append(f"{tag}: unsupported unit has windows")
            parsed[u["unit"]] = {"unit": u, "status": "UNSUPPORTED_FREQUENCY"}
            continue
        if u["status"] not in ("MEASURED", "SHORT_WINDOW"):
            problems.append(f"{tag}: status {u['status']!r}"); continue
        if req and req not in supported:
            problems.append(f"{tag}: measured at a request absent from the supported list")
        for w in ws:
            nums = [w[k] for k in ("ops", "event_ms", "host_ms", "energy_start_mj", "energy_end_mj", "energy_mj", "per_op_ms", "per_op_mj")]
            try:
                values = [float(x) for x in nums]
            except ValueError:
                problems.append(f"{tag}: non-numeric window values"); break
            if not all(math.isfinite(v) for v in values):
                problems.append(f"{tag}: non-finite window values ({w['role']} {w['window']})"); break
            ops_, event, host, e0, e1, e = values[:6]
            if ops_ < 1 or ops_ != int(ops_) or event <= 0 or host <= 0 or e <= 0:
                problems.append(f"{tag}: nonpositive ops/time/energy in {w['role']} {w['window']}")
            if e1 < e0 or e != e1 - e0:
                problems.append(f"{tag}: energy counter went backwards or energy_mj != end - start ({w['role']} {w['window']})")
            if not (math.isclose(values[6], event / ops_, rel_tol=1e-9) and math.isclose(values[7], e / ops_, rel_tol=1e-9)):
                problems.append(f"{tag}: per-op values are not window / ops ({w['role']} {w['window']})")
        warm = [w for w in ws if w["role"] == "warmup"]
        pilot = [w for w in ws if w["role"] == "pilot"]
        meas = [w for w in ws if w["role"] == "measured"]
        if len(warm) != 1 or warm[0]["window"] != "0" or warm[0]["ops"] != str(numbers["warmup_ops"]) or len(ws) != len(warm) + len(pilot) + len(meas):
            problems.append(f"{tag}: warm-up / role records malformed")
        if not pilot or [w["window"] for w in pilot] != [str(i) for i in range(len(pilot))] \
                or [w["ops"] for w in pilot] != [str(min(numbers["max_ops"], 2 ** i)) for i in range(len(pilot))]:
            problems.append(f"{tag}: pilot windows are not 0..p-1 with 1, 2, 4, ... ops")
            continue
        last = pilot[-1]
        if any(float(w["event_ms"]) >= numbers["pilot_ms"] for w in pilot[:-1]) or \
                not (float(last["event_ms"]) >= numbers["pilot_ms"] or int(last["ops"]) >= numbers["max_ops"]):
            problems.append(f"{tag}: pilot did not stop at the first window reaching pilot_ms")
        per_op = float(last["event_ms"]) / int(last["ops"])
        if u["ops_per_window"] != str(min(numbers["max_ops"], max(1, math.ceil(numbers["target_ms"] / per_op)))):
            problems.append(f"{tag}: ops_per_window {u['ops_per_window']} is not fixed from the pilot (ceil(target / pilot per-op time))")
        if [w["window"] for w in meas] != [str(i) for i in range(n_windows)]:
            problems.append(f"{tag}: measured windows {[w['window'] for w in meas]} are not exactly 0..{n_windows - 1} once each")
            continue
        if {w["ops"] for w in meas} != {u["ops_per_window"]}:
            problems.append(f"{tag}: measured windows do not all use the unit's fixed op count {u['ops_per_window']}")
            continue
        short = any(float(w["event_ms"]) < min_window for w in meas)
        if short != (u["status"] == "SHORT_WINDOW"):
            problems.append(f"{tag}: status {u['status']} inconsistent with window lengths (min {min_window} ms)")
        for w in meas:
            got = len(samples_by.get((u["unit"], "measured", w["window"]), []))
            if got != int(w["clock_samples"]):
                problems.append(f"{tag}: window {w['window']} declares {w['clock_samples']} clock samples, {got} recorded")
        out = outputs_by.get(u["unit"], [])
        try:
            vals = [float(o["value"]) for o in out]
        except ValueError:
            vals = []
        if len(out) != SAMPLE_COUNT or not all(math.isfinite(v) for v in vals) or not any(vals) or any(o["operator"] != u["operator"] for o in out):
            problems.append(f"{tag}: output samples missing, non-finite or all zero")
        parsed[u["unit"]] = {"unit": u, "status": "VALID" if u["status"] == "MEASURED" else "SHORT_WINDOW", "measured": meas,
                             "samples": [s for w in meas for s in samples_by.get((u["unit"], "measured", w["window"]), [])]}
    return problems, {"identity": identity, "environment": environment, "execution": execution, "points": points, "ops": ops,
                      "units": parsed, "numbers": numbers}


def export(raw, parsed, a):
    expected_points = [(f"mhz_{f}", f) for f in grid(a.expect_grid)] + ([("unlocked", 0)] if a.expect_unlocked else [])
    by_key = {(v["unit"]["operator"], v["unit"]["point"]): v for v in parsed["units"].values()}
    rows, coverage = [], {}
    for op in OPERATORS:
        for label, mhz in expected_points:
            v = by_key.get((op, label))
            row = {"operator": op, "point": label, "requested_mhz": mhz, "status": "MISSING" if v is None else v["status"]}
            if v and v["status"] in ("VALID", "SHORT_WINDOW"):
                meas = v["measured"]
                per_ms = [float(w["per_op_ms"]) for w in meas]
                per_mj = [float(w["per_op_mj"]) for w in meas]
                clocks = [int(s["graphics_mhz"]) for s in v["samples"]]
                row.update(ops_per_window=meas[0]["ops"], windows=len(meas), median_per_op_ms=st.median(per_ms), median_per_op_mj=st.median(per_mj),
                           window_per_op_ms=";".join(f"{x:.9g}" for x in per_ms), window_per_op_mj=";".join(f"{x:.9g}" for x in per_mj),
                           window_event_ms=";".join(w["event_ms"] for w in meas), clock_samples=len(clocks),
                           sampled_mhz_median=st.median(clocks) if clocks else "",
                           sampled_mhz_min=min(clocks) if clocks else "", sampled_mhz_max=max(clocks) if clocks else "",
                           fraction_within_15mhz=(sum(abs(c - mhz) <= CLOCK_TOLERANCE_MHZ for c in clocks) / len(clocks)) if clocks and mhz else "",
                           temperature_c_range=f"{min(int(w['temperature_start_c']) for w in meas)}-{max(int(w['temperature_end_c']) for w in meas)}")
            rows.append(row)
            coverage[row["status"]] = coverage.get(row["status"], 0) + 1
    expected_labels = {label for label, _ in expected_points}
    extra = sorted(k for k in by_key if k[1] not in expected_labels)
    a.out.mkdir(parents=True)
    fields = ["operator", "point", "requested_mhz", "status", "ops_per_window", "windows", "median_per_op_ms", "median_per_op_mj",
              "window_per_op_ms", "window_per_op_mj", "window_event_ms", "clock_samples", "sampled_mhz_median", "sampled_mhz_min",
              "sampled_mhz_max", "fraction_within_15mhz", "temperature_c_range"]
    with open(a.out / "profile_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    numerical = None
    if a.numerical_receipt:
        doc = json.loads(Path(a.numerical_receipt).read_text())
        numerical = {"path": str(a.numerical_receipt), "sha256": sha(a.numerical_receipt), "status": doc.get("status"),
                     "profiler_source_sha256": doc.get("profiler_source_sha256")}
    receipt = {"status": "PARSED_RAW_PROFILE_NOT_A_MODEL_INPUT", "model_loadable": False,
               "coverage_complete": coverage.get("VALID", 0) == len(rows), "coverage": coverage, "extra_measured_points": [list(e) for e in extra],
               "raw_directory": str(raw), "raw_files_sha256": {f.name: sha(f) for f in sorted(raw.iterdir()) if f.is_file()},
               "identity": parsed["identity"], "binary_sha256": a.binary_sha, "source_sha256": a.source_sha,
               "environment": parsed["environment"], "schedule_seed": parsed["numbers"]["seed"], "window_parameters": parsed["numbers"], "expected_grid": a.expect_grid, "expected_unlocked": a.expect_unlocked,
               "numerical_receipt": numerical,
               "per_op_rule": EXECUTION["per_op_rule"],
               "clock_reading": "fraction of in-window samples within +/-15 MHz of the request; reported, not a frequency-attainment PASS",
               "parser_sha256": sha(__file__), "reference_ops_sha256": sha(reference_ops.__file__),
               "table_sha256": sha(a.out / "profile_table.csv")}
    (a.out / "profile_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--binary-sha", default=None)
    ap.add_argument("--source-sha", default=None)
    ap.add_argument("--numerical-receipt", type=Path, default=None)
    ap.add_argument("--expect-shape", default="2097152,16,256")
    ap.add_argument("--expect-grid", default="480:1410:15")
    ap.add_argument("--expect-unlocked", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"STOP: {a.out} exists (exports are never overwritten)")
    problems, parsed = validate(a.raw, a)
    if problems:
        print("\n".join(f"   {x}" for x in problems[:60]))
        print(f"STOP: raw profile rejected -- {len(problems)} problems; nothing exported")
        return 3
    receipt = export(a.raw, parsed, a)
    print(f"exported {a.out / 'profile_table.csv'}: coverage {receipt['coverage']}, complete={receipt['coverage_complete']}, model_loadable=false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
