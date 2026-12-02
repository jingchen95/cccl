#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Auxiliary-cost observations read from validated phase-boundary driver runs; never a calibration or freeze.

The coordinator supplies a hash-bound request: the evidence validator, the approved driver identity and, per run, the
wrapper directory with its expected document and stored VALID_RUN_EVIDENCE receipt. Every run is revalidated through
validate_run (including its independent tiny gate) and must reproduce the stored receipt exactly. Only then are the
driver's own task_trace / trace_origins / switches / clock_samples records read, from the same bytes whose hashes the
recomputed receipt lists.

Extracted: per-GPU shared_pull GPU-event spans; per-GPU NVML request/return durations per transition; the first in-load
clock query after return that matches the target within 15 MHz (an upper bound on effective time, never a proof of
instant or sustained application). Not derivable from these files and reported as MISSING_EVIDENCE: component energies,
incremental dispatch and idle power. The status is never CALIBRATED_COMPONENTS or FROZEN; formal_result is always false.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import statistics


SCHEMA_VERSION = 1
MATCH_MHZ = 15
STAGES = ("calibration", "diagnostic")
REQUEST_KEYS = {"schema_version", "kind", "synthetic", "validator", "approved_runtime", "runs"}
RUN_KEYS = {"label", "wrapper_dir", "expected", "receipt"}
SHAPE_KEYS = ("propagation_steps", "dense_steps", "rows", "nnz_per_row", "features", "batches", "gpus", "slots_per_gpu")
APPROVED_STATUS = {False: "APPROVED_COMPILE_IDENTITY_NOT_GPU_VALIDATED", True: "SYNTHETIC_APPROVED_COMPILE_IDENTITY"}
OUTPUT_STATUS = {False: "AUXILIARY_OBSERVATIONS_PARTIAL", True: "SYNTHETIC_AUXILIARY_OBSERVATIONS"}
PULL_IDENTITY = ("-1", "shared_pull", "-1", "-1", "-1")
PULL_SCOPE = ("GPU event span on the pulling GPU's own stream, from the event before its peer copies to the event after "
              "them. Excludes host submission and any token wait before the start event. Collected with trace events "
              "enabled; contention with concurrent GPU0 work is not separated. Time only; no energy.")
SWITCH_SCOPE = ("Host steady-clock duration of the synchronous NVML locked-clock request inside the drain host task "
                "(switches.csv cost_ms). Same host clock as clock_samples.csv. Time only; no energy.")
EFFECTIVE_SCOPE = ("First in-window clock query of the same GPU that starts at or after the request return, ends before "
                   "the next request on that GPU, and reads the target within 15 MHz. lag_upper_bound_ms = its query end "
                   "minus the return. An upper bound on when the clock was observed; neither instant application nor "
                   "residency for the rest of the phase is implied.")
INTERPRETATION = "first_matching_sample_is_an_upper_bound_not_instant_application"
NOT_DERIVABLE = {
    "shared_pull_energy": "NVML gives one whole-card counter per GPU per replay; the trace has no component energy counter, "
                          "so replay energy cannot be assigned to an individual pull.",
    "drain_switch_energy": "Same: no per-request energy counter; whole-replay energy cannot be assigned to a switch.",
    "incremental_dispatch": "Replay time minus traced kernel spans mixes host submission, token waits, drain callbacks, "
                            "NVML calls and concurrency; it is not an incremental dispatch measurement above the "
                            "profiler loop. Per-GPU gaps are reported only as GAPS_NOT_DISPATCH diagnostics.",
    "idle_power": "The driver has no idle window; no idle observation exists in these files.",
    "legacy_substitution": "Old whole-driver control costs (9.1 ms / 544 mJ) and energy_scale are never read or substituted.",
}


class AuxiliaryStop(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuxiliaryStop(message)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return sha_bytes(Path(path).read_bytes())


def full_sha(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None, f"{label}: full lowercase SHA256 required")
    return value


def load_json_bytes(data, label):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"{label}: duplicate JSON key {key}")
            result[key] = value
        return result
    return json.loads(data.decode(), object_pairs_hook=unique)


def bound(reference, base, label):
    """{path, sha256} -> (resolved path, bytes); relative paths resolve from base."""
    require(isinstance(reference, dict) and set(reference) == {"path", "sha256"}, f"{label}: exact {{path, sha256}} binding required")
    digest = full_sha(reference["sha256"], label)
    path = Path(reference["path"])
    path = (path if path.is_absolute() else base / path).resolve()
    require(path.is_file(), f"{label}: bound file missing")
    data = path.read_bytes()
    require(sha_bytes(data) == digest, f"{label}: bound file hash differs")
    return path, data


def finite(value, label, nonnegative=False):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise AuxiliaryStop(f"{label}: number required") from None
    require(math.isfinite(result), f"{label}: nonfinite value")
    require(not nonnegative or result >= 0, f"{label}: negative value")
    return result


def integer(value, label, minimum=None):
    require(isinstance(value, str) and re.fullmatch(r"-?[0-9]+", value) is not None, f"{label}: integer required")
    result = int(value)
    require(minimum is None or result >= minimum, f"{label}: below {minimum}")
    return result


def rows_of(data, header, name):
    reader = csv.DictReader(io.StringIO(data.decode(), newline=""))
    require(tuple(reader.fieldnames or ()) == tuple(header), f"{name}: exact CSV header required")
    rows = list(reader)
    require(all(None not in row and None not in row.values() for row in rows), f"{name}: malformed row")
    return rows


def iteration_of(row, config, name):
    iteration = integer(row["iteration"], f"{name}.iteration", 0)
    require(iteration < config["warmup"] + config["repeats"], f"{name}: iteration outside the run")
    require(row["warmup"] == str(int(iteration < config["warmup"])), f"{name}: warm-up flag differs from iteration")
    return iteration


def same_domain(left_gpu, right_gpu, what):
    """Event timestamps and origin brackets are only combined within one GPU's own domain."""
    require(left_gpu == right_gpu, f"{what}: cross-GPU clock combination refused")


def median_or_none(values):
    return statistics.median(values) if values else None


def shape_key(config):
    return "/".join(f"{key}={config[key]}" for key in SHAPE_KEYS)


def load_validator(reference, base):
    path, _ = bound(reference, base, "validator")
    spec = importlib.util.spec_from_file_location("_bound_boundary_evidence", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(sha(path) == reference["sha256"], "validator: changed while loading")
    for name in ("validate_run", "read_plan", "HEADERS"):
        require(hasattr(module, name), f"validator: {name} missing")
    return module


def approved_identity(reference, base, synthetic):
    _, data = bound(reference, base, "approved_runtime")
    document = load_json_bytes(data, "approved_runtime")
    require(document.get("schema_version") == 1 and document.get("kind") == "boundary_approved_runtime",
            "approved_runtime: schema/kind differs")
    require(document.get("status") == APPROVED_STATUS[synthetic], "approved_runtime: status/synthetic scope differs")
    return {"source_sha256": full_sha(document.get("source_sha256"), "approved source"),
            "binary_sha256": full_sha(document.get("binary_sha256"), "approved binary")}


def normalized(document):
    return json.loads(json.dumps(document, sort_keys=True))


def validated_run(validator, run, base, approved, synthetic):
    """Revalidate one wrapper and read its records from hash-checked bytes."""
    require(isinstance(run, dict) and set(run) == RUN_KEYS, "run: exact keys label/wrapper_dir/expected/receipt required")
    label = run["label"]
    require(isinstance(label, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", label) is not None, "run: label malformed")
    expected_path, expected_bytes = bound(run["expected"], base, f"{label}: expected")
    receipt_path, receipt_bytes = bound(run["receipt"], base, f"{label}: receipt")
    expected = load_json_bytes(expected_bytes, f"{label}: expected")
    stored = load_json_bytes(receipt_bytes, f"{label}: receipt")
    require(isinstance(stored, dict) and stored.get("status") == "VALID_RUN_EVIDENCE" and stored.get("formal_result") is False,
            f"{label}: stored receipt is not VALID_RUN_EVIDENCE")
    require(isinstance(expected, dict) and expected.get("stage") in STAGES, f"{label}: only calibration/diagnostic stages are read")
    require(expected.get("synthetic", False) is synthetic, f"{label}: synthetic scope differs from request")
    require(expected.get("source_sha256") == approved["source_sha256"] and expected.get("binary_sha256") == approved["binary_sha256"],
            f"{label}: driver identity differs from the approved runtime")
    require(expected.get("tiny_gate") is not None, f"{label}: independent tiny gate required")
    wrapper = Path(run["wrapper_dir"])
    wrapper = (wrapper if wrapper.is_absolute() else base / wrapper).resolve()
    recomputed = validator.validate_run(wrapper, expected)
    require(recomputed.get("status") == "VALID_RUN_EVIDENCE", f"{label}: revalidation failed {recomputed.get('errors')}")
    require(recomputed.get("formal_result") is False and recomputed.get("synthetic") is synthetic, f"{label}: revalidated scope differs")
    require((recomputed.get("tiny_gate") or {}).get("status") == "VALID_TINY_REFERENCE_GATE", f"{label}: tiny gate not revalidated")
    require(normalized(recomputed) == stored, f"{label}: stored receipt differs from recomputation")
    config = recomputed["configuration"]
    application = Path(expected.get("application_dir", wrapper / "application")).resolve()
    evidence = recomputed["evidence_sha256"]
    snapshot, data = {}, {}
    for name in ("raw_runs.csv", "switches.csv", "task_trace.csv", "trace_origins.csv", "clock_samples.csv"):
        path = application / name
        content = path.read_bytes()
        require(evidence.get(str(path)) == sha_bytes(content), f"{label}: {name} differs from the revalidated bytes")
        snapshot[str(path)] = sha_bytes(content)
        data[name] = rows_of(content, validator.HEADERS[name], name)
    plan_path = Path(expected["plan_path"]).resolve()
    tasks, pattern, structure = validator.read_plan(plan_path, config)
    require(sha(plan_path) == expected["plan_sha256"] and structure == recomputed["structure_sha256"], f"{label}: plan changed")
    snapshot[str(plan_path)] = expected["plan_sha256"]
    return {
        "label": label, "config": config, "tasks": tasks, "pattern": pattern, "data": data,
        "inputs": {"label": label, "stage": expected["stage"], "wrapper_dir": str(wrapper),
                   "expected": {"path": str(expected_path), "sha256": sha_bytes(expected_bytes)},
                   "receipt": {"path": str(receipt_path), "sha256": sha_bytes(receipt_bytes)},
                   "tiny_gate_reference_sha256": recomputed["tiny_gate"]["reference_sha256"],
                   "tiny_gate_receipt_sha256": recomputed["tiny_gate"]["receipt_sha256"],
                   "structure_sha256": recomputed["structure_sha256"], "configuration": config,
                   "revalidated_evidence_sha256": evidence, "read_files_sha256": snapshot},
    }


def window_times(rows, config):
    result = {}
    for row in rows:
        iteration = iteration_of(row, config, "raw_runs.csv")
        require(iteration not in result, "raw_runs.csv: duplicate iteration")
        result[iteration] = finite(row["time_ms"], "raw time", nonnegative=True)
        require(result[iteration] > 0, "raw time: positive value required")
    require(set(result) == set(range(config["warmup"] + config["repeats"])), "raw_runs.csv: missing iteration")
    return result


def origins_of(rows, config):
    result = {}
    for row in rows:
        iteration = iteration_of(row, config, "trace_origins.csv")
        gpu = integer(row["gpu"], "origin GPU", 0)
        require(gpu < config["gpus"] and (iteration, gpu) not in result, "trace_origins.csv: foreign/duplicate origin")
        begin, end = finite(row["host_begin_ms"], "origin begin"), finite(row["host_end_ms"], "origin end")
        require(begin <= end <= 0, "trace_origins.csv: inverted or post-window origin bracket")
        result[iteration, gpu] = (begin, end)
    wanted = {(i, g) for i in range(config["warmup"] + config["repeats"]) for g in range(config["gpus"])}
    require(set(result) == wanted, "trace_origins.csv: missing GPU/iteration origin")
    return result


def spans_of(rows, config):
    """{(iteration, gpu): {(task_id, kind, batch, step, region): (start, end)}} in each GPU's own event domain."""
    result = {}
    for row in rows:
        iteration = iteration_of(row, config, "task_trace.csv")
        gpu = integer(row["gpu"], "trace GPU", 0)
        require(gpu < config["gpus"] and row["lane"] == "0", "task_trace.csv: foreign GPU/lane")
        identity = (row["task_id"], row["kind"], row["batch"], row["step"], row["region_id"])
        if identity[1] == "shared_pull":
            require(identity == PULL_IDENTITY, "task_trace.csv: shared_pull with a task/batch/step/region identity")
        start, end = finite(row["start_ms"], "trace start", True), finite(row["end_ms"], "trace end", True)
        require(end >= start, "task_trace.csv: inverted span")
        group = result.setdefault((iteration, gpu), {})
        require(identity not in group, f"task_trace.csv: duplicate span {identity} i{iteration}/g{gpu}")
        group[identity] = (start, end)
    return result


def first_clocks(tasks):
    result = {}
    for task in tasks:
        result.setdefault(task["gpu"], task["frequency_mhz"])
    return result


def pull_bytes(config, gpu):
    if gpu == 0:
        return 0
    rows, nnz, features = config["rows"], config["nnz_per_row"], config["features"]
    return (rows + 1) * 4 + rows * nnz * 4 + rows * nnz * 4 + features * features * 4


def extract_pulls(run):
    config = run["config"]
    if not config["trace"]:
        return {"status": "MISSING_EVIDENCE", "reason": "run has no task trace", "records": []}
    spans = spans_of(run["data"]["task_trace.csv"], config)
    origins = origins_of(run["data"]["trace_origins.csv"], config)
    clocks = first_clocks(run["tasks"])
    records = []
    for iteration in range(config["warmup"] + config["repeats"]):
        for gpu in range(config["gpus"]):
            span = spans.get((iteration, gpu), {}).get(PULL_IDENTITY)
            require(span is not None, f"task_trace.csv: shared_pull missing i{iteration}/g{gpu}")
            begin, end = origins[iteration, gpu]
            records.append({
                "run": run["label"], "iteration": iteration, "warmup": iteration < config["warmup"], "gpu": gpu,
                "source": "peer_copy_from_gpu0" if gpu else "gpu0_home_no_copy", "copy_bytes": pull_bytes(config, gpu),
                "requested_mhz_during_pull": clocks[gpu], "duration_ms": span[1] - span[0],
                "window_start_bracket_ms": [span[0] + begin, span[0] + end],
                "window_end_bracket_ms": [span[1] + begin, span[1] + end], "origin_uncertainty_ms": end - begin})
    return {"status": "OBSERVED_GPU_EVENT_SPAN", "records": records}


def occupancy(run):
    """Per-GPU traced span sum/union/gaps in that GPU's own domain; gaps are not dispatch."""
    config = run["config"]
    if not config["trace"]:
        return []
    spans = spans_of(run["data"]["task_trace.csv"], config)
    result = []
    for (iteration, gpu), group in sorted(spans.items()):
        ordered = sorted(group.values())
        union, cursor = 0.0, None
        for start, end in ordered:
            if cursor is None or start >= cursor:
                union += end - start
                cursor = end
            elif end > cursor:
                union += end - cursor
                cursor = end
        result.append({"run": run["label"], "iteration": iteration, "warmup": iteration < config["warmup"], "gpu": gpu,
                       "spans": len(ordered), "span_sum_ms": sum(end - start for start, end in ordered),
                       "span_union_ms": union, "first_start_to_last_end_ms": max(e for _, e in ordered) - ordered[0][0],
                       "gaps_ms": max(e for _, e in ordered) - ordered[0][0] - union, "label": "GAPS_NOT_DISPATCH"})
    return result


def switches_of(run):
    config = run["config"]
    collected = {}
    for row in run["data"]["switches.csv"]:
        iteration = iteration_of(row, config, "switches.csv")
        gpu = integer(row["gpu"], "switch GPU", 0)
        require(gpu < config["gpus"], "switches.csv: foreign GPU")
        start, end = finite(row["start_ms"], "switch start", True), finite(row["end_ms"], "switch end", True)
        cost = finite(row["cost_ms"], "switch cost", True)
        require(end >= start and cost > 0, "switches.csv: inverted or nonpositive request interval")
        identity = (gpu, integer(row["task_id"], "switch task", 0), integer(row["from_mhz"], "switch from", 0),
                    integer(row["to_mhz"], "switch to", 0))
        collected.setdefault((iteration, gpu), []).append(
            {"identity": identity, "start_ms": start, "end_ms": end, "cost_ms": cost,
             "observed_at_return_mhz": integer(row["observed_mhz"], "switch observed", 0)})
    for iteration in range(config["warmup"] + config["repeats"]):
        for gpu in range(config["gpus"]):
            wanted = [item for item in run["pattern"] if item[0] == gpu]
            actual = [item["identity"] for item in collected.get((iteration, gpu), [])]
            require(actual == wanted, f"switches.csv: missing/duplicate/wrong-task switch i{iteration}/g{gpu}")
    require(set(collected) <= {(i, g) for i in range(config["warmup"] + config["repeats"]) for g in range(config["gpus"])},
            "switches.csv: foreign iteration/GPU")
    return collected


def samples_of(run):
    config = run["config"]
    result = {}
    for row in run["data"]["clock_samples.csv"]:
        iteration = iteration_of(row, config, "clock_samples.csv")
        gpu = integer(row["gpu"], "sample GPU", 0)
        require(gpu < config["gpus"], "clock_samples.csv: foreign GPU")
        start, end = finite(row["start_ms"], "sample start", True), finite(row["end_ms"], "sample end", True)
        require(end >= start, "clock_samples.csv: inverted query bracket")
        group = result.setdefault((iteration, gpu), [])
        require(not group or (start > group[-1]["start_ms"] and start >= group[-1]["end_ms"]), "clock_samples.csv: nonmonotonic query")
        group.append({"gpu": gpu, "start_ms": start, "end_ms": end, "observed_mhz": integer(row["observed_mhz"], "sample MHz", 0)})
    return result


def quantum(value):
    """Spacing of a value printed with the driver's default six significant digits (switches.csv has no setprecision)."""
    return 0.0 if value == 0 else 10.0 ** (math.floor(math.log10(abs(value))) - 5)


def direction_of(source, target):
    if source and target:
        return "up" if target > source else "down"
    return "unlocked_transition"


def effective(call, gpu, samples, next_start, window_end):
    """First post-return matching query on this GPU before its next request; None means not observed."""
    target = call["identity"][3]
    own = []
    for sample in samples:
        same_domain(sample["gpu"], gpu, "effective-clock search")
        own.append(sample)
    during = [s for s in own if s["start_ms"] < call["end_ms"] and s["end_ms"] > call["start_ms"]]
    eligible = [s for s in own if s["start_ms"] >= call["end_ms"] and s["end_ms"] <= window_end
                and (next_start is None or s["end_ms"] <= next_start)]
    result = {"samples_during_request": [[s["start_ms"], s["end_ms"], s["observed_mhz"]] for s in during],
              "eligible_post_return_samples": len(eligible)}
    if not target:
        return dict(result, status="NOT_APPLICABLE_UNLOCKED_TARGET", lag_upper_bound_ms=None)
    index = next((i for i, s in enumerate(eligible) if abs(s["observed_mhz"] - target) <= MATCH_MHZ), None)
    if index is None:
        reason = "no eligible post-return in-window sample" if not eligible else f"no eligible sample within {MATCH_MHZ} MHz"
        return dict(result, status="NOT_OBSERVED", lag_upper_bound_ms=None, reason=reason)
    match = eligible[index]
    before = eligible[:index]
    return dict(result, status="FIRST_MATCH_OBSERVED", lag_upper_bound_ms=match["end_ms"] - call["end_ms"],
                first_match_query_ms=[match["start_ms"], match["end_ms"]], first_match_observed_mhz=match["observed_mhz"],
                nonmatching_before_match=len(before),
                last_nonmatching_query_ms=[before[-1]["start_ms"], before[-1]["end_ms"]] if before else None,
                nonmatching_after_match_before_next_request=sum(abs(s["observed_mhz"] - target) > MATCH_MHZ for s in eligible[index + 1:]))


def drain_brackets(run, gpu, call, spans, origin):
    """Predecessor-end and successor-start brackets in host time, from this GPU's own origin only."""
    tasks = [task for task in run["tasks"] if task["gpu"] == gpu]
    index = next(i for i, task in enumerate(tasks) if task["task_id"] == call["identity"][1])
    task, previous = tasks[index], tasks[index - 1]
    successor = ("-1", "init", str(task["batch"]), "-1", "-1") if task["step"] == 0 else (
        str(task["task_id"]), task["kind"], str(task["batch"]), str(task["step"]), str(task["region_id"]))
    predecessor = (str(previous["task_id"]), previous["kind"], str(previous["batch"]), str(previous["step"]), str(previous["region_id"]))
    require(predecessor in spans and successor in spans, "task_trace.csv: switch neighbour span missing")
    begin, end = origin
    return {"predecessor_end_to_request_start_ms": [call["start_ms"] - (spans[predecessor][1] + end),
                                                    call["start_ms"] - (spans[predecessor][1] + begin)],
            "return_to_successor_start_ms": [spans[successor][0] + begin - call["end_ms"], spans[successor][0] + end - call["end_ms"]],
            "scope": "host bracket through this GPU's own trace origin; includes callback scheduling; not dispatch"}


def extract_switches(run, window):
    config = run["config"]
    if not config["allow_clocks"]:
        return {"status": "MISSING_EVIDENCE", "reason": "run has clock control disabled", "records": []}
    calls = switches_of(run)
    samples = samples_of(run)
    spans = spans_of(run["data"]["task_trace.csv"], config) if config["trace"] else None
    origins = origins_of(run["data"]["trace_origins.csv"], config) if config["trace"] else None
    records = []
    for (iteration, gpu), items in sorted(calls.items()):
        own = samples.get((iteration, gpu), [])
        for position, call in enumerate(items):
            next_start = items[position + 1]["start_ms"] if position + 1 < len(items) else None
            _, task_id, source, target = call["identity"]
            record = {"run": run["label"], "iteration": iteration, "warmup": iteration < config["warmup"], "gpu": gpu,
                      "task_id": task_id, "from_mhz": source, "to_mhz": target, "direction": direction_of(source, target),
                      "request_start_ms": call["start_ms"], "return_ms": call["end_ms"], "request_return_ms": call["cost_ms"],
                      "observed_at_return_mhz_diagnostic": call["observed_at_return_mhz"],
                      "timestamp_quantum_ms": max(quantum(call["start_ms"]), quantum(call["end_ms"])),
                      "effective": effective(call, gpu, own, next_start, window[iteration])}
            if spans is not None:
                record["drain_brackets"] = drain_brackets(run, gpu, call, spans[iteration, gpu], origins[iteration, gpu])
            records.append(record)
    after = []
    for (iteration, gpu), group in sorted(samples.items()):
        late = [s for s in group if s["end_ms"] > window[iteration]]
        if late:
            after.append({"run": run["label"], "iteration": iteration, "gpu": gpu,
                          "queries": [[s["start_ms"], s["end_ms"], s["observed_mhz"]] for s in late]})
    return {"status": "OBSERVED_HOST_REQUEST_RETURN" if records else "NO_SWITCH_IN_PLAN", "records": records,
            "samples_after_window_end": after}


def pull_groups(records, configs):
    groups = {}
    for record in records:
        key = (shape_key(configs[record["run"]]), record["gpu"], record["requested_mhz_during_pull"], record["source"])
        groups.setdefault(key, []).append(record)
    result = []
    for (shape, gpu, mhz, source), items in sorted(groups.items()):
        measured = [item["duration_ms"] for item in items if not item["warmup"]]
        result.append({"shape": shape, "gpu": gpu, "requested_mhz_during_pull": mhz, "source": source,
                       "measured_values_ms": measured, "median_ms": median_or_none(measured), "measured_count": len(measured),
                       "warmup_values_excluded_ms": [item["duration_ms"] for item in items if item["warmup"]],
                       "runs": sorted({item["run"] for item in items}), "scope": PULL_SCOPE})
    return result


def lag_summary(records):
    observed = [r["effective"]["lag_upper_bound_ms"] for r in records if r["effective"]["status"] == "FIRST_MATCH_OBSERVED"]
    missing = sum(r["effective"]["status"] == "NOT_OBSERVED" for r in records)
    status = ("NOT_APPLICABLE_UNLOCKED_TARGET" if records and all(r["effective"]["status"] == "NOT_APPLICABLE_UNLOCKED_TARGET" for r in records)
              else "MISSING_EVIDENCE" if not observed else "PARTIAL_NOT_OBSERVED" if missing else "FIRST_MATCH_UPPER_BOUND")
    return {"lag_status": status, "lag_upper_bound_median_ms": median_or_none(observed) if status == "FIRST_MATCH_UPPER_BOUND" else None,
            "observed_only_lag_median_ms_diagnostic": median_or_none(observed), "observed_count": len(observed), "not_observed_count": missing}


def switch_groups(records, configs):
    exact, direction = {}, {}
    for record in records:
        if record["warmup"]:
            continue
        shape = shape_key(configs[record["run"]])
        exact.setdefault((shape, record["gpu"], record["direction"], record["from_mhz"], record["to_mhz"]), []).append(record)
        direction.setdefault((shape, record["gpu"], record["direction"]), []).append(record)
    by_pair = [dict({"shape": s, "gpu": g, "direction": d, "from_mhz": f, "to_mhz": t, "measured_count": len(items),
                     "request_return_median_ms": statistics.median(i["request_return_ms"] for i in items),
                     "runs": sorted({i["run"] for i in items})}, **lag_summary(items))
               for (s, g, d, f, t), items in sorted(exact.items())]
    by_direction = [dict({"shape": s, "gpu": g, "direction": d, "measured_count": len(items),
                          "pairs_pooled": sorted({(i["from_mhz"], i["to_mhz"]) for i in items}),
                          "request_return_median_ms": statistics.median(i["request_return_ms"] for i in items),
                          "pooling_scope": "pooled over the listed transitions of one shape; transfer to other pairs is an assumption"},
                         **lag_summary(items))
                    for (s, g, d), items in sorted(direction.items())]
    return by_pair, by_direction


def direction_coverage(by_direction, configs):
    missing = []
    for shape in sorted({shape_key(config) for config in configs.values()}):
        gpus = next(config["gpus"] for config in configs.values() if shape_key(config) == shape)
        for gpu in range(gpus):
            for direction in ("up", "down"):
                group = next((g for g in by_direction if (g["shape"], g["gpu"], g["direction"]) == (shape, gpu, direction)), None)
                if group is None or group["lag_status"] != "FIRST_MATCH_UPPER_BOUND":
                    missing.append({"shape": shape, "gpu": gpu, "direction": direction,
                                    "status": "MISSING_EVIDENCE" if group is None else group["lag_status"]})
    return missing


def read_auxiliary(request_path, request_sha256):
    """Return the observation document or raise AuxiliaryStop."""
    request_path = Path(request_path).resolve()
    _, request_bytes = bound({"path": str(request_path), "sha256": request_sha256}, request_path.parent, "request")
    request = load_json_bytes(request_bytes, "request")
    require(isinstance(request, dict) and set(request) == REQUEST_KEYS, "request: exact keys required")
    require(request["schema_version"] == SCHEMA_VERSION and request["kind"] == "boundary_auxiliary_request", "request: schema/kind differs")
    synthetic = request["synthetic"]
    require(type(synthetic) is bool, "request: synthetic must be a bool")
    base = request_path.parent
    validator = load_validator(request["validator"], base)
    approved = approved_identity(request["approved_runtime"], base, synthetic)
    require(isinstance(request["runs"], list) and request["runs"], "request: nonempty runs required")
    runs = [validated_run(validator, run, base, approved, synthetic) for run in request["runs"]]
    require(len({run["label"] for run in runs}) == len(runs), "request: duplicate run label")
    configs = {run["label"]: run["config"] for run in runs}
    pulls, switches, after, occupied, pull_status = [], [], [], [], {}
    replay_energy = []
    for run in runs:
        window = window_times(run["data"]["raw_runs.csv"], run["config"])
        pulled = extract_pulls(run)
        pull_status[run["label"]] = pulled["status"]
        pulls += pulled["records"]
        switched = extract_switches(run, window)
        switches += switched["records"]
        after += switched.get("samples_after_window_end", [])
        occupied += occupancy(run)
        for row in run["data"]["raw_runs.csv"]:
            replay_energy.append({"run": run["label"], "iteration": int(row["iteration"]), "warmup": row["warmup"] == "1",
                                  "time_ms": float(row["time_ms"]), "per_gpu_energy_mj": row["per_gpu_energy_mj"]})
    by_pair, by_direction = switch_groups(switches, configs)
    missing_directions = direction_coverage(by_direction, configs)
    missing = {key: {"status": "MISSING_EVIDENCE", "reason": reason} for key, reason in NOT_DERIVABLE.items()}
    missing["legacy_substitution"]["status"] = "REFUSED"
    return {
        "schema_version": SCHEMA_VERSION, "kind": "boundary_auxiliary_observations", "status": OUTPUT_STATUS[synthetic],
        "synthetic": synthetic, "formal_result": False, "calibrated_components": False, "frozen": False, "model_loadable": False,
        "approved_driver_identity": approved,
        "components": {
            "shared_pull": {"time": "OBSERVED_GPU_EVENT_SPAN" if pulls else "MISSING_EVIDENCE", "energy": "MISSING_EVIDENCE"},
            "drain_request": {"time": "OBSERVED_HOST_REQUEST_RETURN" if switches else "MISSING_EVIDENCE", "energy": "MISSING_EVIDENCE"},
            "effective_clock": {"lag": "FIRST_MATCH_UPPER_BOUND" if switches and not missing_directions else
                                "PARTIAL_OR_MISSING" if switches else "MISSING_EVIDENCE",
                                "missing_or_partial_gpu_directions": missing_directions, "interpretation": INTERPRETATION},
            "dispatch": {"time": "MISSING_EVIDENCE", "energy": "MISSING_EVIDENCE"},
            "idle": {"power": "MISSING_EVIDENCE"},
        },
        "shared_pull": {"scope": PULL_SCOPE, "per_run_status": pull_status, "records": pulls,
                        "groups": pull_groups(pulls, configs),
                        "rules": "per GPU only; no cross-GPU event subtraction; per-GPU durations are never summed into a makespan"},
        "switches": {"scope": SWITCH_SCOPE, "effective_scope": EFFECTIVE_SCOPE, "match_tolerance_mhz": MATCH_MHZ,
                     "records": switches, "groups_by_pair": by_pair, "groups_by_direction": by_direction,
                     "samples_after_window_end_diagnostic": after},
        "per_gpu_trace_occupancy_diagnostic": occupied,
        "whole_replay_energy_context": {"records": replay_energy,
                                        "scope": "whole-card counters per GPU per replay; not apportionable to pull/switch/dispatch"},
        "not_derivable": missing,
        "inputs": {"request": {"path": str(request_path), "sha256": request_sha256},
                   "reader_source_sha256": sha(Path(__file__).resolve()),
                   "validator": {"path": str(validator.__file__), "sha256": request["validator"]["sha256"]},
                   "approved_runtime": request["approved_runtime"], "runs": [run["inputs"] for run in runs]},
    }


def observe(request_path, request_sha256):
    """Fail-closed wrapper: the observation document, or AUXILIARY_READ_STOPPED with the reason."""
    try:
        return read_auxiliary(request_path, request_sha256)
    except (AuxiliaryStop, OSError, KeyError, TypeError, ValueError, IndexError, StopIteration, csv.Error, UnicodeDecodeError) as error:
        return {"schema_version": SCHEMA_VERSION, "kind": "boundary_auxiliary_observations", "status": "AUXILIARY_READ_STOPPED",
                "formal_result": False, "calibrated_components": False, "frozen": False, "errors": [str(error)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        print("refusing to overwrite an existing output")
        return 2
    result = observe(args.request, args.request_sha256)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out is not None and result["status"] != "AUXILIARY_READ_STOPPED":
        args.out.write_text(text)
    print(text, end="")
    return 3 if result["status"] == "AUXILIARY_READ_STOPPED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
