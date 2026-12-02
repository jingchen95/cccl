#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Strict evidence reader for one phase-boundary process; never a formal analyser.

The trusted caller supplies the expected configuration and full identities. A
driver's EXECUTION_COMPLETE line is execution evidence, not numerical accuracy.
The five-block/freeze/role checks belong to the campaign coordinator.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import struct


CONFIG_NUMBERS = (
    "propagation_steps", "dense_steps", "rows", "nnz_per_row", "features", "batches", "gpus",
    "slots_per_gpu", "warmup", "repeats", "clock_sample_ms",
)
CONFIG_FLAGS = ("trace", "verify", "dump_full", "allow_clocks")
PLAN_HEADER = (
    "task_id", "kind", "batch", "step", "slot", "gpu", "lane", "region_id", "frequency_mhz", "rows", "nnz", "features",
)
HEADERS = {
    "raw_runs.csv": ("iteration", "warmup", "time_ms", "energy_mj", "per_gpu_energy_mj", "switches", "clocks_end_mhz"),
    "switches.csv": ("iteration", "warmup", "gpu", "task_id", "from_mhz", "to_mhz", "observed_mhz", "start_ms", "cost_ms", "end_ms"),
    "task_trace.csv": ("iteration", "warmup", "task_id", "kind", "batch", "step", "region_id", "gpu", "lane", "start_ms", "end_ms"),
    "trace_origins.csv": ("iteration", "warmup", "gpu", "host_begin_ms", "host_end_ms"),
    "clock_samples.csv": ("iteration", "warmup", "gpu", "start_ms", "end_ms", "observed_mhz"),
    "verification.csv": ("iteration", "warmup", "batch", "sum", "sum_of_squares", "min", "max", "finite", "nonzero", "full_output"),
    "samples.csv": ("iteration", "warmup", "batch", "sample", "index", "value"),
    "memory.csv": ("gpu", "uuid", "pci_bus", "total_bytes", "free_before_bytes", "known_data_bytes", "queried_workspace_bytes", "slots", "free_after_bytes"),
}
FIXED_METADATA = {
    "schema_version": "1", "status": "EXECUTION_COMPLETE", "exit_code": "0", "buffers_per_slot": "2",
    "activation_layout": "row-major", "input_mode": "batch-reset", "shared_home": "gpu0",
    "shared_pull": "explicit-peer-prologue", "per_gpu_task_order": "serial-token-rw", "switch_mode": "drain",
    "initial_clock": "before-window", "initial_clock_wait_ms": "100", "trace_events_created": "before-window",
    "clock_sampler": "precreated-bounded-storage", "warmup_outputs_recorded": "1", "blas_math": "CUBLAS_PEDANTIC_MATH",
    "spmm_algorithm": "CUSPARSE_SPMM_ALG_DEFAULT", "blas_m": "features", "blas_n": "rows", "blas_k": "features",
    "blas_operands": "W;X", "clock_observation_scope": "in-window-samples-and-after-call;coverage-needs-analysis",
}


class EvidenceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"{Path(path).name}: duplicate JSON key {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def integer(value, label, minimum=None):
    require(isinstance(value, (str, int)) and not isinstance(value, bool)
            and re.fullmatch(r"-?[0-9]+", str(value)) is not None, f"{label}: integer required")
    result = int(value)
    require(minimum is None or result >= minimum, f"{label}: below {minimum}")
    return result


def number(value, label, positive=False, nonnegative=False):
    require(not isinstance(value, bool), f"{label}: boolean is not a counter")
    try:
        result = float(value)
    except (ValueError, TypeError):
        raise EvidenceError(f"{label}: finite number required") from None
    require(math.isfinite(result), f"{label}: nonfinite number")
    require(not positive or result > 0, f"{label}: positive number required")
    require(not nonnegative or result >= 0, f"{label}: nonnegative number required")
    return result


def pci_identity(value):
    match = re.fullmatch(r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", str(value))
    require(match is not None, "PCI bus identity malformed")
    return tuple(int(part, 16) for part in match.groups())


def read_csv(path, header):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames or ()) == tuple(header), f"{Path(path).name}: exact CSV header required")
        rows = list(reader)
    require(all(None not in row and None not in row.values() for row in rows), f"{Path(path).name}: malformed row")
    return rows


def read_metadata(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        require("=" in line, "execution.txt: malformed metadata row")
        key, value = line.split("=", 1)
        require(key and key not in result, f"execution.txt: duplicate/empty key {key!r}")
        result[key] = value
    return result


def config_checked(config):
    require(isinstance(config, dict), "expected config: object required")
    require(set(config) == set(CONFIG_NUMBERS + CONFIG_FLAGS), "expected config: missing/unknown fields")
    result = {key: integer(config[key], f"config.{key}", 0 if key in ("warmup", "clock_sample_ms") else 1)
              for key in CONFIG_NUMBERS}
    for key in CONFIG_FLAGS:
        require(type(config[key]) is bool, f"config.{key}: bool required")
        result[key] = config[key]
    require(result["clock_sample_ms"] <= 1000, "clock_sample_ms exceeds driver limit")
    require(result["gpus"] <= result["batches"], "each GPU must have a batch")
    require(not result["dump_full"] or (result["verify"] and result["rows"] * result["features"] * result["batches"] <= 1000000),
            "full dumps require tiny verification")
    return result


def read_plan(path, config):
    raw = read_csv(path, PLAN_HEADER)
    steps = config["propagation_steps"] + config["dense_steps"]
    require(len(raw) == config["batches"] * steps, "plan: incomplete task coverage")
    tasks, ids, next_step, previous_batch, phases, regions, clocks, switches = [], set(), {}, {}, {}, {}, {}, []
    for row in raw:
        task = {key: integer(value, f"plan.{key}", 0) if key != "kind" else value for key, value in row.items()}
        batch, step, gpu, slot = task["batch"], task["step"], task["gpu"], task["slot"]
        require(task["task_id"] not in ids, "plan: duplicate task ID")
        ids.add(task["task_id"])
        require(batch < config["batches"] and gpu == batch % config["gpus"] and task["lane"] == 0, "plan: batch/GPU/lane identity")
        require(slot == gpu * config["slots_per_gpu"] + (batch // config["gpus"]) % config["slots_per_gpu"], "plan: slot mapping differs from declared policy")
        require(task["rows"] == config["rows"] and task["nnz"] == config["nnz_per_row"] and task["features"] == config["features"], "plan: shape mismatch")
        require(step < steps and task["task_id"] == batch * steps + step and step == next_step.get(batch, 0), "plan: reordered/missing phase step")
        next_step[batch] = step + 1
        phase = int(step >= config["propagation_steps"])
        require(task["kind"] == ("gemm" if phase else "spmm"), "plan: wrong operator kind")
        if step == 0:
            old = previous_batch.get(gpu)
            require(old is None or (old < batch and next_step[old] == steps), "plan: per-GPU batches interleave or reorder")
            previous_batch[gpu] = batch
        key = (batch, phase)
        region_identity = (batch, phase, task["frequency_mhz"])
        region_key = (gpu, task["region_id"])
        require(key not in phases or phases[key] == task["region_id"], "plan: phase split into several regions")
        require(region_key not in regions or regions[region_key] == region_identity, "plan: region spans phase/batch/clock")
        phases[key], regions[region_key] = task["region_id"], region_identity
        if gpu in clocks and clocks[gpu] != task["frequency_mhz"]:
            switches.append((gpu, task["task_id"], clocks[gpu], task["frequency_mhz"]))
        clocks[gpu] = task["frequency_mhz"]
        tasks.append(task)
    require(set(next_step) == set(range(config["batches"])) and all(value == steps for value in next_step.values()), "plan: missing batch")
    structural = [{key: value for key, value in task.items() if key != "frequency_mhz"} for task in tasks]
    fingerprint = hashlib.sha256(json.dumps(structural, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return tasks, switches if config["allow_clocks"] else [], fingerprint


def expected_argv(binary, plan, application, config):
    result = [str(binary), "--plan", str(plan), "--output", str(application)]
    for key in CONFIG_NUMBERS:
        result += ["--" + key.replace("_", "-"), str(config[key])]
    for key in ("trace", "verify", "dump_full"):
        if config[key]:
            result.append("--" + key.replace("_", "-"))
    if not config["allow_clocks"]:
        result.append("--no-clocks")
    return result


def validate_argv(argv, binary, plan, application, config, exact=None):
    require(isinstance(argv, list) and all(isinstance(value, str) for value in argv), "argv.json: string array required")
    if exact is not None:
        require(argv == exact, "argv.json differs from expected exact invocation")
    require(bool(argv) and argv[0] == str(binary), "argv.json: binary path differs")
    values, flags = {}, set()
    arguments = iter(argv[1:])
    for argument in arguments:
        if argument in ("--trace", "--verify", "--dump-full", "--no-clocks"):
            require(argument not in flags, f"argv.json: duplicate flag {argument}")
            flags.add(argument)
        else:
            require(argument in {"--plan", "--output"} | {"--" + key.replace("_", "-") for key in CONFIG_NUMBERS}, f"argv.json: unknown argument {argument}")
            require(argument not in values, f"argv.json: duplicate argument {argument}")
            try:
                values[argument] = next(arguments)
            except StopIteration:
                raise EvidenceError("argv.json: missing argument value") from None
    require(values.get("--plan") == str(plan) and values.get("--output") == str(application), "argv.json: plan/output path differs")
    for key in CONFIG_NUMBERS:
        require(values.get("--" + key.replace("_", "-")) == str(config[key]), f"argv.json: explicit {key} differs/missing")
    wanted_flags = {"--" + key.replace("_", "-") for key in ("trace", "verify", "dump_full") if config[key]}
    if not config["allow_clocks"]:
        wanted_flags.add("--no-clocks")
    require(flags == wanted_flags, "argv.json: mode/trace/clock flags differ")


def pairs_field(value, label, gpus, positive=False):
    result = {}
    for item in value.split(";"):
        require(item.count("=") == 1, f"{label}: malformed GPU pair")
        key, raw = item.split("=", 1)
        gpu = integer(key, label, 0)
        require(gpu not in result, f"{label}: duplicate GPU")
        result[gpu] = number(raw, label, positive=positive, nonnegative=True)
    require(set(result) == set(range(gpus)), f"{label}: GPU set mismatch")
    return result


def iteration_fields(row, config, label):
    iteration = integer(row["iteration"], f"{label}.iteration", 0)
    require(iteration < config["warmup"] + config["repeats"], f"{label}: foreign iteration")
    require(row["warmup"] == str(int(iteration < config["warmup"])), f"{label}: warm-up flag mismatch")
    return iteration


def raw_checked(rows, config, switch_count):
    require(len(rows) == config["warmup"] + config["repeats"], "raw_runs.csv: missing/extra rows")
    result = {}
    for expected_iteration, row in enumerate(rows):
        iteration = iteration_fields(row, config, "raw_runs.csv")
        require(iteration == expected_iteration, "raw_runs.csv: duplicate/reordered iteration")
        time = number(row["time_ms"], "raw time", positive=True)
        energy = number(row["energy_mj"], "raw energy", positive=not config["verify"], nonnegative=True)
        per_gpu = pairs_field(row["per_gpu_energy_mj"], "per-GPU energy", config["gpus"], positive=not config["verify"])
        require(math.isclose(sum(per_gpu.values()), energy, rel_tol=1e-12, abs_tol=1e-6), "raw energy sum differs from per-GPU counters")
        ending = pairs_field(row["clocks_end_mhz"], "end clocks", config["gpus"], positive=True)
        require(integer(row["switches"], "raw switches", 0) == switch_count, "raw switch count differs from plan")
        result[iteration] = {"time_ms": time, "energy_mj": energy, "per_gpu_energy_mj": per_gpu,
                             "ending_clock_mhz": ending}
    return result


def switch_timing_tolerance(begin, end, cost):
    """Conservative consistency bound for three independently rounded fields."""
    def quantum(value):
        return 10.0 ** (math.floor(math.log10(abs(value))) - 5) if value else 0.0
    return sum(quantum(value) for value in (begin, end, cost)) / 2 + 8 * math.ulp(max(1.0, begin, end, cost))


def switches_checked(rows, config, expected_switches, raw):
    patterns = {gpu: [item for item in expected_switches if item[0] == gpu] for gpu in range(config["gpus"])}
    collected = {(iteration, gpu): [] for iteration in raw for gpu in patterns}
    for row in rows:
        iteration = iteration_fields(row, config, "switches.csv")
        gpu = integer(row["gpu"], "switch GPU", 0)
        require(gpu < config["gpus"], "switches.csv: foreign GPU")
        begin = number(row["start_ms"], "switch start", nonnegative=True)
        end = number(row["end_ms"], "switch end", nonnegative=True)
        cost = number(row["cost_ms"], "switch cost", positive=True)
        # Each field is printed independently with six significant digits.
        # Bound the sum of their half-quanta, including decimal-to-binary parse
        # round-off; a tolerance based on only the largest timestamp is smaller.
        tolerance = switch_timing_tolerance(begin, end, cost)
        require(end >= begin and abs((end - begin) - cost) <= tolerance, "switch timing/cost inconsistent")
        require(end <= raw[iteration]["time_ms"] + tolerance, "switch after completion")
        observed = integer(row["observed_mhz"], "switch observed clock", 1)
        item = (gpu, integer(row["task_id"], "switch task", 0), integer(row["from_mhz"], "switch from", 0), integer(row["to_mhz"], "switch to", 0))
        collected[iteration, gpu].append({"identity": item, "start_ms": begin, "end_ms": end, "cost_ms": cost, "observed_mhz": observed})
    for (iteration, gpu), items in collected.items():
        require([item["identity"] for item in items] == patterns[gpu], f"switches.csv: missing/duplicate/reordered/wrong switch i{iteration}/g{gpu}")
        require(all(left["end_ms"] <= right["start_ms"] + 5e-6 * max(1, right["start_ms"])
                    for left, right in zip(items, items[1:])), "switches.csv: overlapping calls on one GPU")
    return collected


def memory_checked(rows, config, tasks, node_gpus=None):
    require(len(rows) == config["gpus"], "memory.csv: exact GPU rows required")
    result, uuids, buses = {}, set(), set()
    for row in rows:
        gpu = integer(row["gpu"], "memory GPU", 0)
        require(gpu < config["gpus"] and gpu not in result, "memory.csv: duplicate/foreign GPU")
        pci = pci_identity(row["pci_bus"])
        require(row["uuid"] and row["uuid"] not in uuids and pci not in buses, "memory.csv: missing/duplicate PCI/UUID identity")
        uuids.add(row["uuid"]); buses.add(pci)
        values = {key: integer(row[key], f"memory.{key}", 0) for key in HEADERS["memory.csv"][3:]}
        require(values["total_bytes"] > 0 and values["free_before_bytes"] <= values["total_bytes"]
                and values["free_after_bytes"] <= values["total_bytes"], "memory.csv: invalid byte capacity")
        slots = len({task["slot"] for task in tasks if task["gpu"] == gpu})
        known = slots * 2 * config["rows"] * config["features"] * 4 + (config["rows"] + 1) * 4 \
            + config["rows"] * config["nnz_per_row"] * 8 + config["features"] ** 2 * 4
        require(values["slots"] == slots and values["known_data_bytes"] == known, "memory.csv: exact two-buffer data/slot accounting mismatch")
        require(values["free_before_bytes"] >= known + slots * max(1, values["queried_workspace_bytes"]) + (3 << 30), "memory.csv: data/workspace reserve insufficient")
        require(values["free_after_bytes"] >= 3 << 30, "memory.csv: actual post-allocation reserve below3GiB")
        if node_gpus is not None:
            expected = node_gpus.get(str(gpu))
            require(isinstance(expected, dict), "node_gpus: missing GPU binding")
            require(expected.get("uuid") == row["uuid"] and pci_identity(expected.get("pci_bus")) == pci,
                    "memory.csv: allocated node GPU identity differs")
            if "cuda_total_bytes" in expected:
                require(integer(expected["cuda_total_bytes"], "node CUDA capacity", 1) == values["total_bytes"],
                        "memory.csv: CUDA capacity differs from same-API node probe")
        result[gpu] = dict(row)
    return result


def traces_checked(rows, origins, config, tasks, raw, switches):
    if not config["trace"]:
        require(not rows and not origins, "trace disabled but trace evidence has rows")
        return {"trace": False}
    expected_order = {gpu: [(-1, "shared_pull", -1, -1, -1, gpu, 0)] for gpu in range(config["gpus"])}
    for task in tasks:
        gpu = task["gpu"]
        if task["step"] == 0:
            expected_order[gpu].append((-1, "init", task["batch"], -1, -1, gpu, 0))
        expected_order[gpu].append((task["task_id"], task["kind"], task["batch"], task["step"], task["region_id"], gpu, 0))
    spans = {(iteration, gpu): {} for iteration in raw for gpu in expected_order}
    for row in rows:
        iteration = iteration_fields(row, config, "task_trace.csv")
        identity = (integer(row["task_id"], "trace task"), row["kind"], integer(row["batch"], "trace batch"),
                    integer(row["step"], "trace step"), integer(row["region_id"], "trace region"),
                    integer(row["gpu"], "trace GPU", 0), integer(row["lane"], "trace lane", 0))
        gpu = identity[5]
        require(gpu < config["gpus"] and identity in expected_order[gpu], "task_trace.csv: foreign task/init/pull identity")
        require(identity not in spans[iteration, gpu], "task_trace.csv: duplicate span")
        start = number(row["start_ms"], "trace start", nonnegative=True)
        end = number(row["end_ms"], "trace end", nonnegative=True)
        require(end >= start, "task_trace.csv: negative duration")
        spans[iteration, gpu][identity] = (start, end)
    brackets = {}
    for row in origins:
        iteration = iteration_fields(row, config, "trace_origins.csv")
        gpu = integer(row["gpu"], "origin GPU", 0)
        key = iteration, gpu
        require(gpu < config["gpus"] and key not in brackets, "trace_origins.csv: foreign/duplicate origin")
        begin = number(row["host_begin_ms"], "origin begin")
        end = number(row["host_end_ms"], "origin end")
        require(begin <= end <= 0, "trace_origins.csv: origin must bracket a pre-window base event")
        brackets[key] = begin, end
    require(set(brackets) == set(spans), "trace_origins.csv: missing GPU/iteration")
    for key, by_identity in spans.items():
        require(set(by_identity) == set(expected_order[key[1]]), "task_trace.csv: missing span coverage")
        ordered = [by_identity[identity] for identity in expected_order[key[1]]]
        require(all(left[1] <= right[0] + 1e-4 for left, right in zip(ordered, ordered[1:])), "task_trace.csv: per-GPU serial order overlaps/reorders")
        # A GPU-relative end plus its origin bracket is host-time uncertain. Only
        # reject an end that lies beyond completion for every possible origin.
        require(ordered[-1][1] + brackets[key][0] <= raw[key[0]]["time_ms"] + 0.02, "task_trace.csv: trace necessarily after host completion")
        gpu_tasks = [task for task in tasks if task["gpu"] == key[1]]
        for call in switches[key]:
            index = next(i for i, task in enumerate(gpu_tasks) if task["task_id"] == call["identity"][1])
            task, previous = gpu_tasks[index], gpu_tasks[index - 1]
            identity = (-1, "init", task["batch"], -1, -1, task["gpu"], 0) if task["step"] == 0 else (
                task["task_id"], task["kind"], task["batch"], task["step"], task["region_id"], task["gpu"], 0)
            predecessor = (previous["task_id"], previous["kind"], previous["batch"], previous["step"],
                           previous["region_id"], previous["gpu"], 0)
            tolerance = 0.02 + 5e-6 * max(1, call["start_ms"], call["end_ms"])
            require(by_identity[identity][0] + brackets[key][1] >= call["end_ms"] - tolerance,
                    "task_trace.csv: work necessarily begins before its clock request returns")
            require(by_identity[predecessor][1] + brackets[key][0] <= call["start_ms"] + tolerance,
                    "task_trace.csv: preceding work necessarily outlives its drain request")
    return {"trace": True, "spans": len(rows), "origins": len(origins),
            "alignment_scope": "per-GPU event domain plus host origin bracket; no cross-GPU exact alignment"}


def clocks_checked(rows, config, tasks, switches, raw, coverage_policy=None):
    if config["clock_sample_ms"] == 0:
        require(not rows, "sampling disabled but clock_samples has rows")
        return {"sampling": False, "clock_attainment_proven": False}
    samples = {(iteration, gpu): [] for iteration in raw for gpu in range(config["gpus"])}
    for row in rows:
        iteration = iteration_fields(row, config, "clock_samples.csv")
        gpu = integer(row["gpu"], "sample GPU", 0)
        require(gpu < config["gpus"], "clock_samples.csv: foreign GPU")
        start = number(row["start_ms"], "clock sample start", nonnegative=True)
        end = number(row["end_ms"], "clock sample end", nonnegative=True)
        require(end >= start, "clock_samples.csv: negative query duration")
        observed = integer(row["observed_mhz"], "sample observed clock", 1)
        group = samples[iteration, gpu]
        require(not group or start > group[-1][0] and start >= group[-1][1], "clock_samples.csv: repeated/nonmonotonic query")
        group.append((start, end, observed))
    first_clocks = {}
    for task in tasks:
        first_clocks.setdefault(task["gpu"], task["frequency_mhz"])
    diagnostics = []
    for (iteration, gpu), all_samples in samples.items():
        in_window = [sample for sample in all_samples if sample[1] <= raw[iteration]["time_ms"]]
        require(in_window, f"clock_samples.csv: no in-window coverage i{iteration}/g{gpu}")
        gaps = [in_window[0][0], raw[iteration]["time_ms"] - in_window[-1][1]]
        gaps += [right[0] - left[1] for left, right in zip(in_window, in_window[1:])]
        if coverage_policy is not None:
            require(len(in_window) >= integer(coverage_policy["min_samples_per_gpu"], "minimum clock samples", 1), "clock sample count below frozen minimum")
            require(max(gaps) <= number(coverage_policy["max_gap_ms"], "maximum clock gap", positive=True), "clock sample gap exceeds frozen coverage policy")
        compared, matched, during_switch = 0, 0, 0
        for start, end, observed in in_window:
            calls = switches[iteration, gpu]
            if any(start < call["end_ms"] and end > call["start_ms"] for call in calls):
                during_switch += 1
                continue
            completed = [call for call in calls if call["end_ms"] <= start]
            requested = completed[-1]["identity"][3] if completed else first_clocks[gpu]
            if config["allow_clocks"] and requested > 0:
                compared += 1
                matched += int(abs(observed - requested) <= 15)
        diagnostics.append({"iteration": iteration, "gpu": gpu, "samples_in_window": len(in_window),
                            "post_completion_samples": len(all_samples) - len(in_window), "maximum_unsampled_gap_ms": max(gaps),
                            "samples_comparable_to_completed_request": compared, "samples_overlapping_switch_call": during_switch,
                            "matching_within_15mhz": matched, "matching_fraction": matched / compared if compared else None})
    return {"sampling": True, "clock_attainment_proven": False, "coverage": diagnostics,
            "comparison_scope": "observations after request return; not proof of phase-wide effective clock"}


def verification_checked(records, samples, config, directory):
    if not config["verify"]:
        require(not records and not samples, "measurement contains verification work/evidence")
        return {"verification": False}
    expected_keys = {(iteration, batch) for iteration in range(config["warmup"] + config["repeats"]) for batch in range(config["batches"])}
    found, vectors, full_values = {}, {}, {}
    count = config["rows"] * config["features"]
    for row in records:
        iteration = iteration_fields(row, config, "verification.csv")
        batch = integer(row["batch"], "verification batch", 0)
        key = iteration, batch
        require(key in expected_keys and key not in found, "verification.csv: duplicate/foreign batch output")
        require(row["finite"] == "1" and row["nonzero"] == "1", "verification.csv: nonfinite/zero output")
        values = [number(row[field], f"verification.{field}", positive=True) for field in ("sum", "sum_of_squares", "min", "max")]
        total, square, low, high = values
        tolerance = 1e-10 * max(total, square, high * count, 1e-30)
        require(low <= high and count * low <= total + tolerance and total <= count * high + tolerance, "verification.csv: impossible range/sum")
        require(total * total / count <= square + tolerance and square <= count * high * high + tolerance, "verification.csv: impossible second moment")
        expected_filename = f"output_i{iteration}_b{batch}.f32" if config["dump_full"] else ""
        require(row["full_output"] == expected_filename, "verification.csv: full output filename mismatch")
        if config["dump_full"]:
            output = (directory / expected_filename).read_bytes()
            require(len(output) == count * 4, "verification.csv: full output size mismatch")
            full = struct.unpack(f"<{count}f", output)
            require(all(math.isfinite(value) and value > 0 for value in full), "full verification output is nonfinite/nonpositive")
            computed = (sum(full), sum(value * value for value in full), min(full), max(full))
            require(all(math.isclose(value, exact, rel_tol=1e-12, abs_tol=1e-30) for value, exact in zip(values, computed)),
                    "verification.csv: moments/range differ from full output")
            full_values[key] = full
        found[key] = values
    require(set(found) == expected_keys, "verification.csv: incomplete output coverage")
    for row in samples:
        iteration = iteration_fields(row, config, "samples.csv")
        batch = integer(row["batch"], "sample batch", 0)
        sample = integer(row["sample"], "sample number", 0)
        key = iteration, batch
        require(key in expected_keys and sample < 64, "samples.csv: foreign sample/batch")
        expected_index = 0 if sample == 0 else count - 1 if sample == 1 else (sample * 2654435761 + 12345) % count
        require(integer(row["index"], "sample index", 0) == expected_index, "samples.csv: wrong fixed index")
        vector = vectors.setdefault(key, {})
        require(sample not in vector, "samples.csv: duplicate sample")
        value = number(row["value"], "sample value", positive=True)
        require(found[key][2] - 1e-8 * found[key][3] <= value <= found[key][3] * (1 + 1e-8), "samples.csv: sample outside output range")
        if config["dump_full"]:
            require(struct.pack("<f", value) == struct.pack("<f", full_values[key][expected_index]),
                    "samples.csv: sample differs from full-output indexed value")
        vector[sample] = value
    require(set(vectors) == expected_keys and all(set(vector) == set(range(64)) for vector in vectors.values()), "samples.csv: incomplete sample coverage")
    for batch in range(config["batches"]):
        for iteration in range(1, config["warmup"] + config["repeats"]):
            require(found[iteration, batch] == found[0, batch] and vectors[iteration, batch] == vectors[0, batch],
                    "verification: repeated output moments/samples differ")
    signatures = {(tuple(found[0, batch]), tuple(sorted(vectors[0, batch].items()))) for batch in range(config["batches"])}
    require(len(signatures) == config["batches"], "verification: batch outputs are indistinguishable")
    return {"verification": True, "reproducibility": "recorded moments and fixed-index FP32 samples equal",
            "independent_full_size_accuracy_proven": False, "records": len(records), "samples": len(samples)}


def wrapper_checked(wrapper, expected, config, bound, application, argv):
    result_path, contract_path, invocation_path = (wrapper / name for name in ("process_result.json", "contract.json", "invocation.json"))
    result, contract, invocation = (load_json(path) for path in (result_path, contract_path, invocation_path))
    require(all(isinstance(document, dict) for document in (result, contract, invocation)), "wrapper: JSON objects required")
    digest = expected["contract_sha256"]
    require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None, "wrapper: expected full contract SHA required")
    require(sha(contract_path) == digest and result.get("contract_sha256") == digest, "wrapper: contract identity differs")
    synthetic = expected.get("synthetic", False)
    require(type(synthetic) is bool and result.get("synthetic") is synthetic and contract.get("synthetic") is synthetic,
            "wrapper: synthetic scope differs")
    require(result.get("schema_version") == 1 and result.get("formal_result") is False
            and contract.get("schema_version") == 1 and contract.get("kind") == "boundary_process_contract",
            "wrapper: schema/formal state differs")
    prefix = "SYNTHETIC_" if synthetic else ""
    require(result.get("status") == prefix + "PROCESS_COMPLETED_EVIDENCE_PENDING", "wrapper: process did not complete successfully")
    require(type(result.get("application_returncode")) is int and result["application_returncode"] == 0
            and type(result.get("wrapper_exit_code")) is int and result["wrapper_exit_code"] == 0,
            "wrapper: application/cleanup/postflight exit failed")
    require(result.get("preflight") == result.get("postflight") == "IDENTITIES_AND_ALLOCATION_MATCH", "wrapper: identity/allocation checks failed")
    require(result.get("issues") == [] and "interrupted_signal" in result and result["interrupted_signal"] is None
            and result.get("timed_out") is False, "wrapper: interruption/issues present or missing completion flags")
    require(result.get("stage") == contract.get("stage") == expected["stage"], "wrapper: stage differs")
    require(contract.get("config") == invocation.get("config") == config, "wrapper: contract/invocation config differs")
    cleanup = result.get("cleanup", {})
    require(cleanup.get("status") == "PASS" and cleanup.get("exit_code") == 0
            or cleanup.get("status") == "NOT_REQUESTED" and (not config["allow_clocks"] or synthetic),
            "wrapper: cleanup missing/failed for real clock control")
    require(invocation.get("schema_version") == 1 and invocation.get("stage") == expected["stage"]
            and invocation.get("synthetic") is synthetic and invocation.get("argv") == argv
            and invocation.get("driver_output") == str(application), "wrapper: invocation identity differs")
    for role, invocation_key in (("plan", "executed_plan"), ("binary", "binary"), ("source", "source")):
        require(invocation.get(invocation_key) == {"path": str(bound[role]), "sha256": expected[f"{role}_sha256"]},
                f"wrapper: invocation {role} identity differs")
    require(contract.get("plan", {}).get("sha256") == expected["plan_sha256"], "wrapper: contract plan differs")
    require(invocation.get("contract", {}).get("sha256") == digest, "wrapper: invoked contract differs")
    original_base = Path(invocation["contract"]["path"]).resolve().parent
    files = [result_path, contract_path, invocation_path]
    node = binding = None
    binding_path = None
    for role in ("runtime_binding", "node_receipt"):
        reference = contract.get(role)
        require(isinstance(reference, dict) and invocation.get(role) == reference, f"wrapper: {role} reference differs")
        path = Path(reference["path"])
        if not path.is_absolute():
            path = original_base / path
        path = path.resolve()
        require(re.fullmatch(r"[0-9a-f]{64}", str(reference.get("sha256"))) is not None and sha(path) == reference["sha256"],
                f"wrapper: {role} file changed/missing")
        files.append(path)
        if role == "node_receipt":
            node = load_json(path)
        else:
            binding = load_json(path)
            binding_path = path
    require(isinstance(binding, dict) and binding.get("schema_version") == 1
            and binding.get("kind") == "boundary_runtime_binding" and binding.get("synthetic") is synthetic,
            "wrapper: runtime binding schema/scope differs")
    for key, invoked in (("binary", "binary"), ("driver_source", "source")):
        reference = binding.get(key, {})
        path = Path(reference["path"])
        if not path.is_absolute():
            path = binding_path.parent / path
        require({"path": str(path.resolve()), "sha256": reference.get("sha256")} == invocation[invoked],
                f"wrapper: runtime binding {key} differs")
    require(isinstance(node, dict), "wrapper: node receipt object required")
    devices = node.get("devices", [])
    require(isinstance(devices, list), "wrapper: node devices required")
    node_gpus = {}
    for device in devices:
        require(isinstance(device, dict), "wrapper: node device object required")
        index = integer(device["cuda_index"], "node CUDA index", 0)
        integer(device["memory_total_bytes"], "node NVML capacity", 1)
        require(index not in node_gpus, "wrapper: duplicate node CUDA index")
        node_gpus[str(index)] = {"uuid": device["uuid"], "pci_bus": device["pci_bus_id"]}
        if "cuda_total_bytes" in device:
            node_gpus[str(index)]["cuda_total_bytes"] = device["cuda_total_bytes"]
    require(set(str(index) for index in range(config["gpus"])).issubset(node_gpus), "wrapper: allocated node GPU mapping incomplete")
    if expected.get("node_gpus") is not None:
        for index in range(config["gpus"]):
            wanted = expected["node_gpus"].get(str(index), {})
            actual = node_gpus[str(index)]
            require(wanted.get("uuid") == actual["uuid"] and pci_identity(wanted.get("pci_bus")) == pci_identity(actual["pci_bus"]),
                    "wrapper: node receipt differs from expected allocation")
    return {"synthetic": synthetic, "cleanup": cleanup["status"], "files": files, "node_gpus": node_gpus}


def _validate_run(wrapper, expected):
    require(isinstance(expected, dict), "expected: object required")
    require(expected.get("stage") in ("verification", "calibration", "diagnostic", "timing"), "expected stage required")
    config = config_checked(expected["config"])
    require((expected["stage"] == "verification") == config["verify"], "stage and verification flag differ")
    require(expected["stage"] != "calibration" or config["trace"], "calibration: task trace required")
    if expected["stage"] == "timing":
        require(not config["trace"] and not config["verify"] and not config["dump_full"] and config["allow_clocks"]
                and config["clock_sample_ms"] > 0, "timing: trace/checksum/dump disabled and clocks/sampling enabled required")
        require(isinstance(expected.get("node_gpus"), dict) and isinstance(expected.get("clock_coverage_policy"), dict),
                "timing: allocated node identity and predeclared clock coverage policy required")
        require(expected.get("tiny_gate") is not None, "timing: independent tiny numerical gate required")
    if config["clock_sample_ms"] == 0:
        require(config["verify"] and expected["stage"] in ("verification", "diagnostic"), "sampling0 only allowed in explicit verification diagnostics")
    application = Path(expected.get("application_dir", wrapper / "application")).resolve()
    bound = {}
    for role in ("binary", "source", "plan"):
        path = Path(expected[f"{role}_path"]).resolve()
        digest = expected[f"{role}_sha256"]
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None, f"{role}: full lowercase SHA256 required")
        require(path.is_file() and sha(path) == digest, f"{role}: bound file hash differs/missing")
        bound[role] = path
    argv_path = Path(expected.get("argv_path", wrapper / "argv.json"))
    exit_path = Path(expected.get("exit_code_path", wrapper / "exit_code.txt"))
    require(exit_path.read_text().strip() == "0", "process exit must be exactly0, not missing/NOT_LAUNCHED/failure")
    argv = load_json(argv_path)
    validate_argv(argv, bound["binary"], bound["plan"], application, config, expected.get("expected_argv"))
    wrapper_receipt = wrapper_checked(wrapper, expected, config, bound, application, argv)
    tasks, pattern, fingerprint = read_plan(bound["plan"], config)
    if "structure_sha256" in expected:
        require(fingerprint == expected["structure_sha256"], "plan: structure fingerprint mismatch")
    metadata = read_metadata(application / "execution.txt")
    wanted = dict(FIXED_METADATA)
    wanted.update({key: str(value) for key, value in config.items() if key in CONFIG_NUMBERS})
    wanted.update({key: str(int(value)) for key, value in config.items() if key in CONFIG_FLAGS})
    wanted.update(plan_source=str(bound["plan"]), mode="verification" if config["verify"] else "measurement",
                  verification_scope="finite/nonzero outputs; independent comparison still required" if config["verify"] else "none")
    for key, value in wanted.items():
        require(metadata.get(key) == value, f"execution.txt: {key} differs/missing ({metadata.get(key)!r} != {value!r})")
    data = {name: read_csv(application / name, header) for name, header in HEADERS.items()}
    raw = raw_checked(data["raw_runs.csv"], config, len(pattern))
    memory = memory_checked(data["memory.csv"], config, tasks, expected.get("node_gpus", wrapper_receipt["node_gpus"]))
    switches = switches_checked(data["switches.csv"], config, pattern, raw)
    traces = traces_checked(data["task_trace.csv"], data["trace_origins.csv"], config, tasks, raw, switches)
    clocks = clocks_checked(data["clock_samples.csv"], config, tasks, switches, raw, expected.get("clock_coverage_policy"))
    verification = verification_checked(data["verification.csv"], data["samples.csv"], config, application)
    tiny = validate_reference_gate(expected["tiny_gate"], expected) if expected.get("tiny_gate") is not None else None
    require(tiny is None or tiny["status"] == "VALID_TINY_REFERENCE_GATE", "independent tiny reference gate invalid")
    files = [application / name for name in HEADERS] + [application / "execution.txt", argv_path, exit_path] + wrapper_receipt["files"]
    if config["dump_full"]:
        files += [application / row["full_output"] for row in data["verification.csv"]]
    return {"status": "VALID_RUN_EVIDENCE", "formal_result": False, "synthetic": wrapper_receipt["synthetic"],
            "independent_full_size_accuracy_proven": False,
            "structure_sha256": fingerprint, "configuration": config, "raw": raw, "memory": memory,
            "trace": traces, "clocks": clocks, "verification": verification, "tiny_gate": tiny,
            "evidence_sha256": {str(path): sha(path) for path in sorted(set(files))},
            "limits": "one process only; campaign freeze/roles/all-five-block integrity remain separate; cleanup checked through the bound wrapper receipt"}


def validate_run(wrapper, expected):
    """Read actual files and return a fail-closed JSON-serializable run receipt."""
    try:
        return _validate_run(Path(wrapper).resolve(), expected)
    except (EvidenceError, OSError, KeyError, TypeError, ValueError, csv.Error, AttributeError, IndexError, OverflowError) as error:
        return {"status": "INVALID_RUN_EVIDENCE", "formal_result": False, "errors": [str(error)]}


def validate_reference_gate(gate, parent_expected):
    """Revalidate a tiny process and recompute its independent reference result.

    gate={wrapper_dir, expected, reference_path/reference_sha256,
          receipt_path/receipt_sha256}. Its expected stage must be verification
    without a nested gate. This prevents a self-declared PASS from being proof.
    """
    try:
        tiny_expected = gate["expected"]
        require(tiny_expected.get("stage") == "verification" and not tiny_expected.get("tiny_gate"), "tiny gate: non-recursive verification stage required")
        require(tiny_expected["config"]["verify"] and tiny_expected["config"]["dump_full"], "tiny gate: full verification output required")
        for key in ("source_sha256", "binary_sha256"):
            require(tiny_expected[key] == parent_expected[key], f"tiny gate: {key} differs from execution")
        for key in ("propagation_steps", "dense_steps", "gpus", "slots_per_gpu"):
            require(tiny_expected["config"][key] == parent_expected["config"][key], f"tiny gate: {key} not covered")
        require(tiny_expected["config"]["batches"] >= tiny_expected["config"]["gpus"] * (tiny_expected["config"]["slots_per_gpu"] + 1), "tiny gate: slot reuse not exercised")
        run = validate_run(gate["wrapper_dir"], tiny_expected)
        require(run["status"] == "VALID_RUN_EVIDENCE", f"tiny gate: run integrity failed {run.get('errors')}")
        reference = Path(gate["reference_path"])
        receipt = Path(gate["receipt_path"])
        require(sha(reference) == gate["reference_sha256"] and re.fullmatch(r"[0-9a-f]{64}", gate["reference_sha256"]) is not None, "tiny gate: reference source identity mismatch")
        require(sha(receipt) == gate["receipt_sha256"] and re.fullmatch(r"[0-9a-f]{64}", gate["receipt_sha256"]) is not None, "tiny gate: receipt identity mismatch")
        result = load_json(receipt)
        require(result.get("status") == "PASS" and result.get("scope") == "tiny-independent-full-field-row-major-reference"
                and result.get("tolerance_times_reference_rms") == 2e-5 and result.get("campaign_size_accuracy_proven") is False,
                "tiny gate: exact independent reference PASS/scope/tolerance required")
        spec = importlib.util.spec_from_file_location("_bound_phase_reference", reference)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        application = Path(tiny_expected.get("application_dir", Path(gate["wrapper_dir"]) / "application"))
        recomputed = module.compare_directory(application, tolerance=2e-5)
        require(recomputed == result and recomputed["status"] == "PASS", "tiny gate: reference receipt differs from actual full-output recomputation")
        return {"status": "VALID_TINY_REFERENCE_GATE", "formal_result": False,
                "scope": "independent tiny full-field accuracy for this K/L/GPU/slot configuration, not full-size accuracy",
                "reference_sha256": sha(reference), "receipt_sha256": sha(receipt), "run_evidence_sha256": run["evidence_sha256"]}
    except (EvidenceError, OSError, KeyError, TypeError, ValueError, csv.Error, AttributeError, IndexError, OverflowError) as error:
        return {"status": "INVALID_TINY_REFERENCE_GATE", "formal_result": False, "errors": [str(error)]}


def compare_verification_runs(left_wrapper, left_expected, right_wrapper, right_expected, tiny_gate, mode="trace"):
    """Compare sampled outputs after tiny accuracy; mode is trace or policy.

    Trace mode additionally requires the exact same frequency-bearing plan and
    all flags except trace. Policy mode permits frequency changes on the same
    structure but cannot be reported as trace instrumentation equivalence.
    """
    left, right = validate_run(left_wrapper, left_expected), validate_run(right_wrapper, right_expected)
    try:
        require(left["status"] == right["status"] == "VALID_RUN_EVIDENCE", "equivalence: both run integrity gates required")
        require(left_expected["config"]["verify"] and right_expected["config"]["verify"], "equivalence: verification-only evidence required")
        require(mode in ("trace", "policy"), "equivalence: unknown comparison mode")
        for key in CONFIG_NUMBERS:
            if key != "clock_sample_ms":
                require(left_expected["config"][key] == right_expected["config"][key], f"equivalence: {key} differs")
        require(left_expected["source_sha256"] == right_expected["source_sha256"] and left_expected["binary_sha256"] == right_expected["binary_sha256"], "equivalence: implementation differs")
        require(left["structure_sha256"] == right["structure_sha256"], "equivalence: structure differs")
        for key in CONFIG_FLAGS:
            if key != "trace":
                require(left_expected["config"][key] == right_expected["config"][key], f"equivalence: {key} flag differs")
        if mode == "trace":
            require(left_expected["config"]["trace"] != right_expected["config"]["trace"], "equivalence: trace on/off pair required")
            require(left_expected["plan_sha256"] == right_expected["plan_sha256"], "equivalence: trace comparison plan differs")
        tiny = validate_reference_gate(tiny_gate, left_expected)
        require(tiny["status"] == "VALID_TINY_REFERENCE_GATE", "equivalence: independent tiny accuracy gate required")
        left_app = Path(left_expected.get("application_dir", Path(left_wrapper) / "application"))
        right_app = Path(right_expected.get("application_dir", Path(right_wrapper) / "application"))
        for name in ("verification.csv", "samples.csv"):
            require(read_csv(left_app / name, HEADERS[name]) == read_csv(right_app / name, HEADERS[name]), f"equivalence: {name} differs")
        return {"status": "VERIFIED_OUTPUT_EQUIVALENCE", "formal_result": False,
                "comparison_mode": mode,
                "scope": "recorded moments/samples and tiny independent gate; not independent full-size accuracy"}
    except (EvidenceError, OSError, KeyError, TypeError, ValueError, csv.Error, AttributeError, IndexError, OverflowError) as error:
        return {"status": "INVALID_OUTPUT_EQUIVALENCE", "formal_result": False, "errors": [str(error)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wrapper", type=Path)
    parser.add_argument("--expected", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = validate_run(args.wrapper, load_json(args.expected))
    output = json.dumps(result, indent=2) + "\n"
    if args.out:
        require(not args.out.exists(), "refusing to overwrite existing run receipt")
        args.out.write_text(output)
    print(output, end="")
    return 0 if result["status"] == "VALID_RUN_EVIDENCE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
