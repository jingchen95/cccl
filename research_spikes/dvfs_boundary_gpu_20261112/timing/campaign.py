# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Frozen boundary campaign reader shared by run_timing.py and analyze_timing.py.

It reads the coordinator's FROZEN manifest and every referenced file; it never
selects, scores, reorders or fills plans. Process collection, run evidence and
paired statistics are the existing runner/analysis modules, loaded by path.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KS = (8, 16, 32)
SLACKS = (0.05, 0.10)
MARGINS = (0.0, 0.02)
BLOCKS = ("1", "2", "3", "4", "5")
SHAPE = dict(rows=2097152, nnz_per_row=16, features=256, batches=64, gpus=4, slots_per_gpu=2)
TIMING = dict(warmup=1, repeats=1, clock_sample_ms=10, trace=False, verify=False, dump_full=False, allow_clocks=True)
COVERAGE = {"min_samples_per_gpu": 2, "max_gap_ms": 100}
ROLE_IDS = ("static_pick", "dynamic_pick", "mean_control", "portfolio_pick")
TINY_KEYS = {"wrapper_dir", "expected", "reference_path", "reference_sha256", "receipt_path", "receipt_sha256"}
APPROVED_STATUS = "APPROVED_COMPILE_IDENTITY_NOT_GPU_VALIDATED"
INITIAL_CLOCK_WAIT_S = 0.1  # driver sleeps 100 ms per replay before its window (phase_boundary.cu replay()).
HEX = re.compile(r"[0-9a-f]{64}\Z")


class FreezeError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise FreezeError(message)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def tools():
    """The existing collectors/readers; nothing here reimplements them."""
    return {
        "process": module("timing_process", ROOT / "runner/process/run_contract.py"),
        "evidence": module("timing_evidence", ROOT / "runner/evidence/validate_evidence.py"),
        "stats": module("timing_paired_stats", ROOT / "analysis/paired_stats.py"),
        "capture": module("timing_capture", ROOT / "capture/run_capture.py"),
    }


def campaign_config(k):
    return dict(SHAPE, propagation_steps=k, dense_steps=2 * k, **TIMING)


def positive(value, label):
    require(not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0,
            f"{label} must be finite and positive")
    return float(value)


def matched(value, allowed, label):
    require(not isinstance(value, bool) and isinstance(value, (int, float)), f"{label} must be numeric")
    hits = [item for item in allowed if math.isclose(value, item, rel_tol=0, abs_tol=1e-12)]
    require(len(hits) == 1, f"{label} {value!r} is not one of {allowed}")
    return hits[0]


def plan_clocks(path):
    """Per-GPU sets of requested phase clocks, read from the actual CSV."""
    clocks = {}
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            clocks.setdefault(int(row["gpu"]), set()).add(int(row["frequency_mhz"]))
    return clocks


def load_document(api, path, label):
    try:
        document = api["process"].load_json(path)
    except ValueError as error:
        raise FreezeError(f"{label}: {error}") from error
    require(isinstance(document, dict), f"{label}: JSON object required")
    return document


def bound(api, reference, base, label):
    try:
        return api["process"].check_reference(reference, base, label)
    except ValueError as error:
        raise FreezeError(str(error)) from error


def check_model(api, path):
    """The model must carry its observation inputs and explicit assumptions."""
    model = load_document(api, path, "model")
    observations = model.get("inputs", model.get("observations"))
    require(isinstance(observations, (dict, list)) and observations, "model: observation sources (inputs) missing or empty")
    require(isinstance(model.get("assumptions"), (dict, list)) and model["assumptions"], "model: assumption sources missing or empty")
    return model


def check_runtime(api, freeze, base, synthetic):
    process = api["process"]
    binding_path = bound(api, freeze.get("runtime_binding"), base, "runtime binding")
    approved_path = bound(api, freeze.get("approved_runtime"), base, "approved runtime")
    try:
        runtime = process.check_binding(freeze["runtime_binding"], base, synthetic)
    except ValueError as error:
        raise FreezeError(f"runtime binding: {error}") from error
    approved = load_document(api, approved_path, "approved runtime")
    require(approved.get("schema_version") == 1 and approved.get("kind") == "boundary_approved_runtime",
            "approved runtime kind/version mismatch")
    status = approved.get("status")
    require(status == APPROVED_STATUS or synthetic and isinstance(status, str) and status.startswith("SYNTHETIC_"),
            "approved runtime status is not an approved compile identity")
    require(approved.get("source_sha256") == process.sha(runtime["driver_source"])
            and approved.get("binary_sha256") == process.sha(runtime["binary"]),
            "bound source/binary differ from the approved runtime")
    binding = load_document(api, binding_path, "runtime binding")
    if not synthetic:
        require(binding.get("approved_runtime", {}).get("sha256") == freeze["approved_runtime"]["sha256"],
                "runtime binding names another approved runtime")
    return dict(runtime, binding=binding_path, approved=approved_path)


def check_plans(api, freeze, base):
    process, evidence = api["process"], api["evidence"]
    entries = freeze.get("plans")
    require(isinstance(entries, list) and entries, "plans: nonempty list required")
    plans, physical = {}, {}
    for index, entry in enumerate(entries):
        require(isinstance(entry, dict), f"plans[{index}]: object required")
        identifier = entry.get("id")
        require(isinstance(identifier, str) and identifier and identifier not in plans, f"plans[{index}]: unique id required")
        k = entry.get("k")
        require(k in KS and not isinstance(k, bool), f"plan {identifier}: K must be one of {KS}")
        config = entry.get("config")
        require(config == campaign_config(k), f"plan {identifier}: config differs from the fixed K{k} timing config")
        path = bound(api, entry.get("plan"), base, f"plan {identifier}")
        digest = entry["plan"]["sha256"]
        require(digest not in physical, f"plan {identifier}: same CSV as {physical.get(digest)}; keep one physical id and alias roles")
        physical[digest] = identifier
        try:
            process.check_plan(path, config)
            tasks, pattern, fingerprint = evidence.read_plan(path, config)
        except ValueError as error:
            raise FreezeError(f"plan {identifier}: {error}") from error
        static = not pattern
        if "static" in entry:
            require(entry["static"] is static, f"plan {identifier}: declared static flag differs from its CSV")
        prediction = entry.get("prediction")
        require(isinstance(prediction, dict), f"plan {identifier}: prediction required")
        plans[identifier] = dict(id=identifier, k=k, config=config, path=path, sha256=digest, fingerprint=fingerprint,
                                 static=static, switches=len(pattern), clocks=plan_clocks(path),
                                 prediction={key: positive(prediction.get(key), f"plan {identifier} predicted {key}")
                                             for key in ("time_ms", "energy_mj")})
    return plans


def check_controls(freeze, plans):
    controls = {}
    for name, clock in (("reference_by_k", 1410), ("unlocked_by_k", 0)):
        table = freeze.get(name)
        require(isinstance(table, dict) and set(table) == {str(k) for k in KS}, f"{name}: exactly K8/16/32 required")
        for key, identifier in table.items():
            plan = plans.get(identifier)
            require(plan is not None and plan["k"] == int(key), f"{name}[{key}]: plan of the same K required (no borrowing)")
            require(plan["static"] and all(values == {clock} for values in plan["clocks"].values()),
                    f"{name}[{key}]: every task must request {clock} MHz")
        controls[name] = {int(key): value for key, value in table.items()}
    return controls


def check_roles(freeze, plans):
    roles = freeze.get("roles")
    require(isinstance(roles, list), "roles: list required")
    seen = {}
    for index, role in enumerate(roles):
        require(isinstance(role, dict), f"roles[{index}]: object required")
        k = role.get("k")
        require(k in KS and not isinstance(k, bool), f"roles[{index}]: K must be one of {KS}")
        key = (k, matched(role.get("slack"), SLACKS, "slack"), matched(role.get("prediction_margin"), MARGINS, "prediction_margin"))
        require(key not in seen, f"roles: duplicate {key}")
        missing = []
        for field in ROLE_IDS + ("dynamic_diagnostic",):
            if field not in role and field == "dynamic_diagnostic":
                continue
            require(field in role, f"role {key}: {field} missing (null with missing_reason is allowed)")
            identifier = role[field]
            if identifier is None:
                missing.append(field)
                continue
            plan = plans.get(identifier)
            require(plan is not None and plan["k"] == k, f"role {key}: {field} must name a plan of the same K")
            if field in ("static_pick", "mean_control"):
                require(plan["static"], f"role {key}: {field} must be a static plan")
            if field in ("dynamic_pick", "dynamic_diagnostic"):
                require(not plan["static"], f"role {key}: {field} must be a dynamic plan")
        reason = role.get("missing_reason")
        if missing and missing != ["dynamic_diagnostic"]:
            explained = isinstance(reason, str) and reason.strip() or isinstance(reason, dict) and all(
                isinstance(reason.get(field), str) and reason[field].strip() for field in missing if field != "dynamic_diagnostic")
            require(explained, f"role {key}: null {missing} without missing_reason")
        seen[key] = dict(role, k=k, slack=key[1], prediction_margin=key[2], primary=key[1] == 0.05 and key[2] == 0.0)
    expected = {(k, s, m) for k in KS for s in SLACKS for m in MARGINS}
    require(set(seen) == expected, f"roles: missing {sorted(expected - set(seen))}")
    return [seen[key] for key in sorted(seen)]


def check_orders(freeze, plans):
    orders = freeze.get("block_orders")
    require(freeze.get("blocks") == 5 and not isinstance(freeze.get("blocks"), bool), "blocks must be 5")
    require(isinstance(orders, dict) and set(orders) == set(BLOCKS), "block_orders: exactly blocks 1..5 required")
    for block in BLOCKS:
        order = orders[block]
        require(isinstance(order, list) and len(order) == len(plans) and set(order) == set(plans),
                f"block {block}: every physical plan exactly once required")
    return {block: list(orders[block]) for block in BLOCKS}


def tiny_gates(api, freeze, runtime, check):
    gates = freeze.get("tiny_gates_by_k")
    require(isinstance(gates, dict) and set(gates) == {str(k) for k in KS}, "tiny_gates_by_k: exactly K8/16/32 required")
    for key, gate in gates.items():
        require(isinstance(gate, dict) and set(gate) == TINY_KEYS, f"tiny gate K{key}: existing evidence tiny_gate keys required")
        if check:
            parent = dict(source_sha256=api["process"].sha(runtime["driver_source"]),
                          binary_sha256=api["process"].sha(runtime["binary"]), config=campaign_config(int(key)))
            result = api["evidence"].validate_reference_gate(gate, parent)
            require(result.get("status") == "VALID_TINY_REFERENCE_GATE", f"tiny gate K{key}: {result.get('errors')}")
    return {int(key): gate for key, gate in gates.items()}


def load_freeze(api, path, sha256, *, allow_synthetic=False, check_tiny=True):
    """Read and check the complete freeze; raise FreezeError on any gap."""
    require(isinstance(sha256, str) and HEX.fullmatch(sha256) is not None, "freeze SHA must be full lowercase hex")
    path = Path(path).resolve(strict=True)
    require(api["process"].sha(path) == sha256, "freeze bytes differ from the caller's SHA")
    freeze = load_document(api, path, "freeze")
    require(freeze.get("schema_version") == 1 and freeze.get("kind") == "boundary_campaign_freeze", "freeze kind/version mismatch")
    require(freeze.get("status") == "FROZEN", "freeze status must be FROZEN")
    synthetic = freeze.get("synthetic", False)
    require(isinstance(synthetic, bool), "freeze synthetic flag must be Boolean")
    require(not synthetic or allow_synthetic, "SYNTHETIC freeze requires the explicit synthetic flag")
    base = path.parent
    runtime = check_runtime(api, freeze, base, synthetic)
    model_path = bound(api, freeze.get("model"), base, "model")
    check_model(api, model_path)
    plans = check_plans(api, freeze, base)
    controls = check_controls(freeze, plans)
    roles = check_roles(freeze, plans)
    orders = check_orders(freeze, plans)
    gates = tiny_gates(api, freeze, runtime, check_tiny)
    require(freeze.get("clock_coverage_policy") == COVERAGE, f"clock_coverage_policy must be exactly {COVERAGE}")
    references = [(freeze[name], name) for name in ("runtime_binding", "approved_runtime", "model")]
    references += [(entry["plan"], f"plan {entry['id']}") for entry in freeze["plans"]]
    return dict(path=path, sha256=sha256, base=base, freeze=freeze, synthetic=synthetic, runtime=runtime, model=model_path,
                plans=plans, reference_by_k=controls["reference_by_k"], unlocked_by_k=controls["unlocked_by_k"],
                roles=roles, orders=orders, tiny_gates=gates, references=references)


def recheck(api, context):
    """All freeze inputs must still have their frozen bytes."""
    require(api["process"].sha(context["path"]) == context["sha256"], "freeze changed after it was read")
    for reference, label in context["references"]:
        bound(api, reference, context["base"], label)


def flat_order(context):
    return [(block, position, identifier) for block in BLOCKS for position, identifier in enumerate(context["orders"][block])]


def node_gpus(node):
    result = {}
    for device in node["devices"]:
        entry = {"uuid": device["uuid"], "pci_bus": device["pci_bus_id"]}
        if "cuda_memory_total_bytes" in device:
            entry["cuda_total_bytes"] = device["cuda_memory_total_bytes"]
        result[str(device["cuda_index"])] = entry
    return result


def expected_for(api, context, identifier, wrapper, contract, node):
    """The evidence gate's expected document, rebuilt from the freeze alone."""
    process, evidence = api["process"], api["evidence"]
    plan, runtime = context["plans"][identifier], context["runtime"]
    wrapper = Path(wrapper)
    return dict(stage="timing", synthetic=context["synthetic"], contract_sha256=process.sha(contract),
                source_path=str(runtime["driver_source"]), source_sha256=process.sha(runtime["driver_source"]),
                binary_path=str(runtime["binary"]), binary_sha256=process.sha(runtime["binary"]),
                plan_path=str(wrapper / "plan.csv"), plan_sha256=plan["sha256"], structure_sha256=plan["fingerprint"],
                config=plan["config"], node_gpus=node_gpus(node), clock_coverage_policy=dict(COVERAGE),
                tiny_gate=context["tiny_gates"][plan["k"]],
                expected_argv=evidence.expected_argv(runtime["binary"], wrapper / "plan.csv", wrapper / "application", plan["config"]))


def measured(receipt, config):
    """Measured counter window(s); warm-up excluded, inner repeats averaged."""
    raw = receipt["raw"]
    rows = [raw[i] if i in raw else raw[str(i)] for i in range(config["warmup"], config["warmup"] + config["repeats"])]
    return {"time_ms": sum(r["time_ms"] for r in rows) / len(rows), "energy_mj": sum(r["energy_mj"] for r in rows) / len(rows),
            "measured_iterations": len(rows)}


def budget(context, budget_seconds):
    """Composition from frozen predictions; never a walltime guarantee."""
    replays_per_process = TIMING["warmup"] + TIMING["repeats"]
    per_k = {}
    for plan in context["plans"].values():
        item = per_k.setdefault(plan["k"], {"physical_plans": 0, "predicted_replay_seconds": 0.0})
        item["physical_plans"] += 1
        item["predicted_replay_seconds"] += len(BLOCKS) * replays_per_process * plan["prediction"]["time_ms"] / 1000
    processes = len(BLOCKS) * len(context["plans"])
    replay_seconds = sum(item["predicted_replay_seconds"] for item in per_k.values())
    waits = processes * replays_per_process * INITIAL_CLOCK_WAIT_S
    return {
        "physical_plans": len(context["plans"]), "blocks": len(BLOCKS), "processes": processes,
        "replays": processes * replays_per_process, "replays_per_process": "1 warm-up + 1 measured, same process",
        "per_k": {str(k): per_k[k] for k in sorted(per_k)},
        "predicted_replay_seconds": replay_seconds,
        "declared_initial_clock_wait_seconds": waits,
        "predicted_lower_bound_seconds": replay_seconds + waits,
        "not_predicted": ["process start, ~10 GiB allocation and generators per GPU, workspace query, NVML/CUDA init",
                          "per-replay CUDASTF context and logical-data setup", "cleanup clock reset (<=5 s timeout per process)",
                          "CPU evidence validation including tiny-gate recomputation per run", "I/O"],
        "budget_seconds": budget_seconds,
        "budget_covers_predicted_lower_bound": budget_seconds >= replay_seconds + waits,
        "scope": "composition from frozen predictions; not a walltime guarantee",
    }
