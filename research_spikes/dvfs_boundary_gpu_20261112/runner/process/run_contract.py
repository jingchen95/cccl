#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Identity-bound process collection only; never a numerical/formal analyser.

Default CLI operation is a preview. Actual GPU execution is not part of this
module's CPU tests. Timing needs the coordinator's prospective-freeze validator.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time


DRIVER_SOURCE_SHA256 = "7e221c1dbb38bb7bb81bc6c872737180bf4cfc0151559fd4b975c515ba4d1b9d"
DRIVER_BINARY_SHA256 = "38e98e80f9e11c9969aba07ca4696185dfb323092696f872f81c3e1b93e92db8"
FRONTEND_RECEIPT_SHA256 = "5ca461b7977116974e5a2e0bfc293783494ae3d6b8f0b6a73c60ecccd3836893"
DEPENDENCY_MANIFEST_SHA256 = "cba73b2ac9b0841f7f48da0a96a29da7183364c00e97534ad4ca7562f09a14bb"
TERMINATION_GRACE_SECONDS = 2
CLEANUP_TIMEOUT_SECONDS = 5
CONFIG_INTS = ("rows", "nnz_per_row", "features", "batches", "gpus", "slots_per_gpu", "propagation_steps", "dense_steps", "warmup", "repeats", "clock_sample_ms")
CONFIG_BOOLS = ("trace", "verify", "dump_full", "allow_clocks")
PLAN_HEADER = ("task_id", "kind", "batch", "step", "slot", "gpu", "lane", "region_id", "frequency_mhz", "rows", "nnz", "features")
HEX = re.compile(r"[0-9a-f]{64}\Z")
UUID = re.compile(r"GPU-[0-9a-fA-F-]+\Z")
PCI = re.compile(r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\Z")


class ContractError(ValueError):
    pass


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, document):
    Path(path).write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path):
    try:
        return json.loads(Path(path).read_text(), object_pairs_hook=no_duplicate_keys)
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"unreadable JSON {path}: {error}") from error


def reference(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha(path)}


def check_reference(item, base, label):
    if not isinstance(item, dict) or set(item) != {"path", "sha256"} or not isinstance(item.get("path"), str):
        raise ContractError(f"{label}: expected path/full-sha reference")
    if not isinstance(item["sha256"], str) or not HEX.fullmatch(item["sha256"]):
        raise ContractError(f"{label}: sha256 must be full lowercase hex")
    path = Path(item["path"])
    path = path if path.is_absolute() else Path(base) / path
    try:
        path = path.resolve(strict=True)
        if not path.is_file() or sha(path) != item["sha256"]:
            raise ContractError(f"{label}: missing or changed file {path}")
    except OSError as error:
        raise ContractError(f"{label}: missing or unreadable {path}") from error
    return path


def check_config(config):
    if not isinstance(config, dict) or set(config) != set(CONFIG_INTS + CONFIG_BOOLS):
        raise ContractError("config must contain exactly the declared CLI fields")
    for key in CONFIG_INTS:
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if key in {"warmup", "clock_sample_ms"} else 1):
            raise ContractError(f"invalid integer config: {key}")
    if config["clock_sample_ms"] > 1000:
        raise ContractError("clock_sample_ms exceeds driver limit")
    for key in CONFIG_BOOLS:
        if not isinstance(config[key], bool):
            raise ContractError(f"invalid Boolean config: {key}")
    if config["dump_full"] and (not config["verify"] or config["rows"] * config["features"] * config["batches"] > 1000000):
        raise ContractError("dump_full requires tiny verification")
    if config["rows"] * config["nnz_per_row"] > 2147483647:
        raise ContractError("CSR exceeds int32 capacity")
    if config["features"] ** 2 > 2147483647 or config["batches"] * (config["propagation_steps"] + config["dense_steps"]) > 2147483647:
        raise ContractError("weights or task identities exceed driver int32 capacity")
    return config


def build_argv(config, binary_path, plan_path, application_output):
    check_config(config)
    argv = [str(binary_path), "--plan", str(plan_path), "--output", str(application_output)]
    for key in CONFIG_INTS:
        argv += ["--" + key.replace("_", "-"), str(config[key])]
    for key in ("trace", "verify", "dump_full"):
        if config[key]:
            argv.append("--" + key.replace("_", "-"))
    if not config["allow_clocks"]:
        argv.append("--no-clocks")
    return argv


def check_plan(path, config):
    """Reject shape/order/slot changes before invoking even a valid binary."""
    check_config(config)
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(PLAN_HEADER):
            raise ContractError("plan schema differs from driver")
        rows = list(reader)
    total_steps = config["propagation_steps"] + config["dense_steps"]
    if len(rows) != config["batches"] * total_steps:
        raise ContractError("plan task coverage differs from config")
    seen, next_steps, previous_batch, phase_regions, region_owners = set(), {}, {}, {}, {}
    for row in rows:
        if set(row) != set(PLAN_HEADER) or None in row:
            raise ContractError("invalid CSV row width")
        try:
            values = {key: int(row[key]) for key in PLAN_HEADER if key != "kind"}
        except (ValueError, TypeError) as error:
            raise ContractError("non-integer plan field") from error
        if any(str(values[key]) != row[key] for key in values):
            raise ContractError("noncanonical integer plan field")
        batch, step, gpu = values["batch"], values["step"], values["gpu"]
        if not 0 <= batch < config["batches"] or not 0 <= step < total_steps or gpu != batch % config["gpus"]:
            raise ContractError("plan batch/step/GPU ownership mismatch")
        expected_slot = gpu * config["slots_per_gpu"] + (batch // config["gpus"]) % config["slots_per_gpu"]
        if values["slot"] != expected_slot or values["lane"] != 0:
            raise ContractError("plan slot/lane mismatch")
        if values["task_id"] != batch * total_steps + step or values["task_id"] in seen:
            raise ContractError("duplicate or wrong task identity")
        seen.add(values["task_id"])
        if step != next_steps.get(batch, 0):
            raise ContractError("reordered or missing step")
        next_steps[batch] = step + 1
        if step == 0:
            old = previous_batch.get(gpu)
            if old is not None and (old >= batch or next_steps[old] != total_steps):
                raise ContractError("per-GPU submission order mismatch")
            previous_batch[gpu] = batch
        if row["kind"] != ("spmm" if step < config["propagation_steps"] else "gemm"):
            raise ContractError("phase kind mismatch")
        if (values["rows"], values["nnz"], values["features"]) != (config["rows"], config["nnz_per_row"], config["features"]):
            raise ContractError("plan shape mismatch")
        if values["frequency_mhz"] < 0 or values["region_id"] < 0:
            raise ContractError("negative clock or region")
        phase = int(step >= config["propagation_steps"])
        owner = (batch, phase, values["frequency_mhz"])
        region = (gpu, values["region_id"])
        if region in region_owners and region_owners[region] != owner:
            raise ContractError("region spans batches/phases/clocks")
        region_owners[region] = owner
        phase_key = (batch, phase)
        if phase_key in phase_regions and phase_regions[phase_key] != region:
            raise ContractError("phase spans regions")
        phase_regions[phase_key] = region
    if set(previous_batch) != set(range(config["gpus"])):
        raise ContractError("not every allocated GPU appears")


def approved_identity(binding, base):
    expected = {"source_sha256": DRIVER_SOURCE_SHA256, "binary_sha256": DRIVER_BINARY_SHA256,
                "frontend_receipt_sha256": FRONTEND_RECEIPT_SHA256,
                "dependency_manifest_sha256": DEPENDENCY_MANIFEST_SHA256, "dependency_count": 1088}
    if binding.get("approved_runtime") is None:
        return expected
    path = check_reference(binding["approved_runtime"], base, "approved compile identity")
    document = load_json(path)
    if not isinstance(document, dict) or document.get("schema_version") != 1 or document.get("kind") != "boundary_approved_runtime" \
            or document.get("status") != "APPROVED_COMPILE_IDENTITY_NOT_GPU_VALIDATED":
        raise ContractError("invalid explicit approved compile identity")
    for key in ("source_sha256", "binary_sha256", "frontend_receipt_sha256", "dependency_manifest_sha256"):
        if not isinstance(document.get(key), str) or not HEX.fullmatch(document[key]):
            raise ContractError(f"approved compile identity lacks full {key}")
    count = document.get("dependency_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ContractError("approved compile dependency_count must be positive")
    return {key: document[key] for key in expected}


def check_binding(binding_ref, base, synthetic):
    path = check_reference(binding_ref, base, "runtime binding")
    binding = load_json(path)
    if not isinstance(binding, dict) or binding.get("schema_version") != 1 or binding.get("kind") != "boundary_runtime_binding" or binding.get("synthetic") is not synthetic:
        raise ContractError("runtime binding kind/version/synthetic mismatch")
    binary = check_reference(binding.get("binary"), path.parent, "binary")
    if not os.access(binary, os.X_OK):
        raise ContractError("bound binary is not executable")
    source = check_reference(binding.get("driver_source"), path.parent, "driver source")
    manifest = check_reference(binding.get("dependency_manifest"), path.parent, "dependency manifest")
    receipt = check_reference(binding.get("build_receipt"), path.parent, "build receipt")
    dependency_doc = load_json(manifest)
    dependencies = dependency_doc.get("files") if isinstance(dependency_doc, dict) else None
    if not isinstance(dependencies, dict) or not dependencies:
        raise ContractError("no included dependency hashes")
    mappings = binding.get("path_map", {})
    if not isinstance(mappings, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in mappings.items()):
        raise ContractError("invalid explicit dependency path map")
    if set(mappings) - set(dependencies):
        raise ContractError("dependency path map contains unknown original files")
    for old, digest in dependencies.items():
        check_reference({"path": mappings.get(old, old), "sha256": digest}, manifest.parent, f"dependency {old}")
    if synthetic:
        with binary.open("rb") as stream:
            shebang = stream.readline(1024)
        if binding["binary"]["sha256"] == DRIVER_BINARY_SHA256 or not re.fullmatch(rb"#![^\n]*python(?:3(?:\.\d+)?)?\r?\n", shebang):
            raise ContractError("synthetic collection accepts Python fixtures, not the actual GPU binary")
    if not synthetic:
        expected = approved_identity(binding, path.parent)
        if binding["binary"]["sha256"] != expected["binary_sha256"] or binding["driver_source"]["sha256"] != expected["source_sha256"]:
            raise ContractError("real binding does not name the approved driver source/binary")
        if binding["dependency_manifest"]["sha256"] != expected["dependency_manifest_sha256"] or len(dependencies) != expected["dependency_count"]:
            raise ContractError("real included-dependency manifest differs from approved build")
        if binding["build_receipt"]["sha256"] != expected["frontend_receipt_sha256"]:
            raise ContractError("real front-end receipt differs from approved build")
        build = load_json(receipt)
        if not isinstance(build, dict) or build.get("status") != "COMPILED_ONLY_NOT_GPU_VALIDATED" or build.get("source_unchanged_after_compile") is not True:
            raise ContractError("front-end build is not a complete immutable compilation")
        if expected["source_sha256"] not in build.get("source_hashes", {}).values():
            raise ContractError("front-end receipt does not bind the actual driver source")
    return {"binary": binary, "driver_source": source, "binding": path, "dependencies": len(dependencies)}


def frontend_binding(receipt_path, dependency_manifest, binary_path, source_path, path_map=None, approved_runtime=None):
    """Describe the existing approved compile, with explicit relocation only.

    This writes nothing and does not launch the binary. check_binding() must
    subsequently verify every runtime file at the selected node/path.
    """
    receipt_ref, dependency_ref = reference(receipt_path), reference(dependency_manifest)
    binary_ref, source_ref = reference(binary_path), reference(source_path)
    result = {"schema_version": 1, "kind": "boundary_runtime_binding", "synthetic": False,
              "binary": binary_ref, "driver_source": source_ref, "build_receipt": receipt_ref,
              "dependency_manifest": dependency_ref, "path_map": path_map or {}}
    if approved_runtime is not None:
        result["approved_runtime"] = reference(approved_runtime)
    expected = approved_identity(result, Path(receipt_path).resolve().parent)
    checks = ((receipt_ref, expected["frontend_receipt_sha256"]), (dependency_ref, expected["dependency_manifest_sha256"]),
              (binary_ref, expected["binary_sha256"]), (source_ref, expected["source_sha256"]))
    if any(item["sha256"] != digest for item, digest in checks):
        raise ContractError("front-end artifacts do not match the approved compile")
    return result


def parse_time(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError, AttributeError) as error:
        raise ContractError("invalid UTC allocation time") from error
    if parsed.tzinfo is None:
        raise ContractError("allocation time must have a timezone")
    return parsed.astimezone(timezone.utc)


def check_live_scope(node, environment, synthetic):
    if synthetic:
        return
    allocation = node.get("allocation", {})
    if not isinstance(allocation, dict):
        raise ContractError("invalid scheduler allocation record")
    key = {"oar": "OAR_JOB_ID", "slurm": "SLURM_JOB_ID"}.get(allocation.get("scheduler"))
    if not key or not allocation.get("job_id") or str(environment.get(key, "")) != str(allocation["job_id"]):
        raise ContractError("not in the node receipt's allocated scheduler job")
    if allocation.get("hostname") != socket.gethostname():
        raise ContractError("not on the node receipt's hostname")
    now = datetime.now(timezone.utc)
    if not parse_time(node.get("valid_from_utc")) <= now <= parse_time(node.get("valid_until_utc")):
        raise ContractError("node allocation receipt outside its valid time")


def check_node(node_ref, base, config, environment, synthetic):
    path = check_reference(node_ref, base, "allocated node receipt")
    node = load_json(path)
    status = "SYNTHETIC_ALLOCATED_NODE" if synthetic else "ALLOCATED_NODE_VERIFIED"
    if not isinstance(node, dict) or node.get("schema_version") != 1 or node.get("kind") != "boundary_allocated_node" or node.get("status") != status or node.get("synthetic") is not synthetic:
        raise ContractError("invalid allocated node receipt")
    devices = node.get("devices")
    if not isinstance(devices, list) or len(devices) != config["gpus"] or any(not isinstance(device, dict) for device in devices):
        raise ContractError("node device count mismatch")
    indices = [d.get("cuda_index") for d in devices]
    if any(isinstance(i, bool) or not isinstance(i, int) for i in indices) or sorted(indices) != list(range(config["gpus"])):
        raise ContractError("node CUDA indices are not exact contiguous visible indices")
    for field, pattern in (("uuid", UUID), ("pci_bus_id", PCI)):
        values = [d.get(field) for d in devices]
        if any(not isinstance(v, str) or not pattern.fullmatch(v) for v in values):
            raise ContractError(f"node {field} mapping is missing or duplicated")
        normalized = [value.lower() for value in values] if field == "uuid" else [
            tuple(int(part, 16) for part in value.replace(".", ":").split(":")) for value in values
        ]
        if len(values) != len(set(normalized)):
            raise ContractError(f"node {field} mapping is missing or duplicated")
    for device in devices:
        if not isinstance(device.get("name"), str) or "A100" not in device["name"]:
            raise ContractError("node is not the declared A100 platform")
        memory = device.get("memory_total_bytes")
        if isinstance(memory, bool) or not isinstance(memory, int) or memory <= 0:
            raise ContractError("node capacity must be actual positive bytes")
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        if key not in node.get("environment", {}) or node["environment"][key] != environment.get(key):
            raise ContractError(f"node visibility environment mismatch: {key}")
    # Allocation identity comes from this runner's live scheduler environment,
    # never from a child-environment override supplied by the contract.
    check_live_scope(node, os.environ, synthetic)
    return node


def check_supported_clocks(plan, config, node):
    if not config["allow_clocks"]:
        return
    requested = {gpu: set() for gpu in range(config["gpus"])}
    with Path(plan).open(newline="") as stream:
        for row in csv.DictReader(stream):
            frequency = int(row["frequency_mhz"])
            if frequency:
                requested[int(row["gpu"])].add(frequency)
    for device in node["devices"]:
        needed = requested[device["cuda_index"]]
        if not needed:
            continue
        supported = device.get("supported_graphics_clocks_mhz")
        if not isinstance(supported, list) or not supported or any(isinstance(f, bool) or not isinstance(f, int) or f <= 0 for f in supported):
            raise ContractError("node supported graphics-clock table is missing or invalid")
        if len(set(supported)) != len(supported) or needed - set(supported):
            raise ContractError(f"unsupported requested graphics clocks on visible GPU {device['cuda_index']}: {sorted(needed - set(supported))}")


def process_environment(declared, synthetic):
    if not isinstance(declared, dict) or any(not isinstance(k, str) or not (v is None or isinstance(v, str)) for k, v in declared.items()):
        raise ContractError("environment must map names to exact strings or null")
    effective = dict(os.environ)
    for key, value in declared.items():
        if key.startswith(("OAR_", "SLURM_", "PBS_")) and value != os.environ.get(key):
            raise ContractError(f"cannot override live allocation environment: {key}")
        if value is None:
            effective.pop(key, None)
        else:
            effective[key] = value
    relevant = {k: v for k, v in effective.items() if k.startswith(("CUDA_", "NVIDIA_", "CUBLAS_", "CUSPARSE_", "LD_")) or k == "PATH"}
    if not synthetic and set(relevant) - set(declared):
        raise ContractError(f"unbound execution environment: {sorted(set(relevant) - set(declared))}")
    return effective, relevant


def cleanup_argv(document, base, node, synthetic):
    if document is None:
        return None
    if not isinstance(document, dict) or not isinstance(document.get("argv"), list) or not document["argv"]:
        raise ContractError("invalid cleanup command")
    argv = document["argv"]
    if any(not isinstance(value, str) or not value for value in argv) or not Path(argv[0]).is_absolute():
        raise ContractError("cleanup argv must be explicit with an absolute executable")
    files = document.get("files")
    if not isinstance(files, list) or not files:
        raise ContractError("cleanup executable/script identities are required")
    checked = [check_reference(item, base, "cleanup input") for item in files]
    if Path(argv[0]).resolve() not in checked:
        raise ContractError("cleanup executable is not identity-bound")
    if not os.access(argv[0], os.X_OK):
        raise ContractError("bound cleanup is not executable")
    uuids = [d["uuid"] for d in sorted(node["devices"], key=lambda d: d["cuda_index"])]
    if document.get("gpu_uuids") != uuids:
        raise ContractError("cleanup GPU scope differs from allocated UUIDs")
    if not synthetic and (Path(argv[0]).name != "nvidia-smi" or argv[1:] != ["--id=" + ",".join(uuids), "--reset-gpu-clocks"]):
        raise ContractError("real cleanup is restricted to reset clocks of exactly the allocated UUIDs")
    if synthetic:
        with Path(argv[0]).open("rb") as stream:
            if not re.fullmatch(rb"#![^\n]*python(?:3(?:\.\d+)?)?\r?\n", stream.readline(1024)):
                raise ContractError("synthetic cleanup accepts Python fixtures only")
    return argv


def make_contract(binding, node, plan, config, stage="diagnostic", synthetic=False, environment=None, cleanup=None, **extra):
    """Create a reviewable document; this does not validate or execute it."""
    result = {"schema_version": 1, "kind": "boundary_process_contract", "synthetic": synthetic,
              "stage": stage, "runtime_binding": reference(binding), "node_receipt": reference(node),
              "plan": reference(plan), "config": check_config(config), "runner_sha256": sha(__file__),
              "environment": environment or {}, "cleanup": cleanup}
    result.update(extra)
    return result


def check_timeout(document, node, synthetic, require_timeout_fit=True):
    timeout = document.get("timeout_seconds")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0):
        raise ContractError("timeout_seconds must be finite positive seconds")
    if not synthetic:
        if timeout is None:
            raise ContractError("real process timeout is required")
        remaining = (parse_time(node.get("valid_until_utc")) - datetime.now(timezone.utc)).total_seconds()
        if require_timeout_fit and timeout + TERMINATION_GRACE_SECONDS + CLEANUP_TIMEOUT_SECONDS + 1 > remaining:
            raise ContractError("real process timeout plus cleanup grace must fit the current allocation")


def inspect_contract(path, expected_sha, allow_synthetic=False, *, require_timeout_fit=True):
    path = Path(path).resolve(strict=True)
    if not isinstance(expected_sha, str) or not HEX.fullmatch(expected_sha) or sha(path) != expected_sha:
        raise ContractError("contract full SHA mismatch")
    doc = load_json(path)
    if not isinstance(doc, dict) or doc.get("schema_version") != 1 or doc.get("kind") != "boundary_process_contract":
        raise ContractError("contract kind/version mismatch")
    synthetic = doc.get("synthetic")
    if not isinstance(synthetic, bool) or synthetic and not allow_synthetic:
        raise ContractError("SYNTHETIC requires the explicit self-test flag")
    if doc.get("runner_sha256") != sha(__file__):
        raise ContractError("runner source changed after contract construction")
    if doc.get("stage") not in {"verification", "calibration", "diagnostic", "timing"}:
        raise ContractError("unknown process stage")
    config = check_config(doc.get("config"))
    if (doc["stage"] == "verification") != config["verify"]:
        raise ContractError("verification stage/driver flag mismatch")
    if doc["stage"] == "timing" and (config["trace"] or config["dump_full"] or config["clock_sample_ms"] == 0):
        raise ContractError("timing requires trace/dump off and in-load clock sampling")
    binding = check_binding(doc.get("runtime_binding"), path.parent, synthetic)
    plan = check_reference(doc.get("plan"), path.parent, "plan")
    check_plan(plan, config)
    environment, relevant_environment = process_environment(doc.get("environment"), synthetic)
    node = check_node(doc.get("node_receipt"), path.parent, config, environment, synthetic)
    check_supported_clocks(plan, config, node)
    cleanup = cleanup_argv(doc.get("cleanup"), path.parent, node, synthetic)
    if not synthetic and config["allow_clocks"] and cleanup is None:
        raise ContractError("real clock control requires allocated-UUID cleanup")
    additional = doc.get("additional_artifacts", [])
    if not isinstance(additional, list):
        raise ContractError("additional_artifacts must be a reference list")
    for index, item in enumerate(additional):
        check_reference(item, path.parent, f"additional artifact {index}")
    if doc["stage"] == "timing":
        check_reference(doc.get("freeze"), path.parent, "prospective freeze")
    check_timeout(doc, node, synthetic, require_timeout_fit)
    return {"contract": doc, "path": path, "binding": binding, "plan": plan, "config": config,
            "node": node, "environment": environment, "relevant_environment": relevant_environment, "cleanup_argv": cleanup}


def wrapper_code(application_code, interrupted=None):
    if interrupted:
        return 128 + interrupted
    if application_code is None:
        return 2
    return 128 - application_code if application_code < 0 else application_code


def run_contract(contract_path, contract_sha256, output, *, allow_synthetic=False, execute=False, pre_launch_validator=None):
    """Collect one process. The optional validator returns issue strings.

    The coordinator must supply pre_launch_validator for timing. It must validate
    the actual prospective freeze/order/role, not merely a status label.
    """
    if not execute:
        context = inspect_contract(contract_path, contract_sha256, allow_synthetic)
        return {"status": "PREVIEW_ONLY", "formal_result": False, "stage": context["contract"]["stage"],
                "binary": str(context["binding"]["binary"]), "config": context["config"]}
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = {"schema_version": 1, "status": "PREFLIGHT_PENDING", "formal_result": False,
              "application_returncode": None, "wrapper_exit_code": 2, "started_utc": utc_now(),
              "contract_sha256": contract_sha256, "issues": [], "cleanup": {"status": "NOT_ARMED"}}
    (output / "exit_code.txt").write_text("NOT_LAUNCHED\n")
    dump(output / "process_result.json", result)
    context = None
    child = None
    interrupted = []
    interruption_time = []
    previous_handlers = {}
    copied_hashes = {}
    cleanup_armed = False
    try:
        context = inspect_contract(contract_path, contract_sha256, allow_synthetic)
        doc = context["contract"]
        result["synthetic"] = doc["synthetic"]
        result["stage"] = doc["stage"]
        if doc["stage"] == "timing" and pre_launch_validator is None:
            raise ContractError("timing needs the coordinator's prospective-freeze validator")
        shutil.copyfile(context["path"], output / "contract.json")
        shutil.copyfile(context["plan"], output / "plan.csv")
        copied_hashes = {name: sha(output / name) for name in ("contract.json", "plan.csv")}
        argv = build_argv(context["config"], context["binding"]["binary"], output / "plan.csv", output / "application")
        dump(output / "argv.json", argv)
        copied_hashes["argv.json"] = sha(output / "argv.json")
        invocation = {"schema_version": 1, "stage": doc["stage"], "synthetic": doc["synthetic"],
                      "contract": reference(context["path"]), "runtime_binding": doc["runtime_binding"],
                      "node_receipt": doc["node_receipt"], "original_plan": reference(context["plan"]),
                      "executed_plan": reference(output / "plan.csv"), "binary": reference(context["binding"]["binary"]),
                      "source": reference(context["binding"]["driver_source"]), "driver_output": str(output / "application"),
                      "config": context["config"], "argv": argv, "environment": context["relevant_environment"],
                      "runtime_dependencies_checked": context["binding"]["dependencies"]}
        dump(output / "invocation.json", invocation)
        copied_hashes["invocation.json"] = sha(output / "invocation.json")
        if pre_launch_validator is not None:
            issues = pre_launch_validator(doc, invocation)
            if not isinstance(issues, list) or issues:
                raise ContractError(f"coordinator pre-launch gate refused: {issues}")
        result["preflight"] = "IDENTITIES_AND_ALLOCATION_MATCH"

        def forward(signum, _frame):
            if not interrupted:
                interrupted.append(signum)
                interruption_time.append(time.monotonic())
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signum)
                except ProcessLookupError:
                    pass

        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, forward)
        with (output / "stdout.log").open("wb") as stdout, (output / "stderr.log").open("wb") as stderr:
            if interrupted:
                raise ContractError("interrupted before launch")
            child = subprocess.Popen(argv, stdout=stdout, stderr=stderr, env=context["environment"], start_new_session=True)
            cleanup_armed = True
            result["application_pid"] = child.pid
            result["application_started_utc"] = utc_now()
            dump(output / "process_result.json", result)
            if interrupted and child.poll() is None:
                os.killpg(child.pid, interrupted[0])
            began = time.monotonic()
            timeout = doc.get("timeout_seconds")
            timed_out = False
            while True:
                try:
                    returncode = child.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    if timeout is not None and time.monotonic() - began >= timeout and not interrupted:
                        timed_out = True
                        forward(signal.SIGTERM, None)
                    if interrupted and time.monotonic() - interruption_time[0] >= TERMINATION_GRACE_SECONDS and child.poll() is None:
                        os.killpg(child.pid, signal.SIGKILL)
            result["timed_out"] = timed_out
        result["application_returncode"] = returncode
        result["application_ended_utc"] = utc_now()
        result["interrupted_signal"] = interrupted[0] if interrupted else None
        (output / "exit_code.txt").write_text(str(returncode) + "\n")
        result["wrapper_exit_code"] = wrapper_code(returncode, result["interrupted_signal"])
        try:
            # The completed process no longer needs its full original timeout
            # budget. The allocation must still be live for postflight/cleanup.
            inspect_contract(contract_path, contract_sha256, allow_synthetic, require_timeout_fit=False)
            for name, expected in copied_hashes.items():
                if sha(output / name) != expected:
                    raise ContractError(f"runner evidence changed during application: {name}")
            result["postflight"] = "IDENTITIES_AND_ALLOCATION_MATCH"
        except (ContractError, OSError) as error:
            result["postflight"] = "FAIL"
            result["issues"].append(str(error))
            if result["wrapper_exit_code"] == 0:
                result["wrapper_exit_code"] = 2
        result["status"] = "PROCESS_COMPLETED_EVIDENCE_PENDING" if result["wrapper_exit_code"] == 0 else "PROCESS_FAILED"
    except Exception as error:
        result["status"] = "PROCESS_FAILED" if child is not None else "PREFLIGHT_REJECTED"
        result["issues"].append(str(error))
        if child is not None:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=TERMINATION_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            result["application_returncode"] = child.returncode
            (output / "exit_code.txt").write_text(str(child.returncode) + "\n")
        result["wrapper_exit_code"] = wrapper_code(result["application_returncode"], interrupted[0] if interrupted else None) or 2
    finally:
        if cleanup_armed and context is not None and context["cleanup_argv"] is not None:
            try:
                check_live_scope(context["node"], os.environ, context["contract"]["synthetic"])
                cleanup = cleanup_argv(context["contract"].get("cleanup"), context["path"].parent,
                                       context["node"], context["contract"]["synthetic"])
                with (output / "cleanup_stdout.log").open("wb") as stdout, (output / "cleanup_stderr.log").open("wb") as stderr:
                    done = subprocess.run(cleanup, stdout=stdout, stderr=stderr, env=context["environment"],
                                          check=False, timeout=CLEANUP_TIMEOUT_SECONDS)
                result["cleanup"] = {"status": "PASS" if done.returncode == 0 else "FAIL", "exit_code": done.returncode, "argv": cleanup}
                if done.returncode and result["wrapper_exit_code"] == 0:
                    result["wrapper_exit_code"] = 2
            except (ContractError, OSError, subprocess.TimeoutExpired) as error:
                result["cleanup"] = {"status": "REFUSED_OR_FAILED", "exit_code": None, "issue": str(error)}
                if result["wrapper_exit_code"] == 0:
                    result["wrapper_exit_code"] = 2
        elif cleanup_armed:
            result["cleanup"] = {"status": "NOT_REQUESTED"}
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        if context is not None and context["contract"]["synthetic"]:
            result["status"] = "SYNTHETIC_" + result["status"]
        if result["wrapper_exit_code"] != 0 and result["status"].endswith("PROCESS_COMPLETED_EVIDENCE_PENDING"):
            result["status"] = "SYNTHETIC_PROCESS_FAILED" if result.get("synthetic") else "PROCESS_FAILED"
        result["ended_utc"] = utc_now()
        dump(output / "process_result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        result = run_contract(args.contract, args.contract_sha256, args.output,
                              allow_synthetic=args.allow_synthetic, execute=args.execute)
        print(json.dumps(result, indent=2))
        return result.get("wrapper_exit_code", 0)
    except (ContractError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
