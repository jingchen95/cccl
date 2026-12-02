#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Validate GCN plans and record a fail-closed executor contract on a reserved node.

This is diagnostic preparation, not a frozen experiment. Application completion is separate
from numerical verification, which additionally requires all checksum/sample comparisons.
Input plans and preparation metadata are never edited.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time


SAMPLES_PER_BATCH = 64
CUDA_ENVIRONMENT = ("CUDA_LAUNCH_BLOCKING", "CUDA_DEVICE_MAX_CONNECTIONS", "CUDASTF_SERIALIZE", "STF_SERIALIZE")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(line for line in stream if not line.startswith("#"))
        fields = reader.fieldnames or []
        rows = list(reader)
    if not fields or len(fields) != len(set(fields)) or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"malformed/duplicate CSV columns: {path}")
    return rows


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def boolean_environment(name, default="0"):
    value = os.environ.get(name, default)
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be exactly 0 or 1")
    return value == "1"


def verify_identity(directory, identity):
    relative = identity["path"]
    if Path(relative).name != relative:
        raise ValueError(f"identity must name a file in the plan directory: {relative}")
    if sha256(directory / relative) != identity["sha256"]:
        raise ValueError(f"plan/manifest SHA256 mismatch: {relative}")


def inspect_plan(path):
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"empty plan: {path.name}")
    for key in ("features", "rows", "nnz", "slot"):
        if key in rows[0] and any(row[key] == "" for row in rows):
            raise ValueError(f"empty {key} column in {path.name}")
    dimensions = {int(row["features"]) for row in rows if row.get("features")}
    if len(dimensions) > 1:
        raise ValueError(f"features differ within {path.name}")
    features = next(iter(dimensions), 256)
    fallback_rows = max(int(row.get("rows") or 0) or 2097152 for row in rows)
    fallback_nnz = 16 if any(int(row.get("nnz") or 0) == 0 for row in rows) else max(int(row["nnz"]) for row in rows)
    tasks, task_ids, shape_of, slots, gpu_sms, regions = set(), set(), {}, {}, {}, {}
    gpus, clocks = set(), set()
    for row in rows:
        task_id = int(row["task_id"])
        if task_id < 0 or task_id in task_ids:
            raise ValueError(f"duplicate/negative task_id: {path.name}")
        task_ids.add(task_id)
        batch, layer, gpu = (int(row[key]) for key in ("batch", "layer", "gpu"))
        lane, sms, clock = (int(row[key]) for key in ("lane", "lane_sms", "frequency_mhz"))
        kind = row["kind"]
        if min(batch, layer, gpu, sms, clock) < 0 or lane not in (0, 1) or kind not in ("spmm", "gemm"):
            raise ValueError(f"invalid task assignment: {path.name}")
        key = (batch, layer, kind)
        if key in tasks:
            raise ValueError(f"duplicate batch/layer/kind: {path.name}")
        predecessor = (batch, layer, "spmm") if kind == "gemm" else (batch, layer - 1, "gemm")
        if (kind == "gemm" or layer > 0) and predecessor not in tasks:
            raise ValueError(f"plan submission order violates the GCN chain: {path.name}")
        tasks.add(key)
        shape = (int(row.get("rows") or 0) or fallback_rows, int(row.get("nnz") or 0) or fallback_nnz)
        if min(*shape, features) <= 0 or shape_of.setdefault(batch, shape) != shape:
            raise ValueError(f"invalid/inconsistent batch shape: {path.name}")
        slot = int(row["slot"]) if row.get("slot") else batch % 4
        if slot < 0 or slots.setdefault(batch, slot) != slot:
            raise ValueError(f"invalid/inconsistent batch slot: {path.name}")
        if gpu_sms.setdefault(gpu, sms) != sms:
            raise ValueError(f"SM split changes within GPU: {path.name}")
        region = int(row["region_id"])
        if region < 0 or regions.setdefault(region, (gpu, lane, clock)) != (gpu, lane, clock):
            raise ValueError(f"region assignment changes within region: {path.name}")
        gpus.add(gpu)
        clocks.add(clock)
    batches = max(batch for batch, _, _ in tasks) + 1
    layers = max(layer for _, layer, _ in tasks) + 1
    expected = {(batch, layer, kind) for batch in range(batches) for layer in range(layers) for kind in ("spmm", "gemm")}
    if tasks != expected:
        raise ValueError(f"incomplete batches/layers: {path.name}")
    if task_ids != set(range(len(rows))):
        raise ValueError(f"task_id must cover 0..N-1: {path.name}")
    remaining = {batch: layers * 2 for batch in range(batches)}
    started, owner = set(), {}
    for row in rows:
        batch = int(row["batch"])
        slot = slots[batch]
        if batch not in started:
            previous = owner.get(slot)
            if previous is not None and remaining[previous]:
                raise ValueError(f"plan submission order violates slot reuse: {path.name}")
            owner[slot] = batch
            started.add(batch)
        remaining[batch] -= 1
    return {
        "name": path.stem, "file": path.name, "sha256": sha256(path), "batches": batches, "layers": layers,
        "rows": max(shape[0] for shape in shape_of.values()), "nnz_per_row": fallback_nnz, "features": features,
        "slots": max(slots.values()) + 1, "gpus": sorted(gpus), "locked_clocks": any(clocks),
        "batch_shapes": [{"batch": batch, "rows": shape_of[batch][0], "nnz_per_row": shape_of[batch][1]} for batch in range(batches)],
    }


def load_plan_set(directory, pattern=""):
    directory = Path(directory).resolve()
    manifest = read_csv(directory / "manifest.csv")
    physical = {}
    for row in manifest:
        if not row.get("file"):
            continue
        filename = row["file"]
        if Path(filename).name != filename or not filename.endswith(".csv") or filename == "manifest.csv":
            raise ValueError(f"invalid manifest file: {filename}")
        if filename in physical or Path(filename).stem != row["plan"]:
            raise ValueError("manifest physical plans must be unique and agree with filenames")
        physical[filename] = row
    if not physical:
        raise ValueError("manifest has no physical plans")
    actual = {path.name for path in directory.glob("*.csv") if path.name != "manifest.csv"}
    if actual != set(physical):
        raise ValueError(f"stale/missing plan CSVs versus manifest: {sorted(actual.symmetric_difference(physical))}")
    stock = [row for row in physical.values() if row["policy"] == "default"]
    if not stock:
        raise ValueError("manifest lacks a stock/default reference")
    max_k = max(int(row["k"]) for row in stock)
    references = [row["plan"] for row in stock if int(row["k"]) == max_k]
    if len(references) != 1:
        raise ValueError("manifest must identify one max-k default reference")
    reference = references[0]
    regex = re.compile(pattern) if pattern else None
    names = [row["plan"] for row in physical.values() if regex is None or regex.search(row["plan"])]
    if not names:
        raise ValueError("PLAN_FILTER matched zero declared plans")
    if reference not in names:
        names.append(reference)
    plans = [inspect_plan(directory / (name + ".csv")) for name in names]
    for plan in plans:
        if len(plan["gpus"]) != int(physical[plan["file"]]["k"]):
            raise ValueError(f"manifest k does not match {plan['name']}")
    first = plans[0]
    for plan in plans[1:]:
        if any(plan[key] != first[key] for key in ("batches", "layers", "features", "batch_shapes")):
            raise ValueError("selected plans describe different GCN workloads")
    preparation_path = directory / "preparation.json"
    preparation = json.loads(preparation_path.read_text()) if preparation_path.exists() else None
    if preparation:
        verify_identity(directory, preparation["manifest"])
        declared = {row["name"]: row for row in preparation["plans"]}
        if set(declared) != {Path(name).stem for name in physical}:
            raise ValueError("preparation plan set differs from manifest")
        for record in preparation["plans"]:
            verify_identity(directory, record["file"])
        for plan in plans:
            if any(plan[key] != preparation["shape"][key] for key in ("rows", "features", "nnz_per_row")):
                raise ValueError("preparation shape differs from executor CSV")
    return directory, reference, plans, preparation


def parse_sidecar(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        key, separator, value = line.partition("=")
        if not separator or key in result:
            raise ValueError(f"malformed/duplicate sidecar field: {path}")
        result[key] = value
    return result


def validate_sidecar(path, plan, repeats, warmup, checksum, trace, clocks, switch_mode, shared_home="gpu"):
    sidecar = parse_sidecar(path)
    expected = {
        "schema_version": "1", "status": "PASS", "plan": plan["name"], "mode": "verification" if checksum else "measurement",
        "input_mode": "batch-reset", "initialization_timing": "inside-window", "repeats": str(repeats),
        "warmup": str(warmup), "trace": str(int(trace)), "allow_clocks": str(int(clocks)),
        "switch_mode": switch_mode, "samples_per_batch": str(SAMPLES_PER_BATCH),
        "warmup_outputs_recorded": "0", "checksum_gpu_work_in_window": str(int(checksum)),
        "checksum_readback_timing": "outside-window" if checksum else "absent",
        **{key: str(plan[key]) for key in ("rows", "nnz_per_row", "features", "batches", "layers", "slots")},
        "batch_shapes": ";".join(f"{shape['batch']}:{shape['rows']}:{shape['nnz_per_row']}" for shape in plan["batch_shapes"]),
    }
    if shared_home != "gpu" or "shared_home" in sidecar:  # binaries before 2026-10-27 do not write the field
        expected["shared_home"] = shared_home
    if any(sidecar.get(key) != value for key, value in expected.items()):
        mismatch = {key: {"expected": value, "actual": sidecar.get(key)} for key, value in expected.items() if sidecar.get(key) != value}
        raise ValueError(f"executor configuration mismatch: {mismatch}")
    return {"path": str(path), "sha256": sha256(path), "values": sidecar}


def driver_library_path(site, temporary):
    if site == "minerva":
        return os.environ.get("GCN_LIBRARY_PATH", str(Path(os.environ.get("CONDA_PREFIX", "/data/users/chjing/miniforge3/envs/cuda-env")) / "lib") + ":/lib/x86_64-linux-gnu")
    driver = os.environ.get("GCN_DRIVER_LIBRARY_DIR")
    if driver is None:
        for executable in ("/sbin/ldconfig", "ldconfig"):
            try:
                result = subprocess.run([executable, "-p"], capture_output=True, text=True, check=False)
            except FileNotFoundError:
                continue
            match = re.search(r"libnvidia-ml\.so\.1\s+.*=>\s+(\S+)", result.stdout)
            if match:
                driver = str(Path(match.group(1)).parent)
                break
    if driver is None:
        raise ValueError("cannot locate NVML driver library; set GCN_DRIVER_LIBRARY_DIR explicitly")
    library = temporary / "lib"
    library.mkdir()
    for name in ("libnvidia-ml.so.1", "libcuda.so.1", "libnvidia-ptxjitcompiler.so.1", "libnvidia-nvvm.so.4", "libnvidia-nvvm.so"):
        candidates = [Path(driver) / name] + sorted(Path(driver).glob(name + ".*"))
        source = next((path for path in candidates if path.exists()), None)
        if source:
            shutil.copyfile(source, library / name)
    if not (library / "libnvidia-ml.so.1").is_file():
        raise ValueError("NVML driver library is missing")
    return str(library) + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")


def validate_raw_runs(runs, plans, repeats, checksum):
    expected = {(plan["name"], repeat): plan for plan in plans for repeat in range(repeats)}
    observed = set()
    for row in read_csv(runs / "raw_runs.csv"):
        key = (row["plan"], int(row["repeat"]))
        if key not in expected or key in observed:
            raise ValueError("unexpected/duplicate raw replay")
        observed.add(key)
        plan = expected[key]
        if any(int(row[field]) != plan[field] for field in ("batches", "layers", "rows", "features", "slots")):
            raise ValueError("raw replay shape/configuration differs from contract")
        if int(row["gpus"]) != len(plan["gpus"]):
            raise ValueError("raw replay GPU count differs from contract")
        if any(not math.isfinite(float(row[field])) or float(row[field]) <= 0 for field in ("time_ms", "energy_mj")):
            raise ValueError("raw replay has non-finite/non-positive time or energy")
    if observed != set(expected):
        raise ValueError("missing expected raw replays")
    if not checksum and any((runs / name).exists() for name in ("checksums.csv", "samples.csv")):
        raise ValueError("measurement produced verification-only outputs")


def validate_completed_app_evidence(directory, run_contract=None, run_status=None):
    """Bind a complete application attempt set to its binary/configuration/sidecar evidence.

    Recovered results use local copied sidecars, never the original node's binary/absolute paths.
    RUNNING is accepted while the runner invokes numerical checking after every application has
    finished. A failed process or missing evidence is always rejected, regardless of output CSVs.
    """
    directory = Path(directory)
    declared = run_contract if run_contract is not None else json.loads((directory / "run_contract.json").read_text())
    status = run_status if run_status is not None else json.loads((directory / "run_status.json").read_text())
    if status.get("status") not in ("RUNNING", "VERIFICATION_PASS", "MEASUREMENTS_COMPLETE_UNVERIFIED"):
        raise ValueError("application status is failed or unsupported")
    plans = {plan["name"]: plan for plan in declared["plans"]}
    names = declared["selected_plans"]
    if len(plans) != len(declared["plans"]) or len(names) != len(set(names)) or set(names) != set(plans):
        raise ValueError("application evidence has inconsistent selected plans")
    if declared["reference_plan"] not in plans:
        raise ValueError("application reference is not selected")
    if sha256(directory / "manifest.csv") != declared["manifest_sha256"]:
        raise ValueError("copied manifest SHA256 differs from the run contract")
    copied = directory / "plans"
    actual_plans = {path.name for path in copied.glob("*.csv") if path.name != "manifest.csv"}
    if actual_plans != {plan["file"] for plan in plans.values()}:
        raise ValueError("copied plan set differs from the run contract")
    for plan in plans.values():
        if Path(plan["file"]).name != plan["file"] or sha256(copied / plan["file"]) != plan["sha256"]:
            raise ValueError("copied plan SHA256 differs from the run contract")
    digest = declared["binary"]["sha256"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("missing/invalid declared binary SHA256")
    environment = (directory / "environment.txt").read_text()
    if re.findall(r"^binary_sha256=([0-9a-f]{64})$", environment, re.MULTILINE) != [digest]:
        raise ValueError("environment binary SHA256 differs from the run contract")
    expected = {(name, False) for name in names} | {(declared["reference_plan"], True)}
    observed = set()
    for record in status["apps"]:
        key = (record["plan"], record["preflight"])
        if type(record["preflight"]) is not bool or key not in expected or key in observed:
            raise ValueError("unexpected/duplicate application evidence")
        observed.add(key)
        if type(record.get("exit_code")) is not int or record["exit_code"] != 0:
            raise ValueError(f"application exit was not zero: {record['plan']}")
        plan = plans[record["plan"]]
        preflight = record["preflight"]
        destination = directory / "preflight" if preflight else directory / "workers/runs"
        path = destination / (record["plan"] + ".execution.txt")
        runtime = validate_sidecar(path, plan, 1 if preflight else declared["expected_repeats"],
                                   0 if preflight else declared["warmup"], declared["checksum"], declared["trace"],
                                   not preflight, declared["switch_mode"], declared.get("shared_home", "gpu"))
        if record["execution"]["sha256"] != runtime["sha256"] or record["execution"]["values"] != runtime["values"]:
            raise ValueError("execution sidecar SHA256/values differ from application evidence")
        argv = record["argv"]
        if not isinstance(argv, list) or not all(isinstance(value, str) for value in argv):
            raise ValueError("application argv is not a string array")
        if argv.count(declared["binary"]["path"]) != 1:
            raise ValueError("application argv differs from declared binary path")
        expected_options = {
            "--plan": str(Path(declared["execution_output_directory"]) / "plans" / plan["file"]),
            "--output": str(Path(declared["execution_output_directory"]) / ("preflight" if preflight else "workers/runs")),
            "--rows": str(plan["rows"]), "--nnz-per-row": str(plan["nnz_per_row"]),
            "--features": str(plan["features"]), "--inflight": str(plan["slots"]),
            "--input-mode": "batch-reset", "--switch-mode": declared["switch_mode"],
            "--shared-home": declared.get("shared_home", "gpu"),
            "--repeats": str(1 if preflight else declared["expected_repeats"]),
            "--warmup": str(0 if preflight else declared["warmup"]),
        }
        for option, value in expected_options.items():
            if argv.count(option) != 1 or argv.index(option) + 1 >= len(argv) or argv[argv.index(option) + 1] != value:
                raise ValueError(f"application argv {option} differs from declared configuration")
        for option, present in (("--checksum", declared["checksum"]), ("--trace", declared["trace"]), ("--no-clocks", preflight)):
            if argv.count(option) != int(present):
                raise ValueError(f"application argv {option} differs from declared mode")
    if observed != expected:
        raise ValueError("missing expected application completion evidence")
    return {"applications": len(observed), "binary_sha256": digest, "execution_sidecars_verified": True}


def execute(args):
    checksum = boolean_environment("CHECKSUM")
    shared_home = os.environ.get("GCN_SHARED_HOME", "gpu")  # host: read-only graph/W in pinned host memory (no D2D peer copies)
    if shared_home not in ("gpu", "host"):
        raise ValueError("GCN_SHARED_HOME must be gpu or host")
    trace = boolean_environment("GCN_TRACE")
    switch_mode = os.environ.get("SWITCH_MODE", "drain")
    if switch_mode not in ("drain", "daemon"):
        raise ValueError("SWITCH_MODE must be drain or daemon")
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"output already exists; choose a NEW directory: {output}")
    binary = args.binary.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"executor is missing/not executable: {binary}")
    directory, reference, plans, preparation = load_plan_set(args.plan_dir, os.environ.get("PLAN_FILTER", ""))
    source_hashes = {str(directory / name): sha256(directory / name) for name in ["manifest.csv"] + [plan["file"] for plan in plans]}
    if preparation:
        source_hashes[str(directory / "preparation.json")] = sha256(directory / "preparation.json")
    output.mkdir(parents=True, exist_ok=False)
    copied = output / "plans"
    copied.mkdir()
    shutil.copyfile(directory / "manifest.csv", output / "manifest.csv")
    shutil.copyfile(directory / "manifest.csv", copied / "manifest.csv")
    for plan in plans:
        shutil.copyfile(directory / plan["file"], copied / plan["file"])
        plan["expected_repeats"] = args.repeats
    if preparation:
        shutil.copyfile(directory / "preparation.json", output / "preparation.json")
    order = list(plans)
    seed = int(os.environ.get("GCN_ORDER_SEED", "0"))
    random.Random(seed).shuffle(order)
    contract = {
        "schema_version": 1, "status": "diagnostic-preparation/not-frozen", "mode": "verification" if checksum else "measurement",
        "checksum": checksum, "input_mode": "batch-reset", "initialization_timing": "inside-window",
        "model_scope": "batch-reset initialization is timed but absent from the existing operator-only predictions; no frozen model-validation claim",
        "reference_plan": reference, "selected_plans": [plan["name"] for plan in plans], "plans": plans,
        "shape": {key: plans[0][key] for key in ("rows", "nnz_per_row", "features")},
        "expected_repeats": args.repeats, "samples_per_batch": SAMPLES_PER_BATCH, "warmup": 1,
        "trace": trace, "switch_mode": switch_mode, "shared_home": shared_home, "plan_filter": os.environ.get("PLAN_FILTER", ""),
        "caller_cuda_environment": {key: os.environ.get(key) for key in CUDA_ENVIRONMENT},
        "order_seed": seed, "execution_order": [plan["name"] for plan in order],
        "source_plan_directory": str(directory), "source_hashes": source_hashes,
        "execution_output_directory": str(output),
        "manifest_sha256": sha256(output / "manifest.csv"),
        "binary": {"path": str(binary), "sha256": sha256(binary)},
        "runner": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__), "site": args.site},
        "preparation_origin": preparation,
        "verification": "application completion is not numerical PASS; compare all declared checksum/sample outputs separately",
        "input_contract": "every batch receives deterministic batch-specific input in both modes; initialization is inside each timed replay; checksum adds reductions/readback only in verification",
    }
    write_json(output / "run_contract.json", contract)
    status = {"status": "RUNNING", "apps": [], "numerically_verified": False}
    write_json(output / "run_status.json", status)
    root_prefix = ["sudo-g5k"] if args.site == "g5k" else ["sudo", "-n"]
    gpu_ids, have_root = [], False
    try:
        query = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, check=True)
        gpu_ids = [value.strip() for value in query.stdout.splitlines() if value.strip()]
        if not gpu_ids or any(gpu >= len(gpu_ids) for plan in plans for gpu in plan["gpus"]):
            raise ValueError("selected plans exceed visible GPU count")
        try:
            have_root = subprocess.run(root_prefix + ["id"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode == 0
        except FileNotFoundError:
            have_root = False
        if not have_root:
            raise ValueError("clock-controlled applications require root permission; --no-clocks is allowed only in preflight")
        with (output / "environment.txt").open("w") as stream:
            stream.write(f"host={os.uname().nodename}\nhave_root=1\nrepeats={args.repeats}\nchecksum={int(checksum)}\n")
            stream.write(f"binary_sha256={contract['binary']['sha256']}\ninput_mode=batch-reset\nshared_home={shared_home}\n")
            subprocess.run(["nvidia-smi", "--query-gpu=index,name,pci.bus_id,driver_version,power.limit,clocks.max.sm", "--format=csv"], stdout=stream, stderr=subprocess.STDOUT, check=True)
        with tempfile.TemporaryDirectory(prefix="planned_gcn_contract_") as temporary_name:
            temporary = Path(temporary_name)
            library_path = driver_library_path(args.site, temporary)
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpu_ids), LD_LIBRARY_PATH=library_path)
            runs = output / "workers/runs"
            runs.mkdir(parents=True)
            if args.site == "minerva":
                # /data is NFS with root_squash: the sudo-run application writes as nobody, so its output directories must
                # be world-writable (Slurm 279446 lost every root-written file and failed on the execution sidecar)
                for path in (output, output / "workers", runs):
                    os.chmod(path, 0o777)

            def application(plan, preflight=False):
                destination = output / "preflight" if preflight else runs
                destination.mkdir(exist_ok=True)
                if args.site == "minerva":
                    os.chmod(destination, 0o777)
                repeats, warmup = (1, 0) if preflight else (args.repeats, 1)
                command = [str(binary), "--plan", str(copied / plan["file"]), "--repeats", str(repeats), "--warmup", str(warmup),
                           "--rows", str(plan["rows"]), "--nnz-per-row", str(plan["nnz_per_row"]), "--features", str(plan["features"]),
                           "--inflight", str(plan["slots"]), "--input-mode", "batch-reset", "--switch-mode", switch_mode,
                           "--shared-home", shared_home, "--output", str(destination)]
                if checksum:
                    command.append("--checksum")
                if trace:
                    command.append("--trace")
                if preflight:
                    command.append("--no-clocks")
                else:
                    command = root_prefix + ["env", "CUDA_VISIBLE_DEVICES=" + environment["CUDA_VISIBLE_DEVICES"],
                                             "LD_LIBRARY_PATH=" + library_path] + [key + "=" + environment[key] for key in CUDA_ENVIRONMENT if key in environment] + command
                record = {"plan": plan["name"], "preflight": preflight, "argv": command,
                          "environment": {key: environment.get(key) for key in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", *CUDA_ENVIRONMENT)}}
                status["apps"].append(record)
                write_json(output / "run_status.json", status)
                label = "preflight" if preflight else plan["name"]
                started = time.monotonic()
                with (output / (label + ".log")).open("w") as log:
                    process = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False)
                record.update(exit_code=process.returncode, elapsed_s=time.monotonic() - started)
                write_json(output / "run_status.json", status)
                if process.returncode:
                    raise ValueError(f"{label} application failed with exit {process.returncode}; see {label}.log")
                record["execution"] = validate_sidecar(destination / (plan["name"] + ".execution.txt"), plan,
                                                       repeats, warmup, checksum, trace, not preflight, switch_mode, shared_home)
                if sha256(binary) != contract["binary"]["sha256"] or sha256(copied / plan["file"]) != plan["sha256"]:
                    raise ValueError("binary/copied plan changed during execution")
                write_json(output / "run_status.json", status)

            application(next(plan for plan in plans if plan["name"] == reference), preflight=True)
            for plan in order:
                application(plan)
                subprocess.run(root_prefix + ["nvidia-smi", "-i", ",".join(gpu_ids), "-rgc"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        validate_raw_runs(runs, plans, args.repeats, checksum)
        status["application_evidence"] = validate_completed_app_evidence(output, contract, status)
        write_json(output / "run_status.json", status)
        if checksum:
            import compare_checksums

            validation = compare_checksums.validate_directory(output, require_contract=True)
            status["numerical_validation"] = validation
            if validation["status"] != "PASS":
                raise ValueError("checksum/sample numerical verification failed")
            status["numerically_verified"] = True
        for path, digest in source_hashes.items():
            if sha256(path) != digest:
                raise ValueError("source plan/preparation changed during execution")
        status["status"] = "VERIFICATION_PASS" if checksum else "MEASUREMENTS_COMPLETE_UNVERIFIED"
        (output / "status.txt").write_text(status["status"] + "\n")
        write_json(output / "run_status.json", status)
        print(f"{status['status']}: {len(plans)} plans x {args.repeats} repeats; reference {reference}")
    except BaseException as error:
        status.update(status="FAIL", error=str(error))
        write_json(output / "run_status.json", status)
        (output / "status.txt").write_text("FAIL\n")
        raise
    finally:
        if have_root and gpu_ids:
            subprocess.run(root_prefix + ["nvidia-smi", "-i", ",".join(gpu_ids), "-rgc"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=("g5k", "minerva"), required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        execute(args)
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        print(f"GCN_RUN_FAIL: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
