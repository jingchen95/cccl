#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Capture the nine unexecuted stages after preserved OAR2248600 tiny evidence.

Default preview. Explicit execution queries the allocated node and invokes the
already implemented collectors. This entry does not select, freeze or time a
formal candidate campaign. Every application outcome and gate is retained.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INTEGRATION = ROOT / "profiler_integration_20261113"
GRID = list(range(480, 1411, 15))
KS = (8, 16, 32)
PLAN_FIELDS = ("task_id", "kind", "batch", "step", "slot", "gpu", "lane", "region_id", "frequency_mhz", "rows", "nnz", "features")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def tools():
    return {
        "node": module("capture_node", ROOT / "runner/node/node_preflight.py"),
        "driver": module("capture_driver_process", ROOT / "runner/process/run_contract.py"),
        "evidence": module("capture_evidence", ROOT / "runner/evidence/validate_evidence.py"),
        "profiler": module("capture_profiler_process", INTEGRATION / "collection/collect_profile.py"),
        "adapter": module("capture_operator_adapter", INTEGRATION / "adapter/adapt_operator_profile.py"),
    }


def profile_config(rows=2097152, nnz=16, features=256, *, verify=False):
    return dict(gpu=0, rows=rows, nnz_per_row=nnz, features=features, batch=0, seed=20261113,
                windows=3, warmup_ops=3, settle_ms=100, clock_sample_ms=10, max_ops=1000000,
                target_window_ms=2500, pilot_ms=300, min_window_ms=1000,
                unlocked=not verify, verify_only=verify, require_complete_grid=not verify,
                operators=["spmm", "gemm", "init"], frequencies=[] if verify else list(GRID))


def driver_config(k, *, verify=False):
    return dict(rows=64 if verify else 2097152, nnz_per_row=4 if verify else 16,
                features=8 if verify else 256, batches=12 if verify else 64, gpus=4,
                slots_per_gpu=2, propagation_steps=k, dense_steps=2 * k, warmup=1,
                repeats=2, clock_sample_ms=0 if verify else 10,
                trace=True, verify=verify, dump_full=verify, allow_clocks=True)


def original_schedule():
    steps = [dict(name=f"profiler_tiny_{rows}_{nnz}_{features}", tool="profiler", mode="verification",
                  config=profile_config(rows, nnz, features, verify=True), timeout_seconds=180)
             for rows, nnz, features in ((64, 4, 8), (1024, 16, 256))]
    for k in KS:
        for name, fs, fg in (("static", 1410, 1410), ("dynamic", 1005, 1410)):
            steps.append(dict(name=f"driver_tiny_k{k}_{name}", tool="driver", mode="verification",
                              config=driver_config(k, verify=True), clocks=[fs, fg], timeout_seconds=180))
    steps.append(dict(name="operator_full_grid", tool="profiler", mode="profile", config=profile_config(), timeout_seconds=3000))
    for k in KS:
        steps.append(dict(name=f"reference_trace_k{k}", tool="driver", mode="calibration", config=driver_config(k),
                          clocks=[1410, 1410], timeout_seconds=600))
    steps.append(dict(name="dynamic_trace_k8", tool="driver", mode="diagnostic", config=driver_config(8),
                      clocks=[1005, 1410], timeout_seconds=600))
    return steps


def schedule():
    """Exactly nine original stages; four completed tiny processes are reused."""
    return original_schedule()[4:]


def read_prior_prefix(args, process):
    """Validate the explicit, immutable prefix and existing CPU amendment receipt."""
    bindings = {}
    for role in ("prior_capture_status", "prior_revalidation", "prefix_revalidator"):
        path = getattr(args, role).resolve()
        if process.sha(path) != getattr(args, role + "_sha256"):
            raise ValueError(f"caller-bound {role} SHA differs")
        setattr(args, role, path)
        bindings[role] = process.reference(path)
    prior = process.load_json(args.prior_capture_status)
    expected = original_schedule()[:4]
    records = prior.get("steps", [])
    if prior.get("status") != "CAPTURE_FAILED" or prior.get("formal_result") is not False \
            or [r.get("name") for r in records] != [s["name"] for s in expected] \
            or [r.get("status") for r in records] != ["CAPTURED_VALIDATED_NOT_FROZEN"] * 3 + ["FAILED"]:
        raise ValueError("prior capture is not the fixed four-process2248600 prefix")
    if 'switch timing/cost inconsistent' not in prior.get("error", ""):
        raise ValueError("prior capture failure is not the declared timestamp issue")
    receipt = process.load_json(args.prior_revalidation)
    if receipt.get("status") != "REVALIDATED_TINY_EVIDENCE_ONLY" or receipt.get("formal_result") is not False \
            or receipt.get("gpu_executed") is not False or set(receipt.get("runs", {})) != {"static", "dynamic"}:
        raise ValueError("prior amended tiny evidence receipt missing")
    return expected, receipt, bindings


def reuse_prefix(args, api, profile, output, prior_steps, prior_receipt, driver):
    """Recompute tiny gates on this CPU; reuse no performance or node data."""
    process, adapter = api["driver"], api["adapter"]
    runner = module("capture_prefix_revalidator", args.prefix_revalidator)
    sibling = args.prefix_revalidator.with_name("validate_evidence_rounded.py")
    if process.sha(sibling) != process.sha(Path(api["evidence"].__file__)) \
            or process.sha(sibling) != prior_receipt["validator"]["sha256"]:
        raise ValueError("continuation and prefix revalidation must use the same amended validator")
    capture_root = args.prior_capture_status.parent.parent
    results = args.prior_capture_status.parent
    current = runner.run(capture_root, output / "reused_revalidation")
    if current.get("status") != "REVALIDATED_TINY_EVIDENCE_ONLY":
        raise RuntimeError("prior tiny full revalidation failed: " + json.dumps(current))
    wrappers, gates, records = [], {}, []
    parser, reference_ops = adapter.load_profiler(args.profiler_root.resolve())
    for step in prior_steps:
        directory = results / step["name"]
        wrapper = directory / "run"
        if step["tool"] == "profiler":
            record = adapter.bind_run(wrapper)
            application = adapter.run_evidence(directory, record, profile["binary"], profile["source"], synthetic=False, verification=True)
            identity = reference_ops.key_values(application / "identity.txt")
            if identity.get("profiler_source_sha256") != process.sha(profile["source"]):
                raise ValueError("reused profiler producer source differs")
            adapter.command_options(directory, record, application, identity, verification=True)
            numeric = reference_ops.compare_dump(application)
            if numeric.get("status") != "PASS" or {r["operator"] for r in numeric.get("comparisons", [])} != {"spmm", "gemm", "init"}:
                raise RuntimeError("reused profiler tiny independent comparison failed")
            process.dump(output / (step["name"] + "_reference_recomputed.json"), numeric)
            wrappers.append(wrapper)
        else:
            policy = "static" if step["clocks"][0] == step["clocks"][1] else "dynamic"
            run = current["runs"][policy]
            expected = run["expected"]
            previous = prior_receipt["runs"][policy]
            if any(run.get(key) != previous.get(key) for key in ("expected_file", "original_evidence", "expected")):
                raise ValueError("preserved tiny expected/original receipt changed since prior revalidation")
            if expected.get("config") != step["config"] or run.get("evidence_status") != "VALID_RUN_EVIDENCE" \
                    or run.get("numeric_status") != "PASS" or expected.get("source_sha256") != process.sha(driver["driver_source"]) \
                    or expected.get("binary_sha256") != process.sha(driver["binary"]) \
                    or Path(run["wrapper_dir"]).resolve() != wrapper.resolve():
                raise ValueError("reused driver tiny configuration/identity differs")
            numeric_path = output / "reused_revalidation" / f"{policy}_reference.json"
            reference_source = driver["driver_source"].with_name("reference.py")
            gates[8, policy] = dict(wrapper_dir=str(wrapper), expected=expected,
                                   reference_path=str(reference_source), reference_sha256=process.sha(reference_source),
                                   receipt_path=str(numeric_path), receipt_sha256=process.sha(numeric_path))
        records.append(dict(name=step["name"], tool=step["tool"], mode="verification", status="REUSED_TINY_REVALIDATED_CPU",
                            original_directory=str(directory), files=[process.reference(p) for p in sorted(directory.rglob("*")) if p.is_file()],
                            scope="same-implementation tiny accuracy only; no reused performance, node, topology or clock costs"))
    for role in ("prior_capture_status", "prior_revalidation", "prefix_revalidator"):
        if process.sha(getattr(args, role)) != getattr(args, role + "_sha256"):
            raise ValueError(f"prior {role} changed during revalidation")
    if set(gates) != {(8, "static"), (8, "dynamic")} or len(wrappers) != 2:
        raise ValueError("fixed K8/two-profiler prefix incomplete")
    return wrappers, gates, records


def write_plan(path, config, sparse_mhz, dense_mhz):
    """Same fixed global submission order as the existing draft exporter."""
    k, m = config["propagation_steps"], config["dense_steps"]
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, PLAN_FIELDS, lineterminator="\n")
        writer.writeheader()
        for gpu in range(config["gpus"]):
            for batch in range(gpu, config["batches"], config["gpus"]):
                for step in range(k + m):
                    sparse = step < k
                    writer.writerow(dict(zip(PLAN_FIELDS, (
                        batch * (k + m) + step, "spmm" if sparse else "gemm", batch, step,
                        gpu * config["slots_per_gpu"] + (batch // config["gpus"]) % config["slots_per_gpu"],
                        gpu, 0, 2 * batch + int(not sparse), sparse_mhz if sparse else dense_mhz,
                        config["rows"], config["nnz_per_row"], config["features"]))))


def declared_environment():
    return {key: value for key, value in os.environ.items()
            if key.startswith(("CUDA_", "NVIDIA_", "CUBLAS_", "CUSPARSE_", "LD_")) or key == "PATH"}


def cleanup(nvidia_smi, devices, process):
    uuids = [device["uuid"] for device in devices]
    return {"argv": [str(nvidia_smi), "--id=" + ",".join(uuids), "--reset-gpu-clocks"],
            "files": [process.reference(nvidia_smi)], "gpu_uuids": uuids}


def require_success(result):
    if result.get("application_returncode") != 0 or result.get("wrapper_exit_code") != 0:
        raise RuntimeError("application/collector failed: " + json.dumps(result))


def bounded_timeout(ceiling, deadline):
    remaining = deadline - time.monotonic() - 9
    if remaining <= 0:
        raise RuntimeError("capture allocation budget exhausted before the next process")
    return min(ceiling, remaining)


def query_node(api, binding, output, ttl):
    """Use the existing helper and receipt producer; no replacement GPU logic."""
    node = api["node"]
    job = os.environ.get("OAR_JOB_ID", "")
    if not job.isdecimal() or int(job) <= 0:
        raise RuntimeError("capture execution requires a live OAR allocation")
    binary = node.check_binding(binding)
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False, timeout=60)
    raw = output / "node.probe.json"
    raw.write_text(result.stdout)
    (output / "node.probe.stderr.txt").write_text(result.stderr)
    (output / "node.probe.exit_code.txt").write_text(str(result.returncode) + "\n")
    if result.returncode:
        raise RuntimeError(f"node query failed: {result.returncode}")
    document = node.make_receipt(json.loads(result.stdout), gpus=4, required_clocks=GRID,
                                 environment=os.environ, hostname=socket.gethostname(), valid_for_seconds=ttl)
    document["probe"] = {"path": str(raw), "sha256": node.sha(raw), "exit_code": result.returncode,
                         "binding_path": str(binding), "binding_sha256": node.sha(binding)}
    path = output / "node.json"
    api["driver"].dump(path, document)
    return path, document


def expected_driver(process, source, binary, wrapper, contract, plan, step, node, tiny_gate=None):
    expected = dict(stage=step["mode"], synthetic=False, contract_sha256=process.sha(contract),
                    source_path=str(source), source_sha256=process.sha(source),
                    binary_path=str(binary), binary_sha256=process.sha(binary),
                    plan_path=str(wrapper / "plan.csv"), plan_sha256=process.sha(plan), config=step["config"],
                    node_gpus={str(d["cuda_index"]): {"uuid": d["uuid"], "pci_bus": d["pci_bus_id"],
                                                   "cuda_total_bytes": d["cuda_memory_total_bytes"]} for d in node["devices"]})
    if tiny_gate is not None:
        expected["tiny_gate"] = tiny_gate
    return expected


def execute_capture(args, api=None):
    api = api or tools()
    process, profiler, evidence, adapter = (api[key] for key in ("driver", "profiler", "evidence", "adapter"))
    output = args.output.resolve()
    # Resolve and bind all caller-selected artifacts before any node query.
    for key in ("driver_binding", "profiler_binding", "probe_binding", "nvidia_smi"):
        path, expected = getattr(args, key).resolve(), getattr(args, key + "_sha256")
        if process.sha(path) != expected:
            raise ValueError(f"caller-bound {key} SHA differs")
        setattr(args, key, path)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= args.allocation_budget_seconds <= 8 * 3600:
        raise ValueError("allocation budget must be positive and at most eight hours")
    prior_steps, prior_receipt, prior_bindings = read_prior_prefix(args, process)
    driver = process.check_binding(process.reference(args.driver_binding), args.driver_binding.parent, False)
    profile = profiler.check_binding(process.reference(args.profiler_binding), args.profiler_binding.parent, False)
    profile_root = args.profiler_root.resolve()
    if profile["source"] != profile_root / "src/operator_profiler.cu":
        raise ValueError("profiler binding source must be inside the selected profiler tree")
    if not driver["driver_source"].with_name("reference.py").is_file():
        raise ValueError("driver's independent reference.py must accompany the bound source")
    adapter.source_compatibility(driver["driver_source"], profile["source"])
    parser, reference_ops = adapter.load_profiler(profile_root)
    reference_source = driver["driver_source"].with_name("reference.py")
    driver_reference = module("capture_driver_reference", reference_source)
    output.mkdir(parents=True, exist_ok=False)
    process.dump(output / "schedule.json", schedule())
    result = dict(schema_version=1, status="CAPTURE_STARTED", formal_result=False, real_campaign_freeze=False,
                  output=str(output), steps=[], schedule=process.reference(output / "schedule.json"),
                  allocation_budget_seconds=args.allocation_budget_seconds,
                  inputs={name: process.reference(getattr(args, name)) for name in
                          ("driver_binding", "profiler_binding", "probe_binding", "nvidia_smi")})
    manifest = output / "capture_status.json"
    result["prior_inputs"] = prior_bindings
    result["reused_steps"] = []
    result["continuation_scope"] = "nine new processes plus four preserved tiny processes from2248600; not thirteen apps in one job"
    process.dump(manifest, result)
    began = time.monotonic()
    deadline = began + args.allocation_budget_seconds
    tiny_profile_wrappers, tiny_driver_gates = [], {}
    try:
        tiny_profile_wrappers, tiny_driver_gates, result["reused_steps"] = reuse_prefix(
            args, api, profile, output, prior_steps, prior_receipt, driver)
        result["reused_revalidation"] = process.reference(output / "reused_revalidation/REVALIDATION.json")
        process.dump(manifest, result)
        node_path, node = query_node(api, args.probe_binding, output, args.allocation_budget_seconds)
        result["node"] = process.reference(node_path)
        environment = declared_environment()
        driver_cleanup = cleanup(args.nvidia_smi, node["devices"], process)
        profile_cleanup = cleanup(args.nvidia_smi, [node["devices"][0]], process)
        for step in schedule():
            record = dict(name=step["name"], status="STARTED", tool=step["tool"], mode=step["mode"])
            result["steps"].append(record)
            process.dump(manifest, result)
            directory = output / step["name"]
            directory.mkdir()
            contract_path, wrapper = directory / "contract_input.json", directory / "run"
            timeout = bounded_timeout(step["timeout_seconds"], deadline)
            artifacts = [process.reference(Path(__file__).resolve())]
            if step["tool"] == "profiler":
                contract = profiler.make_contract(args.profiler_binding, node_path, step["config"], environment=environment,
                                                 cleanup=None if step["mode"] == "verification" else profile_cleanup,
                                                 timeout_seconds=timeout, additional_artifacts=artifacts)
                process.dump(contract_path, contract)
                collected = profiler.collect(contract_path, process.sha(contract_path), wrapper, execute=True)
                require_success(collected)
                if step["mode"] == "verification":
                    checked = reference_ops.compare_dump(wrapper / "application")
                    if checked.get("status") != "PASS" or {r["operator"] for r in checked.get("comparisons", [])} != {"spmm", "gemm", "init"}:
                        raise RuntimeError("profiler tiny independent reference failed: " + json.dumps(checked))
                    process.dump(directory / "reference.json", checked)
                    tiny_profile_wrappers.append(wrapper)
                else:
                    files = dict(driver_source=process.reference(driver["driver_source"]), driver_binary=process.reference(driver["binary"]),
                                 profiler_source=process.reference(profile["source"]), profiler_binary=process.reference(profile["binary"]),
                                 build_receipt=process.reference(profile["build_receipt"]),
                                 build_script=process.reference(profile_root / "src/build_sm80.sh"),
                                 dependencies=process.reference(profile["dependency_manifest"]),
                                 parser_source=process.reference(profile_root / "tools/parse_profile.py"),
                                 reference_source=process.reference(profile_root / "tools/reference_ops.py"))
                    expectation = dict(schema_version=1, synthetic=False, operator_shape=dict(rows=2097152, nnz=16, features=256),
                                       required_grid_mhz=[0] + GRID, minimum_window_ms=1000, measured_windows=3, files=files,
                                       raw_profile=adapter.bind_run(wrapper), tiny_runs=[adapter.bind_run(p) for p in tiny_profile_wrappers])
                    path = directory / "operator_expectation.json"
                    process.dump(path, expectation)
                    checked = adapter.adapt(path, directory / "operator_components", profiler_root=profile_root)
                    if checked.get("status") != "OPERATOR_COMPONENTS_PENDING_AUXILIARY":
                        raise RuntimeError("operator acceptance returned an unexpected status")
                    record["operator_components"] = process.reference(directory / "operator_components/operator_components.json")
            else:
                plan = directory / "plan.csv"
                write_plan(plan, step["config"], *step["clocks"])
                process.check_plan(plan, step["config"])
                contract = process.make_contract(args.driver_binding, node_path, plan, step["config"], stage=step["mode"],
                                                 environment=environment, cleanup=driver_cleanup, timeout_seconds=timeout,
                                                 additional_artifacts=artifacts + [process.reference(reference_source)])
                process.dump(contract_path, contract)
                collected = process.run_contract(contract_path, process.sha(contract_path), wrapper, execute=True)
                require_success(collected)
                k = step["config"]["propagation_steps"]
                expected = expected_driver(process, driver["driver_source"], driver["binary"], wrapper, contract_path, plan, step, node,
                                           None if step["mode"] == "verification" else tiny_driver_gates[k, "static"])
                expected_path = directory / "expected.json"
                process.dump(expected_path, expected)
                checked = evidence.validate_run(wrapper, expected)
                process.dump(directory / "evidence.json", checked)
                if checked.get("status") != "VALID_RUN_EVIDENCE":
                    raise RuntimeError("driver evidence rejected: " + json.dumps(checked))
                if step["mode"] == "verification":
                    numeric = driver_reference.compare_directory(wrapper / "application")
                    receipt = directory / "reference.json"
                    process.dump(receipt, numeric)
                    if numeric.get("status") != "PASS":
                        raise RuntimeError("driver tiny independent reference failed: " + json.dumps(numeric))
                    policy = "static" if step["clocks"][0] == step["clocks"][1] else "dynamic"
                    tiny_driver_gates[k, policy] = dict(wrapper_dir=str(wrapper), expected=expected,
                                                      reference_path=str(reference_source), reference_sha256=process.sha(reference_source),
                                                      receipt_path=str(receipt), receipt_sha256=process.sha(receipt))
                    if policy == "dynamic":
                        static = tiny_driver_gates[k, "static"]
                        equivalent = evidence.compare_verification_runs(static["wrapper_dir"], static["expected"], wrapper, expected,
                                                                         static, mode="policy")
                        process.dump(directory / "policy_equivalence.json", equivalent)
                        if equivalent.get("status") != "VERIFIED_OUTPUT_EQUIVALENCE":
                            raise RuntimeError("tiny static/dynamic outputs differ: " + json.dumps(equivalent))
                record["evidence"] = process.reference(directory / "evidence.json")
            record["status"] = "CAPTURED_VALIDATED_NOT_FROZEN"
            record["process_result"] = process.reference(wrapper / "process_result.json")
            process.dump(manifest, result)
        result.update(status="CAPTURED_NOT_FROZEN", elapsed_seconds=time.monotonic() - began,
                      missing=["independent auxiliary component energy/idle/incremental-dispatch acceptance",
                               "complete calibrated costs and actual re-score/select/freeze", "five formal paired timing blocks"])
        process.dump(manifest, result)
        return result
    except BaseException as error:
        result.update(status="CAPTURE_FAILED", elapsed_seconds=time.monotonic() - began, error=f"{type(error).__name__}: {error}")
        if result["steps"] and result["steps"][-1]["status"] == "STARTED":
            result["steps"][-1]["status"] = "FAILED"
        process.dump(manifest, result)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path)
    for role in ("driver-binding", "profiler-binding", "probe-binding", "nvidia-smi"):
        parser.add_argument("--" + role, type=Path)
        parser.add_argument("--" + role + "-sha256")
    parser.add_argument("--profiler-root", type=Path, default=INTEGRATION / "runtime_v2")
    for role in ("prior-capture-status", "prior-revalidation", "prefix-revalidator"):
        parser.add_argument("--" + role, type=Path)
        parser.add_argument("--" + role + "-sha256")
    parser.add_argument("--allocation-budget-seconds", type=int, default=7200,
                        help="hard capture budget, default 7200s; not a runtime prediction")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(status="PREVIEW_ONLY", gpu_execution=False, job_submission=False, steps=schedule(),
                              application_processes=len(schedule()), reused_processes=4,
                              allocation_budget_seconds=args.allocation_budget_seconds,
                              outcome="CAPTURED_NOT_FROZEN; no selection or formal timing"), indent=2))
        return 0
    if args.output is None or any(getattr(args, role) is None or getattr(args, role + "_sha256") is None
                                  for role in ("driver_binding", "profiler_binding", "probe_binding", "nvidia_smi", "prior_capture_status", "prior_revalidation", "prefix_revalidator")):
        parser.error("--execute requires a fresh output, runtime bindings and all three prior-evidence path/SHA bindings")
    try:
        result = execute_capture(args)
    except Exception as error:
        print(f"CAPTURE_FAILED: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
