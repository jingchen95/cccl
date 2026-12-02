#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Two frozen reference diagnostics; prove parallel start before formal timing."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import sys


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def bracket_check(trace, origins, tasks, config):
    """Only compare same-device events translated by that device's host bracket."""
    result = []
    first = {}
    for gpu in range(config["gpus"]):
        own = [r for r in tasks if int(r["gpu"]) == gpu]
        batch = int(own[0]["batch"])
        final = max((r for r in own if int(r["batch"]) == batch), key=lambda r: int(r["step"]))
        if int(final["step"]) != config["propagation_steps"] + config["dense_steps"] - 1:
            raise ValueError("first own batch lacks its final task")
        first[gpu] = batch, int(final["task_id"])
    for iteration in range(config["warmup"] + config["repeats"]):
        per_gpu = []
        for gpu, (batch, final_id) in first.items():
            origin = [r for r in origins if int(r["iteration"]) == iteration and int(r["gpu"]) == gpu]
            init = [r for r in trace if int(r["iteration"]) == iteration and int(r["gpu"]) == gpu
                    and r["kind"] == "init" and int(r["batch"]) == batch]
            final = [r for r in trace if int(r["iteration"]) == iteration and int(r["gpu"]) == gpu
                     and int(r["task_id"]) == final_id]
            if len(origin) != 1 or len(init) != 1 or len(final) != 1:
                raise ValueError("startup origin/init/final coverage is not unique")
            lower, upper = float(origin[0]["host_begin_ms"]), float(origin[0]["host_end_ms"])
            start, end = float(init[0]["start_ms"]), float(final[0]["end_ms"])
            if not all(math.isfinite(v) for v in (lower, upper, start, end)) or lower > upper or start > end:
                raise ValueError("invalid startup event/origin bracket")
            per_gpu.append(dict(gpu=gpu, batch=batch, final_task_id=final_id,
                                init_host_bracket_ms=[lower + start, upper + start],
                                first_batch_completion_host_bracket_ms=[lower + end, upper + end]))
        latest_init_upper = max(r["init_host_bracket_ms"][1] for r in per_gpu)
        earliest_completion_lower = min(r["first_batch_completion_host_bracket_ms"][0] for r in per_gpu)
        result.append(dict(iteration=iteration, warmup=iteration < config["warmup"], per_gpu=per_gpu,
                           latest_first_init_upper_ms=latest_init_upper,
                           earliest_first_batch_completion_lower_ms=earliest_completion_lower,
                           all_gpus_start_before_any_first_batch_completes=latest_init_upper < earliest_completion_lower))
    return dict(status="PARALLEL_START_PROVEN" if all(r["all_gpus_start_before_any_first_batch_completes"] for r in result)
                else "PARALLEL_START_NOT_PROVEN", iterations=result,
                rule="latest first-init upper host bracket < earliest first-own-batch-final-task lower host bracket",
                scope="same-GPU event offsets plus that GPU's host origin bracket; no cross-device event subtraction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("boundary-root", "freeze", "node-receipt", "nvidia-smi", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("freeze", "node-receipt", "nvidia-smi"):
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--timing-budget-seconds", type=int, required=True)
    parser.add_argument("--process-timeout-seconds", type=int, default=600)
    args = parser.parse_args()
    root, freeze_path = args.boundary_root.resolve(strict=True), args.freeze.resolve(strict=True)
    glue = module("startup_timing_glue", root / "timing_integration_20261113/glue.py")
    if glue.sha(freeze_path) != args.freeze_sha256:
        raise ValueError("startup freeze differs")
    freeze = glue.read(freeze_path)
    campaign, _, _ = glue.delivered()
    api = glue.timing_api(freeze, freeze_path.parent, campaign)
    process, evidence, capture = api["process"], api["evidence"], api["capture"]
    context = campaign.load_freeze(api, freeze_path, args.freeze_sha256)
    node_path, smi = args.node_receipt.resolve(strict=True), args.nvidia_smi.resolve(strict=True)
    if process.sha(node_path) != args.node_receipt_sha256 or process.sha(smi) != args.nvidia_smi_sha256:
        raise ValueError("startup node receipt/nvidia-smi differs")
    node = process.load_json(node_path)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = dict(status="STARTUP_DIAGNOSTICS_STARTED", formal_result=False,
                 freeze=process.reference(freeze_path), node_receipt=process.reference(node_path), runs=[])
    status_path = output / "startup_status.json"
    process.dump(status_path, state)
    try:
        for k in (8, 32):
            campaign.recheck(api, context)
            identifier = context["reference_by_k"][k]
            plan, runtime = context["plans"][identifier], context["runtime"]
            config = dict(plan["config"], warmup=1, repeats=1, trace=True)
            remaining = (process.parse_time(node["valid_until_utc"]) - datetime.now(timezone.utc)).total_seconds()
            timeout = min(args.process_timeout_seconds, remaining - args.timing_budget_seconds - 9)
            if timeout <= 0:
                raise ValueError("no startup budget remains without consuming the frozen timing budget")
            directory = output / f"reference_k{k}"
            directory.mkdir()
            contract_path, wrapper = directory / "contract_input.json", directory / "run"
            contract = process.make_contract(runtime["binding"], node_path, plan["path"], config, stage="diagnostic",
                                             synthetic=False, environment=capture.declared_environment(),
                                             cleanup=capture.cleanup(smi, node["devices"], process), timeout_seconds=timeout,
                                             freeze=process.reference(freeze_path),
                                             additional_artifacts=[process.reference(Path(__file__).resolve()), process.reference(freeze_path)])
            process.dump(contract_path, contract)
            record = dict(k=k, plan_id=identifier, status="STARTED", config=config,
                          contract=process.reference(contract_path), model_reference=plan["prediction"], directory=str(directory),
                          runtime_binding=process.reference(runtime["binding"]),
                          source=process.reference(runtime["driver_source"]), binary=process.reference(runtime["binary"]))
            state["runs"].append(record)
            process.dump(status_path, state)
            result = process.run_contract(contract_path, process.sha(contract_path), wrapper, execute=True)
            record.update(process_result=process.reference(wrapper / "process_result.json"),
                          application_returncode=result.get("application_returncode"), wrapper_exit_code=result.get("wrapper_exit_code"))
            if result.get("application_returncode") != 0 or result.get("wrapper_exit_code") != 0:
                raise ValueError(f"startup K{k} process failed; raw evidence retained")
            expected = capture.expected_driver(process, runtime["driver_source"], runtime["binary"], wrapper,
                                               contract_path, plan["path"], dict(mode="diagnostic", config=config), node,
                                               context["tiny_gates"][k])
            expected["clock_coverage_policy"] = dict(campaign.COVERAGE)
            expected["expected_argv"] = evidence.expected_argv(runtime["binary"], wrapper / "plan.csv", wrapper / "application", config)
            process.dump(directory / "expected.json", expected)
            record["expected"] = process.reference(directory / "expected.json")
            checked = evidence.validate_run(wrapper, expected)
            process.dump(directory / "evidence.json", checked)
            record["evidence"] = process.reference(directory / "evidence.json")
            if checked.get("status") != "VALID_RUN_EVIDENCE":
                raise ValueError(f"startup K{k} evidence refused; data retained")
            proof = bracket_check(rows(wrapper / "application/task_trace.csv"), rows(wrapper / "application/trace_origins.csv"),
                                  rows(plan["path"]), config)
            process.dump(directory / "startup_parallelism.json", proof)
            record["parallelism"] = process.reference(directory / "startup_parallelism.json")
            record["measured"] = campaign.measured(checked, config)
            record["status"] = proof["status"]
            process.dump(status_path, state)
            print(json.dumps(dict(k=k, startup=proof["status"], model_reference=plan["prediction"],
                                  actual_reference=record["measured"], comparison="informational only; no fit/reselection/error threshold")))
            if proof["status"] != "PARALLEL_START_PROVEN":
                raise ValueError(f"startup K{k} parallelism not proven; no formal timing launched")
        campaign.recheck(api, context)
        state["status"] = "STARTUP_PARALLELISM_CONFIRMED"
        process.dump(status_path, state)
        return 0
    except BaseException as error:
        state.update(status="STARTUP_DIAGNOSTICS_FAILED", error=f"{type(error).__name__}: {error}")
        process.dump(status_path, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
