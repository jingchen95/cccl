#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Execute the five frozen timing blocks inside an existing allocation.

Default preview. The root creates the node receipt, calibration and freeze in the
real allocation first; this entry only consumes them. Each physical plan runs as
one process.run_contract(stage=timing) and is checked by evidence.validate_run.
Nothing is reordered, dropped or repeated on the basis of measurements.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import campaign


CLEANUP_GRACE_SECONDS = 9


def bind(api, path, digest, label):
    path = Path(path).resolve(strict=True)
    campaign.require(isinstance(digest, str) and campaign.HEX.fullmatch(digest) is not None, f"{label}: full SHA required")
    campaign.require(api["process"].sha(path) == digest, f"{label}: bytes differ from the caller's SHA")
    return path


def check_node(api, context, path):
    """Static receipt checks; run_contract repeats them with the live allocation."""
    node = campaign.load_document(api, path, "node receipt")
    status = "SYNTHETIC_ALLOCATED_NODE" if context["synthetic"] else "ALLOCATED_NODE_VERIFIED"
    campaign.require(node.get("kind") == "boundary_allocated_node" and node.get("status") == status
                     and node.get("synthetic") is context["synthetic"], "node receipt kind/status/synthetic mismatch")
    devices = node.get("devices")
    campaign.require(isinstance(devices, list) and len(devices) == campaign.SHAPE["gpus"], "node receipt must list the four GPUs")
    node["devices"] = sorted(devices, key=lambda device: device["cuda_index"])
    for plan in context["plans"].values():
        try:
            api["process"].check_supported_clocks(plan["path"], plan["config"], node)
        except ValueError as error:
            raise campaign.FreezeError(f"plan {plan['id']}: {error}") from error
    return node


def prepare(args, api):
    context = campaign.load_freeze(api, args.freeze, args.freeze_sha256, allow_synthetic=args.allow_synthetic)
    node_path = bind(api, args.node_receipt, args.node_receipt_sha256, "node receipt")
    node = check_node(api, context, node_path)
    nvidia_smi = bind(api, args.nvidia_smi, args.nvidia_smi_sha256, "nvidia-smi")
    campaign.require(1 <= args.budget_seconds <= 24 * 3600, "budget must be positive and at most 24 h")
    plan_budget = campaign.budget(context, args.budget_seconds)
    return context, node_path, node, nvidia_smi, plan_budget


def launch_gate(api, context, node_path, position, completed):
    """pre_launch_validator for one run: freeze, plan, config and in-block order."""
    process = api["process"]
    block, index, identifier = position
    plan = context["plans"][identifier]
    runtime = context["runtime"]

    def validate(contract, invocation):
        issues = []
        try:
            campaign.recheck(api, context)
        except (campaign.FreezeError, OSError) as error:
            issues.append(str(error))
        if contract.get("freeze") != {"path": str(context["path"]), "sha256": context["sha256"]}:
            issues.append("contract freeze reference differs")
        if contract.get("stage") != "timing" or invocation.get("stage") != "timing":
            issues.append("stage must be timing")
        if contract.get("campaign_position") != {"block": block, "position": index, "plan_id": identifier}:
            issues.append("contract campaign position differs")
        if completed != campaign.flat_order(context)[:len(completed)] or len(completed) != campaign.flat_order(context).index(position):
            issues.append("previous runs do not follow the frozen block order")
        if contract.get("plan", {}).get("sha256") != plan["sha256"] or invocation.get("executed_plan", {}).get("sha256") != plan["sha256"] \
                or invocation.get("original_plan", {}).get("path") != str(plan["path"]):
            issues.append("plan differs from the frozen physical plan")
        if contract.get("config") != plan["config"] or invocation.get("config") != plan["config"]:
            issues.append("config differs from the frozen plan config")
        if invocation.get("binary", {}).get("sha256") != process.sha(runtime["binary"]) \
                or invocation.get("source", {}).get("sha256") != process.sha(runtime["driver_source"]):
            issues.append("binary/source differ from the frozen runtime")
        if contract.get("node_receipt", {}).get("sha256") != process.sha(node_path):
            issues.append("node receipt differs from the caller-bound receipt")
        return issues

    return validate


def run_record(position, context, directory):
    block, index, identifier = position
    return dict(block=block, position=index, plan_id=identifier, k=context["plans"][identifier]["k"],
                directory=str(directory), status="STARTED")


def execute(args, api=None):
    api = api or campaign.tools()
    process, evidence, capture = api["process"], api["evidence"], api["capture"]
    context, node_path, node, nvidia_smi, plan_budget = prepare(args, api)
    campaign.require(plan_budget["budget_covers_predicted_lower_bound"], "budget is below the frozen predicted replay lower bound")
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    state = dict(schema_version=1, kind="boundary_timing_campaign", status="TIMING_STARTED", formal_result=False,
                 synthetic=context["synthetic"], winner_declared=False,
                 inputs=dict(freeze={"path": str(context["path"]), "sha256": context["sha256"]},
                             node_receipt=process.reference(node_path), nvidia_smi=process.reference(nvidia_smi),
                             run_timing=process.reference(Path(__file__).resolve()),
                             campaign=process.reference(Path(campaign.__file__).resolve())),
                 frozen_order=campaign.flat_order(context), budget=plan_budget, runs=[])
    status_path = output / "timing_status.json"
    process.dump(status_path, state)
    environment = capture.declared_environment()
    cleanup = capture.cleanup(nvidia_smi, node["devices"], process)
    artifacts = [process.reference(Path(__file__).resolve()), process.reference(Path(campaign.__file__).resolve())]
    began = time.monotonic()
    deadline = began + args.budget_seconds
    completed = []
    try:
        for position in campaign.flat_order(context):
            block, index, identifier = position
            remaining = deadline - time.monotonic() - CLEANUP_GRACE_SECONDS
            if remaining <= 0:
                state["status"] = "TIMING_BUDGET_EXHAUSTED"
                break
            plan = context["plans"][identifier]
            directory = output / f"block{block}" / f"{index:03d}"
            directory.mkdir(parents=True)
            record = run_record(position, context, directory)
            state["runs"].append(record)
            process.dump(status_path, state)
            contract_path, wrapper = directory / "contract_input.json", directory / "run"
            contract = process.make_contract(context["runtime"]["binding"], node_path, plan["path"], plan["config"], stage="timing",
                                             synthetic=context["synthetic"], environment=environment, cleanup=cleanup,
                                             timeout_seconds=min(args.process_timeout_seconds, remaining),
                                             freeze={"path": str(context["path"]), "sha256": context["sha256"]},
                                             campaign_position={"block": block, "position": index, "plan_id": identifier},
                                             additional_artifacts=artifacts)
            process.dump(contract_path, contract)
            record["contract"] = process.reference(contract_path)
            result = process.run_contract(contract_path, process.sha(contract_path), wrapper, execute=True,
                                          allow_synthetic=context["synthetic"],
                                          pre_launch_validator=launch_gate(api, context, node_path, position, completed))
            record.update(process_status=result.get("status"), application_returncode=result.get("application_returncode"),
                          wrapper_exit_code=result.get("wrapper_exit_code"), issues=result.get("issues", []))
            if (wrapper / "process_result.json").is_file():
                record["process_result"] = process.reference(wrapper / "process_result.json")
            if result.get("wrapper_exit_code") != 0 or not str(result.get("status")).endswith("PROCESS_COMPLETED_EVIDENCE_PENDING"):
                record["status"] = "PROCESS_FAILED"
                state["status"] = "TIMING_PROCESS_FAILED"
                break
            expected = campaign.expected_for(api, context, identifier, wrapper, contract_path, node)
            process.dump(directory / "expected.json", expected)
            receipt = evidence.validate_run(wrapper, expected)
            process.dump(directory / "evidence.json", receipt)
            record.update(expected=process.reference(directory / "expected.json"), evidence=process.reference(directory / "evidence.json"),
                          evidence_status=receipt.get("status"))
            # An evidence rejection is kept and the fixed order continues; it is not retried or replaced.
            record["status"] = "VALID" if receipt.get("status") == "VALID_RUN_EVIDENCE" else "EVIDENCE_INVALID"
            if record["status"] == "VALID":
                record["measured"] = campaign.measured(receipt, plan["config"])
            completed.append(position)
            process.dump(status_path, state)
        else:
            campaign.recheck(api, context)
            valid = sum(record["status"] == "VALID" for record in state["runs"])
            state["status"] = "TIMING_COMPLETE_PENDING_ANALYSIS" if valid == len(state["frozen_order"]) else "TIMING_INCOMPLETE_EVIDENCE"
    except BaseException as error:
        state.update(status="TIMING_FAILED", error=f"{type(error).__name__}: {error}")
        if state["runs"] and state["runs"][-1]["status"] == "STARTED":
            state["runs"][-1]["status"] = "FAILED"
        raise
    finally:
        state.update(elapsed_seconds=time.monotonic() - began,
                     valid_runs=sum(record["status"] == "VALID" for record in state["runs"]),
                     expected_runs=len(state["frozen_order"]))
        process.dump(status_path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("freeze", "node-receipt", "nvidia-smi"):
        parser.add_argument("--" + role, type=Path, required=True)
        parser.add_argument("--" + role + "-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, required=True, help="hard timing budget; not a runtime prediction")
    parser.add_argument("--process-timeout-seconds", type=int, default=600, help="per-process ceiling, bounded by the remaining budget")
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    api = campaign.tools()
    try:
        if not args.execute:
            context, _, _, _, plan_budget = prepare(args, api)
            print(json.dumps(dict(status="PREVIEW_ONLY", gpu_execution=False, job_submission=False, synthetic=context["synthetic"],
                                  freeze_sha256=context["sha256"], processes=plan_budget["processes"], budget=plan_budget,
                                  outcome="TIMING_COMPLETE_PENDING_ANALYSIS at best; never a winner"), indent=2))
            return 0
        state = execute(args, api)
    except (campaign.FreezeError, ValueError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 2
    print(json.dumps({key: state[key] for key in ("status", "valid_runs", "expected_runs")}, indent=2))
    return 0 if state["status"] == "TIMING_COMPLETE_PENDING_ANALYSIS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
