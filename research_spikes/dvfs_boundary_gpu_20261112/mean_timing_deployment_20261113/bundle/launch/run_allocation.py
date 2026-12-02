#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Thin allocation entry: existing node producer -> timing wrapper -> analysis."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys


SOURCE_SHA = "52d89838e11a9967622aab1e1220b872785eaa48a8eea8802b128bfbfeeaa8f3"
BINARY_SHA = "5bd6eaae61b2d4ff7fd7fa4276c7adc0b6110cd588f342373ac6732300769414"
VALIDATOR_SHA = "b79688f6361fec613406cf63be808db4aba87ebbe887c82f4f8a8e83503a1ca5"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def bound(value, base):
    path = (base / value["path"]).resolve(strict=True)
    if sha(path) != value["sha256"]:
        raise ValueError(f"bound file changed: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("boundary-root", "freeze", "probe-binding", "nvidia-smi", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("freeze", "probe-binding", "nvidia-smi"):
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--budget-seconds", type=int, required=True)
    parser.add_argument("--allocation-deadline-utc", required=True,
                        help="actual scheduler allocation end, ISO8601; not now plus a fresh walltime")
    parser.add_argument("--process-timeout-seconds", type=int, default=600)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root = args.boundary_root.resolve(strict=True)
    freeze_path = args.freeze.resolve(strict=True)
    if sha(freeze_path) != args.freeze_sha256:
        raise ValueError("freeze differs from its caller-bound SHA")
    freeze = json.loads(freeze_path.read_text())
    if freeze.get("status") != "FROZEN" or freeze.get("synthetic") is not False:
        raise ValueError("actual frozen campaign required")
    approved = json.loads(bound(freeze["approved_runtime"], freeze_path.parent).read_text())
    if approved.get("source_sha256") != SOURCE_SHA or approved.get("binary_sha256") != BINARY_SHA:
        raise ValueError("this entry is for the unchanged approved boundary driver")
    if sha(bound(freeze["validator"], freeze_path.parent)) != VALIDATOR_SHA:
        raise ValueError("freeze differs from the accepted timestamp parser")
    if not 1 <= args.budget_seconds <= freeze["timing_budget"]["budget_seconds"]:
        raise ValueError("budget must fit the frozen ceiling")
    if args.process_timeout_seconds < 1:
        raise ValueError("positive process timeout required")
    deadline = datetime.fromisoformat(args.allocation_deadline_utc.replace("Z", "+00:00"))
    if deadline.tzinfo is None:
        raise ValueError("allocation deadline needs a timezone")
    if not args.execute:
        print(json.dumps(dict(status="PREVIEW_ONLY", gpu_execution=False,
                              timing_budget=freeze["timing_budget"], output=str(args.output)), indent=2))
        return 0
    job = os.environ.get("OAR_JOB_ID", "")
    if not job.isdecimal() or int(job) <= 0:
        raise ValueError("active OAR allocation required")
    probe_binding = args.probe_binding.resolve(strict=True)
    nvidia_smi = args.nvidia_smi.resolve(strict=True)
    if sha(probe_binding) != args.probe_binding_sha256 or sha(nvidia_smi) != args.nvidia_smi_sha256:
        raise ValueError("probe binding or nvidia-smi changed")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = dict(status="ALLOCATION_STARTED", formal_result=False, allocation_job=job,
                 allocation_deadline_utc=deadline.isoformat(), freeze=str(freeze_path), steps=[])
    status_path = output / "allocation_status.json"

    def save():
        status_path.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")

    def run(name, argv):
        state["status"] = name.upper() + "_RUNNING"
        save()
        with (output / (name + ".stdout.log")).open("w") as out, (output / (name + ".stderr.log")).open("w") as err:
            result = subprocess.run(argv, stdout=out, stderr=err, check=False)
        (output / (name + ".exit_code.txt")).write_text(str(result.returncode) + "\n")
        state["steps"].append(dict(name=name, argv=argv, exit_code=result.returncode))
        save()
        if result.returncode:
            state["status"] = name.upper() + "_FAILED"
            save()
            return result.returncode
        return 0

    save()
    try:
        node_path = root / "runner/node/node_preflight.py"
        spec = importlib.util.spec_from_file_location("actual_timing_node", node_path)
        node = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(node)
        helper = node.check_binding(probe_binding)
        now = datetime.now(timezone.utc)
        if (deadline - now).total_seconds() < args.budget_seconds + 75:
            raise ValueError("allocation remaining time cannot fit node query, timing budget and cleanup")
        with (output / "node.probe.json").open("w") as out, (output / "node.probe.stderr.txt").open("w") as err:
            result = subprocess.run([str(helper)], stdout=out, stderr=err, timeout=60, check=False)
        (output / "node.probe.exit_code.txt").write_text(str(result.returncode) + "\n")
        if result.returncode:
            state["status"] = "NODE_QUERY_FAILED"
            save()
            return result.returncode
        probe = json.loads((output / "node.probe.json").read_text())
        stamp = datetime.now(timezone.utc)
        # Compute TTL AFTER querying, so the receipt never extends the real allocation.
        ttl = min(8 * 3600, math.floor((deadline - stamp).total_seconds()) - 1)
        if ttl < args.budget_seconds + 9:
            raise ValueError("node receipt cannot cover timing budget plus cleanup")
        clocks = set()
        for plan in freeze["plans"]:
            with bound(plan["plan"], freeze_path.parent).open(newline="") as stream:
                clocks.update(int(row["frequency_mhz"]) for row in csv.DictReader(stream))
        clocks = sorted(clocks)
        receipt = node.make_receipt(probe, gpus=4, required_clocks=clocks, environment=os.environ,
                                    hostname=socket.gethostname(), valid_for_seconds=ttl, now=stamp)
        receipt["probe"] = dict(path=str(output / "node.probe.json"), sha256=sha(output / "node.probe.json"),
                                exit_code=0, binding_path=str(probe_binding), binding_sha256=sha(probe_binding))
        receipt_path = output / "node.json"
        dump(receipt_path, receipt)
        rc = run("startup", [sys.executable, "-B", str(Path(__file__).with_name("startup_diagnostic.py")),
                             "--boundary-root", str(root), "--freeze", str(freeze_path), "--freeze-sha256", args.freeze_sha256,
                             "--node-receipt", str(receipt_path), "--node-receipt-sha256", sha(receipt_path),
                             "--nvidia-smi", str(nvidia_smi), "--nvidia-smi-sha256", sha(nvidia_smi),
                             "--timing-budget-seconds", str(args.budget_seconds),
                             "--process-timeout-seconds", str(args.process_timeout_seconds), "--output", str(output / "startup")])
        if rc:
            return rc
        argv = [sys.executable, "-B", str(root / "timing_integration_20261113/run_timing.py"),
                "--freeze", str(freeze_path), "--freeze-sha256", args.freeze_sha256,
                "--node-receipt", str(receipt_path), "--node-receipt-sha256", sha(receipt_path),
                "--nvidia-smi", str(nvidia_smi), "--nvidia-smi-sha256", sha(nvidia_smi),
                "--output", str(output / "timing"), "--budget-seconds", str(args.budget_seconds),
                "--process-timeout-seconds", str(args.process_timeout_seconds), "--execute"]
        rc = run("timing", argv)
        if rc:
            return rc
        rc = run("analysis", [sys.executable, "-B", str(root / "timing_integration_20261113/analyze_timing.py"),
                              "--freeze", str(freeze_path), "--freeze-sha256", args.freeze_sha256,
                              "--timing", str(output / "timing"), "--output", str(output / "analysis")])
        if rc:
            return rc
        state["status"] = "ANALYSIS_COMMAND_COMPLETED"
        # Formal status is the analyzer's output, never inferred from this wrapper.
        save()
        return 0
    except BaseException as error:
        state.update(status="ALLOCATION_ENTRY_FAILED", error=f"{type(error).__name__}: {error}")
        save()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
