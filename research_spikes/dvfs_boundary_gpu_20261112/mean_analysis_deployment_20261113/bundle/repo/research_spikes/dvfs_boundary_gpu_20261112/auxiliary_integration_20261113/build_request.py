#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Bind completed capture diagnostics for the independent auxiliary reader.

This constructs a request, not an acceptance receipt. The reader performs the
actual stored-versus-recomputed evidence and tiny-reference checks afterward.
No GPU API, application, network or scheduler operation occurs here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"missing input: {path}")
    return {"path": str(path), "sha256": sha(path)}


def read_json(path):
    return json.loads(Path(path).read_text())


def build_request(capture, approved_runtime, validator, output, *, allow_synthetic=False, allow_partial=False):
    capture, output = Path(capture).resolve(), Path(output).resolve()
    status_path = capture / "capture_status.json"
    capture_ref = reference(status_path)
    status = read_json(status_path)
    if output.exists() or output.with_suffix(output.suffix + ".selection.json").exists():
        raise FileExistsError("request or selection record already exists")
    if status.get("schema_version") != 1 or status.get("formal_result") is not False or status.get("real_campaign_freeze") is not False:
        raise ValueError("capture is not the non-formal capture schema")
    synthetic = status.get("synthetic", False)
    if type(synthetic) is not bool or (synthetic and not allow_synthetic):
        raise ValueError("synthetic capture requires explicit allowance")
    if status.get("status") != "CAPTURED_NOT_FROZEN":
        if not allow_partial or status.get("status") != "CAPTURE_FAILED":
            raise ValueError("capture incomplete; --allow-partial is required for completed diagnostics only")
    approved_ref, validator_ref = reference(approved_runtime), reference(validator)
    approved = read_json(approved_runtime)
    expected_status = "SYNTHETIC_APPROVED_COMPILE_IDENTITY" if synthetic else "APPROVED_COMPILE_IDENTITY_NOT_GPU_VALIDATED"
    if (approved.get("schema_version") != 1 or approved.get("kind") != "boundary_approved_runtime"
            or approved.get("status") != expected_status):
        raise ValueError("approved runtime schema/synthetic scope differs")
    identities = {key: approved.get(key) for key in ("source_sha256", "binary_sha256")}
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in identities.values()):
        raise ValueError("full approved source/binary hashes required")
    runs, excluded, seen = [], [], set()
    for step in status.get("steps", []):
        if step.get("tool") != "driver" or step.get("mode") not in ("calibration", "diagnostic"):
            continue
        name = step.get("name", "")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name) or name in seen:
            raise ValueError("malformed or duplicate capture step name")
        seen.add(name)
        if step.get("status") != "CAPTURED_VALIDATED_NOT_FROZEN":
            if not allow_partial:
                raise ValueError(f"diagnostic step incomplete: {name}")
            excluded.append({"name": name, "status": step.get("status")})
            continue
        directory = capture / name
        expected_path, receipt_path = directory / "expected.json", directory / "evidence.json"
        expected_ref, receipt_ref = reference(expected_path), reference(receipt_path)
        if step.get("evidence") != receipt_ref:
            raise ValueError(f"capture status does not bind the actual stored evidence: {name}")
        expected, receipt = read_json(expected_path), read_json(receipt_path)
        if expected.get("stage") != step["mode"] or expected.get("synthetic", False) is not synthetic:
            raise ValueError(f"capture/expected stage or synthetic scope differs: {name}")
        if any(expected.get(key) != value for key, value in identities.items()):
            raise ValueError(f"capture expected driver differs from approved runtime: {name}")
        if expected.get("tiny_gate") is None:
            raise ValueError(f"independent tiny gate missing: {name}")
        if receipt.get("status") != "VALID_RUN_EVIDENCE" or receipt.get("formal_result") is not False:
            raise ValueError(f"stored evidence is not valid: {name}")
        runs.append({"label": name, "wrapper_dir": str(directory / "run"), "expected": expected_ref, "receipt": receipt_ref})
    if not runs:
        raise ValueError("no completed calibration/diagnostic runs")
    request = {"schema_version": 1, "kind": "boundary_auxiliary_request", "synthetic": synthetic,
               "validator": validator_ref, "approved_runtime": approved_ref, "runs": runs}
    if sha(status_path) != capture_ref["sha256"]:
        raise ValueError("capture status changed during request construction")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(request, stream, indent=2); stream.write("\n")
    selection = {"status": "AUXILIARY_REQUEST_BOUND_NOT_ACCEPTED", "formal_result": False,
                 "capture_status": capture_ref, "request": reference(output), "included_runs": [row["label"] for row in runs],
                 "excluded_incomplete_diagnostics": excluded, "partial_capture_explicit": allow_partial,
                 "constructor_source_sha256": sha(__file__),
                 "precision_note": "Reader lag values use rounded switch timestamps; timestamp_quantum_ms is resolution, not exact application time. For a conservative return-relative lag bound allow at least half the return timestamp quantum; do not silently rewrite original observations."}
    output.with_suffix(output.suffix + ".selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--approved-runtime", required=True, type=Path)
    parser.add_argument("--validator", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    result = build_request(args.capture, args.approved_runtime, args.validator, args.output,
                           allow_synthetic=args.allow_synthetic, allow_partial=args.allow_partial)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
