#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU-only revalidation at the original Lille paths; never executes an ELF."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(capture_root, output):
    capture_root, output = capture_root.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    validator_path = Path(__file__).with_name("validate_evidence_rounded.py")
    validator = load_module("rounding_amended_validator", validator_path)
    result = {"status": "REVALIDATION_STARTED", "formal_result": False,
              "gpu_executed": False, "original_failed_receipt_preserved": True,
              "validator": {"path": str(validator_path), "sha256": sha(validator_path)},
              "runs": {}}
    try:
        reference = None
        reference_path = None
        for policy in ("static", "dynamic"):
            directory = capture_root / "results_2248600" / f"driver_tiny_k8_{policy}"
            wrapper = directory / "run"
            expected_path = directory / "expected.json"
            expected = json.loads(expected_path.read_text())
            evidence = validator.validate_run(wrapper, expected)
            (output / f"{policy}_evidence_amended.json").write_text(json.dumps(evidence, indent=2) + "\n")
            if evidence.get("status") != "VALID_RUN_EVIDENCE":
                raise ValueError(f"{policy} full evidence check failed: {evidence.get('errors')}")
            if reference is None:
                reference_path = Path(expected["source_path"]).with_name("reference.py")
                contract = json.loads((wrapper / "contract.json").read_text())
                declared = next(item for item in contract["additional_artifacts"] if item["path"] == str(reference_path))
                if sha(reference_path) != declared["sha256"]:
                    raise ValueError("original independent reference source identity differs")
                reference = load_module("original_tiny_reference", reference_path)
            numeric = reference.compare_directory(wrapper / "application", tolerance=2e-5)
            (output / f"{policy}_reference.json").write_text(json.dumps(numeric, indent=2) + "\n")
            if numeric.get("status") != "PASS":
                raise ValueError(f"{policy} tiny numerical comparison failed")
            old_numeric = json.loads((directory / "reference.json").read_text()) if policy == "static" else None
            if old_numeric is not None:
                if old_numeric.get("status") != "PASS" or old_numeric.get("scope") != numeric["scope"]:
                    raise ValueError("preserved static reference was not an independent PASS")
                previous = [(row["iteration"], row["batch"], row["output_sha256"]) for row in old_numeric["comparisons"]]
                current = [(row["iteration"], row["batch"], row["output_sha256"]) for row in numeric["comparisons"]]
                if previous != current:
                    raise ValueError("recomputed reference reads different full outputs")
            result["runs"][policy] = {"wrapper_dir": str(wrapper), "expected": expected,
                                      "expected_file": {"path": str(expected_path), "sha256": sha(expected_path)},
                                      "original_evidence": {"path": str(directory / "evidence.json"), "sha256": sha(directory / "evidence.json")},
                                      "source_sha256": sha(expected["source_path"]), "binary_sha256": sha(expected["binary_path"]),
                                      "evidence_status": evidence["status"], "numeric_status": numeric["status"],
                                      "numeric_report_equals_original": numeric == old_numeric if old_numeric is not None else None,
                                      "numeric_note": "A new CPU recomputation is retained; full-output hashes and independent PASS are checked. Floating error ratios may differ across CPU/Python runtimes."}
        static = result["runs"]["static"]
        gate = {"wrapper_dir": static["wrapper_dir"], "expected": static["expected"],
                "reference_path": str(reference_path), "reference_sha256": sha(reference_path),
                "receipt_path": str(output / "static_reference.json"), "receipt_sha256": sha(output / "static_reference.json")}
        dynamic = result["runs"]["dynamic"]
        equivalent = validator.compare_verification_runs(static["wrapper_dir"], static["expected"],
                                                         dynamic["wrapper_dir"], dynamic["expected"], gate, mode="policy")
        (output / "policy_equivalence.json").write_text(json.dumps(equivalent, indent=2) + "\n")
        if equivalent.get("status") != "VERIFIED_OUTPUT_EQUIVALENCE":
            raise ValueError(f"policy equivalence failed: {equivalent.get('errors')}")
        result.update(status="REVALIDATED_TINY_EVIDENCE_ONLY", tiny_gate=gate,
                      limits="K8 tiny only; remaining nine capture processes not run; not calibration, freeze, or formal timing")
    except Exception as error:
        result.update(status="REVALIDATION_FAILED", error=f"{type(error).__name__}: {error}")
    (output / "REVALIDATION.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.capture_root, args.output)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "REVALIDATED_TINY_EVIDENCE_ONLY" else 1)
