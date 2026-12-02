#!/usr/bin/env python3
"""Prepare the 2253960 evidence-only correction in a fresh directory on Lille."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory


MANIFEST_SHA = "648191a8e59f33a5057404f68ae506aafa1c0f8f98640ed8c545650736898e95"
FREEZE_SHA = "1bd0c2803dbaa177ac71ca60222890c120e63492d28be4c0715d652d514880a9"
OLD_ORDER = ('    "propagation_steps", "dense_steps", "rows", "nnz_per_row", "features", "batches", "gpus",\n'
             '    "slots_per_gpu", "warmup", "repeats", "clock_sample_ms",')
NEW_ORDER = ('    "rows", "nnz_per_row", "features", "batches", "gpus", "slots_per_gpu",\n'
             '    "propagation_steps", "dense_steps", "warmup", "repeats", "clock_sample_ms",')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def ref(path):
    return {"path": str(path.resolve(strict=True)), "sha256": sha(path)}


def bound(binding):
    path = Path(binding["path"])
    if sha(path) != binding["sha256"]:
        raise ValueError(f"bound input changed: {path}")
    return path


def dump(path, document):
    with path.open("x") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")


def replace_once(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"expected exactly one occurrence in {path}")
    path.write_text(source.replace(old, new, 1))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prepare(original_bundle, output):
    manifest_path = original_bundle / "manifest.json"
    if sha(manifest_path) != MANIFEST_SHA:
        raise ValueError("original launch manifest differs from 2253960")
    manifest = read(manifest_path)
    for name, digest in manifest["files"].items():
        bound({"path": str(original_bundle / name), "sha256": digest})
    if manifest["freeze_sha256"] != FREEZE_SHA:
        raise ValueError("original freeze identity differs from 2253960")
    original_freeze = bound({"path": manifest["freeze_path"], "sha256": FREEZE_SHA})
    freeze = read(original_freeze)
    old_validator = bound(freeze["validator"])
    old_glue = bound(freeze["timing_implementation"]["integration"])

    output.mkdir(parents=False, exist_ok=False)
    bundle = output / "bundle"
    shutil.copytree(original_bundle, bundle)
    runtime = output / "runtime"
    shutil.copytree(old_glue.parent.parent, runtime, ignore=shutil.ignore_patterns("__pycache__"))
    validator = output / "validate_evidence.py"
    shutil.copyfile(old_validator, validator)
    replace_once(validator, OLD_ORDER, NEW_ORDER)
    validator_ref = ref(validator)

    glue_path = runtime / old_glue.parent.name / old_glue.name
    launch = bundle / "launch/run_allocation.py"
    for path in (glue_path, launch):
        replace_once(path, freeze["validator"]["sha256"], validator_ref["sha256"])
    freeze["validator"] = validator_ref
    freeze["timing_implementation"]["integration"] = ref(glue_path)
    freeze_path = output / "frozen_predictions.json"
    dump(freeze_path, freeze)

    source_manifest_path = bundle / "launch/SOURCE_MANIFEST.json"
    source_manifest = read(source_manifest_path)
    source_manifest["files"][launch.name] = sha(launch)
    source_manifest_path.unlink()
    dump(source_manifest_path, source_manifest)
    manifest.update(freeze_path=str(freeze_path), freeze_sha256=sha(freeze_path))
    manifest["files"] = {name: sha(bundle / name) for name in manifest["files"]}
    manifest["supersedes_freeze_sha256"] = FREEZE_SHA
    manifest["validator"] = validator_ref
    manifest["boundary_root"] = str(runtime)
    (bundle / "manifest.json").unlink()
    dump(bundle / "manifest.json", manifest)
    return original_freeze, freeze_path, glue_path


def audit(original_freeze, freeze_path, glue_path, startup):
    glue = load("revised_timing_glue", glue_path)
    old, new = read(original_freeze), read(freeze_path)
    old["validator"] = new["validator"]
    old["timing_implementation"]["integration"] = new["timing_implementation"]["integration"]
    if old != new:
        raise ValueError("campaign changed outside the two evidence-tool references")
    campaign, _, _ = glue.delivered()
    api = glue.timing_api(new, freeze_path.parent, campaign)
    context = campaign.load_freeze(api, freeze_path, sha(freeze_path))
    process, validator = api["process"], api["evidence"]
    for plan in context["plans"].values():
        config = plan["config"]
        paths = (context["runtime"]["binary"], plan["path"], startup / "run/application")
        for mode in (config, dict(config, trace=True), dict(config, allow_clocks=False)):
            if validator.expected_argv(*paths, mode) != process.build_argv(mode, *paths):
                raise ValueError("runner and validator produce different invocations")
    expected = read(startup / "expected.json")
    wrapper = startup / "run"
    actual = read(wrapper / "argv.json")
    evidence = validator.expected_argv(expected["binary_path"], wrapper / "plan.csv", wrapper / "application", expected["config"])
    if expected["expected_argv"] == actual or evidence != actual:
        raise ValueError("2253960 must reproduce the old mismatch and pass the new exact check")
    expected["expected_argv"] = evidence
    checked = validator.validate_run(wrapper, expected)
    if checked["status"] != "VALID_RUN_EVIDENCE":
        raise ValueError(f"2253960 evidence still fails after the argv correction: {checked}")
    bracket = load("startup_bracket", freeze_path.parent / "bundle/launch/startup_diagnostic.py")
    application = wrapper / "application"
    proof = bracket.bracket_check(bracket.rows(application / "task_trace.csv"),
                                  bracket.rows(application / "trace_origins.csv"),
                                  bracket.rows(wrapper / "plan.csv"), expected["config"])
    if proof["status"] != "PARALLEL_START_PROVEN":
        raise ValueError(f"2253960 parallel start not proven after exact comparison passes: {proof}")
    return {"status": "CPU_AUDIT_PASSED", "freeze_sha256": sha(freeze_path), "plans": len(context["plans"]),
            "blocks": new["blocks"], "replayed": checked["status"], "startup_parallelism": proof["status"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-bundle", type=Path, required=True)
    parser.add_argument("--startup", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Omit to audit without retaining deployment files.")
    args = parser.parse_args()
    original_bundle = args.original_bundle.resolve(strict=True)
    startup = args.startup.resolve(strict=True)
    if args.output is None:
        with TemporaryDirectory(prefix="boundary-argv-audit-") as temp:
            print(json.dumps(audit(*prepare(original_bundle, Path(temp) / "candidate"), startup), indent=2))
    else:
        output = args.output.resolve()
        receipt = audit(*prepare(original_bundle, output), startup)
        dump(output / "CPU_AUDIT.json", receipt)
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
