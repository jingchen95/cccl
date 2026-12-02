#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Validate all declared GCN plans/replays/batches and their 64 indexed samples.

New results use pre-run run_contract.json; legacy directories require independent expectations from their
environment/manifest or explicit CLI arguments. Observed checksum counts never determine expected coverage.
Every replay, including later reference replays, is compared with the reference's first declared replay.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

RTOL, ATOL, SAMPLES = 1e-4, 1e-6, 64


def sample_position(index, rows, features):
    if index < 4:
        return rows - 1 if index & 1 else 0, features - 1 if index & 2 else 0
    return (index * 2654435761 + 12345) % rows, (index * 40503 + 7) % features


def read_csv(path, required):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(line for line in stream if not line.startswith("#"))
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not set(required) <= set(names):
            raise ValueError(f"{path}: missing or duplicate CSV columns")
        rows = list(reader)
    if not rows or any(None in row or any(row[name] is None for name in required) for row in rows):
        raise ValueError(f"{path}: empty or malformed CSV")
    return rows


def integer(value, label, minimum=0):
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: expected integer") from None
    if isinstance(value, bool) or str(result) != str(value) or result < minimum:
        raise ValueError(f"{label}: invalid integer {value!r}")
    return result


def finite(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: invalid number") from None
    if not math.isfinite(result):
        raise ValueError(f"{label}: non-finite value")
    return result


def exact(actual, expected, label):
    actual, expected = set(actual), set(expected)
    if actual != expected:
        raise ValueError(f"{label}: incomplete or unexpected coverage; missing={sorted(expected - actual)[:4]}, "
                         f"extra={sorted(actual - expected)[:4]}")


def keyed(rows, columns, label):
    result = {}
    for row in rows:
        key = tuple(row[name] if name == "plan" else integer(row[name], f"{label} {name}") for name in columns)
        if key in result:
            raise ValueError(f"{label}: duplicate key {key}")
        result[key] = row
    return result


def sidecar(path):
    rows = [line.rstrip("\n").split("=", 1) for line in path.read_text().splitlines() if "=" in line]
    if len(rows) != len({key for key, value in rows}):
        raise ValueError(f"{path}: duplicate metadata field")
    return dict(rows)


def manifest_files(directory):
    rows = read_csv(directory / "manifest.csv", ("plan", "policy", "k", "file"))
    files = {}
    for row in rows:
        if not row["file"] and row.get("alias"):
            continue  # alias rows name an existing physical plan; the runner never executes an alias file
        name = Path(row["file"]).stem
        if not name or Path(row["file"]).name != row["file"]:
            raise ValueError("manifest plan file must be a CSV basename")
        if name in files:
            raise ValueError("manifest has duplicate physical plans")
        files[name] = row
    if any(not row["file"] and row.get("alias") and row["plan"] not in files for row in rows):
        raise ValueError("manifest alias refers to a missing physical plan")
    return files


def expectations(directory, reference=None, expected_repeats=None, expected_plans=None, require_contract=False):
    if expected_plans is not None and len(expected_plans) != len(set(expected_plans)):
        raise ValueError("duplicate explicit expected plans")
    path = directory / "run_contract.json"
    if path.exists():
        contract = json.loads(path.read_text())
        if (contract.get("schema_version") != 1 or contract.get("mode") != "verification"
                or contract.get("checksum") is not True or contract.get("input_mode") != "batch-reset"
                or contract.get("samples_per_batch") != SAMPLES):
            raise ValueError("run_contract must declare verification/checksum/batch-reset/64 samples")
        names = contract["selected_plans"]
        if not names or len(names) != len(set(names)):
            raise ValueError("run_contract: empty or duplicate selected plans")
        entries = contract["plans"]
        if len(entries) != len({entry["name"] for entry in entries}):
            raise ValueError("run_contract: duplicate plan metadata")
        plans = {entry["name"]: entry for entry in entries}
        exact(plans, names, "run_contract selected plans")
        exact((plan.stem for plan in (directory / "plans").glob("*.csv") if plan.name != "manifest.csv"),
              names, "copied plan CSVs")
        exact((path.name[:-len(".execution.txt")] for path in (directory / "workers" / "runs").glob("*.execution.txt")),
              names, "execution metadata plans")
        count = integer(contract["expected_repeats"], "expected_repeats", 1)
        chosen_ref = contract["reference_plan"]
        if reference is not None and reference != chosen_ref:
            raise ValueError("explicit reference differs from run_contract")
        if expected_repeats is not None and expected_repeats != count:
            raise ValueError("explicit repeats differ from run_contract")
        if expected_plans is not None:
            exact(expected_plans, names, "explicit plans vs run_contract")
        for name, entry in plans.items():
            if integer(entry["expected_repeats"], f"{name} repeats", 1) != count:
                raise ValueError(f"{name}: repeat declaration differs from run_contract")
            if entry["file"] != f"{name}.csv" or Path(entry["file"]).name != entry["file"]:
                raise ValueError(f"{name}: invalid plan filename")
            used = directory / "plans" / entry["file"]
            if hashlib.sha256(used.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"{name}: plan CSV hash differs")
            for field in ("batches", "layers", "rows", "features", "slots", "nnz_per_row"):
                integer(entry[field], f"{name} {field}", 1)
            shapes = keyed(entry["batch_shapes"], ("batch",), "batch shape metadata")
            exact(shapes, {(batch,) for batch in range(entry["batches"])}, "declared batch shapes")
            for shape in shapes.values():
                integer(shape["nnz_per_row"], "batch nnz per row", 1)
            if max(integer(shape["rows"], "declared batch rows", 1) for shape in shapes.values()) != entry["rows"]:
                raise ValueError("declared maximum rows differ from batch shapes")
        from gcn_run_contract import validate_completed_app_evidence

        validate_completed_app_evidence(directory, run_contract=contract)
        return chosen_ref, count, plans, "run_contract.json"

    if require_contract or (directory / "preparation.json").exists() or any(
            (directory / "workers" / "runs").glob("*.execution.txt")):
        raise ValueError("modern checksum validation requires the missing run_contract.json")

    manifest = manifest_files(directory)
    environment = (directory / "environment.txt").read_text() if (directory / "environment.txt").exists() else ""
    declared = re.search(r"(?:^|\s)repeats=(\d+)(?:\s|$)", environment)
    if expected_repeats is None and declared is None:
        raise ValueError("legacy run needs independently declared expected repeats (environment or --expected-repeats)")
    count = integer(expected_repeats if expected_repeats is not None else declared[1], "expected repeats", 1)
    if declared is not None and int(declared[1]) != count:
        raise ValueError("explicit repeats differ from environment")
    selected = set(manifest)
    plan_filter = re.search(r"(?:^|\s)plan_filter=(.*?) checksum=", environment)
    plan_dir = re.search(r"(?:^|\s)plan_dir=(\S+)", environment)
    if plan_filter and plan_filter[1]:
        pattern = re.compile(plan_filter[1])
        selected = {name for name, row in manifest.items()
                    if pattern.search(f"{plan_dir[1] if plan_dir else ''}/{row['file']}")}
    if expected_plans is not None:
        if plan_filter is not None:
            exact(expected_plans, selected, "explicit plans vs recorded selection")
        selected = set(expected_plans)
        if not selected <= set(manifest):
            raise ValueError("explicit expected plan is absent from manifest")
    if not selected:
        raise ValueError("empty selected plan set")
    if reference is None:
        defaults = [name for name in selected if manifest[name]["policy"] == "default"]
        if not defaults:
            raise ValueError("no manifest default reference; provide --reference")
        max_k = max(integer(manifest[name]["k"], "manifest k", 1) for name in defaults)
        refs = [name for name in defaults if int(manifest[name]["k"]) == max_k]
        if len(refs) != 1:
            raise ValueError("ambiguous manifest reference; provide --reference")
        reference = refs[0]
    plans = {}
    for name in sorted(selected):
        plan = read_csv(directory / "plans" / manifest[name]["file"], ("batch", "layer"))
        batches = {integer(row["batch"], "plan batch") for row in plan}
        layers = {integer(row["layer"], "plan layer") for row in plan}
        exact(batches, range(max(batches) + 1), f"{name} plan batches")
        exact(layers, range(max(layers) + 1), f"{name} plan layers")
        plans[name] = {"batches": len(batches), "layers": len(layers)}
    return reference, count, plans, "legacy environment/manifest/plan declarations"


def ratio(error, tolerance):
    return error / tolerance if tolerance else (0.0 if error == 0 else math.inf)


def indexed_excess(values, reference):
    exact(values, reference, "indexed sample positions")
    if not reference:
        raise ValueError("empty indexed reference")
    if any(not math.isfinite(value) for value in (*values.values(), *reference.values())):
        raise ValueError("non-finite indexed value")
    scale = max(abs(value) for value in reference.values())
    return max(ratio(abs(values[index] - value), RTOL * abs(value) + ATOL * scale)
               for index, value in reference.items())


def validate_directory(directory, reference=None, expected_repeats=None, expected_plans=None, require_contract=False):
    directory = Path(directory)
    reference, repeats, plans, evidence = expectations(directory, reference, expected_repeats, expected_plans, require_contract)
    if reference not in plans:
        raise ValueError("reference is not in the selected plan set")
    runs = directory / "workers" / "runs"
    raw = keyed(read_csv(runs / "raw_runs.csv", ("plan", "repeat", "batches", "layers", "rows", "features",
                                                "slots", "gpus", "time_ms", "energy_mj")),
                ("plan", "repeat"), "raw runs")
    exact(raw, {(name, repeat) for name in plans for repeat in range(repeats)}, "raw replay IDs")
    for name, expected in plans.items():
        first = raw[(name, 0)]
        for field in ("batches", "layers", "rows", "features"):
            value = integer(first[field], f"{name} {field}", 1)
            if field in expected and expected[field] != value:
                raise ValueError(f"{name}: raw {field} differs from declaration")
            expected.setdefault(field, value)
        for repeat in range(repeats):
            for field in ("batches", "layers", "rows", "features"):
                if integer(raw[(name, repeat)][field], field, 1) != expected[field]:
                    raise ValueError(f"{name}: raw shape changed across replays")
            run = raw[(name, repeat)]
            slots, gpus = integer(run["slots"], "raw slots", 1), integer(run["gpus"], "raw gpus", 1)
            if slots != integer(first["slots"], "first replay slots", 1) or gpus != integer(first["gpus"], "first replay gpus", 1):
                raise ValueError(f"{name}: raw GPU/slot configuration changed across replays")
            if "slots" in expected and slots != expected["slots"] or "gpus" in expected and gpus != len(expected["gpus"]):
                raise ValueError(f"{name}: raw GPU/slot configuration differs from contract")
            if any(finite(run[field], field) <= 0 for field in ("time_ms", "energy_mj")):
                raise ValueError(f"{name}: non-positive raw time/energy")
        if tuple(expected[field] for field in ("batches", "layers", "features", "rows")) != tuple(
                integer(raw[(reference, 0)][field], field, 1) for field in ("batches", "layers", "features", "rows")):
            raise ValueError(f"{name}: shape differs from reference")
        if evidence == "run_contract.json":
            execution = sidecar(runs / f"{name}.execution.txt")
            want = {"schema_version": "1", "status": "PASS", "plan": name, "mode": "verification",
                    "input_mode": "batch-reset", "initialization_timing": "inside-window",
                    "repeats": str(repeats), "samples_per_batch": str(SAMPLES),
                    "warmup_outputs_recorded": "0", "checksum_gpu_work_in_window": "1",
                    "checksum_readback_timing": "outside-window"}
            want.update({field: str(expected[field]) for field in ("batches", "layers", "rows", "features", "slots", "nnz_per_row")})
            want["batch_shapes"] = ";".join(f"{shape['batch']}:{shape['rows']}:{shape['nnz_per_row']}"
                                           for shape in sorted(expected["batch_shapes"], key=lambda shape: shape["batch"]))
            if any(execution.get(field) != value for field, value in want.items()):
                raise ValueError(f"{name}: execution metadata differs from verification contract")
    moments = keyed(read_csv(runs / "checksums.csv", ("plan", "repeat", "batch", "rows", "sum", "sum_of_squares")),
                    ("plan", "repeat", "batch"), "checksums")
    keys = {(name, repeat, batch) for name, entry in plans.items() for repeat in range(repeats)
            for batch in range(entry["batches"])}
    exact(moments, keys, "checksum plan/replay/batch IDs")
    samples = {}
    for row in read_csv(runs / "samples.csv", ("plan", "repeat", "batch", "rows", "index", "row", "feature", "value")):
        key = (row["plan"], integer(row["repeat"], "sample repeat"), integer(row["batch"], "sample batch"))
        index = integer(row["index"], "sample index")
        group = samples.setdefault(key, {})
        if index in group:
            raise ValueError(f"samples: duplicate index {key}/{index}")
        group[index] = row
    exact(samples, keys, "sample plan/replay/batch IDs")
    values, numeric_moments = {}, {}
    for key in sorted(keys):
        name, repeat, batch = key
        entry, moment = plans[name], moments[key]
        rows = integer(moment["rows"], "checksum rows", 1)
        if rows > entry["rows"]:
            raise ValueError("checksum rows exceed declared maximum")
        if "batch_shapes" in entry:
            shapes = {shape["batch"]: shape for shape in entry["batch_shapes"]}
            if integer(shapes[batch]["rows"], "declared batch rows", 1) != rows:
                raise ValueError(f"{key}: checksum shape differs from contract")
        if rows != integer(moments[(reference, 0, batch)]["rows"], "reference batch rows", 1):
            raise ValueError(f"{key}: checksum shape differs from reference")
        numeric_moments[key] = finite(moment["sum"], "checksum sum"), finite(moment["sum_of_squares"], "checksum squares")
        if numeric_moments[key][1] < 0:
            raise ValueError("negative sum of squares")
        exact(samples[key], range(SAMPLES), f"{key} sample indices")
        values[key] = {}
        for index, sample in samples[key].items():
            if integer(sample["rows"], "sample rows", 1) != rows:
                raise ValueError(f"{key}: sample shape differs from checksum")
            position = integer(sample["row"], "sample row"), integer(sample["feature"], "sample feature")
            if position != sample_position(index, rows, entry["features"]):
                raise ValueError(f"{key}: sample coordinate differs from sample_position at index {index}")
            values[key][index] = finite(sample["value"], "sample value")
    for batch in range(plans[reference]["batches"]):
        key = reference, 0, batch
        if numeric_moments[key][1] <= 0 or not any(values[key].values()):
            raise ValueError(f"reference batch {batch}: all-zero output cannot establish correctness")
    report = {}
    for name, entry in sorted(plans.items()):
        moment_excess, sample_excess = 0.0, 0.0
        for repeat in range(repeats):
            for batch in range(entry["batches"]):
                key, ref_key = (name, repeat, batch), (reference, 0, batch)
                moment_excess = max(moment_excess, *(ratio(abs(value - ref), RTOL * abs(ref))
                                                    for value, ref in zip(numeric_moments[key], numeric_moments[ref_key])))
                sample_excess = max(sample_excess, indexed_excess(values[key], values[ref_key]))
        report[name] = {"status": "PASS" if max(moment_excess, sample_excess) <= 1 else "FAIL",
                        "replays": repeats, "batches": entry["batches"], "moment_tolerance_excess": moment_excess,
                        "indexed_tolerance_excess": sample_excess}
    return {"status": "PASS" if all(row["status"] == "PASS" for row in report.values()) else "FAIL",
            "reference": reference, "expected_repeats": repeats, "coverage_evidence": evidence, "plans": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--reference")
    parser.add_argument("--expected-repeats", type=int)
    parser.add_argument("--expected-plans", nargs="+")
    parser.add_argument("--require-contract", action="store_true")
    args = parser.parse_args(argv)
    status = 0
    for directory in args.directories:
        try:
            result = validate_directory(directory, args.reference, args.expected_repeats, args.expected_plans,
                                        require_contract=args.require_contract)
            print(f"{directory}: reference {result['reference']}, {result['expected_repeats']} measured replays; "
                  f"{result['status']} ({result['coverage_evidence']})")
            for name, row in result["plans"].items():
                print(f"  {name}: {row['status']}; moments excess {row['moment_tolerance_excess']:.3g}, "
                      f"indexed excess {row['indexed_tolerance_excess']:.3g}")
            status = max(status, 0 if result["status"] == "PASS" else 2)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"{directory}: FAIL: {error}")
            status = max(status, 1)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
