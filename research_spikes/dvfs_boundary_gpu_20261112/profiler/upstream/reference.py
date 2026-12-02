#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Independent tiny full-field reference for phase_boundary.cu's row-major math.

No NumPy/GPU dependency: explicitly accumulates CSR propagation and dense products
in Python float64 from float32-rounded generated coefficients and input values.
This reference deliberately has no planner, stream, buffer-slot, or clock logic.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def harmonic(count: int) -> float:
    result = f32(0.0)
    for index in range(1, count + 1):
        result = f32(result + f32(1.0 / index))
    return result


def coefficients(rows: int, degree: int, features: int):
    hn, hf = harmonic(degree - 1), harmonic(features)
    graph = [
        [((row + lane * 8191) % rows,
          f32(1.0 if degree == 1 else (0.95 if lane == 0 else f32(f32(0.05) / lane) / hn)))
         for lane in range(degree)]
        for row in range(rows)
    ]
    weights = [
        [f32(f32(0.99 if row == column else 0.0)
             + f32(f32(f32(0.01) / ((column - row + features) % features + 1)) / hf))
         for column in range(features)]
        for row in range(features)
    ]
    return graph, weights


def initial(rows: int, features: int, batch: int):
    # CUDA compilation must disable FMA contraction to match these generator
    # rounding points; the matrix products themselves still use library math.
    return [
        [f32(f32(f32(0.01) * f32(1.0 + f32(batch / 64.0)))
             + f32(f32(f32(0.002) * ((index * 17 + 11 + batch * 7919) % 251)) / 251.0))
         for index in range(row * features, (row + 1) * features)]
        for row in range(rows)
    ]


def reference(rows: int, degree: int, features: int, batch: int, propagation: int, dense: int):
    if min(rows, degree, features, propagation, dense) < 1 or batch < 0:
        raise ValueError("positive shapes/steps and nonnegative batch required")
    graph, weights = coefficients(rows, degree, features)
    values = initial(rows, features, batch)
    for _ in range(propagation):
        values = [[sum(weight * values[column][feature] for column, weight in graph[row])
                   for feature in range(features)] for row in range(rows)]
    for _ in range(dense):
        values = [[sum(values[row][inner] * weights[inner][column] for inner in range(features))
                   for column in range(features)] for row in range(rows)]
    flattened = [value for row in values for value in row]
    if not all(math.isfinite(value) for value in flattened) or not any(flattened):
        raise ValueError("reference itself became nonfinite or zero")
    return flattened


def read_key_values(path: Path):
    result = {}
    for line in path.read_text().splitlines():
        key, value = line.split("=", 1)
        if key in result:
            raise ValueError(f"duplicate metadata field {key}")
        result[key] = value
    return result


def compare_directory(directory: Path, tolerance: float = 2e-5):
    metadata = read_key_values(directory / "execution.txt")
    exact = {
        "status": "EXECUTION_COMPLETE", "exit_code": "0", "mode": "verification", "verify": "1", "dump_full": "1",
        "buffers_per_slot": "2", "activation_layout": "row-major", "input_mode": "batch-reset",
        "blas_math": "CUBLAS_PEDANTIC_MATH", "spmm_algorithm": "CUSPARSE_SPMM_ALG_DEFAULT",
        "blas_m": "features", "blas_n": "rows", "blas_k": "features", "blas_operands": "W;X",
        "per_gpu_task_order": "serial-token-rw", "switch_mode": "drain", "warmup_outputs_recorded": "1",
    }
    errors = [f"metadata {key}: {metadata.get(key)!r} != {value!r}" for key, value in exact.items() if metadata.get(key) != value]
    if errors:
        return {"status": "FAIL", "errors": errors}
    rows, degree, features, batches, propagation, dense, warmup, repeats = [
        int(metadata[key]) for key in ("rows", "nnz_per_row", "features", "batches", "propagation_steps", "dense_steps", "warmup", "repeats")
    ]
    if rows * features * batches > 1000000 or min(rows, degree, features, batches, propagation, dense, repeats) < 1 or warmup < 0:
        raise ValueError("invalid tiny comparison shape/count")
    with (directory / "verification.csv").open() as stream:
        records = list(csv.DictReader(stream))
    expected_keys = {(iteration, batch) for iteration in range(warmup + repeats) for batch in range(batches)}
    observed_keys = [(int(record["iteration"]), int(record["batch"])) for record in records]
    if len(observed_keys) != len(set(observed_keys)) or set(observed_keys) != expected_keys:
        return {"status": "FAIL", "errors": ["verification record coverage mismatch"]}
    expected_outputs = {batch: reference(rows, degree, features, batch, propagation, dense) for batch in range(batches)}
    if batches > 1 and len({tuple(values) for values in expected_outputs.values()}) != batches:
        return {"status": "FAIL", "errors": ["reference batches are not distinguishable"]}
    reports = []
    for record in records:
        iteration, batch = int(record["iteration"]), int(record["batch"])
        if int(record["warmup"]) != int(iteration < warmup) or record["finite"] != "1" or record["nonzero"] != "1":
            errors.append(f"verification flags fail i{iteration}/b{batch}")
        filename = f"output_i{iteration}_b{batch}.f32"
        if record["full_output"] != filename:
            errors.append(f"wrong full output identity i{iteration}/b{batch}")
            continue
        raw = (directory / filename).read_bytes()
        if len(raw) != rows * features * 4:
            errors.append(f"output size mismatch i{iteration}/b{batch}")
            continue
        actual = list(struct.unpack(f"<{rows * features}f", raw))
        expected = expected_outputs[batch]
        rms = math.sqrt(sum(value * value for value in expected) / len(expected))
        if not math.isfinite(rms) or rms <= 0 or not all(math.isfinite(value) for value in actual):
            errors.append(f"nonfinite output/reference i{iteration}/b{batch}")
            continue
        worst = max(abs(a - b) for a, b in zip(actual, expected)) / rms
        if worst > tolerance:
            errors.append(f"full-field mismatch i{iteration}/b{batch}: {worst} > {tolerance}")
        summaries = {
            "sum": sum(actual), "sum_of_squares": sum(value * value for value in actual),
            "min": min(actual), "max": max(actual),
        }
        for key, computed in summaries.items():
            observed = float(record[key])
            if not math.isfinite(observed) or abs(observed - computed) > 1e-12 * max(1.0, abs(computed)):
                errors.append(f"summary/output disagreement {key} i{iteration}/b{batch}")
        reports.append({"iteration": iteration, "batch": batch, "maximum_error_over_reference_rms": worst,
                        "output_sha256": hashlib.sha256(raw).hexdigest()})
    return {"status": "PASS" if not errors else "FAIL", "scope": "tiny-independent-full-field-row-major-reference",
            "tolerance_times_reference_rms": tolerance, "errors": errors, "comparisons": reports,
            "campaign_size_accuracy_proven": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare_directory(args.compare)
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.write_text(payload)
    print(payload, end="")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
