#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Independent single-operator reference for operator_profiler --verify-only dumps (tiny shapes, no GPU needed here).

Data: the executor's generator convention, taken from executor/reference.py (copied read-only to ../upstream with its
sha256 in ../UPSTREAM_SOURCES.sha256; the hash is checked on import). Mathematics: written here independently of that
file's chain function, as explicit row-major float64 accumulation:
  spmm  Y[r][f] = sum_lane A[r][col(r,lane)] * X[col][f]        (CSR rows, row-major X and Y, NON_TRANSPOSE)
  gemm  Y[r][c] = sum_k X[r][k] * W[k][c]                         (row-major Y = X W; never W X or X^T-based)
  init  the executor's generator values, which must match bit for bit (FP32 generator, --fmad=false)
compare_dump() checks the dump's identity metadata, sizes, finiteness, and every value: spmm / gemm within
2e-5 x reference RMS (the executor's tiny gate), init exactly. Altered layout, transposed operands, a skipped operator
(output = input) or a wrong shape fail. Passing says tiny-shape numerical identity only, not campaign-size accuracy.
  usage: reference_ops.py --compare DUMP_DIR [--output receipt.json]"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / "upstream"
TOLERANCE = 2e-5


def _load_upstream_reference():
    want = {line.split()[1].rsplit("/", 1)[1]: line.split()[0] for line in (HERE.parent / "UPSTREAM_SOURCES.sha256").read_text().splitlines()}
    path = UPSTREAM / "reference.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != want["reference.py"]:
        raise RuntimeError("upstream reference.py differs from its recorded sha256")
    spec = importlib.util.spec_from_file_location("executor_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


executor_reference = _load_upstream_reference()
f32 = executor_reference.f32


def data(rows, degree, features, batch):
    """(graph rows [(column, coefficient)], W[F][F], X0[N][F]) from the executor's generator convention."""
    graph, weights = executor_reference.coefficients(rows, degree, features)
    return graph, weights, executor_reference.initial(rows, features, batch)


def spmm(graph, x):
    features = len(x[0])
    return [[sum(weight * x[column][f] for column, weight in row) for f in range(features)] for row in graph]


def gemm(x, w):
    features = len(w[0])
    inner = len(w)
    return [[sum(x[r][k] * w[k][c] for k in range(inner)) for c in range(features)] for r in range(len(x))]


def flat(matrix):
    return [value for row in matrix for value in row]


def expected_outputs(rows, degree, features, batch):
    graph, weights, x0 = data(rows, degree, features, batch)
    return {"spmm": flat(spmm(graph, x0)), "gemm": flat(gemm(x0, weights)), "init": flat(x0)}


IDENTITY = {  # identity.txt fields that must match exactly (the call / math / layout / initializer identity)
    "schema_version": "1", "activation_layout": "row-major", "precision": "fp32",
    "spmm_call": "cusparseSpMM;CSR int32 base0;A(rows,rows);X,Y row-major(rows,features) ld=features;CUSPARSE_ORDER_ROW",
    "spmm_operations": "NON_TRANSPOSE,NON_TRANSPOSE", "spmm_algorithm": "CUSPARSE_SPMM_ALG_DEFAULT", "spmm_alpha_beta": "1,0",
    "spmm_descriptors": "per-call-create-destroy;cusparseSetStream-per-call",
    "gemm_call": "cublasSgemm;row-major Y=XW as column-major Y^T=W^T X^T", "gemm_mnk": "features,rows,features",
    "gemm_operands": "W;X", "gemm_ld": "features,features,features", "gemm_ops": "CUBLAS_OP_N,CUBLAS_OP_N", "gemm_alpha_beta": "1,0",
    "blas_math": "CUBLAS_PEDANTIC_MATH", "gemm_stream": "cublasSetStream-per-call",
    "graph_initializer": "executor initialize_graph (self 0.95, neighbours (row+lane*8191) mod rows, 0.05 harmonic)",
    "weight_initializer": "executor initialize_weights (0.99 I + 0.01 circulant harmonic)",
    "input_initializer": "executor initialize_input(batch)", "generator_build": "--fmad=false",
    "operator_buffers": "independent input/output per operator",
    "executor_source_sha256": "7e221c1dbb38bb7bb81bc6c872737180bf4cfc0151559fd4b975c515ba4d1b9d",
}


def read_csv(path, dict_rows=True):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream)) if dict_rows else list(csv.reader(stream))


def key_values(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k in out:
            raise ValueError(f"duplicate field {k} in {path}")
        out[k] = v
    return out


def identity_problems(identity):
    problems = [f"identity {k}={identity.get(k)!r} (expected {v!r})" for k, v in IDENTITY.items() if identity.get(k) != v]
    batch = identity.get("batch", "")
    if identity.get("init_call") != f"initialize_input<<<ceil(rows*features/256),256>>>;batch={batch}":
        problems.append(f"identity init_call={identity.get('init_call')!r}")
    return problems


def compare_dump(directory: Path):
    directory = Path(directory)
    errors = []
    execution = key_values(directory / "execution.txt")
    if execution.get("status") != "EXECUTION_COMPLETE" or execution.get("mode") != "verify-only":
        errors.append(f"execution status/mode {execution.get('status')}/{execution.get('mode')}")
    identity = key_values(directory / "identity.txt")
    errors += identity_problems(identity)
    if errors:
        return {"status": "FAIL", "errors": errors}
    rows, degree, features, batch = (int(identity[k]) for k in ("rows", "nnz_per_row", "features", "batch"))
    if rows * features > 1000000:
        return {"status": "FAIL", "errors": ["not a tiny shape"]}
    expected = expected_outputs(rows, degree, features, batch)
    records = read_csv(directory / "dump.csv")
    ops = [r["operator"] for r in records]
    if len(ops) != len(set(ops)) or not set(ops) <= set(expected) or not ops:
        return {"status": "FAIL", "errors": [f"dump operators {ops}"]}
    reports = []
    for r in records:
        op = r["operator"]
        raw = (directory / r["file"]).read_bytes() if (directory / r["file"]).exists() else b""
        if r["file"] != f"output_{op}.f32" or int(r["elements"]) != rows * features or len(raw) != rows * features * 4:
            errors.append(f"{op}: output file/size mismatch"); continue
        actual = list(struct.unpack(f"<{rows * features}f", raw))
        want = expected[op]
        if not all(math.isfinite(v) for v in actual) or not any(actual):
            errors.append(f"{op}: nonfinite or all-zero output"); continue
        if op == "init":
            mismatches = sum(1 for a, b in zip(actual, want) if a != f32(b))
            if mismatches:
                errors.append(f"init: {mismatches} values differ from the executor generator (exact FP32 match required)")
            reports.append({"operator": op, "mismatching_values": mismatches})
            continue
        rms = math.sqrt(sum(v * v for v in want) / len(want))
        worst = max(abs(a - b) for a, b in zip(actual, want)) / rms
        if not (math.isfinite(worst) and worst <= TOLERANCE):
            errors.append(f"{op}: full-field error {worst} > {TOLERANCE} x reference RMS")
        reports.append({"operator": op, "maximum_error_over_reference_rms": worst, "output_sha256": hashlib.sha256(raw).hexdigest()})
    return {"status": "PASS" if not errors else "FAIL", "scope": "tiny single-operator full-field row-major reference",
            "tolerance_times_reference_rms": TOLERANCE, "init_rule": "exact FP32", "errors": errors, "comparisons": reports,
            "profiler_source_sha256": identity.get("profiler_source_sha256"), "campaign_size_accuracy_proven": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    result = compare_dump(a.compare)
    payload = json.dumps(result, indent=2) + "\n"
    if a.output:
        if a.output.exists():
            raise FileExistsError(a.output)
        a.output.write_text(payload)
    print(payload, end="")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
