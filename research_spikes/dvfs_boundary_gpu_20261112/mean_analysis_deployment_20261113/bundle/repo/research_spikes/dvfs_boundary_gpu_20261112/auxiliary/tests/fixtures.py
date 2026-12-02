# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""SYNTHETIC wrapper/application directories in the driver's exact formats; never GPU observations.

The wrapper layout follows runner/evidence/test_validate_evidence.py (sha256 e64bfbca...) and the driver writers in
executor/phase_boundary.cu (52d89838...). Timelines are built in host time and converted to each GPU's own event domain
through that GPU's synthetic origin, so the validator's per-GPU drain/order checks hold. Stored receipts are produced by
the bound validator itself."""
import csv
import importlib.util
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
VALIDATOR = ROOT / "runner/evidence/validate_evidence.py"
REFERENCE = ROOT / "executor/reference.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = load(VALIDATOR, "fixture_evidence")
reference = load(REFERENCE, "fixture_reference")


def write_csv(path, header, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1))
    return {"path": str(Path(path).resolve()), "sha256": gate.sha(path)}


def identity(root):
    """Synthetic binary/source and the coordinator's approved-runtime document."""
    root.mkdir(parents=True, exist_ok=True)
    binary, source = root / "fake_binary", root / "fake_source"
    binary.write_bytes(b"SYNTHETIC binary identity only; never executed")
    source.write_bytes(b"SYNTHETIC source identity only")
    approved = save_json(root / "approved_runtime.json", {
        "schema_version": 1, "kind": "boundary_approved_runtime", "status": "SYNTHETIC_APPROVED_COMPILE_IDENTITY",
        "source_sha256": gate.sha(source), "binary_sha256": gate.sha(binary)})
    return {"binary": binary.resolve(), "source": source.resolve(), "approved": approved}


def config_for(gpus, verify, trace, clocks):
    return dict(propagation_steps=1, dense_steps=1, rows=2, nnz_per_row=2, features=2, batches=4 * gpus, gpus=gpus,
                slots_per_gpu=2, warmup=1, repeats=3, clock_sample_ms=1 if clocks else 0, trace=trace, verify=verify,
                dump_full=verify, allow_clocks=clocks)


def write_wrapper(base, expected):
    binding = save_json(base / "runtime_binding.json", {
        "schema_version": 1, "kind": "boundary_runtime_binding", "synthetic": True,
        "binary": {"path": expected["binary_path"], "sha256": expected["binary_sha256"]},
        "driver_source": {"path": expected["source_path"], "sha256": expected["source_sha256"]}})
    devices = [{"cuda_index": gpu, "uuid": f"GPU-SYNTHETIC-{gpu}", "pci_bus_id": f"0000:{gpu + 1:02x}:00.0",
                "memory_total_bytes": (16 << 30) + 1024, "cuda_total_bytes": 16 << 30} for gpu in range(expected["config"]["gpus"])]
    node = save_json(base / "node_receipt.json", {"devices": devices, "synthetic": True})
    contract = save_json(base / "contract.json", {
        "schema_version": 1, "kind": "boundary_process_contract", "stage": expected["stage"], "synthetic": True,
        "config": expected["config"], "runtime_binding": binding, "node_receipt": node,
        "plan": {"path": expected["plan_path"], "sha256": expected["plan_sha256"]}})
    expected.update(contract_sha256=contract["sha256"], synthetic=True)
    invocation = {"schema_version": 1, "stage": expected["stage"], "synthetic": True, "contract": contract,
                  "runtime_binding": binding, "node_receipt": node, "config": expected["config"],
                  "argv": json.loads((base / "argv.json").read_text()), "driver_output": str(base / "application")}
    for role, key in (("plan", "executed_plan"), ("binary", "binary"), ("source", "source")):
        invocation[key] = {"path": expected[f"{role}_path"], "sha256": expected[f"{role}_sha256"]}
    save_json(base / "invocation.json", invocation)
    save_json(base / "process_result.json", {
        "schema_version": 1, "status": "SYNTHETIC_PROCESS_COMPLETED_EVIDENCE_PENDING", "application_returncode": 0,
        "wrapper_exit_code": 0, "formal_result": False, "synthetic": True, "stage": expected["stage"],
        "contract_sha256": contract["sha256"], "preflight": "IDENTITIES_AND_ALLOCATION_MATCH",
        "postflight": "IDENTITIES_AND_ALLOCATION_MATCH", "issues": [], "interrupted_signal": None, "timed_out": False,
        "cleanup": {"status": "NOT_REQUESTED"}})


def sample_index(sample, count):
    return 0 if sample == 0 else count - 1 if sample == 1 else (sample * 2654435761 + 12345) % count


def make_run(base, ids, stage="calibration", gpus=2, trace=True, clocks=True, verify=False, spmm_mhz=1005, gemm_mhz=1410,
             lag=None, pull_ms=None, tiny=None):
    """lag[(gpu, direction)] = ms until the new clock is observed after return; None = never observed within 15 MHz."""
    base = base.resolve()
    base.mkdir(parents=True)
    app = base / "application"
    app.mkdir()
    config = config_for(gpus, verify, trace, clocks)
    plan = base / "plan.csv"
    rows = []
    for batch in range(config["batches"]):
        for step in range(2):
            gpu = batch % gpus
            rows.append([2 * batch + step, "spmm" if step == 0 else "gemm", batch, step, 2 * gpu + (batch // gpus) % 2, gpu, 0,
                         2 * batch + step, spmm_mhz if step == 0 else gemm_mhz, 2, 2, 2])
    write_csv(plan, gate.PLAN_HEADER, rows)
    expected = dict(stage=stage, config=config, binary_path=str(ids["binary"]), binary_sha256=gate.sha(ids["binary"]),
                    source_path=str(ids["source"]), source_sha256=gate.sha(ids["source"]), plan_path=str(plan),
                    plan_sha256=gate.sha(plan),
                    node_gpus={str(g): {"uuid": f"GPU-SYNTHETIC-{g}", "pci_bus": f"0000:{g + 1:02x}:00.0", "cuda_total_bytes": 16 << 30}
                               for g in range(gpus)})
    if clocks:
        expected["clock_coverage_policy"] = {"min_samples_per_gpu": 5, "max_gap_ms": 15}
    (base / "argv.json").write_text(json.dumps(gate.expected_argv(ids["binary"], plan, app, config)))
    (base / "exit_code.txt").write_text("0\n")
    metadata = dict(gate.FIXED_METADATA)
    metadata.update({k: str(v) for k, v in config.items() if k in gate.CONFIG_NUMBERS})
    metadata.update({k: str(int(v)) for k, v in config.items() if k in gate.CONFIG_FLAGS})
    metadata.update(mode="verification" if verify else "measurement", plan_source=str(plan),
                    verification_scope="finite/nonzero outputs; independent comparison still required" if verify else "none")
    (app / "execution.txt").write_text("".join(f"{k}={v}\n" for k, v in metadata.items()))
    tasks, pattern, structure = gate.read_plan(plan, config)
    expected["structure_sha256"] = structure
    lag = {} if lag is None else lag
    pull_ms = pull_ms or {g: (0.0 if g == 0 else 0.4 + 0.1 * g) for g in range(gpus)}
    out = {name: [] for name in gate.HEADERS}
    count = config["rows"] * config["features"]
    for iteration in range(config["warmup"] + config["repeats"]):
        warm = int(iteration < config["warmup"])
        ends, events = {}, []
        for gpu in range(gpus):
            begin, end = -1.0 - 0.1 * gpu, -0.9 - 0.1 * gpu
            origin = (begin + end) / 2
            if trace:
                out["trace_origins.csv"].append([iteration, warm, gpu, begin, end])
            cursor = 0.2 + 0.05 * gpu
            spans = [(-1, "shared_pull", -1, -1, -1, cursor, cursor + pull_ms[gpu])]
            cursor += pull_ms[gpu] + 0.1 * iteration
            clock = next(t["frequency_mhz"] for t in tasks if t["gpu"] == gpu)
            for task in (t for t in tasks if t["gpu"] == gpu):
                if clocks and task["frequency_mhz"] != clock:
                    start = round(cursor + 0.3, 4)
                    stop = round(start + 0.5 + 0.01 * gpu, 4)
                    direction = "up" if task["frequency_mhz"] > clock else "down"
                    out["switches.csv"].append([iteration, warm, gpu, task["task_id"], clock, task["frequency_mhz"],
                                                clock or 1410, start, repr(stop - start), stop])
                    events.append((gpu, stop, task["frequency_mhz"], clock, lag.get((gpu, direction), 0.4)))
                    cursor = stop + 0.2
                clock = task["frequency_mhz"]
                if task["step"] == 0:
                    spans.append((-1, "init", task["batch"], -1, -1, cursor, cursor + 0.5))
                    cursor += 0.5
                spans.append((task["task_id"], task["kind"], task["batch"], task["step"], task["region_id"], cursor, cursor + 2.0))
                cursor += 2.0
            ends[gpu] = cursor
            if trace:
                for item in spans:
                    out["task_trace.csv"].append([iteration, warm, *item[:5], gpu, 0, repr(item[5] - origin), repr(item[6] - origin)])
        window = round(max(ends.values()) + 0.5, 4)
        energy = 0 if verify else 100.0
        out["raw_runs.csv"].append([iteration, warm, window, energy, ";".join(f"{g}={energy / gpus}" for g in range(gpus)),
                                    len(pattern), ";".join(f"{g}={gemm_mhz or 1410}" for g in range(gpus))])
        if clocks:
            for gpu in range(gpus):
                first = next(t["frequency_mhz"] for t in tasks if t["gpu"] == gpu)
                own = [e for e in events if e[0] == gpu]
                time = 0.1 + 0.01 * gpu
                while time < window + 2.0:
                    observed = first
                    for _, returned, target, source, delay in own:
                        if returned <= time:
                            observed = target if delay is not None and returned + delay <= time else (
                                source if delay is not None else target - 45)
                            observed = observed or 1410
                    out["clock_samples.csv"].append([iteration, warm, gpu, repr(round(time, 4)), repr(round(time + 0.05, 4)), observed])
                    time += 1.0
        if verify:
            for batch in range(config["batches"]):
                values = [reference.f32(v) for v in reference.reference(2, 2, 2, batch, 1, 1)]
                filename = f"output_i{iteration}_b{batch}.f32"
                (app / filename).write_bytes(struct.pack(f"<{count}f", *values))
                out["verification.csv"].append([iteration, warm, batch, repr(sum(values)), repr(sum(v * v for v in values)),
                                                repr(min(values)), repr(max(values)), 1, 1, filename])
                for sample in range(64):
                    index = sample_index(sample, count)
                    out["samples.csv"].append([iteration, warm, batch, sample, index, repr(values[index])])
    known = 2 * 2 * 2 * 2 * 4 + 3 * 4 + 2 * 2 * 8 + 2 * 2 * 4
    out["memory.csv"] = [[g, f"GPU-SYNTHETIC-{g}", f"0000:{g + 1:02x}:00.0", 16 << 30, 14 << 30, known, 128, 2, 13 << 30]
                         for g in range(gpus)]
    for name, values in out.items():
        write_csv(app / name, gate.HEADERS[name], values)
    write_wrapper(base, expected)
    if tiny is not None:
        expected["tiny_gate"] = tiny
    return expected


def make_tiny_gate(base, ids, gpus=2):
    expected = make_run(base, ids, stage="verification", gpus=gpus, trace=False, clocks=False, verify=True)
    result = reference.compare_directory(base.resolve() / "application")
    assert result["status"] == "PASS", result
    receipt = save_json(base / "reference_result.json", result)
    return {"wrapper_dir": str(base.resolve()), "expected": expected, "reference_path": str(REFERENCE.resolve()),
            "reference_sha256": gate.sha(REFERENCE), "receipt_path": receipt["path"], "receipt_sha256": receipt["sha256"]}


def bind_run(base, label, expected, receipt=None):
    """Write expected.json and the validator's own stored receipt (or a supplied one)."""
    expected_ref = save_json(base / f"{label}_expected.json", expected)
    stored = gate.validate_run(base / label, expected) if receipt is None else receipt
    receipt_ref = save_json(base / f"{label}_receipt.json", stored)
    return {"label": label, "wrapper_dir": str((base / label).resolve()), "expected": expected_ref, "receipt": receipt_ref}


def make_request(base, ids, runs, synthetic=True):
    path = base / "request.json"
    save_json(path, {"schema_version": 1, "kind": "boundary_auxiliary_request", "synthetic": synthetic,
                     "validator": {"path": str(VALIDATOR.resolve()), "sha256": gate.sha(VALIDATOR)},
                     "approved_runtime": ids["approved"], "runs": runs})
    return path, gate.sha(path)


def standard(base, gpus=2, **run_options):
    """One tiny gate plus one calibration run; returns (request path, sha, expected, ids)."""
    ids = identity(base / "identity")
    tiny = make_tiny_gate(base / "tiny", ids, gpus=gpus)
    expected = make_run(base / "calibration", ids, gpus=gpus, tiny=tiny, **run_options)
    run = bind_run(base, "calibration", expected)
    path, digest = make_request(base, ids, [run])
    return path, digest, expected, ids
