#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Run the E4 A100 instrumentation probe and summarise the resulting phases."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time

from prepare_inputs import sha256


SETUP = {
    "qr": ("library_handles", "context_and_input_buffers", "task_submission",
           "logical_dag_check_and_export", "materialize_regions", "structure_export_and_executor_setup"),
    "gcn": ("gpu_state", "dag_buffers"),
}
REPLAY = {
    "qr": ("restore_before_window", "window", "drain_after_window", "bookkeeping_and_verification_after_window"),
    "gcn": ("clock_set_and_settle", "checksum_reset_context_and_registration", "window", "post_window_readback"),
}
CLEANUP = ("clock_reset", "result_export")
REUSE_REPEATS = (1, 10)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_phases(path, backend, plan, legacy_times_ms):
    rows = csv_rows(path)
    repeats = len(legacy_times_ms)
    expected = [(key, -1) for key in SETUP[backend]]
    expected += [(key, iteration) for iteration in range(repeats + 1) for key in REPLAY[backend]]
    expected += [(key, -1) for key in CLEANUP]
    actual = [(row["phase"], int(row["iteration"])) for row in rows]
    require(actual == expected, f"{path}: phase order or coverage differs")
    if backend == "gcn":
        require({row["plan"] for row in rows} == {plan} and
                len({row["process_start_wall_ns"] for row in rows}) == 1, f"{path}: mixed process identities")
    phases = {}
    previous_end = None
    for key, row in zip(actual, rows):
        start, end = int(row["start_wall_ns"]), int(row["end_wall_ns"])
        require(0 < start <= end and previous_end in (None, start), f"{path}: noncontiguous or reversed phase")
        millis = (end - start) / 1e6
        require(math.isclose(millis, float(row["duration_ms"]), abs_tol=1e-6), f"{path}: phase duration mismatch")
        gpu_energy = [int(row[f"gpu{gpu}_energy_mj"]) for gpu in range(4)]
        require(min(gpu_energy) >= 0 and sum(gpu_energy) == int(row["total_gpu_energy_mj"]),
                f"{path}: inconsistent per-GPU phase energy")
        phases[key] = (millis, sum(gpu_energy) / 1000)
        previous_end = end
    require(all(phases[("window", i)][0] + 0.01 >= legacy for i, legacy in enumerate(legacy_times_ms, 1)),
            f"{path}: phase window does not contain legacy time")

    def sum_phases(keys):
        values = [phases[key] for key in keys]
        time_ms = sum(v[0] for v in values)
        return {"time_ms": time_ms, "gpu_energy_counter_j": sum(v[1] for v in values)}

    recurring_keys = [(key, i) for i in range(1, repeats + 1) for key in REPLAY[backend]]
    recurring_total = sum_phases(recurring_keys)
    recurring_mean = {key: value / repeats for key, value in recurring_total.items()}
    return {
        "setup": sum_phases([(key, -1) for key in SETUP[backend]]),
        "warmup": sum_phases([(key, 0) for key in REPLAY[backend]]),
        "recurring": recurring_mean,
        "recurring_total": recurring_total,
        "recorded_cleanup": sum_phases([(key, -1) for key in CLEANUP]),
        "measured_phases_ms": {key: sum(phases[key, i][0] for i in range(1, repeats + 1)) / repeats
                               for key in REPLAY[backend]},
        "recurring_extra_ms": (recurring_total["time_ms"] - sum(legacy_times_ms)) / repeats,
        "recorded_total_ms": sum(v[0] for v in phases.values()),
        "recorded_total_gpu_energy_counter_j": sum(v[1] for v in phases.values()),
    }


def paired_summary(report):
    pairs = defaultdict(dict)
    for run in report:
        if isinstance(run["cycle"], int):
            key = (run["backend"], run["plan"], run["cycle"])
            pairs[key][run["phase_log"]] = run
    result = []
    for (backend, plan, cycle), states in sorted(pairs.items()):
        require(set(states) == {True, False}, f"incomplete pair: {backend}/{plan}/{cycle}")
        off, on = states[False], states[True]
        row = {"backend": backend, "plan": plan, "cycle": cycle}
        for field in ("legacy_time_ms", "legacy_gpu_energy_j", "process_wall_ms"):
            row[field + "_change_pct"] = 100 * (on[field] / off[field] - 1)
        result.append(row)
    return result


def reuse_summary(report):
    groups = defaultdict(list)
    for run in report:
        if run["cycle"] != "verify":
            groups[run["backend"], run["plan"], run["measured_repeats"]].append(run)
    result = []
    require(len(groups) == 8, "expected two plans and two reuse counts per backend")
    for (backend, plan, repeats), runs in sorted(groups.items()):
        require(len(runs) == 2 and {r["cycle"] for r in runs} == {f"reuse{repeats}_1", f"reuse{repeats}_2"},
                f"incomplete reuse pairs: {backend}/{plan}/{repeats}")
        metrics = {key: median(r[key] for r in runs) for key in (
            "legacy_time_ms", "legacy_gpu_energy_j", "process_wall_ms", "wall_time_outside_phase_edges_ms",
        )}
        for phase in ("setup", "warmup", "recurring", "recurring_total", "recorded_cleanup"):
            metrics[phase] = {key: median(r["phases"][phase][key] for r in runs)
                              for key in ("time_ms", "gpu_energy_counter_j")}
        metrics["recorded_total_gpu_energy_counter_j"] = median(
            r["phases"]["recorded_total_gpu_energy_counter_j"] for r in runs)
        result.append(dict(backend=backend, plan=plan, measured_replays_per_process=repeats, blocks=2, **metrics))
    return result


class Probe:
    def __init__(self, args, binaries, plans, temporary, devices, library_path, gcn_contract):
        self.args = args
        self.binaries = binaries
        self.plans = plans
        self.temporary = temporary
        self.devices = devices
        self.library_path = library_path
        self.gcn = gcn_contract
        self.report = []

    def run(self, backend, plan, cycle, phase_log, measured_repeats=1):
        verification = cycle == "verify"
        mode = "on" if phase_log else "off"
        suffix = f"{backend}_{cycle}_{plan}_{mode}"
        result = self.args.output / suffix
        result.mkdir()
        transient = self.temporary / suffix
        transient.mkdir()
        plan_file = self.plans / (plan + ".csv")
        argv = [str(self.binaries[backend]), "--plan", str(plan_file), "--warmup", "1", "--switch-mode", "drain"]
        if backend == "qr":
            argv += ["--results-dir", str(transient), "--factorization", "qr", "--ntiles", "12", "--tile-size", "4096",
                     "--qr-buffers", "region", "--transport", "direct_src", "--inline-capture", "1", "--publish", "none",
                     "--repetitions", str(measured_repeats), "--energy-batch-repetitions", "1", "--skip-graph-dot"]
            if verification:
                argv.append("--verify")
        else:
            metadata = self.gcn.inspect_plan(plan_file)
            argv += ["--output", str(transient), "--repeats", str(measured_repeats), "--input-mode", "batch-reset", "--shared-home", "gpu",
                     "--rows", str(metadata["rows"]), "--nnz-per-row", str(metadata["nnz_per_row"]),
                     "--features", str(metadata["features"]), "--inflight", str(metadata["slots"])]
            if verification:
                argv.append("--checksum")
        if phase_log:
            argv.append("--phase-log")
        environment = dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=self.devices, LD_LIBRARY_PATH=self.library_path)
        env_args = [f"{key}={value}" for key, value in environment.items()]
        process_timeout = max(120, (measured_repeats + 1) * 25 + 60)
        command = ["sudo-g5k", "timeout", "--kill-after=5s", f"{process_timeout}s",
                   "env", "-u", "CUDA_LAUNCH_BLOCKING", "-u", "CUDA_DEVICE_MAX_CONNECTIONS",
                   "-u", "CUDASTF_SERIALIZE", "-u", "STF_SERIALIZE"] + env_args + argv
        reset = ["sudo-g5k", "nvidia-smi", "-i", self.devices, "-rgc"]
        record = {"backend": backend, "plan": plan, "cycle": cycle, "phase_log": phase_log,
                  "measured_repeats": measured_repeats, "argv": command,
                  "environment": environment, "started_utc": datetime.now(timezone.utc).isoformat()}
        write_json(result / "invocation.json", record)
        with (result / "process.log").open("w") as log:
            subprocess.run(reset, stdout=log, stderr=subprocess.STDOUT, check=True)
            start = time.monotonic_ns()
            try:
                completed = subprocess.run(command, cwd=transient, stdout=log, stderr=subprocess.STDOUT,
                                           timeout=process_timeout + 20, check=False)
                record["exit_code"] = completed.returncode
            except subprocess.TimeoutExpired:
                record["error"] = f"launcher exceeded its {process_timeout + 20}-second timeout"
                raise
            finally:
                record["process_wall_ms"] = (time.monotonic_ns() - start) / 1e6
                write_json(result / "invocation.json", record)
                try:
                    # Transfer only this newly created node-local output to the submitting user.
                    subprocess.run(["sudo-g5k", "chown", "-R", "-h", f"{os.getuid()}:{os.getgid()}", str(transient)],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                    shutil.copytree(transient, result / "raw")
                finally:
                    subprocess.run(reset, stdout=log, stderr=subprocess.STDOUT, check=True)
        require(record["exit_code"] == 0, f"{suffix} exited {record['exit_code']}")
        raw = result / "raw"
        if backend == "qr":
            summary = self.gcn.parse_sidecar(raw / "summary.txt")
            expect = {"status": "PASS", "verification_failures": "0", "skipped_tasks": "", "factorization": "qr",
                      "mode": "verification" if verification else "measurement", "tile_size": "4096", "ntiles": "12",
                      "qr_buffers": "region", "publish_mode": "none", "task_capture": "inline", "input_residency": "device",
                      "restore_source": "device", "computation_tasks": "650",
                      "switch_mode": "drain", "transport": "DIRECT_P2P_SRC_STREAM", "clocks_reset": "true"}
            require(all(summary.get(k) == v for k, v in expect.items()), f"{suffix}: QR summary differs from declaration")
            rows = csv_rows(raw / "raw_runs.csv")
            ids = [(row["iteration"], row["warmup"], row["batch_repetitions"]) for row in rows]
            require(ids == [("0", "1", "1")] + [(str(i), "0", "1") for i in range(1, measured_repeats + 1)],
                    f"{suffix}: bad QR replay IDs")
            if verification:
                for iteration in (0, 1):
                    v = self.gcn.parse_sidecar(raw / f"verification_{iteration}.txt")
                    error, threshold = float(v["backward_error"]), float(v["threshold"])
                    require(v["status"] == "PASS" and v["diagonal_ok"] == "true" and v["skipped_tasks"] == "0" and
                            math.isfinite(threshold) and 0 <= error <= threshold and threshold > 0,
                            f"{suffix}: QR verification {iteration} failed")
            measured_rows = rows[1:]
            time_column, energy_column = "makespan_ms", "total_gpu_energy_mj"
        else:
            self.gcn.validate_sidecar(raw / (plan + ".execution.txt"), metadata, measured_repeats, 1,
                                      verification, False, True, "drain")
            self.gcn.validate_raw_runs(raw, [metadata], measured_repeats, verification)
            measured_rows = sorted(csv_rows(raw / "raw_runs.csv"), key=lambda row: int(row["repeat"]))
            time_column, energy_column = "time_ms", "energy_mj"
        times = [float(row[time_column]) for row in measured_rows]
        energies = [float(row[energy_column]) / 1000 for row in measured_rows]
        require(all(math.isfinite(v) and v > 0 for v in times + energies), f"{suffix}: invalid legacy timing")
        legacy_time, legacy_energy = sum(times) / measured_repeats, sum(energies) / measured_repeats
        record.update(legacy_time_ms=legacy_time, legacy_gpu_energy_j=legacy_energy)
        phase_file = raw / "phases.csv"
        require(phase_file.is_file() == phase_log, f"{suffix}: phase log presence differs from requested mode")
        if phase_log:
            record["phases"] = read_phases(phase_file, backend, plan, times)
            record["wall_time_outside_phase_edges_ms"] = record["process_wall_ms"] - record["phases"]["recorded_total_ms"]
        write_json(result / "invocation.json", record)
        self.report.append(record)
        print(f"{suffix} PASS, legacy window {legacy_time:.1f} ms", flush=True)


def verify_gcn_outputs(args, plans, compare_checksums):
    # Compare all four numerical outputs to the default plan with phase logging off.
    # The cross-check reuses the existing numerical validator on explicitly declared aliases.
    root = args.output / "gcn_verification_comparison"
    workers = root / "workers/runs"
    workers.mkdir(parents=True)
    (root / "plans").mkdir()
    rows = defaultdict(list)
    manifest = []
    for plan in plans:
        for mode in ("off", "on"):
            alias = f"{plan}_{mode}"
            target = alias + ".csv"
            shutil.copyfile(args.inputs / (plan + ".csv"), root / "plans" / target)
            manifest.append(dict(plan=alias, policy="default" if alias == "default_k4_off" else "control", k=4, file=target))
            raw = args.output / f"gcn_verify_{plan}_{mode}/raw"
            for filename in ("raw_runs.csv", "checksums.csv", "samples.csv"):
                rows[filename].extend({**row, "plan": alias} for row in csv_rows(raw / filename))
    for path, entries in [(root / "manifest.csv", manifest)] + [(workers / k, v) for k, v in rows.items()]:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    verdict = compare_checksums.validate_directory(root, reference="default_k4_off", expected_repeats=1,
                                                  expected_plans=[row["plan"] for row in manifest])
    write_json(root / "verification.json", verdict)
    require(verdict["status"] == "PASS", "GCN verification across phase-log states failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--execute", action="store_true", help="run inside an existing chuc allocation")
    parser.add_argument("--reuse", action="store_true", help="measure 1 versus 10 replays per persistent process")
    args = parser.parse_args()
    args.inputs, args.build, args.output = (path.resolve() for path in (args.inputs, args.build, args.output))
    inputs = json.loads((args.inputs / "inputs.json").read_text())
    for records in inputs["cases"].values():
        for record in records:
            require(sha256(args.inputs / (record["name"] + ".csv")) == record["sha256"], "plan hash mismatch")
    for name, digest in inputs["tools"].items():
        require(sha256(args.inputs / name) == digest, f"validation tool differs: {name}")
    design = {"cases": inputs["cases"], "verification_per_backend": 4, "timing_per_backend": 8}
    if args.reuse:
        design.update(status="REUSE_MEASUREMENT", repeats=REUSE_REPEATS, paired_blocks=2, phase_log=True)
    else:
        design.update(status="DIAGNOSTIC_PROBE", phase_log_order=[[False, True], [True, False]])
    print(json.dumps(design, indent=2))
    if not args.execute:
        return
    require(os.environ.get("OAR_JOB_ID"), "run the probe inside its OAR allocation")
    binary_hashes = {name: digest for digest, name in (line.split() for line in (args.build / "binaries.sha256").read_text().splitlines())}
    binaries = {backend: args.build / (backend + "_phase_probe") for backend in ("qr", "gcn")}
    for binary in binaries.values():
        require(os.access(binary, os.X_OK) and sha256(binary) == binary_hashes[binary.name], f"invalid binary: {binary}")
    sys.path.insert(0, str(args.inputs))
    import compare_checksums
    import gcn_run_contract

    gpu_query = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,pci.bus_id,memory.total,driver_version",
                                         "--format=csv,noheader,nounits"], text=True)
    gpu_rows = list(csv.reader(gpu_query.splitlines(), skipinitialspace=True))
    require(len(gpu_rows) == 4 and all("A100" in row[1] and int(row[3]) >= 39000 for row in gpu_rows), "four A100s required")
    devices = ",".join(row[0] for row in sorted(gpu_rows, key=lambda row: row[2]))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "gpus.csv").write_text(gpu_query)
    write_json(args.output / "campaign.json", {"oar_job_id": os.environ["OAR_JOB_ID"], "host": os.uname().nodename,
                                               "binaries": binary_hashes, "inputs": inputs, "design": design})
    with tempfile.TemporaryDirectory(prefix="e4_phase_probe_", dir="/tmp") as directory:
        temporary = Path(directory)
        local_plans = temporary / "plans"
        local_plans.mkdir()
        for records in inputs["cases"].values():
            for record in records:
                name = record["name"] + ".csv"
                copied = Path(shutil.copyfile(args.inputs / name, local_plans / name))
                require(sha256(copied) == record["sha256"], f"staged plan differs: {name}")
        local_binaries = {}
        for backend, binary in binaries.items():
            local_binaries[backend] = Path(shutil.copy2(binary, temporary / binary.name))
            require(sha256(local_binaries[backend]) == binary_hashes[binary.name], f"staged binary differs: {binary.name}")
        libraries = gcn_run_contract.driver_library_path("g5k", temporary)
        nvcc = shutil.which("nvcc")
        require(nvcc, "load the A100 CUDA toolkit before running the probe")
        toolkit = Path(nvcc).resolve().parents[1]
        libraries += ":" + str(next(path for path in (toolkit / "lib64", toolkit / "lib") if path.is_dir()))
        probe = Probe(args, local_binaries, local_plans, temporary, devices, libraries, gcn_run_contract)
        for backend, records in inputs["cases"].items():
            for plan in (record["name"] for record in records):
                for phase_log in (False, True):
                    probe.run(backend, plan, "verify", phase_log)
        verify_gcn_outputs(args, [row["name"] for row in inputs["cases"]["gcn"]], compare_checksums)
        if args.reuse:
            for block in (1, 2):
                counts = REUSE_REPEATS if block == 1 else reversed(REUSE_REPEATS)
                for repeats in counts:
                    for backend, records in inputs["cases"].items():
                        plans = records if block == 1 else reversed(records)
                        for record in plans:
                            probe.run(backend, record["name"], f"reuse{repeats}_{block}", True, repeats)
            result = {"status": "REUSE_MEASUREMENTS_COMPLETE", "groups": reuse_summary(probe.report),
                      "limits": "Allocated-GPU counter energy on logged phase boundaries only. CPU and offline energy, "
                                "process launch and teardown energy, and full-system break-even are outside this measurement. "
                                "Individual short-phase energy is diagnostic. Independent observations are paired process blocks.",
                      "invocations": probe.report}
            write_json(args.output / "reuse_analysis.json", result)
            print(f"REUSE_MEASUREMENTS_COMPLETE {args.output / 'reuse_analysis.json'}", flush=True)
            return
        for cycle, flags in enumerate(((False, True), (True, False)), start=1):
            for backend, records in inputs["cases"].items():
                plans = records if cycle == 1 else reversed(records)
                for record in plans:
                    for phase_log in flags:
                        probe.run(backend, record["name"], cycle, phase_log)
        result = {"status": "PROBE_COMPLETE", "scope": "diagnostic only; two pairs per plan, no formal performance result",
                  "limits": "NVML counter deltas are diagnostic. Process exit and teardown are not covered by phase energy.",
                  "pairs": paired_summary(probe.report), "invocations": probe.report}
        write_json(args.output / "probe_analysis.json", result)
    print(f"PROBE_COMPLETE {args.output / 'probe_analysis.json'}", flush=True)


if __name__ == "__main__":
    main()
