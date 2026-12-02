# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Versioned canonical component-cost interface, independent of profiler format.

This module consumes hashed raw-window CSVs produced by a separately bound
profiler adapter. It never loads the historical GCN curves or energy_scale.
Its sequential scorer is a declared approximation, not hardware validation.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median


GRID = tuple(range(480, 1411, 15))
MATH = {
    "activation_layout": "row-major",
    "spmm_data_type": "CUDA_R_32F",
    "spmm_algorithm": "CUSPARSE_SPMM_ALG_DEFAULT",
    "gemm_call": "F,N,F",
    "gemm_operands": "W;X",
    "gemm_leading_dimensions": "F,F,F",
    "blas_math": "CUBLAS_PEDANTIC_MATH",
    "buffers_per_slot": 2,
    "per_gpu_task_order": "serial-token-rw",
    "initializers": "lazy-csr-self-.95;dense-identity-.99;batch-reset-v1",
}
OPERATOR_FIELDS = ("kind", "frequency_mhz", "iteration", "warmup", "operations", "wall_ms", "energy_mj")
AUX_FIELDS = ("component", "gpu", "frequency_mhz", "direction", "iteration", "warmup", "operations",
              "wall_ms", "energy_mj", "lag_upper_ms", "power_w")
ASSUMPTIONS = {
    "operator_cost": "median_per_op_wall_and_board_energy",
    "dispatch_cost": "incremental_above_profile_loop",
    "pull_overlap": "serialized_per_gpu",
    "clock_application": "conservative_lag_as_idle",
    "transition_transfer": "same_direction_representative",
    "energy_accounting": "all_in_segments_plus_idle_tail",
    "interpolation": "none",
}


class Blocked(ValueError):
    """Required evidence or identity is absent; never substitute nominal costs."""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def number(value, label, *, positive=False):
    if isinstance(value, bool):
        raise Blocked(f"{label}: boolean is not a number")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise Blocked(f"{label}: numeric value required") from None
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise Blocked(f"{label}: finite {'positive' if positive else 'nonnegative'} value required")
    return result


def integer(value, label, *, minimum=0):
    result = number(value, label)
    if not result.is_integer() or result < minimum:
        raise Blocked(f"{label}: integer >= {minimum} required")
    return int(result)


@dataclass(frozen=True)
class Shape:
    k: int
    m: int
    rows: int = 2097152
    nnz: int = 16
    features: int = 256
    batches: int = 64
    gpus: int = 4
    slots_per_gpu: int = 2

    def validate(self, synthetic=False):
        if any(type(v) is not int or v < 1 for v in self.__dict__.values()):
            raise Blocked("positive integer shape fields required")
        if self.batches % self.gpus or self.nnz > self.rows or self.slots_per_gpu != 2:
            raise Blocked("even batches, degree <= rows and exactly two slots/GPU required")
        if not synthetic and (self.k not in (8, 16, 32) or self.m != 2 * self.k or
                              (self.rows, self.nnz, self.features, self.batches, self.gpus) !=
                              (2097152, 16, 256, 64, 4)):
            raise Blocked("actual planning shape differs from the prospective protocol")


@dataclass(frozen=True)
class Point:
    time_ms: float
    energy_mj: float
    lag_ms: float = 0.0

    def __post_init__(self):
        for field, value in self.__dict__.items():
            number(value, field)


def _read_csv(path, fields):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fields:
            raise Blocked(f"{path.name}: canonical raw CSV header differs")
        rows = list(reader)
    if not rows:
        raise Blocked(f"{path.name}: no raw records")
    return rows


def _bound_file(base, record, label):
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise Blocked(f"{label}: path/full sha256 binding required")
    path = (base / record["path"]).resolve()
    expected = record["sha256"]
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise Blocked(f"{label}: full lowercase sha256 required")
    if not path.is_file() or sha(path) != expected:
        raise Blocked(f"{label}: bound file missing or changed")
    return path


def _measured(rows, key, repetitions):
    records = [(integer(r["iteration"], "iteration"), integer(r["warmup"], "warmup")) for r in rows]
    if records != [(0, 1)] + [(i, 0) for i in range(1, repetitions + 1)]:
        raise Blocked(f"{key}: exact warm-up 0 and measured iterations 1..{repetitions} required")
    return rows[1:]


class Costs:
    """Validated canonical inputs; immutable file identities are rechecked on use."""

    def __init__(self, path, shape, *, expected_driver, allow_synthetic=False):
        self.path = Path(path).resolve()
        self.package_sha256 = sha(self.path)
        self.package = json.loads(self.path.read_text())
        package = self.package
        expected_fields = {"schema_version", "status", "shape", "math", "units", "assumptions", "driver_identity",
                           "files", "original_profile_outputs", "grid_mhz", "actual_supported_mhz", "measured_windows",
                           "minimum_operator_window_ms", "idle_provenance"}
        if set(package) != expected_fields:
            raise Blocked("canonical component fields differ; no hidden nominal correction/energy_scale is accepted")
        self.synthetic = package.get("status") == "SYNTHETIC_COMPONENTS"
        if package.get("schema_version") != 1 or package.get("status") not in (
                "SYNTHETIC_COMPONENTS", "CALIBRATED_COMPONENTS"):
            raise Blocked("canonical component package schema/status missing")
        if self.synthetic and not allow_synthetic:
            raise Blocked("synthetic component data require explicit allowance")
        shape.validate(self.synthetic)
        self.shape = shape
        if package.get("shape") != shape.__dict__:
            raise Blocked("component package shape, including phase mix, differs")
        if package.get("math") != MATH:
            raise Blocked("operator/layout/math/initializer identity differs from new driver")
        if package.get("units") != {"time": "ms", "energy": "mJ", "power": "W", "clock": "MHz"}:
            raise Blocked("component units differ")
        if package.get("assumptions") != ASSUMPTIONS:
            raise Blocked("required modelling approximations must be explicit and exact")
        if set(expected_driver) != {"source_sha256", "binary_sha256"}:
            raise Blocked("caller must bind actual driver source and binary")
        if package.get("driver_identity") != expected_driver:
            raise Blocked("component package applies to another driver identity")
        required = {"driver_source", "driver_binary", "profiler_source", "profiler_binary", "environment",
                    "auxiliary_environment", "operator_windows", "auxiliary_windows", "clock_diagnostics", "adapter_source", "adapter_receipt"}
        files = package.get("files", {})
        if set(files) != required:
            raise Blocked(f"component evidence files incomplete: expected {sorted(required)}")
        self.files = {key: _bound_file(self.path.parent, value, key) for key, value in files.items()}
        if sha(self.files["driver_source"]) != expected_driver["source_sha256"] or sha(self.files["driver_binary"]) != expected_driver["binary_sha256"]:
            raise Blocked("driver files do not reproduce the expected source/binary identity")
        environment = json.loads(self.files["environment"].read_text())
        if environment.get("math") != MATH or environment.get("operator_shape") != {
                "rows": shape.rows, "nnz": shape.nnz, "features": shape.features}:
            raise Blocked("profile environment math/shape differs")
        if environment.get("profiler_source_sha256") != sha(self.files["profiler_source"]) or environment.get("profiler_binary_sha256") != sha(self.files["profiler_binary"]):
            raise Blocked("profile environment source/binary identity differs")
        if environment.get("synthetic") is not self.synthetic:
            raise Blocked("environment synthetic status differs")
        hardware = environment.get("hardware", {})
        if not isinstance(hardware.get("gpu_name"), str) or "A100" not in hardware["gpu_name"] or not hardware.get("gpu_uuid"):
            raise Blocked("profile GPU platform/UUID is not an identified A100")
        if any(not hardware.get(field) for field in ("driver_version", "cuda_runtime_version", "cublas_version", "cusparse_version")):
            raise Blocked("profile software versions missing")
        number(hardware.get("power_limit_w"), "profile power limit", positive=True)
        idle_policy = package.get("idle_provenance", {})
        if idle_policy.get("mode") not in ("measured_each_workpoint", "compatible_bound_archive") or not idle_policy.get("scope"):
            raise Blocked("idle provenance and compatibility/application scope must be explicit")
        if idle_policy["mode"] == "compatible_bound_archive" and not idle_policy.get("compatibility_assumption"):
            raise Blocked("archived idle transfer requires its declared compatibility assumption")
        auxiliary_environment = json.loads(self.files["auxiliary_environment"].read_text())
        expected_aux_status = "SYNTHETIC_AUXILIARY_EVIDENCE" if self.synthetic else "AUXILIARY_COMPONENT_EVIDENCE"
        if auxiliary_environment.get("status") != expected_aux_status or auxiliary_environment.get("driver_identity") != expected_driver \
                or auxiliary_environment.get("shape") != shape.__dict__ or auxiliary_environment.get("math") != MATH:
            raise Blocked("pull/dispatch/drain evidence belongs to another driver/control/shape identity")
        auxiliary_receipts = auxiliary_environment.get("producer_run_receipts", [])
        if not isinstance(auxiliary_receipts, list) or not auxiliary_receipts:
            raise Blocked("auxiliary producer run receipts missing")
        self.auxiliary_receipts = [_bound_file(self.path.parent, record, "auxiliary run receipt") for record in auxiliary_receipts]
        for path in self.auxiliary_receipts:
            record = json.loads(path.read_text())
            if record.get("status") != ("SYNTHETIC_RUN_EVIDENCE" if self.synthetic else "VALID_RUN_EVIDENCE") \
                    or record.get("driver_identity") != expected_driver or record.get("shape") != shape.__dict__:
                raise Blocked("auxiliary run validation receipt identity/status differs")
        self.auxiliary_bindings = auxiliary_receipts
        receipt = json.loads(self.files["adapter_receipt"].read_text())
        expected_inputs = {key: sha(path) for key, path in self.files.items() if key not in ("adapter_receipt", "driver_source", "driver_binary")}
        if receipt.get("status") != ("SYNTHETIC_ADAPTER" if self.synthetic else "CANONICAL_PROFILE_ADAPTER_COMPLETE") or receipt.get("files_sha256") != expected_inputs:
            raise Blocked("canonical adapter receipt does not bind its raw tables and producer inputs")
        if receipt.get("auxiliary_run_receipts_sha256") != [sha(path) for path in self.auxiliary_receipts]:
            raise Blocked("canonical adapter does not bind auxiliary run validation receipts")
        if package.get("original_profile_outputs") is None:
            raise Blocked("original profiler output bindings missing")
        originals = package["original_profile_outputs"]
        if not isinstance(originals, list) or not originals:
            raise Blocked("original profiler output bindings empty")
        self.originals = [_bound_file(self.path.parent, row, "original profiler output") for row in originals]
        if receipt.get("original_profile_outputs_sha256") != [sha(p) for p in self.originals]:
            raise Blocked("adapter original-output hashes differ")
        self.grid = tuple(package.get("grid_mhz", ()))
        if not self.grid or len(self.grid) != len(set(self.grid)) or tuple(sorted(self.grid)) != self.grid or any(type(f) is not int or (f != 0 and f not in GRID) for f in self.grid):
            raise Blocked("requested grid must be unique sorted 15 MHz points or explicit unlocked 0")
        if 0 not in self.grid or 1410 not in self.grid:
            raise Blocked("separate unlocked and locked-fmax component points required")
        if not set(f for f in self.grid if f).issubset(set(package.get("actual_supported_mhz", ()))):
            raise Blocked("requested frequency lacks actual device support")
        if not self.synthetic and self.grid != (0,) + GRID:
            raise Blocked("real common-space selection requires full declared 15 MHz grid coverage")
        repetitions = integer(package.get("measured_windows"), "measured windows", minimum=1)
        if repetitions < 3:
            raise Blocked("at least three component measurement windows required")
        self.minimum_window_ms = number(package.get("minimum_operator_window_ms"), "minimum operator window", positive=True)
        if not self.synthetic and self.minimum_window_ms < 1000:
            raise Blocked("operator energy windows shorter than one second are not accepted")
        self.operator = self._operators(repetitions)
        self.pull, self.dispatch, self.idle, self.drain = self._auxiliary(repetitions)
        self._clock_diagnostics()

    def recheck(self):
        if not self.path.is_file() or sha(self.path) != self.package_sha256:
            raise Blocked("cost package changed after validation")
        for key, path in self.files.items():
            if not path.is_file() or sha(path) != self.package["files"][key]["sha256"]:
                raise Blocked(f"{key}: cost evidence changed after validation")
        for path, binding in zip(self.originals, self.package["original_profile_outputs"]):
            if not path.is_file() or sha(path) != binding["sha256"]:
                raise Blocked("original profiler output changed after validation")
        for path, binding in zip(self.auxiliary_receipts, self.auxiliary_bindings):
            if not path.is_file() or sha(path) != binding["sha256"]:
                raise Blocked("auxiliary producer receipt changed after validation")

    def _operators(self, repetitions):
        groups = {}
        for row in _read_csv(self.files["operator_windows"], OPERATOR_FIELDS):
            key = row["kind"], integer(row["frequency_mhz"], "frequency")
            if key[0] not in ("spmm", "gemm", "init") or key[1] not in self.grid:
                raise Blocked("unknown operator/frequency raw record")
            operations = integer(row["operations"], "operations", minimum=1)
            wall = number(row["wall_ms"], "profile wall time", positive=True)
            warmup = integer(row["warmup"], "warmup")
            energy = number(row["energy_mj"], "profile board energy", positive=not warmup)
            if not warmup and wall < self.minimum_window_ms:
                raise Blocked("raw operator energy window is too short")
            groups.setdefault(key, []).append((row, Point(wall / operations, energy / operations)))
        want = {(kind, f) for kind in ("spmm", "gemm", "init") for f in self.grid}
        if set(groups) != want:
            raise Blocked("missing operator/init frequency coverage; no nominal fallback")
        result = {}
        for key, records in groups.items():
            _measured([row for row, _ in records], key, repetitions)
            if len({integer(row["operations"], "operations") for row, _ in records[1:]}) != 1:
                raise Blocked("operations/window changed after the point's pilot")
            points = [point for _, point in records[1:]]
            result[key] = Point(median(p.time_ms for p in points), median(p.energy_mj for p in points))
            if result[key].time_ms <= 0 or result[key].energy_mj <= 0:
                raise Blocked("operator cost underflowed to a nonpositive value")
        return result

    def _auxiliary(self, repetitions):
        groups = {}
        for row in _read_csv(self.files["auxiliary_windows"], AUX_FIELDS):
            component = row["component"]
            gpu = integer(row["gpu"], "auxiliary GPU")
            if gpu >= self.shape.gpus or component not in ("shared_pull", "dispatch", "idle", "drain"):
                raise Blocked("unknown auxiliary component/GPU")
            frequency = integer(row["frequency_mhz"], "auxiliary frequency")
            direction = row["direction"]
            if component == "drain":
                if frequency != 0 or direction not in ("up", "down"):
                    raise Blocked("drain cost must declare a measured direction")
            elif frequency not in self.grid or direction:
                raise Blocked("auxiliary work-point differs")
            key = component, gpu, frequency, direction
            if component == "idle":
                value = number(row["power_w"], "idle power", positive=True)
            else:
                operations = integer(row["operations"], "auxiliary operations", minimum=1)
                wall = number(row["wall_ms"], "auxiliary time")
                energy = number(row["energy_mj"], "auxiliary all-in energy")
                lag = number(row["lag_upper_ms"], "effective-clock lag")
                if component != "drain" and lag != 0:
                    raise Blocked("lag belongs only to a drain direction")
                if component == "drain" and (wall <= 0 or energy <= 0 or operations != 1):
                    raise Blocked("drain must have positive all-in request cost and one operation")
                value = Point(wall / operations, energy / operations, lag)
            groups.setdefault(key, []).append((row, value))
        wanted = {(c, g, f, "") for c in ("shared_pull", "dispatch", "idle")
                  for g in range(self.shape.gpus) for f in self.grid}
        wanted |= {("drain", g, 0, d) for g in range(self.shape.gpus) for d in ("up", "down")}
        if set(groups) != wanted:
            raise Blocked("missing per-GPU pull/dispatch/idle/bidirectional-drain coverage")
        pull, dispatch, idle, drain = {}, {}, {}, {}
        for key, records in groups.items():
            component, gpu, frequency, direction = key
            if component == "idle":
                if self.package["idle_provenance"]["mode"] == "compatible_bound_archive":
                    indices = [(integer(row["iteration"], "idle sample"), integer(row["warmup"], "idle warmup"))
                               for row, _ in records]
                    if len(indices) < repetitions or indices != [(i, 0) for i in range(len(indices))]:
                        raise Blocked("archived idle samples must preserve unique measured sample indices, without invented warm-ups")
                    values = [value for _, value in records]
                else:
                    _measured([row for row, _ in records], key, repetitions)
                    values = [value for _, value in records[1:]]
                idle[gpu, frequency] = median(values)
                continue
            _measured([row for row, _ in records], key, repetitions)
            values = [value for _, value in records[1:]]
            point = Point(median(p.time_ms for p in values), median(p.energy_mj for p in values),
                          median(p.lag_ms for p in values))
            if component == "shared_pull":
                pull[gpu, frequency] = point
            elif component == "dispatch":
                dispatch[gpu, frequency] = point
            else:
                drain[gpu, direction] = point
        return pull, dispatch, idle, drain

    def _clock_diagnostics(self):
        data = json.loads(self.files["clock_diagnostics"].read_text())
        if data.get("status") != ("SYNTHETIC_CLOCK_DIAGNOSTICS" if self.synthetic else "CLOCK_DIAGNOSTICS_RECORDED"):
            raise Blocked("clock effectiveness diagnostics missing")
        if data.get("interpretation") != "first_matching_sample_is_an_upper_bound_not_instant_application":
            raise Blocked("clock application interpretation is not explicit")
        want = {(g, d) for g in range(self.shape.gpus) for d in ("up", "down")}
        records = data.get("directions", [])
        keys = [(r.get("gpu"), r.get("direction")) for r in records]
        if len(keys) != len(set(keys)) or set(keys) != want:
            raise Blocked("both clock-switch directions per GPU require observations")
        for row in records:
            direction = row["direction"]
            source, target = integer(row.get("from_mhz"), "clock source"), integer(row.get("to_mhz"), "clock target")
            if source not in self.grid or target not in self.grid or not source or not target or (source < target) != (direction == "up") or source == target:
                raise Blocked("clock diagnostic direction/work point invalid")
            if integer(row.get("samples"), "clock samples", minimum=1) < 3:
                raise Blocked("clock direction has inadequate recorded observations")
            raw = row.get("records", [])
            if len(raw) != row["samples"]:
                raise Blocked("clock direction must carry its actual request/return/first-match records")
            if [record.get("iteration") for record in raw] != list(range(1, row["samples"] + 1)):
                raise Blocked("clock trials must have exact unique measured iteration identities")
            request_costs, lags = [], []
            for record in raw:
                start = number(record.get("request_ms"), "clock request time")
                returned = number(record.get("return_ms"), "clock return time")
                matched = number(record.get("first_match_end_ms"), "first matching query end")
                observed = integer(record.get("observed_mhz"), "observed clock")
                if returned <= start or matched < start or abs(observed - target) > 15:
                    raise Blocked("clock request/return/effective observation is invalid")
                request_costs.append(returned - start)
                lags.append(max(0.0, matched - returned))
            lag = number(row.get("lag_upper_ms"), "clock lag upper bound")
            control = self.drain[row["gpu"], direction]
            if not math.isclose(lag, control.lag_ms, rel_tol=1e-12, abs_tol=1e-12) or not math.isclose(lag, median(lags), rel_tol=1e-12, abs_tol=1e-12):
                raise Blocked("drain lag differs from clock diagnostic receipt")
            if not math.isclose(control.time_ms, median(request_costs), rel_tol=1e-12, abs_tol=1e-12):
                raise Blocked("drain request cost differs from actual request/return records")

    def gpu_option(self, gpu, fs, fg):
        """All-in local segments; only final unused time gets an idle tail."""
        if fs not in self.grid or fg not in self.grid or (bool(fs) != bool(fg)):
            raise Blocked("unsupported/mixed unlocked frequency vector")
        batch_count = self.shape.batches // self.shape.gpus
        pull = self.pull[gpu, fs]
        init, sparse, dense = self.operator["init", fs], self.operator["spmm", fs], self.operator["gemm", fg]
        os, og = self.dispatch[gpu, fs], self.dispatch[gpu, fg]
        time = pull.time_ms + batch_count * (init.time_ms + self.shape.k * sparse.time_ms + self.shape.m * dense.time_ms
                                            + (1 + self.shape.k) * os.time_ms + self.shape.m * og.time_ms)
        energy = pull.energy_mj + batch_count * (init.energy_mj + self.shape.k * sparse.energy_mj + self.shape.m * dense.energy_mj
                                                + (1 + self.shape.k) * os.energy_mj + self.shape.m * og.energy_mj)
        switches = 0
        if fs != fg:
            for source, target, count in ((fs, fg, batch_count), (fg, fs, batch_count - 1)):
                control = self.drain[gpu, "up" if target > source else "down"]
                # Explicit conservative approximation, not a hidden runtime wait:
                # work during observed post-return lag is ignored, lag charged idle.
                time += count * (control.time_ms + control.lag_ms)
                energy += count * (control.energy_mj + self.idle[gpu, target] * control.lag_ms)
                switches += count
        return {"time_ms": time, "energy_mj": energy, "idle_w": self.idle[gpu, fg], "switches": switches}

    def score(self, fs, fg):
        if len(fs) != self.shape.gpus or len(fg) != self.shape.gpus:
            raise Blocked("one phase-clock entry per allocated GPU required")
        if any(type(f) is not int for f in list(fs) + list(fg)):
            raise Blocked("integer MHz values required")
        if any(f == 0 for f in list(fs) + list(fg)) and any(f != 0 for f in list(fs) + list(fg)):
            raise Blocked("unlocked is a full control, not a partial clock policy")
        local = [self.gpu_option(g, fs[g], fg[g]) for g in range(self.shape.gpus)]
        total_time = max(v["time_ms"] for v in local)
        total_energy = sum(v["energy_mj"] + v["idle_w"] * (total_time - v["time_ms"]) for v in local)
        number(total_time, "predicted total time", positive=True)
        number(total_energy, "predicted total energy", positive=True)
        return {"time_ms": total_time, "energy_mj": total_energy,
                "switches": sum(v["switches"] for v in local), "local": local,
                "scope": "declared_serial_component_model_not_hardware_validation"}

    def exact_static(self, deadline, frequencies=None):
        """Model optimum on the calibrated static grid via possible finish times.

        For fixed T, each GPU independently minimizes E_g+P_g*(T-T_g).
        An optimum's T is one selected GPU finish time, so enumerating all such
        times avoids Cartesian enumeration. Unlocked is a separate all-GPU plan.
        """
        deadline = number(deadline, "deadline", positive=True)
        frequencies = tuple(frequencies or (f for f in self.grid if f))
        if not frequencies or any(not f or f not in self.grid for f in frequencies):
            raise Blocked("exact static frequencies must be supported locked points")
        options = [[(f, self.gpu_option(g, f, f)) for f in frequencies] for g in range(self.shape.gpus)]
        finishes = sorted({v["time_ms"] for gpu in options for _, v in gpu if v["time_ms"] <= deadline})
        best = None
        for finish in finishes:
            picked = []
            for gpu in options:
                feasible = [(f, v) for f, v in gpu if v["time_ms"] <= finish]
                if not feasible:
                    break
                picked.append(min(feasible, key=lambda x: (x[1]["energy_mj"] + x[1]["idle_w"] * (finish - x[1]["time_ms"]), x[0]))[0])
            if len(picked) != self.shape.gpus:
                continue
            score = self.score(picked, picked)
            candidate = {"clocks_mhz": picked, "score": score}
            if best is None or (score["energy_mj"], score["time_ms"], picked) < (best["score"]["energy_mj"], best["score"]["time_ms"], best["clocks_mhz"]):
                best = candidate
        return {"scope": "exact_within_calibrated_locked_static_grid_and_serial_model", "choice": best,
                "finish_times_evaluated": len(finishes)}

    def best_common_phase(self, deadline):
        """Bounded common-pair search on this model; no legacy DAG simulations."""
        deadline = number(deadline, "deadline", positive=True)
        best = None
        count = 0
        for fs in (f for f in self.grid if f):
            for fg in (f for f in self.grid if f and f != fs):
                score = self.score([fs] * self.shape.gpus, [fg] * self.shape.gpus)
                count += 1
                if score["time_ms"] <= deadline and (best is None or (score["energy_mj"], score["time_ms"], fs, fg) <
                        (best["score"]["energy_mj"], best["score"]["time_ms"], best["spmm_mhz"], best["gemm_mhz"])):
                    best = {"spmm_mhz": fs, "gemm_mhz": fg, "score": score}
        return {"scope": "common_two_phase_pairs_only", "choice": best, "pairs_evaluated": count}
