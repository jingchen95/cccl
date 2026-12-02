# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Small boundary model using accepted operator data and explicit auxiliary assumptions."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


GRID = tuple(range(480, 1411, 15))
KS = (8, 16, 32)
SHAPE = dict(rows=2097152, nnz_per_row=16, features=256, batches=64, gpus=4, slots_per_gpu=2)
MATH = {
    "activation_layout": "row-major", "spmm_data_type": "CUDA_R_32F",
    "spmm_algorithm": "CUSPARSE_SPMM_ALG_DEFAULT", "gemm_call": "F,N,F", "gemm_operands": "W;X",
    "gemm_leading_dimensions": "F,F,F", "blas_math": "CUBLAS_PEDANTIC_MATH", "buffers_per_slot": 2,
    "per_gpu_task_order": "serial-token-rw", "initializers": "lazy-csr-self-.95;dense-identity-.99;batch-reset-v1",
}
OP_FIELDS = ("kind", "frequency_mhz", "iteration", "warmup", "operations", "wall_ms", "energy_mj")


class Blocked(ValueError):
    pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def positive(value, label, zero=False):
    if isinstance(value, bool):
        raise Blocked(f"{label}: boolean is not numeric")
    value = float(value)
    if not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise Blocked(f"{label}: finite {'nonnegative' if zero else 'positive'} value required")
    return value


class Inputs:
    """Hash-bound input reader; accepted adapters keep responsibility for raw validation."""

    def __init__(self, request_path, *, allow_synthetic=False):
        self.request_path = Path(request_path).resolve()
        self.bindings = {}
        self.request = self.load(reference(self.request_path), self.request_path.parent)
        req = self.request
        if req.get("schema_version") != 1 or req.get("kind") != "boundary_model_v2_request":
            raise Blocked("model request schema/kind differs")
        self.synthetic = req.get("synthetic") is True
        if type(req.get("synthetic")) is not bool or self.synthetic and not allow_synthetic:
            raise Blocked("synthetic inputs require explicit allowance")
        self.shape = req.get("shape", SHAPE)
        if set(self.shape) != set(SHAPE) or any(type(v) is not int or v <= 0 for v in self.shape.values()):
            raise Blocked("model shape fields differ")
        if self.shape["slots_per_gpu"] != 2 or self.shape["batches"] % self.shape["gpus"]:
            raise Blocked("two slots/GPU and evenly divided batches required")
        if not self.synthetic and self.shape != SHAPE:
            raise Blocked("actual shape differs from prospective boundary experiment")
        base = self.request_path.parent
        self.approved = self.load(req["approved_runtime"], base)
        if self.approved.get("kind") != "boundary_approved_runtime" or self.approved.get("status") != (
                "SYNTHETIC_APPROVED_COMPILE_IDENTITY" if self.synthetic else "APPROVED_COMPILE_IDENTITY_NOT_GPU_VALIDATED"):
            raise Blocked("approved driver identity/status missing")
        self.driver = {k: self.approved[k] for k in ("source_sha256", "binary_sha256")}
        runtime_path = self.bound(req["runtime_binding"], base)
        self.runtime = self.load(req["runtime_binding"], base)
        if self.runtime.get("synthetic") is not self.synthetic:
            raise Blocked("runtime synthetic scope differs")
        self.scan(self.runtime, runtime_path.parent)
        for key, identity in (("driver_source", "source_sha256"), ("binary", "binary_sha256")):
            path = self.bound(self.runtime[key], runtime_path.parent)
            if sha(path) != self.driver[identity]:
                raise Blocked("runtime differs from approved driver")
        operator_path = self.bound(req["operator_components"], base)
        self.operator_document = self.load(req["operator_components"], base)
        op = self.operator_document
        if op.get("status") != ("SYNTHETIC_" if self.synthetic else "") + "OPERATOR_COMPONENTS_PENDING_AUXILIARY":
            raise Blocked("accepted operator component data missing")
        if op.get("synthetic") is not self.synthetic or op.get("math") != MATH or op.get("driver_identity") != self.driver:
            raise Blocked("operator math/source compatibility differs")
        if op.get("operator_shape") != {"rows": self.shape["rows"], "nnz": self.shape["nnz_per_row"], "features": self.shape["features"]}:
            raise Blocked("operator shape differs")
        compatibility = op.get("source_compatibility", {})
        if set(compatibility.get("generator_sha256", {})) != {"initialize_graph", "initialize_weights", "initialize_input", "harmonic"} \
                or not compatibility.get("normalized_calls"):
            raise Blocked("accepted row-major/generator source compatibility absent")
        self.scan(op, operator_path.parent)
        expectation_path = self.bound(op["expectation"], operator_path.parent)
        self.scan(self.load(op["expectation"], operator_path.parent), expectation_path.parent)
        for key, identity in (("driver_source", "source_sha256"), ("driver_binary", "binary_sha256")):
            if op["producer_bindings"][key]["sha256"] != self.driver[identity]:
                raise Blocked("operator producer binds another driver")
        self.grid = tuple(op["grid_mhz"])
        if tuple(sorted(set(self.grid))) != self.grid or 0 not in self.grid or 1410 not in self.grid:
            raise Blocked("separate unlocked and locked-fmax data required")
        if any(type(f) is not int or f != 0 and f not in GRID for f in self.grid):
            raise Blocked("operator grid differs")
        if not self.synthetic and self.grid != (0,) + GRID:
            raise Blocked("actual 15-MHz common grid incomplete")
        self.operator = self.read_operators(self.bound(op["output_files"]["operator_windows.csv"], operator_path.parent), op)
        aux_path = self.bound(req["auxiliary_observations"], base)
        self.auxiliary = self.load(req["auxiliary_observations"], base)
        aux = self.auxiliary
        if aux.get("status") != ("SYNTHETIC_AUXILIARY_OBSERVATIONS" if self.synthetic else "AUXILIARY_OBSERVATIONS_PARTIAL") \
                or aux.get("approved_driver_identity") != self.driver or aux.get("synthetic") is not self.synthetic:
            raise Blocked("accepted auxiliary observations/source identity missing")
        self.scan(aux["inputs"], aux_path.parent)
        for run in aux["inputs"]["runs"]:
            self.check_shape(run["configuration"])
            expected = self.load(run["expected"], aux_path.parent)
            if {k: expected[k] for k in self.driver} != self.driver:
                raise Blocked("auxiliary run came from another driver")
            for section in ("read_files_sha256", "revalidated_evidence_sha256"):
                for path, expected_sha in run[section].items():
                    self.bound({"path": path, "sha256": expected_sha}, aux_path.parent)
        power_path = self.bound(req["historical_idle_source"], base)
        source = power_path.read_text()
        if "idle_default_w=58.8" not in source or "idle_locked_w=112.0" not in source:
            raise Blocked("declared historical idle-power source does not contain approved values")
        self.pull, self.requests, self.lags, self.auxiliary_reuse = self.read_auxiliary(aux)
        self.recheck()

    def bound(self, binding, base):
        path = (base / binding["path"]).resolve()
        expected = binding["sha256"]
        if not isinstance(expected, str) or len(expected) != 64 or not path.is_file() or sha(path) != expected:
            raise Blocked(f"bound input missing or changed: {path}")
        if path in self.bindings and self.bindings[path] != expected:
            raise Blocked(f"conflicting input identity: {path}")
        self.bindings[path] = expected
        return path

    def load(self, binding, base):
        return json.loads(self.bound(binding, base).read_text())

    def scan(self, value, base):
        if isinstance(value, dict):
            if set(value) == {"path", "sha256"}:
                self.bound(value, base)
            else:
                # Tiny/raw collected-run records keep directory plus basename hashes.
                if "directory" in value and "files_sha256" in value:
                    directory = (base / value["directory"]).resolve()
                    for name, expected in value["files_sha256"].items():
                        self.bound({"path": str(directory / name), "sha256": expected}, base)
                for child in value.values():
                    self.scan(child, base)
        elif isinstance(value, list):
            for child in value:
                self.scan(child, base)

    def recheck(self):
        for path, expected in self.bindings.items():
            if not path.is_file() or sha(path) != expected:
                raise Blocked(f"input changed since scoring: {path}")

    def check_shape(self, config):
        if any(config.get(k) != v for k, v in self.shape.items()) or config.get("propagation_steps") not in KS \
                or config.get("dense_steps") != 2 * config["propagation_steps"]:
            raise Blocked("auxiliary shape/work differs")

    def read_operators(self, path, document):
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != OP_FIELDS:
                raise Blocked("operator canonical CSV header differs")
            groups = {}
            for row in reader:
                key = row["kind"], int(row["frequency_mhz"])
                groups.setdefault(key, []).append(row)
        if set(groups) != {(kind, f) for kind in ("spmm", "gemm", "init") for f in self.grid}:
            raise Blocked("operator/init grid coverage incomplete")
        count = document["measured_windows"]
        if type(count) is not int or count < 3:
            raise Blocked("three measured operator windows required")
        minimum = positive(document["minimum_operator_window_ms"], "minimum profile window")
        if not self.synthetic and minimum < 1000:
            raise Blocked("operator energy windows too short")
        result = {}
        for key, rows in groups.items():
            if [(int(r["iteration"]), int(r["warmup"])) for r in rows] != [(0, 1)] + [(i, 0) for i in range(1, count + 1)]:
                raise Blocked("operator iteration coverage differs")
            if len({int(r["operations"]) for r in rows[1:]}) != 1:
                raise Blocked("operator measured operation count changed")
            times, energies = [], []
            for row in rows[1:]:
                operations = positive(row["operations"], "operations")
                wall = positive(row["wall_ms"], "host profile duration")
                if not operations.is_integer() or wall < minimum:
                    raise Blocked("operator measured window invalid")
                times.append(wall / operations)
                energies.append(positive(row["energy_mj"], "operator board energy") / operations)
            result[key] = (median(times), median(energies))
        return result

    def parse_shape(self, value):
        try:
            config = {key: int(number) for key, number in (item.split("=") for item in value.split("/"))}
            self.check_shape(config)
            return config
        except (AttributeError, ValueError):
            raise Blocked("auxiliary group shape differs") from None

    def read_auxiliary(self, document):
        pulls = {g: [] for g in range(self.shape["gpus"])}
        reuse = {"pull_observed_k": {}, "request_observed_k": {}, "request_measured_counts": {},
                 "request_statistic": "arithmetic mean of all measured per-GPU/direction request-return calls",
                 "reuse": "observed per-GPU pull medians and request means transferred across K and clocks",
                 "request_transfer_assumption": "one observed K/pair group per GPU/direction transferred to other K and clock pairs"}
        for row in document["shared_pull"]["groups"]:
            config = self.parse_shape(row["shape"])
            if row["requested_mhz_during_pull"] != 1410:
                continue
            gpu = row["gpu"]
            if gpu not in pulls or len(row["measured_values_ms"]) != row["measured_count"] or row["measured_count"] < 1:
                raise Blocked("per-GPU measured pull records incomplete")
            values = [positive(v, "pull duration", zero=True) for v in row["measured_values_ms"]]
            if not math.isclose(median(values), positive(row["median_ms"], "pull median", zero=True), rel_tol=1e-8, abs_tol=1e-8):
                raise Blocked("pull median differs from measured values")
            pulls[gpu].extend(values)
            reuse["pull_observed_k"].setdefault(str(gpu), []).append(config["propagation_steps"])
        if any(not values for values in pulls.values()):
            raise Blocked("actual per-GPU 1410 pull data missing")
        requests, lags = {}, {}
        run_configs = {run["label"]: run["configuration"] for run in document["inputs"]["runs"]}
        for row in document["switches"]["groups_by_direction"]:
            config = self.parse_shape(row["shape"])
            key = row["gpu"], row["direction"]
            if key[0] not in pulls or key[1] not in ("up", "down") or row["measured_count"] < 1:
                raise Blocked("actual directional request observations invalid")
            if key in requests:
                raise Blocked("multiple observed-K request groups require an explicit pooling amendment")
            values = []
            for record in document["switches"]["records"]:
                if record.get("warmup") is not False or (record["gpu"], record["direction"]) != key:
                    continue
                observed_config = run_configs.get(record["run"])
                if observed_config is None:
                    raise Blocked("measured request record has no bound run configuration")
                if all(observed_config.get(field) == value for field, value in config.items()):
                    values.append(positive(record["request_return_ms"], "measured request/return"))
            if len(values) != row["measured_count"]:
                raise Blocked("measured request count differs from directional group")
            requests[key] = mean(values)
            reuse["request_measured_counts"][f"{key[0]}:{key[1]}"] = len(values)
            lags[key] = (positive(row["lag_upper_bound_median_ms"], "observed lag", zero=True)
                         if row["lag_status"] == "FIRST_MATCH_UPPER_BOUND" else None)
            reuse["request_observed_k"][f"{key[0]}:{key[1]}"] = config["propagation_steps"]
        if set(requests) != {(g, d) for g in pulls for d in ("up", "down")}:
            raise Blocked("actual request means for both directions/every GPU missing")
        return {g: median(v) for g, v in pulls.items()}, requests, lags, reuse


class Model:
    def __init__(self, inputs, k):
        self.inputs, self.k, self.m = inputs, k, 2 * k
        self.shape, self.grid = inputs.shape, inputs.grid

    @staticmethod
    def idle(frequency):
        return 112.0 if frequency else 58.8

    def local(self, gpu, fs, fg, *, idle_scale=1.0, lag_sensitivity=False):
        if fs not in self.grid or fg not in self.grid or (fs != fg and (not fs or not fg)):
            raise Blocked("dynamic phases require supported locked points; static may include unlocked GPUs")
        n = self.shape["batches"] // self.shape["gpus"]
        init, spmm, gemm = (self.inputs.operator[kind, clock] for kind, clock in (("init", fs), ("spmm", fs), ("gemm", fg)))
        pull = self.inputs.pull[gpu]
        time = pull + n * (init[0] + self.k * spmm[0] + self.m * gemm[0])
        energy = idle_scale * self.idle(fs) * pull + n * (init[1] + self.k * spmm[1] + self.m * gemm[1])
        switches = 0
        if fs != fg:
            for source, target, count in ((fs, fg, n), (fg, fs, n - 1)):
                key = gpu, "up" if target > source else "down"
                duration = self.inputs.requests[key]
                if lag_sensitivity:
                    lag = self.inputs.lags[key]
                    if lag is None:
                        raise Blocked("lag-as-idle sensitivity unavailable: actual target not fully observed")
                    duration += lag
                time += count * duration
                energy += count * idle_scale * self.idle(target) * duration
                switches += count
        return dict(time_ms=time, energy_mj=energy, final_idle_w=idle_scale * self.idle(fg), switches=switches)

    def score(self, fs, fg, **sensitivity):
        if len(fs) != self.shape["gpus"] or len(fg) != self.shape["gpus"] or any(type(f) is not int for f in [*fs, *fg]):
            raise Blocked("one integer clock per GPU/phase required")
        local = [self.local(g, fs[g], fg[g], **sensitivity) for g in range(self.shape["gpus"])]
        time = max(v["time_ms"] for v in local)
        energy = sum(v["energy_mj"] + v["final_idle_w"] * (time - v["time_ms"]) for v in local)
        return dict(time_ms=positive(time, "predicted time"), energy_mj=positive(energy, "predicted energy"),
                    switches=sum(v["switches"] for v in local))

    def exact_static(self, deadline):
        """Exact in this model/grid, including mixed unlocked/locked GPU vectors."""
        options = [[(f, self.local(g, f, f)) for f in self.grid] for g in range(self.shape["gpus"])]
        finishes = sorted({v["time_ms"] for gpu in options for _, v in gpu if v["time_ms"] <= deadline})
        best = None
        for finish in finishes:
            picked = []
            for gpu in options:
                feasible = [(f, v) for f, v in gpu if v["time_ms"] <= finish]
                if not feasible:
                    break
                picked.append(min(feasible, key=lambda x: (x[1]["energy_mj"] + x[1]["final_idle_w"] * (finish - x[1]["time_ms"]), x[0]))[0])
            if len(picked) == self.shape["gpus"]:
                candidate = dict(fs=picked, fg=picked, prediction=self.score(picked, picked))
                if best is None or self.rank(candidate) < self.rank(best):
                    best = candidate
        return best

    @staticmethod
    def rank(candidate):
        return candidate["prediction"]["energy_mj"], candidate["prediction"]["time_ms"], candidate["fs"], candidate["fg"]

    def common_dynamic(self):
        gpus = self.shape["gpus"]
        return [dict(fs=[fs] * gpus, fg=[fg] * gpus, prediction=self.score([fs] * gpus, [fg] * gpus))
                for fs in self.grid if fs for fg in self.grid if fg and fs != fg]
