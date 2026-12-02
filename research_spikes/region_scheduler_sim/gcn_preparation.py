# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU-only checks and provenance for fixed-width, batch-local GCN preparation."""

from __future__ import annotations

import dataclasses
import hashlib
import math
from pathlib import Path

from export_plan import plan_rows


PREPARATION_STATUS = "CPU-preparation/not-frozen/not-GPU-verified"


def file_identity(path, root):
    return {"path": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def audit_batch_static(plan, dag, result, platform, slots_per_gpu):
    """Check the exported order against the executor's slot contract, without running a GPU.

    Memory is a lower bound plus the executor's current fixed allowance, not a capacity guarantee:
    cuSPARSE workspace sizes and CUDASTF/driver/library allocations require a real-device preflight.
    """
    shape = dag.gcn_shape
    if plan.region_deps:
        raise ValueError("GCN preparation requires stream-backend task dependencies")
    if not all(math.isfinite(value) and value > 0 for value in (result.time_ms, result.energy_mj)):
        raise ValueError("GCN prediction must have finite positive time and energy")
    rows = plan_rows(plan, dag, result)
    batch_gpus, batch_slots, gpu_clocks, gpu_slots = {}, {}, {}, {}
    remaining = {}
    for row in rows:
        remaining[row["batch"]] = remaining.get(row["batch"], 0) + 1
    started, current_on_slot, submitted = set(), {}, set()
    for row in rows:
        task, batch, slot, gpu = row["task_id"], row["batch"], row["slot"], row["gpu"]
        if row["lane"] or row["lane_sms"]:
            raise ValueError("batch-static preparation forbids lanes/SM splitting")
        if row["frequency_mhz"] not in (0, *platform.grid):
            raise ValueError("batch-static preparation requires a measured clock")
        if batch_gpus.setdefault(batch, gpu) != gpu:
            raise ValueError("batch-static preparation forbids migrating a batch across GPUs")
        if batch_slots.setdefault(batch, slot) != slot or slot // slots_per_gpu != gpu:
            raise ValueError("batch-static preparation requires GPU-local, consistent slots")
        if gpu_clocks.setdefault(gpu, row["frequency_mhz"]) != row["frequency_mhz"]:
            raise ValueError("batch-static preparation forbids clock changes within a GPU")
        if any(pred not in submitted for pred in dag.preds[task]):
            raise ValueError(f"exported order is not topological before task {task}")
        if batch not in started:
            previous = current_on_slot.get(slot)
            if previous is not None and remaining[previous]:
                raise ValueError("exported order violates executor slot reuse")
            current_on_slot[slot] = batch
            started.add(batch)
        remaining[batch] -= 1
        submitted.add(task)
        gpu_slots.setdefault(gpu, set()).add(slot)
    if submitted != set(dag.by_id):
        raise ValueError("exported plan does not cover the DAG exactly")
    if result.switches:
        raise ValueError("batch-static preparation unexpectedly predicted clock switches")
    last_on_slot, reuse_edges = {}, []
    final_task = {t.group[0]: t.id for t in dag.tasks if t.kind.startswith("gemm")}
    first_task = {t.group[0]: t.id for t in dag.tasks if t.kind.startswith("spmm") and t.group[1] == 0}
    for batch, slot in sorted(dag.slot_of.items()):
        if slot in last_on_slot:
            edge = [final_task[last_on_slot[slot]], first_task[batch]]
            if edge[0] not in dag.preds[edge[1]]:
                raise ValueError("slot-reuse dependency is missing from the simulated DAG")
            reuse_edges.append(edge)
        last_on_slot[slot] = batch
    dense_bytes = shape["rows"] * shape["features"] * 4
    graph_weight_bytes = ((shape["rows"] + 1) * 4 + shape["rows"] * shape["nnz_per_row"] * 8
                          + shape["features"] ** 2 * 4)
    return {
        "status": PREPARATION_STATUS, "batch_local": True, "sm_split": False, "static_clocks": True,
        "slot_of_batch": dag.slot_of, "slot_reuse_edges": reuse_edges,
        "clocks_mhz": gpu_clocks, "memory": {
            "dense_buffer_bytes": dense_bytes, "three_dense_buffers_per_slot_bytes": 3 * dense_bytes,
            "csr_and_weight_replica_bytes_per_gpu": graph_weight_bytes,
            "workspace_allocations_per_gpu": max(dag.slot_of.values()) + 1,
            "workspace_size_bytes": None,
            "per_gpu": {gpu: {"slots_touched": len(slots),
                              "dense_csr_weight_lower_bound_bytes": len(slots) * 3 * dense_bytes + graph_weight_bytes,
                              "executor_preflight_estimate_bytes": len(slots) * 3 * dense_bytes + graph_weight_bytes + (1 << 30)}
                        for gpu, slots in sorted(gpu_slots.items())},
            "capacity_verified": False,
            "caveat": "workspace per global slot per GPU plus runtime/library allocations are unmeasured; +1 GiB is only the executor's existing allowance",
        },
    }


def preparation_metadata(args, platform, shape, reference_ms):
    root = Path(__file__).resolve().parents[2]
    directory = Path(__file__).resolve().parent
    sources = [directory / name for name in (
        "make_g2_plans.py", "gcn_preparation.py", "workloads.py", "export_plan.py", "platforms.py",
        "model.py", "policies.py", "simulator.py",
    )]
    sources.append(root / "research_spikes/planned_gcn_stf/src/planned_gcn_stf.cu")
    model = dataclasses.asdict(platform)
    model["curves"] = {kind: dataclasses.asdict(platform.curve(kind)) for kind in (shape["spmm_kind"], shape["gemm_kind"])}
    return {
        "status": PREPARATION_STATUS, "frozen": False, "gpu_verified": False,
        "generation_args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "shape": shape, "batches": args.batches, "layers": args.layers, "slots_per_gpu": args.inflight,
        "backend": "CUDASTF stream_ctx; task dependencies, not whole-region completion",
        "candidate_scope": "batch-local/no-migration/no-SM-split; default/fmax/uniform/per-GPU-static only",
        "reference_ms": reference_ms,
        "reference_source": "caller supplied; not validated here" if args.ref_ms else "model-only fastest max-k default/fmax; not a measured reference",
        "clock_search": "common measured profile grid; static coordinate descent from uniform, not exhaustive",
        "executor_required_args": ["--rows", str(shape["rows"]), "--nnz-per-row", str(shape["nnz_per_row"]),
                                   "--features", str(shape["features"]), "--switch-mode", args.switch_mode,
                                   "--input-mode", "batch-reset"],
        "features_contract": "--features is REQUIRED; CSV features values must agree with that argument",
        "input_contract": {"mode": "batch-reset", "initialization_timing": "inside-window",
                           "initialization_cost_modelled": False},
        "model_scope": "operator-only predictions; timed input initialization is absent; not frozen model validation",
        "profile_provenance": platform.gcn_profile_provenance,
        "model": model, "source_files": [file_identity(path, root) for path in sources],
        "limitations": [
            "isolated profiles have not been calibrated against this large-shape multi-batch executor",
            "default/unlocked execution is modelled with the max-clock curve, not a new unlocked profile",
            "slot inputs are initially resident where first used; CSR/weight startup replication is not represented by DAG data edges",
            "checked verification and measurement both initialize every batch inside the timed window; "
            "this cost is absent from the operator-only predictions",
            "no measured deadline feasibility, correctness, memory capacity or realized energy claims",
        ],
        "plans": [],
    }
