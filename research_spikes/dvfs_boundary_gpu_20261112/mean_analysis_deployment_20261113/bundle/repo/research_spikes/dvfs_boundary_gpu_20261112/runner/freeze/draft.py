# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Re-score/select into an immutable draft, never a real campaign freeze.

The root integration still must validate actual node/runtime/correctness evidence,
budget and the all-K global timing schedule before any real FROZEN status exists.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from costs import Blocked, Costs, Shape, digest, integer, sha  # noqa: E402


FIELDS = ("task_id", "kind", "batch", "step", "slot", "gpu", "lane", "region_id",
          "frequency_mhz", "rows", "nnz", "features")
SLACKS = (0.05, 0.10)
MARGINS = (0.0, 0.02)


def rows_for(shape, fs, fg):
    rows = []
    for gpu in range(shape.gpus):
        for batch in range(gpu, shape.batches, shape.gpus):
            for step in range(shape.k + shape.m):
                sparse = step < shape.k
                rows.append(dict(zip(FIELDS, (
                    batch * (shape.k + shape.m) + step, "spmm" if sparse else "gemm", batch, step,
                    gpu * 2 + (batch // shape.gpus) % 2, gpu, 0, 2 * batch + (not sparse),
                    fs[gpu] if sparse else fg[gpu], shape.rows, shape.nnz, shape.features))))
    return rows


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def read_candidate(path, shape, grid):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise Blocked("candidate CSV schema differs")
        rows = []
        for row in reader:
            rows.append({key: row[key] if key == "kind" else integer(row[key], key) for key in FIELDS})
    if len(rows) != shape.batches * (shape.k + shape.m):
        raise Blocked("candidate task coverage differs")
    fs, fg = [None] * shape.gpus, [None] * shape.gpus
    for row in rows:
        if row["gpu"] >= shape.gpus:
            raise Blocked("candidate GPU out of range")
        target = fs if row["kind"] == "spmm" else fg
        old = target[row["gpu"]]
        if old is not None and old != row["frequency_mhz"]:
            raise Blocked("candidate has more than two per-GPU phase clocks")
        target[row["gpu"]] = row["frequency_mhz"]
    if any(f is None or f not in grid for f in fs + fg):
        raise Blocked("candidate lacks supported phase clock coverage")
    if any(f == 0 for f in fs + fg) and any(f != 0 for f in fs + fg):
        raise Blocked("candidate partially unlocks a GPU/phase")
    if rows != rows_for(shape, fs, fg):
        raise Blocked("candidate changes order, work, region, lane, slot or shape")
    return rows, fs, fg


def build_draft(pool_path, output, *, allow_synthetic=False):
    """Load fresh verified costs and re-score every decision from that one model."""
    pool_path, output = Path(pool_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    pool_sha = sha(pool_path)
    pool = json.loads(pool_path.read_text())
    if set(pool) != {"schema_version", "shape", "driver_identity", "cost_package", "plans"} or pool["schema_version"] != 1:
        raise Blocked("pool manifest schema differs; no nominal scores are accepted")
    shape = Shape(**pool["shape"])
    cost_path = (pool_path.parent / pool["cost_package"]["path"]).resolve()
    if not cost_path.is_file() or sha(cost_path) != pool["cost_package"].get("sha256"):
        raise Blocked("pool cost package identity differs")
    costs = Costs(cost_path, shape, expected_driver=pool["driver_identity"], allow_synthetic=allow_synthetic)
    candidates, source_records, source_names = {}, [], set()
    structure = digest([{k: v for k, v in row.items() if k != "frequency_mhz"}
                        for row in rows_for(shape, [1410] * shape.gpus, [1410] * shape.gpus)])

    def add(fs, fg, name):
        raw = csv_bytes(rows_for(shape, fs, fg))
        import hashlib
        identity = hashlib.sha256(raw).hexdigest()
        if identity not in candidates:
            candidates[identity] = {"id": identity, "file": f"plans/{identity}.csv", "sha256": identity,
                                    "spmm_mhz": list(fs), "gemm_mhz": list(fg),
                                    "pattern": "static" if fs == fg else "two_phase", "score": costs.score(fs, fg),
                                    "aliases": [], "_bytes": raw}
        candidates[identity]["aliases"].append(name)
        return identity

    for entry in pool["plans"]:
        if set(entry) != {"name", "path", "sha256"} or entry["name"] in source_names:
            raise Blocked("candidate source names/bindings must be unique and complete")
        source_names.add(entry["name"])
        path = (pool_path.parent / entry["path"]).resolve()
        if not path.is_file() or sha(path) != entry["sha256"]:
            raise Blocked("candidate source file missing or changed")
        _, fs, fg = read_candidate(path, shape, costs.grid)
        identifier = add(fs, fg, f"source:{entry['name']}")
        source_records.append({**entry, "resolved_path": str(path), "physical_id": identifier})
    reference = add([1410] * shape.gpus, [1410] * shape.gpus, "locked_fmax_reference")
    unlocked = add([0] * shape.gpus, [0] * shape.gpus, "unlocked_control")
    reference_score = candidates[reference]["score"]
    roles, keep = [], {reference, unlocked}
    search = []

    def best(ids):
        return min(ids, key=lambda p: (candidates[p]["score"]["energy_mj"], candidates[p]["score"]["time_ms"], p)) if ids else None

    for slack in SLACKS:
        deadline = (1 + slack) * reference_score["time_ms"]
        for margin in MARGINS:
            limit = deadline * (1 - margin)
            exact = costs.exact_static(limit)
            common = costs.best_common_phase(limit)
            if exact["choice"]:
                clocks = exact["choice"]["clocks_mhz"]
                add(clocks, clocks, f"exact_static_s{slack}_mu{margin}")
            if common["choice"]:
                row = common["choice"]
                add([row["spmm_mhz"]] * shape.gpus, [row["gemm_mhz"]] * shape.gpus,
                    f"common_phase_s{slack}_mu{margin}")
            uniform_ids = []
            for frequency in (f for f in costs.grid if f):
                uniform_ids.append(add([frequency] * shape.gpus, [frequency] * shape.gpus, f"uniform_grid_{frequency}"))
            uniform = best([p for p in uniform_ids if candidates[p]["score"]["time_ms"] <= limit])
            static = best([p for p, value in candidates.items() if value["pattern"] == "static" and value["score"]["time_ms"] <= limit])
            dynamic = best([p for p, value in candidates.items() if value["pattern"] == "two_phase" and value["score"]["time_ms"] <= limit])
            portfolio = best([p for p in (static, dynamic) if p])
            mean = None
            if dynamic:
                value = candidates[dynamic]
                means = []
                locked_grid = [f for f in costs.grid if f]
                for fs, fg in zip(value["spmm_mhz"], value["gemm_mhz"]):
                    ts = shape.k * costs.operator["spmm", fs].time_ms
                    tg = shape.m * costs.operator["gemm", fg].time_ms
                    target = (fs * ts + fg * tg) / (ts + tg)
                    means.append(min(locked_grid, key=lambda f: (abs(f - target), -f)))
                mean = add(means, means, f"fixed_cut_mean_s{slack}_mu{margin}")
            role = {"slack": slack, "prediction_margin": margin, "hardware_deadline_rule": "same strict reference-relative deadline",
                    "predicted_deadline_ms": deadline, "prediction_selection_limit_ms": limit,
                    "static_pick": static, "dynamic_pick": dynamic, "portfolio_pick": portfolio,
                    "uniform_pick": uniform, "mean_control": mean,
                    "dynamic_missing_reason": None if dynamic else "no distinct two-phase candidate meets this selection limit",
                    "benefit_magnitude_gate": None,
                    "primary_inferential_pair": slack == 0.05 and margin == 0.0}
            roles.append(role)
            keep.update(p for p in (static, dynamic, portfolio, uniform, mean) if p)
            # Neighbour uniform points guard grid-boundary effects without a
            # post-measurement search; all are frozen in this draft timing set.
            for plan in (static, uniform):
                if plan:
                    for frequency in set(candidates[plan]["spmm_mhz"]):
                        locked_grid = [f for f in costs.grid if f]
                        if frequency not in locked_grid:
                            continue
                        index = locked_grid.index(frequency)
                        for neighbour in locked_grid[max(0, index - 1):index + 2]:
                            keep.add(add([neighbour] * shape.gpus, [neighbour] * shape.gpus,
                                         f"uniform_neighbour_{neighbour}"))
            search.append({"slack": slack, "margin": margin, "exact_static": exact,
                           "common_phase": common})
    costs.recheck()
    if sha(pool_path) != pool_sha or any(sha(row["resolved_path"]) != row["sha256"] for row in source_records):
        raise Blocked("pool inputs changed during re-score/select")
    physical = [{k: v for k, v in candidates[p].items() if k != "_bytes"} for p in sorted(keep)]
    orders = {}
    for block in range(1, 6):
        order = sorted(keep)
        random.Random(f"boundary-draft-v1:k{shape.k}:block{block}:{costs.package_sha256}").shuffle(order)
        orders[str(block)] = order
    document = {
        "schema_version": 1,
        "status": "SYNTHETIC_DRAFT" if costs.synthetic else "CALIBRATED_SELECTION_DRAFT_NOT_FROZEN",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "formal_result": False, "real_campaign_freeze": False,
        "scope": "one fixed phase mix; root must bind all-K campaign, runtime/correctness gates and budget",
        "shape": shape.__dict__, "math": costs.package["math"], "model_assumptions": costs.package["assumptions"],
        "driver_identity": pool["driver_identity"], "cost_package": {"path": str(cost_path), "sha256": costs.package_sha256},
        "pool_manifest": {"path": str(pool_path), "sha256": pool_sha}, "sources": source_records,
        "implementation": {"costs.py": sha(Path(__file__).with_name("costs.py")), "draft.py": sha(__file__)},
        "structure_fingerprint": structure, "reference": reference, "unlocked_control": unlocked,
        "roles": roles, "physical_plans": physical, "all_scored_candidates": [{k: v for k, v in value.items() if k != "_bytes"} for _, value in sorted(candidates.items())],
        "search": search, "timing_order": orders, "blocks": 5,
        "statistics": {"fixed_pairs": "static_pick/dynamic_pick from each primary role, prospective identities",
                       "empirical_static_pool": "all timed strict-feasible static, including mu=0 picks; descriptive only",
                       "uncertainty": "all 5^5 paired bootstrap samples; pointwise unadjusted95%; no late-block filtering"},
        "remaining_root_gates": ["actual node/runtime identity and full numerical verification", "actual profile adapter acceptance",
                                 "independent measurement schedule and budget", "all-K complete campaign freeze and strict analysis"],
    }
    # Atomic directory creation prevents overwriting an earlier draft. A partial
    # directory on I/O error is deliberately retained and never marked FROZEN.
    output.mkdir(parents=False, exist_ok=False)
    (output / "plans").mkdir()
    for identifier in sorted(keep):
        (output / candidates[identifier]["file"]).write_bytes(candidates[identifier]["_bytes"])
    with (output / "draft.json").open("x") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with (output / "draft.sha256").open("x") as stream:
        stream.write(f"{sha(output / 'draft.json')}  draft.json\n")
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args()
    try:
        document = build_draft(args.pool, args.output, allow_synthetic=args.allow_synthetic)
    except (Blocked, FileNotFoundError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise SystemExit(f"BLOCKED: no real freeze written: {error}") from error
    print(json.dumps({"status": document["status"], "real_campaign_freeze": False,
                      "physical_plans": len(document["physical_plans"]), "roles": len(document["roles"])}, indent=2))


if __name__ == "__main__":
    main()
