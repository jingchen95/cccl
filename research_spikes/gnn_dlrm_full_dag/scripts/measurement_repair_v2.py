#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Immutable-input analysis. All outputs go to a NEW, disjoint directory.

An epoch's denominator is its incoming *application* clock API duration.
Useful work is a sum of application-only region CUDA-event durations on ONE
GPU in ONE replay; it is not elapsed union time when streams overlap. A mixed
application/validation graph has no separable application duration: n.a.
"""

import argparse
import csv
import hashlib
import json
import math
import statistics as stats
import subprocess
from collections import defaultdict
from pathlib import Path

NA = "n.a."


def read(path):
    if not path.exists():
        return []
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as output:
        writer = csv.DictWriter(output, keys)
        writer.writeheader()
        writer.writerows(rows)


def median(values):
    return stats.median(values) if values else NA


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def summary(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line) if path.exists() else {}


def validation(symbol):
    return any(token in symbol for token in ("OUTPUT", "READOUT", "VERIFY_COPYOUT"))


def operator(symbol):
    for token in ("VERIFY_COPYOUT", "READOUT", "OUTPUT", "SPMM", "GEMM", "EMBEDDING", "INTERACTION"):
        if token in symbol:
            return token
    return symbol


def replay_key(row):
    # Executor's legacy iteration is a replay counter, NOT the NVML batch index.
    return int(row["replay_id"] if "replay_id" in row else row["iteration"])


def closure(nodes, edges):
    reachable = {node: set() for node in nodes}
    for source, destination in edges:
        reachable[source].add(destination)
    changed = True
    while changed:
        changed = False
        for node in nodes:
            new = set().union(*(reachable[child] for child in list(reachable[node]))) if reachable[node] else set()
            if not new <= reachable[node]:
                reachable[node] |= new
                changed = True
    return reachable


def metadata(directory):
    symbols = {int(row["task_id"]): row["symbol"] for row in read(directory / "logical_tasks.csv")}
    assignment = {int(row["task_id"]): int(row["region_id"]) for row in read(directory / "task_regions.csv")}
    handles = {int(row["region_id"]): row for row in read(directory / "region_handles.csv")}
    edges = [(int(row["from_task"]), int(row["to_task"])) for row in read(directory / "logical_edges.csv")]
    regions = {}
    for region, handle in handles.items():
        members = [task for task in symbols if assignment.get(task) == region]
        application = [task for task in members if not validation(symbols[task])]
        kinds = {operator(symbols[task]) for task in application}
        regions[region] = dict(gpu=int(handle["gpu"]), clock=int(handle.get("target_core_clock_mhz") or 0),
                               tasks=members, application=application, separable=len(application) == len(members),
                               classification=("validation-only region" if not application else
                                   "frequency-compromise mixed application region" if len(kinds) > 1 else
                                   "frequency-homogeneous application region"))
    task_reach = closure(symbols, edges)
    region_edges = {(assignment[a], assignment[b]) for a, b in edges if assignment[a] != assignment[b]}
    region_reach = closure(regions, region_edges)
    extra = [(a, b) for a in symbols for b in symbols if a != b and
             assignment[b] in region_reach[assignment[a]] and b not in task_reach[a]]
    return symbols, assignment, handles, regions, edges, extra


def energy_statistics(rows, minimum_batches=5):
    steady = [row for row in rows if row["warmup"] == "0"]
    batches = defaultdict(list)
    for row in steady:
        batches[row["iteration"]].append(row)
    totals = []
    valid = len(batches) >= minimum_batches
    expected_gpus = {row["gpu"] for row in steady}
    for batch in batches.values():
        if {row["gpu"] for row in batch} != expected_gpus or len(batch) != len(expected_gpus):
            valid = False
        if len({row["batch_replays"] for row in batch}) != 1:
            valid = False
        values = []
        for row in batch:
            before, after = int(row["batch_energy_before_mJ"]), int(row["batch_energy_after_mJ"])
            delta, replays = number(row["batch_energy_delta_mJ"]), int(row["batch_replays"])
            if (delta is None or delta <= 0 or delta != after - before or replays <= 0 or
                    float(row["batch_window_ms"]) < 1000 or row.get("status") != "POSITIVE_COUNTER_DELTA"):
                valid = False
            else:
                values.append(delta / replays)
        totals.append(sum(values))
    # Never take a median of just the positive subset of unresolved batches.
    if not valid:
        return dict(energy_status="UNRESOLVED", energy_mj_median=NA, energy_mj_min=NA,
                    energy_mj_max=NA, energy_mj_iqr=NA, energy_batches=len(batches))
    quartiles = stats.quantiles(totals, n=4, method="inclusive")
    return dict(energy_status="RESOLVED_BATCH_COUNTER", energy_mj_median=median(totals),
                energy_mj_min=min(totals), energy_mj_max=max(totals),
                energy_mj_iqr=quartiles[2] - quartiles[0], energy_batches=len(batches))


def directional_cost(profile, source, destination, size):
    pair = sorted((row for row in profile if int(row["source_gpu"]) == source and
                   int(row["destination_gpu"]) == destination), key=lambda row: int(row["bytes"]))
    if not pair or size < int(pair[0]["bytes"]) or size > int(pair[-1]["bytes"]):
        return NA, NA
    lower = max((row for row in pair if int(row["bytes"]) <= size), key=lambda row: int(row["bytes"]))
    upper = min((row for row in pair if int(row["bytes"]) >= size), key=lambda row: int(row["bytes"]))
    fraction = (size - int(lower["bytes"])) / (int(upper["bytes"]) - int(lower["bytes"])) if lower != upper else 0
    time = float(lower["latency_median_ms"]) + fraction * (float(upper["latency_median_ms"]) - float(lower["latency_median_ms"]))
    # Any unresolved zero batch makes this energy lookup unavailable.
    if float(lower["whole_pair_energy_min_mj"]) <= 0 or float(upper["whole_pair_energy_min_mj"]) <= 0:
        return time, NA
    energy = float(lower["whole_pair_energy_median_mj"]) + fraction * (float(upper["whole_pair_energy_median_mj"]) - float(lower["whole_pair_energy_median_mj"]))
    return time, energy


def dlrm_predictions(plan_id, info, symbols, assignment, regions, profile):
    expected = "batch=131072;dense_width=512;embedding_branches=4;table_rows=1048576;embedding_width=128;top_width=256"
    if info.get("configuration") != expected:
        return [], NA, NA, NA
    # Byte cut comes from the actual fixture's FP32 shapes, not observed copies.
    objects = [("bottom_output", 131072 * 512 * 4, "DLRM_BOTTOM_GEMM", "DLRM_INTERACTION"),
               *[(f"embedding_output_b{i}", 131072 * 128 * 4, f"DLRM_EMBEDDING_B{i}", "DLRM_INTERACTION") for i in range(4)],
               ("interaction_output", 131072 * 512 * 4, "DLRM_INTERACTION", "DLRM_TOP_GEMM"),
               ("top_output", 131072 * 256 * 4, "DLRM_TOP_GEMM", "DLRM_OUTPUT")]
    by_symbol = {symbol: task for task, symbol in symbols.items()}
    rows = []
    for obj, size, producer, consumer in objects:
        source = regions[assignment[by_symbol[producer]]]["gpu"]
        destination = regions[assignment[by_symbol[consumer]]]["gpu"]
        time, energy = directional_cost(profile, source, destination, size) if source != destination else (0.0, 0.0)
        rows.append(dict(plan_id=plan_id, object_id=obj, logical_bytes=size, src_gpu=source, dst_gpu=destination,
                         predicted_p2p_bytes=size if source != destination else 0,
                         predicted_p2p_time_ms=time, predicted_p2p_energy_mj=energy,
                         measured_object_copy_ms=NA))
    def total(field):
        return sum(row[field] for row in rows) if all(number(row[field]) is not None for row in rows) else NA
    return rows, total("predicted_p2p_bytes"), total("predicted_p2p_time_ms"), total("predicted_p2p_energy_mj")


def analyze_plan(directory, output, profile):
    input_hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.iterdir() if path.is_file()}
    plan_id = directory.parent.name
    info = summary(directory / "summary.txt")
    symbols, assignment, handles, regions, edges, extra = metadata(directory)
    accounting = read(directory / "replay_accounting.csv")
    launches = read(directory / "region_launches.csv")
    transitions = read(directory / "dvfs_transitions.csv")
    telemetry = read(directory / "gpu_telemetry.csv")
    copies = read(directory / "p2p_copies.csv")
    audits, per_gpu, epochs, transition_rows, region_rows = [], [], [], [], []
    def audit(check, status, detail, replay=NA, gpu=NA):
        audits.append(dict(plan_id=plan_id, replay_id=replay, gpu=gpu, check=check, status=status, detail=detail))
    if not accounting:
        audit("replay_accounting", "NOT_AVAILABLE", "Legacy rows are not automatically PASS")
    measured = [row for row in accounting if row["warmup"] == "0"]
    for replay in measured:
        rid = int(replay["replay_id"])
        start, end = int(replay["wall_start_ns"]), int(replay["wall_end_ns"])
        wall = float(replay["wall_ms"])
        launch = [row for row in launches if replay_key(row) == rid]
        change = [row for row in transitions if replay_key(row) == rid]
        copy = [row for row in copies if replay_key(row) == rid]
        contained = (all(start <= int(row["start_ns"]) <= int(row["end_ns"]) <= end for row in change) and
                     all(start <= int(row["launched_at_ns"]) <= end for row in launch))
        consistent = len(change) == int(replay["dvfs_transition_count"])
        consistent &= len(launch) == int(replay["region_count"])
        consistent &= math.isclose((end - start) / 1e6, wall, rel_tol=1e-6, abs_tol=0.001)
        transition_sum = sum((int(row["end_ns"]) - int(row["start_ns"])) / 1e6 for row in change)
        consistent &= math.isclose(transition_sum, float(replay["dvfs_transition_ms"]), rel_tol=1e-4, abs_tol=0.001)
        audit("same_replay_containment_and_counts", "PASS" if contained and consistent else "FAIL",
              "Executor replay ID joined to host wall interval; no batch divisor", rid)
        for row in change:
            region = regions[int(row["region_id"])]
            transition_rows.append(dict(plan_id=plan_id, replay_id=rid, gpu=row["gpu"], region_id=row["region_id"],
                                        old_frequency_mhz=row["old_mhz"], new_frequency_mhz=row["new_mhz"],
                                        start_ns=row["start_ns"], end_ns=row["end_ns"],
                                        duration_ms=(int(row["end_ns"]) - int(row["start_ns"])) / 1e6,
                                        application=bool(region["application"])))
        gpus = sorted({region["gpu"] for region in regions.values()})
        for gpu in gpus:
            changes = sorted([row for row in change if int(row["gpu"]) == gpu], key=lambda row: int(row["start_ns"]))
            application_changes = [row for row in changes if regions[int(row["region_id"])]["application"]]
            durations = [(int(row["end_ns"]) - int(row["start_ns"])) / 1e6 for row in changes]
            per_gpu.append(dict(plan_id=plan_id, replay_id=rid, gpu=gpu, wall_ms=wall,
                                dvfs_transition_count=len(changes), dvfs_transition_ms_sum=sum(durations),
                                dvfs_transition_ms_median=median(durations)))
            audit("validation_only_transition", "PASS" if len(application_changes) == len(changes) else "FAIL",
                  "Validation region must not trigger clock API", rid, gpu)
            gpu_launch = [row for row in launch if regions[int(row["region_id"])]["gpu"] == gpu]
            # Initial epoch has no attributable incoming transition. Keep it n.a.
            boundaries = [None, *application_changes]
            for index, incoming in enumerate(boundaries):
                outgoing = boundaries[index + 1] if index + 1 < len(boundaries) else None
                epoch_start = int(incoming["end_ns"]) if incoming else start
                # The wait belongs to the OLD frequency epoch: queued useful
                # GPU work may finish during it. The new API starts only after
                # that GPU's outstanding events complete.
                epoch_end = int(outgoing["start_ns"]) if outgoing else end
                members = [row for row in gpu_launch if epoch_start <= int(row["launched_at_ns"]) <= epoch_end]
                application = [row for row in members if regions[int(row["region_id"])]["application"]]
                separable = all(regions[int(row["region_id"])]["separable"] for row in application)
                useful = sum(float(row["execution_ms"]) for row in application) if separable else NA
                into = (int(incoming["end_ns"]) - int(incoming["start_ns"])) / 1e6 if incoming else 0.0
                out = (int(outgoing["end_ns"]) - int(outgoing["start_ns"])) / 1e6 if outgoing else 0.0
                if not incoming and application_changes:
                    frequency = application_changes[0]["old_mhz"] or NA
                else:
                    requested = {regions[int(row["region_id"])]["clock"] for row in application} - {0}
                    frequency = incoming["new_mhz"] if incoming else next(iter(requested)) if len(requested) == 1 else NA
                epochs.append(dict(plan_id=plan_id, replay_id=rid, gpu=gpu, frequency_mhz=frequency,
                                   epoch_start_ns=epoch_start, epoch_end_ns=epoch_end,
                                   useful_application_ms=useful, transition_into_epoch_ms=into,
                                   transition_out_of_epoch_ms=out,
                                   useful_over_transition=useful / into if useful != NA and into > 0 else NA,
                                   denominator="incoming_application_clock_API_ms", duration_semantics="sum_region_CUDA_event_ms_not_union"))
                epoch_samples = [row for row in telemetry if int(row["gpu"]) == gpu and
                                 epoch_start <= int(row["time_ns"]) <= epoch_end and
                                 ("replay_id" not in row or replay_key(row) == rid)]
                clocks = [int(row["observed_sm_clock_mhz"]) for row in epoch_samples]
                epochs[-1].update(achieved_clock_median_mhz=median(clocks), achieved_clock_min_mhz=min(clocks, default=NA),
                                  achieved_clock_max_mhz=max(clocks, default=NA),
                                  power_cap_active_fraction=sum(int(row["power_cap_active"]) for row in epoch_samples)/len(epoch_samples) if epoch_samples else NA,
                                  clock_sampling_semantics="per_GPU_host_frequency_epoch_not_region_GPU_interval")
            for row in gpu_launch:
                region_id = int(row["region_id"])
                region = regions[region_id]
                # Without GPU absolute starts, clock samples cannot be assigned to a
                # region execution interval. Epoch clock stats are descriptive only.
                region_rows.append(dict(plan_id=plan_id, replay_id=rid, region_id=region_id, gpu=gpu,
                                        requested_clock_mhz=region["clock"] or "inherit", classification=region["classification"],
                                        task_ids=";".join(map(str, region["tasks"])),
                                        task_symbols=";".join(symbols[task] for task in region["tasks"]),
                                        region_execution_ms=row["execution_ms"], achieved_region_clock_mhz=NA,
                                        clock_attribution="absolute_GPU_execution_interval_unavailable"))
        # Device is single-stream per GPU in this executor. Wait time overlaps
        # preceding GPU work and MUST NOT be added a second time.
        if len(gpus) == 1:
            required = sum(float(row["execution_ms"]) + float(row["peer_copy_ms"]) for row in launch) + transition_sum
            audit("single_gpu_serial_wall_lower_bound", "PASS" if required <= wall + max(0.2, wall * 0.02) else "FAIL",
                  f"region event sum + copy event sum + clock API={required:.6f}; wall={wall:.6f}; waits not double-counted", rid, gpus[0])
        if copies or int(replay["p2p_copy_count"]) == 0:
            timing = all(number(row.get("copy_ms")) is not None for row in copy)
            agree = (len(copy) == int(replay["p2p_copy_count"]) and sum(int(row["bytes"]) for row in copy) == int(replay["p2p_bytes"]))
            agree &= math.isclose(sum(float(row["copy_ms"]) for row in copy) if timing else -1,
                                  float(replay["p2p_ms_sum"]), rel_tol=1e-4, abs_tol=0.001)
            audit("per_copy_event_accounting", "PASS" if timing and agree else "FAIL", "Copy duration SUM; overlap union unavailable", rid)
        else:
            audit("per_copy_event_accounting", "NOT_AVAILABLE", "Legacy run has no per-copy event records", rid)
    energy = energy_statistics(read(directory / "energy_batches.csv"))
    audit("energy_batch_resolution", "PASS" if energy["energy_status"] == "RESOLVED_BATCH_COUNTER" else "NOT_AVAILABLE",
          "At least five complete positive per-GPU batches >=1s; unresolved batches never discarded")
    verification = directory.parent / "verification"
    verified = list(verification.glob("verification_*.txt"))
    audit("numerical_verification", "PASS" if verified and all(summary(path).get("status") == "PASS" for path in verified) else "NOT_AVAILABLE",
          "Independent verification-mode replay files")
    audit("clocks_reset", "PASS" if info.get("clocks_reset") == "true" else "FAIL", "Runtime controller reset result")
    audit("graph_exec_reuse", "PASS" if info.get("graph_exec_reused") == "true" else "NOT_AVAILABLE", "One materialization; repeated replay")
    predictions, predicted_bytes, predicted_time, predicted_energy = (dlrm_predictions(plan_id, info, symbols, assignment, regions, profile)
                                                                   if info.get("workload") == "DLRM" else ([], NA, NA, NA))
    actual_bytes = int(info.get("actual_peer_copy_bytes", 0))
    if info.get("workload") == "DLRM":
        audit("logical_byte_cut", "PASS" if predicted_bytes == actual_bytes else "FAIL", f"predicted={predicted_bytes}; actual={actual_bytes}")
    legacy_batches = [row for row in read(directory / "raw_runs.csv") if row.get("warmup") == "0"]
    wall = median([float(row["wall_ms"]) for row in measured]) if measured else median([float(row["makespan_ms"]) for row in legacy_batches])
    energy_value = energy["energy_mj_median"]
    application_clocks = {region["clock"] for region in regions.values() if region["application"]} - {0}
    policy_semantics = ("true_application_heterogeneity" if len(application_clocks) > 1 else
                        "uniform_mixed_operator_compromise" if any(region["classification"] == "frequency-compromise mixed application region" for region in regions.values()) else
                        "uniform_application_frequency")
    audit("raw_input_immutability", "PASS" if all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in input_hashes.items()) else "FAIL",
          "SHA256 before/after analysis; raw files never written")
    plan = dict(plan_id=plan_id, workload=info.get("workload"), measured_total_time_ms=wall,
                dvfs_policy_semantics=policy_semantics,
                time_source="per_replay_host_wall_median" if measured else "legacy_batch_mean_median_not_replay_timing",
                gpu_count=len({region["gpu"] for region in regions.values()}), region_count=len(regions),
                wall_ms_min=min((float(row["wall_ms"]) for row in measured), default=NA),
                wall_ms_max=max((float(row["wall_ms"]) for row in measured), default=NA), **energy,
                edp_mj_ms=wall * energy_value if wall != NA and energy_value != NA else NA,
                dvfs_transition_ms_median=median([float(row["dvfs_transition_ms"]) for row in measured]),
                dvfs_transition_count_median=median([int(row["dvfs_transition_count"]) for row in measured]),
                predicted_p2p_bytes=predicted_bytes, actual_p2p_bytes=actual_bytes,
                predicted_p2p_time_ms=predicted_time, predicted_p2p_energy_mj=predicted_energy,
                p2p_copy_ms_sum_median=median([float(row["p2p_ms_sum"]) for row in measured]) if copies or actual_bytes == 0 else NA,
                measured_communication_union_ms=NA, independent_compute_prediction_ms=NA,
                predicted_placement_winner=NA, additional_ordered_task_pairs=len(extra),
                additional_ordering=json.dumps(extra), measurement_status="FAIL" if any(row["status"] == "FAIL" for row in audits) else "PARTIAL" if any(row["status"] == "NOT_AVAILABLE" for row in audits) else "PASS")
    output.mkdir(parents=True, exist_ok=True)
    write(output / "raw_input_sha256.csv", [dict(path=str(path), sha256=digest) for path, digest in input_hashes.items()])
    write(output / "region_summary.csv", region_rows)
    if measured:
        make_figures(directory, output, measured[0], symbols, assignment, regions, edges, extra, launches, transitions, telemetry)
    return plan, per_gpu, epochs, transition_rows, audits, predictions


def make_figures(directory, output, replay, symbols, assignment, regions, edges, extra, launches, transitions, telemetry):
    rid = int(replay["replay_id"])
    start, end = int(replay["wall_start_ns"]), int(replay["wall_end_ns"])
    dot = ["digraph region_plan {", "rankdir=LR;", f'label="Additional ordered task pairs: {len(extra)}";']
    for region_id, region in regions.items():
        members = "\\n".join(symbols[task] for task in region["tasks"])
        dot += [f'subgraph cluster_{region_id} {{ label="R{region_id} GPU {region["gpu"]} request {region["clock"] or "inherit"} MHz\\n{region["classification"]}\\n{members}";']
        dot.extend(f't{task} [label="{task}: {symbols[task]}"];' for task in region["tasks"])
        dot.append("}")
    for source, destination in edges:
        cross = regions[assignment[source]]["gpu"] != regions[assignment[destination]]["gpu"]
        dot.append(f't{source} -> t{destination} [color={"red" if cross else "black"},label="{"cross-GPU logical data edge" if cross else "logical dependency"}"];')
    dot.append("}")
    (output / "region_plan.dot").write_text("\n".join(dot))
    (output / "logical_dag.dot").write_text((directory / "logical_dag.dot").read_text())
    if __import__("shutil").which("dot"):
        subprocess.run(["dot", "-Tsvg", str(output / "region_plan.dot"), "-o", str(output / "region_plan.svg")], check=True)
    selected = [row for row in launches if replay_key(row) == rid]
    changes = [row for row in transitions if replay_key(row) == rid]
    # Timestamp containment is mandatory even with an explicit sampler replay ID.
    samples = [row for row in telemetry if start <= int(row["time_ns"]) <= end and
               ("replay_id" not in row or int(row["replay_id"]) == rid)]
    gpus = sorted({region["gpu"] for region in regions.values()})
    height = 100 + 90 * len(gpus)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}">',
           '<style>text{font:11px monospace}</style>',
           f'<text x="10" y="20">Replay {rid}: enqueue-aligned schematic — NOT absolute GPU execution timestamps</text>',
           '<text x="10" y="38">Blue: event duration anchored at host enqueue; red: true host DVFS API interval; yellow: sampled achieved clock</text>']
    def xpos(ns):
        return 100 + 1050 * (int(ns) - start) / max(1, end - start)
    for index, gpu in enumerate(gpus):
        y = 65 + index * 90
        svg.append(f'<text x="10" y="{y}">GPU {gpu}</text>')
        for row in selected:
            if regions[int(row["region_id"])]["gpu"] != gpu:
                continue
            x = xpos(row["launched_at_ns"])
            width = max(1, 1050 * float(row["execution_ms"]) * 1e6 / (end - start))
            svg.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="13" fill="#4c78a8"><title>R{row["region_id"]}; CUDA-event {row["execution_ms"]} ms; host enqueue anchor only</title></rect>')
        for row in changes:
            if int(row["gpu"]) == gpu:
                svg.append(f'<rect x="{xpos(row["start_ns"]):.2f}" y="{y+20}" width="{max(1,xpos(row["end_ns"])-xpos(row["start_ns"])):.2f}" height="15" fill="#e45756"><title>R{row["region_id"]}: {row["old_mhz"] or "default"} to {row["new_mhz"]} MHz</title></rect>')
        for row in samples:
            if int(row["gpu"]) == gpu:
                svg.append(f'<circle cx="{xpos(row["time_ns"]):.2f}" cy="{y+50}" r="2" fill="#e6b800"><title>achieved {row["observed_sm_clock_mhz"]} MHz; power cap {row["power_cap_active"]}</title></circle>')
    svg.append('<text x="10" y="'+str(height-10)+'">P2P per-copy durations retained in CSV; union/absolute placement not measurable with current events.</text></svg>')
    (output / "region_timeline.svg").write_text("\n".join(svg))
    write(output / "selected_replay_telemetry.csv", samples)
    write(output / "selected_replay_p2p.csv", [row for row in read(directory / "p2p_copies.csv") if replay_key(row) == rid])


def compare(plans):
    groups = defaultdict(list)
    for plan in plans:
        key = plan["plan_id"].rsplit("_", 1)[0]
        # Both uniform_mid and uniform_high share the structural stem.
        for policy in ("uniform_mid", "uniform_high", "heterogeneous"):
            if plan["plan_id"].endswith(policy):
                key = plan["plan_id"][:-len(policy)]
        groups[key].append(plan)
    comparisons = []
    for key, candidates in groups.items():
        hetero = [row for row in candidates if row["plan_id"].endswith("heterogeneous") and
                  row.get("dvfs_policy_semantics") == "true_application_heterogeneity"]
        uniform = [row for row in candidates if "uniform_" in row["plan_id"] and row["measurement_status"] == "PASS"]
        for row in hetero:
            for metric in ("measured_total_time_ms", "energy_mj_median", "edp_mj_ms"):
                valid = [item for item in uniform if number(item[metric]) is not None]
                best = min(valid, key=lambda item: item[metric]) if valid else None
                comparisons.append(dict(structure_key=key, heterogeneous_plan=row["plan_id"], metric=metric,
                    best_uniform_plan=best["plan_id"] if best else NA,
                    benefit_percent=100*(1-row[metric]/best[metric]) if best and number(row[metric]) is not None and row["measurement_status"] == "PASS" else NA))
    return comparisons


def run(args):
    output = args.output.resolve()
    roots = [root.resolve() for root in args.results_root]
    if any(output == root or output.is_relative_to(root) or root.is_relative_to(output) for root in roots):
        raise ValueError("output must be disjoint from immutable raw results")
    output.mkdir(parents=True, exist_ok=False)
    profile = read(args.p2p_profile) if args.p2p_profile else []
    plans, per_gpu, epochs, transitions, audits, predictions = [], [], [], [], [], []
    for root in roots:
        for directory in sorted(root.glob("*/measurement")):
            if args.plan_id and directory.parent.name not in args.plan_id:
                continue
            if not (directory / "summary.txt").exists():
                continue
            plan, gpu, epoch, change, audit, prediction = analyze_plan(directory, output / "figures" / directory.parent.name, profile)
            plans.append(plan); per_gpu.extend(gpu); epochs.extend(epoch); transitions.extend(change); audits.extend(audit); predictions.extend(prediction)
    write(output / "plan_results.csv", plans)
    write(output / "replay_gpu_accounting.csv", per_gpu)
    write(output / "frequency_epochs.csv", epochs)
    write(output / "transitions.csv", transitions)
    write(output / "measurement_repair_v2_audit.csv", audits)
    write(output / "dlrm_communication_predictions.csv", predictions)
    write(output / "gnn_uniform_vs_heterogeneous.csv", compare(plans))
    distributions = []
    for plan in plans:
        values = [row["useful_over_transition"] for row in epochs if row["plan_id"] == plan["plan_id"] and number(row["useful_over_transition"]) is not None]
        distributions.append(dict(plan_id=plan["plan_id"], per_gpu_epoch_ratio_median=median(values),
                                  per_gpu_epoch_ratio_min=min(values, default=NA), per_gpu_epoch_ratio_max=max(values, default=NA), epochs=len(values)))
    write(output / "epoch_ratio_distribution.csv", distributions)
    gpu_stats = []
    for plan in plans:
        gpu_ids = {row["gpu"] for row in per_gpu if row["plan_id"] == plan["plan_id"]}
        for gpu in sorted(gpu_ids):
            rows = [row for row in per_gpu if row["plan_id"] == plan["plan_id"] and row["gpu"] == gpu]
            gpu_stats.append(dict(plan_id=plan["plan_id"], gpu=gpu, replays=len(rows),
                                 transition_ms_sum_per_replay_median=median([row["dvfs_transition_ms_sum"] for row in rows]),
                                 transition_count_per_replay_median=median([row["dvfs_transition_count"] for row in rows])))
    write(output / "plan_gpu_transition_statistics.csv", gpu_stats)
    failures = sum(row["status"] == "FAIL" for row in audits)
    unresolved = sum(row["status"] == "NOT_AVAILABLE" for row in audits)
    recommendation = "C. MORE INSTRUMENTATION REQUIRED" if failures or unresolved or not plans else "A. ACCOUNTING REPAIRED — FULL SWEEP CAN BE RERUN"
    lines = ["# GNN/DLRM Measurement Repair V2", "", "## Executive Summary", "",
             f"Analyzed {len(plans)} plans. Audit: {failures} FAIL; {unresolved} NOT_AVAILABLE. {recommendation}.", "",
             "DVFS amortisation remains unresolved unless matched, fully audited measured comparisons support it. No optimizer or independent placement prediction is implemented.", "",
             "## Scientific semantics", "",
             "Transitions are joined by executor replay ID and checked against that replay's host wall interval. Per-GPU transition statistics precede plan aggregation; no division by energy batch count.", "",
             "Each frequency epoch reports application-only CUDA-event work on one GPU. The denominator is the incoming application clock API duration, excluding waiting (which overlaps previous work). Initial epochs have no denominator. The ratio is useful event-work per attributable transition cost, not a makespan or overlap-aware amortisation prediction. Multi-GPU epoch distributions retain individual GPU rows. Mixed validation/application graphs cannot be decomposed and report n.a.", "",
             "Energy uses at least five independent batches, each >=1s, with raw per-GPU counter endpoints and actual replay count. Any unresolved batch makes aggregate energy and EDP n.a.; zero samples are not removed. Replay wall timing excludes inter-replay diagnostic collection; the whole-GPU energy window includes host/control and diagnostic gaps. These measurement semantics are not interchangeable.", "",
             "Single-GPU accounting checks event work + copy durations + clock API duration against wall time, without adding synchronization wait time twice. The executor uses one stream per GPU. Multi-GPU event sums are not wall time.", "",
             "DLRM byte cuts derive from the validated fixed FP32 fixture shapes. Directional communication lookup/interpolation is MODELED; copy CUDA-event durations and wall time are MEASURED. Copy sums are not communication critical-path/union time. Event handles have no common absolute origin; object IDs are not retained by the copy recorder. Therefore object-level measured time, communication union, compute decomposition and predicted placement winner remain n.a.", "",
             "Timelines use one non-warmup replay only and are explicitly enqueue-aligned schematics. Region achieved-clock attribution is n.a. without GPU absolute intervals; requested clocks and sampled achieved clock/throttle states remain separate. Added region-barrier ordering is computed by quotient reachability minus logical-task reachability.", "",
             "## Plan results", "", "| Plan | Wall ms | Energy mJ | Transition ms | Predicted / actual P2P bytes | Audit |", "|---|---:|---:|---:|---:|---|"]
    for row in plans:
        lines.append(f'| {row["plan_id"]} | {row["measured_total_time_ms"]} | {row["energy_mj_median"]} | {row["dvfs_transition_ms_median"]} | {row["predicted_p2p_bytes"]} / {row["actual_p2p_bytes"]} | {row["measurement_status"]} |')
    lines += ["", "No latency-constrained or predicted placement winner is claimed by this repair report. Detailed per-replay audit, per-GPU epochs, matched comparisons, figures and raw-input provenance accompany this report.",
              "", "## Issue / root cause / fix / evidence", "",
              "| Issue | Root cause | Fix | Validation evidence | Status |", "|---|---|---|---|---|"]
    checks = [("A: DVFS accounting", "Replays summed then divided by batch", "Replay/GPU joins then medians", "same_replay_containment_and_counts"),
              ("B: epoch metric", "Global GPU sums and count proxy", "Per-GPU incoming-API denominator; application-only event work", "single_gpu_serial_wall_lower_bound"),
              ("C: validation clocks", "Validation tail requests HIGH", "Absent target clock; runtime validation-region guard", "validation_only_transition"),
              ("D: energy", "Zero counters; positive-only bias", "Independent >=1s complete DAG batches; unresolved means n.a.", "energy_batch_resolution"),
              ("E: P2P timing", "No replay-level copy events", "Per-copy duration before replay re-records events; sum != union", "per_copy_event_accounting"),
              ("F: placement prediction", "Measured total reused as compute", "No independent prediction or communication subtraction", None),
              ("G: visualization", "Mixed replay anchors and false barrier claim", "One replay schematic; reachability-derived barrier analysis", None),
              ("H: claims", "Legacy rows automatically PASS", "Explicit unavailable/failure states; no unsupported winners", None)]
    for issue, cause, fix, check in checks:
        evidence = [row for row in audits if row["check"] == check] if check else []
        status = ("FAIL" if any(row["status"] == "FAIL" for row in evidence) else
                  "UNRESOLVED" if not evidence or any(row["status"] == "NOT_AVAILABLE" for row in evidence) else "PASS") if check else "IMPLEMENTED (see semantics above)"
        lines.append(f"| {issue} | {cause} | {fix} | {check or 'No quantitative unsupported claims'} | {status} |")
    sources = ["cudax/include/cuda/experimental/__stf/graph/planned_graph_ctx.cuh", "research_spikes/gnn_dlrm_full_dag/src/planned_mixed_dags.cu",
               *["research_spikes/gnn_dlrm_full_dag/scripts/" + name for name in
                 ("generate_crossover_plans.py", "analyze_repaired.py", "plot_repaired.py", "write_repaired_report.py", "collect_and_analyze_repaired.sh",
                  "measurement_repair_v2.py", "generate_compact_v2.py", "test_measurement_repair_v2.py", "uranus_measurement_repair_v2.sbatch")]]
    lines += ["", "## Exact source files changed/added", "", *["- `" + source + "`" for source in sources],
              "", "No raw inputs are rewritten; existing Git/worktree changes were preserved. No commit, push, optimizer, broad sweep or learned/model-fitting phase was started.",
              "", "## Reproduce", "", "```bash", "python3 -B scripts/analyze_repaired.py " + " ".join("--results-root " + str(root) for root in roots) + " --output NEW_DISJOINT_DIRECTORY" + (" --p2p-profile " + str(args.p2p_profile) if args.p2p_profile else "") + "".join(" --plan-id " + name for name in args.plan_id or []), "```", "", "## Recommendation", "", recommendation]
    (output / "GNN_DLRM_MEASUREMENT_REPAIR_V2_REPORT.md").write_text("\n".join(lines) + "\n")
    write(output / "provenance.csv", [dict(results_root=str(root), analyzer="measurement_repair_v2.py",
                                           analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                           plan_id_filter=json.dumps(args.plan_id or []), p2p_profile=str(args.p2p_profile or ""),
                                           p2p_profile_sha256=hashlib.sha256(args.p2p_profile.read_bytes()).hexdigest() if args.p2p_profile else NA) for root in roots])
    print(f"plans={len(plans)} failures={failures} unresolved={unresolved}; {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--p2p-profile", type=Path)
    parser.add_argument("--plan-id", action="append", help="Analyze only selected existing plans (never rerun them)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
