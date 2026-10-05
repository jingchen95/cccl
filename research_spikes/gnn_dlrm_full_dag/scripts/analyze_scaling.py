#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Aggregate scaled GNN/DLRM replay artifacts and emit graph/timeline views."""

from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


def rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def parse_summary(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    if not path.exists():
        return result
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def floats(values: list[str]) -> list[float]:
    return [float(value) for value in values if value not in {"", "NA", "nan"}]


def replay_batch_factor(result_dir: Path) -> float:
    measured = [
        int(row["batch_repetitions"])
        for row in rows(result_dir / "raw_runs.csv")
        if row.get("warmup", "0") in {"0", "False", "false"}
    ]
    return float(statistics.median(measured)) if measured else 1.0


def steady_transitions(result_dir: Path) -> list[dict[str, str]]:
    summary = parse_summary(result_dir / "summary.txt")
    warmups = int(summary.get("warmup_iterations", 0))
    return [row for row in rows(result_dir / "dvfs_transitions.csv") if int(row.get("iteration", 0)) >= warmups]


def operator(symbol: str) -> str:
    if symbol.startswith("GNN_SPMM"):
        return "SpMM"
    if symbol.startswith("GNN_GEMM"):
        return "GEMM"
    if symbol.startswith("GNN_OUTPUT"):
        return "OUTPUT"
    if symbol.startswith("DLRM_EMBEDDING"):
        return "EMBEDDING"
    if "BOTTOM_GEMM" in symbol:
        return "BOTTOM_GEMM"
    if "TOP_GEMM" in symbol:
        return "TOP_GEMM"
    if "INTERACTION" in symbol:
        return "INTERACTION"
    if "READOUT" in symbol:
        return "READOUT"
    return symbol


def task_symbols(result_dir: Path) -> dict[int, str]:
    return {int(row["task_id"]): row["symbol"] for row in rows(result_dir / "logical_tasks.csv")}


def edge_rows(result_dir: Path) -> list[tuple[int, int]]:
    return [(int(row["from_task"]), int(row["to_task"])) for row in rows(result_dir / "logical_edges.csv")]


def task_regions(result_dir: Path) -> dict[int, int]:
    return {int(row["task_id"]): int(row["region_id"]) for row in rows(result_dir / "task_regions.csv")}


def region_properties(result_dir: Path) -> dict[int, tuple[int, int]]:
    result: dict[int, tuple[int, int]] = {}
    for row in rows(result_dir / "region_placements.csv"):
        match = re.search(r"device\(([-0-9]+)\)", row["exec_place"])
        result[int(row["region_id"])] = (int(match.group(1)) if match else -1, int(row["target_core_clock_mhz"] or 0))
    return result


def gnn_edge_bytes(src_symbol: str, dst_symbol: str, manifest: dict[str, str]) -> int:
    rows_per_partition = int(manifest.get("rows_per_partition", 0))
    spmm_width = int(manifest.get("spmm_feature_width", 0))
    gemm_width = int(manifest.get("gemm_output_width", 0))
    if "GNN_SPMM" in src_symbol and "GNN_GEMM" in dst_symbol:
        return rows_per_partition * spmm_width * 4
    if "GNN_GEMM" in src_symbol and "GNN_OUTPUT" in dst_symbol:
        return rows_per_partition * gemm_width * 4
    if "GNN_OUTPUT" in src_symbol and "GNN_READOUT" in dst_symbol:
        return 4
    return 0


def emit_logical_dag_dot(result_dir: Path, workload: str, manifest: dict[str, str]) -> None:
    symbols = task_symbols(result_dir)
    lines = ["digraph logical_dag {", "  rankdir=LR;"]
    for task, symbol in sorted(symbols.items()):
        kind = operator(symbol)
        if workload == "gnn":
            dims = f"rows={manifest.get('rows_per_partition', '')},features={manifest.get('spmm_feature_width', '')}->{manifest.get('gemm_output_width', '')}"
        else:
            dims = "batch=131072"
        label = f"{task}: {symbol}\\n{kind}\\n{dims}".replace('"', '\\"')
        lines.append(f'  t{task} [label="{label}"];')
    for src, dst in edge_rows(result_dir):
        lines.append(f"  t{src} -> t{dst};")
    lines.append("}")
    (result_dir / "logical_dag.dot").write_text("\n".join(lines) + "\n")


def dlrm_objects() -> list[tuple[str, int, str, str]]:
    """Object ID, bytes, producer task symbol, consumer task symbol."""
    batch = 131072
    dense_in = 512
    bottom = 512
    embed_width = 128
    top = 256
    table_rows = 1048576
    return [
        ("dense_input", batch * dense_in * 4, "EXTERNAL", "DLRM_BOTTOM_GEMM"),
        ("bottom_weights", dense_in * bottom * 4, "EXTERNAL", "DLRM_BOTTOM_GEMM"),
        ("bottom_output", batch * bottom * 4, "DLRM_BOTTOM_GEMM", "DLRM_INTERACTION"),
        ("embedding_table", table_rows * embed_width * 4, "EXTERNAL", "DLRM_EMBEDDING_B0..B3"),
        ("embedding_output_b0", batch * embed_width * 4, "DLRM_EMBEDDING_B0", "DLRM_INTERACTION"),
        ("embedding_output_b1", batch * embed_width * 4, "DLRM_EMBEDDING_B1", "DLRM_INTERACTION"),
        ("embedding_output_b2", batch * embed_width * 4, "DLRM_EMBEDDING_B2", "DLRM_INTERACTION"),
        ("embedding_output_b3", batch * embed_width * 4, "DLRM_EMBEDDING_B3", "DLRM_INTERACTION"),
        ("top_weights", bottom * top * 4, "EXTERNAL", "DLRM_TOP_GEMM"),
        ("interaction_output", batch * bottom * 4, "DLRM_INTERACTION", "DLRM_TOP_GEMM"),
        ("top_output", batch * top * 4, "DLRM_TOP_GEMM", "DLRM_OUTPUT"),
    ]


def dlrm_transfer_rows(result_dir: Path, manifest: dict[str, str]) -> list[dict[str, object]]:
    symbols = task_symbols(result_dir)
    assignments = task_regions(result_dir)
    properties = region_properties(result_dir)
    result: list[dict[str, object]] = []
    for object_id, size, producer, consumers in dlrm_objects():
        if ".." in consumers:
            prefix, suffix = consumers.split("..", 1)
            match = re.match(r"(.*B)([0-9])", prefix)
            end = re.match(r"B([0-9]+)$", suffix)
            consumer_symbols = [f"{match.group(1)}{index}" for index in range(int(match.group(2)), int(end.group(1)) + 1)] if match and end else [consumers]
        else:
            consumer_symbols = [consumers]
        producer_region = next((region for task, region in assignments.items() if symbols.get(task) == producer), None)
        if producer_region is None or producer == "EXTERNAL":
            continue
        src_gpu = properties.get(producer_region, (-1, 0))[0]
        for consumer in consumer_symbols:
            consumer_region = next((region for task, region in assignments.items() if symbols.get(task) == consumer), None)
            if consumer_region is None:
                continue
            dst_gpu = properties.get(consumer_region, (-1, 0))[0]
            result.append(
                {
                    "workload": "dlrm",
                    "plan_id": manifest["plan_id"],
                    "object_id": object_id,
                    "shape_bytes": size,
                    "producer_task": producer,
                    "consumer_task": consumer,
                    "producer_gpu": src_gpu,
                    "consumer_gpu": dst_gpu,
                    "predicted_p2p_bytes": size if src_gpu != dst_gpu else 0,
                    "requires_cross_gpu_transfer": src_gpu != dst_gpu,
                }
            )
    return result


def emit_region_plan_dot(result_dir: Path, workload: str, manifest: dict[str, str]) -> tuple[int, int]:
    symbols = task_symbols(result_dir)
    assignments = task_regions(result_dir)
    properties = region_properties(result_dir)
    edges = edge_rows(result_dir)
    predicted_in: defaultdict[int, int] = defaultdict(int)
    predicted_out: defaultdict[int, int] = defaultdict(int)
    cross_edges: list[tuple[int, int, int]] = []
    for src, dst in edges:
        src_region = assignments.get(src, -1)
        dst_region = assignments.get(dst, -1)
        src_gpu = properties.get(src_region, (-1, 0))[0]
        dst_gpu = properties.get(dst_region, (-1, 0))[0]
        if workload == "gnn":
            size = gnn_edge_bytes(symbols.get(src, ""), symbols.get(dst, ""), manifest)
        else:
            size = 0
            for transfer in dlrm_transfer_rows(result_dir, manifest):
                if transfer["producer_task"] == symbols.get(src, "") and transfer["consumer_task"] == symbols.get(dst, ""):
                    size += int(transfer["predicted_p2p_bytes"])
        if src_region != dst_region and src_gpu != dst_gpu and size:
            predicted_out[src_region] += size
            predicted_in[dst_region] += size
            cross_edges.append((src, dst, size))
    dot: list[str] = ["digraph region_plan {", "  rankdir=LR;", "  compound=true;"]
    region_tasks: defaultdict[int, list[int]] = defaultdict(list)
    for task, region in assignments.items():
        region_tasks[region].append(task)
    for region in sorted(region_tasks):
        gpu, clock = properties.get(region, (-1, 0))
        labels = [symbols.get(task, f"task{task}") for task in region_tasks[region]]
        dot.append(f'  subgraph cluster_r{region} {{ label="Region R{region}\\nGPU {gpu}\\nRequest {clock} MHz\\nTasks: {", ".join(labels)}\\nin={predicted_in[region]} B out={predicted_out[region]} B";')
        for task in region_tasks[region]:
            symbol = symbols.get(task, f"task{task}").replace('"', '\\"')
            dot.append(f'    t{task} [label="{task}: {symbol} ({operator(symbol)})"];')
        dot.append("  }")
    for src, dst in edges:
        src_region = assignments.get(src, -1)
        dst_region = assignments.get(dst, -1)
        src_gpu = properties.get(src_region, (-1, 0))[0]
        dst_gpu = properties.get(dst_region, (-1, 0))[0]
        attrs = []
        if src_region != dst_region:
            attrs.append("color=red")
        if src_gpu != dst_gpu and src_gpu >= 0 and dst_gpu >= 0:
            attrs.append('label="P2P"')
            attrs.append("penwidth=2")
        dot.append(f"  t{src} -> t{dst} [{', '.join(attrs)}];")
    dot.append("}")
    (result_dir / "region_plan.dot").write_text("\n".join(dot) + "\n")
    return sum(predicted_in.values()), len(cross_edges)


def emit_timeline(result_dir: Path, workload: str, plan_id: str) -> None:
    launches = rows(result_dir / "region_launches.csv")
    transitions = steady_transitions(result_dir)
    transition_factor = replay_batch_factor(result_dir)
    telemetry = rows(result_dir / "gpu_telemetry.csv")
    properties = region_properties(result_dir)
    if not launches:
        return
    base = min(int(row["launched_at_ns"]) for row in launches)
    end = max(
        int(row["launched_at_ns"]) + int(float(row.get("execution_ms", 0.0)) * 1e6)
        for row in launches
    )
    for row in transitions:
        end = max(end, int(row["end_ns"]))
    span = max(1, end - base)
    width, height = 1100, max(180, 80 + 40 * len({int(row["gpu"]) for row in telemetry or [{"gpu": "0"}]}))
    gpu_ids = sorted({int(row["gpu"]) for row in telemetry}) if telemetry else [0]
    y = {gpu: 60 + index * 40 for index, gpu in enumerate(gpu_ids)}
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           f'<text x="10" y="20" font-size="16">{workload} {plan_id} measured timeline</text>',
           '<style>text{font-family:monospace;font-size:11px}.region{fill:#4c78a8}.transition{fill:#e45756}.transfer{fill:#59a14f}.axis{stroke:#777}</style>']
    for gpu in gpu_ids:
        svg.append(f'<text x="10" y="{y[gpu] + 12}">GPU {gpu}</text><line class="axis" x1="70" y1="{y[gpu] + 8}" x2="1080" y2="{y[gpu] + 8}"/>')
    for row in launches:
        gpu = properties.get(int(row["region_id"]), (-1, 0))[0]
        region = int(row["region_id"])
        if gpu not in y:
            continue
        start = int(row["launched_at_ns"])
        duration_ns = max(1.0, float(row.get("execution_ms", 0.0)) * 1e6)
        x = 70 + 1010 * (start - base) / span
        w = max(2.0, 1010 * duration_ns / span)
        svg.append(f'<rect class="region" x="{x:.2f}" y="{y[gpu]}" width="{w:.2f}" height="16"><title>R{region} {float(row.get("execution_ms", 0.0)):.3f} ms</title></rect>')
        svg.append(f'<text x="{x:.2f}" y="{y[gpu] - 3}">R{region}</text>')
    for row in transitions:
        gpu = int(row["gpu"])
        if gpu not in y:
            continue
        start, stop = int(row["start_ns"]), int(row["end_ns"])
        x = 70 + 1010 * (start - base) / span
        w = max(2.0, 1010 * (stop - start) / span)
        svg.append(f'<rect class="transition" x="{x:.2f}" y="{y[gpu] + 20}" width="{w:.2f}" height="10"><title>DVFS {row.get("old_mhz", "")} -&gt; {row["new_mhz"]}</title></rect>')
    for row in telemetry:
        gpu = int(row["gpu"])
        if gpu not in y:
            continue
        x = 70 + 1010 * (int(row["time_ns"]) - base) / span
        svg.append(f'<circle cx="{x:.2f}" cy="{y[gpu] - 8}" r="1.5" fill="#f2cf5b"><title>clock {row["observed_sm_clock_mhz"]} MHz</title></circle>')
    svg.append("</svg>")
    (result_dir / "region_timeline.svg").write_text("\n".join(svg))


def emit_region_summary(result_dir: Path, workload: str, manifest: dict[str, str]) -> tuple[int, float, float, int]:
    summary = parse_summary(result_dir / "summary.txt")
    properties = region_properties(result_dir)
    symbols = task_symbols(result_dir)
    assignments = task_regions(result_dir)
    launches = rows(result_dir / "region_launches.csv")
    telemetry = rows(result_dir / "gpu_telemetry.csv")
    handles = rows(result_dir / "region_handles.csv")
    transition_factor = replay_batch_factor(result_dir)
    emit_logical_dag_dot(result_dir, workload, manifest)
    predicted_total, cross_edges = emit_region_plan_dot(result_dir, workload, manifest)
    handle_map = {int(row["region_id"]): row for row in handles}
    by_region_tasks: defaultdict[int, list[int]] = defaultdict(list)
    for task, region in assignments.items():
        by_region_tasks[region].append(task)
    out: list[dict[str, object]] = []
    for region, task_ids in sorted(by_region_tasks.items()):
        gpu, clock = properties.get(region, (-1, 0))
        execution = [float(row.get("execution_ms", 0.0)) for row in launches if int(row["region_id"]) == region]
        samples = [row for row in telemetry if int(row["gpu"]) == gpu and not int(row["warmup"])]
        clocks = [float(row["observed_sm_clock_mhz"]) for row in samples]
        caps = [int(row.get("power_cap_active", "0")) for row in samples]
        handle = handle_map.get(region, {})
        out.append(
            {
                "workload": workload,
                "plan_id": manifest["plan_id"],
                "region_id": region,
                "gpu": gpu,
                "requested_clock_mhz": clock,
                "achieved_clock_median_mhz": statistics.median(clocks) if clocks else "",
                "achieved_clock_min_mhz": min(clocks) if clocks else "",
                "achieved_clock_max_mhz": max(clocks) if clocks else "",
                "power_cap_active_fraction": sum(caps) / len(caps) if caps else "",
                "task_count": len(task_ids),
                "task_ids": ";".join(map(str, sorted(task_ids))),
                "task_symbols": ";".join(symbols[task] for task in sorted(task_ids)),
                "operator_types": ";".join(sorted({operator(symbols[task]) for task in task_ids})),
                "region_execution_ms": statistics.median(execution) if execution else "",
                "incoming_p2p_bytes_predicted": 0,
                "outgoing_p2p_bytes_predicted": 0,
                "incoming_p2p_bytes_actual": handle.get("peer_copy_bytes", "0"),
                "outgoing_p2p_bytes_actual": 0,
                "dvfs_transition_before_ms": 0,
                "dvfs_transition_after_ms": 0,
            }
        )
    # Set predicted boundaries from the DOT derivation without parsing text.
    predicted_in_by_region: defaultdict[int, int] = defaultdict(int)
    predicted_out_by_region: defaultdict[int, int] = defaultdict(int)
    for src, dst in edge_rows(result_dir):
        src_region, dst_region = assignments[src], assignments[dst]
        src_gpu, dst_gpu = properties[src_region][0], properties[dst_region][0]
        if workload == "gnn":
            size = gnn_edge_bytes(symbols[src], symbols[dst], manifest)
        else:
            size = sum(
                int(transfer["predicted_p2p_bytes"])
                for transfer in dlrm_transfer_rows(result_dir, manifest)
                if transfer["producer_task"] == symbols[src] and transfer["consumer_task"] == symbols[dst]
            )
        if src_region != dst_region and src_gpu != dst_gpu and size:
            predicted_out_by_region[src_region] += size
            predicted_in_by_region[dst_region] += size
    transitions = steady_transitions(result_dir)
    for row in out:
        region = int(row["region_id"])
        row["incoming_p2p_bytes_predicted"] = predicted_in_by_region[region]
        row["outgoing_p2p_bytes_predicted"] = predicted_out_by_region[region]
        before = [float(t["end_ns"]) - float(t["start_ns"]) for t in transitions if int(t["region_id"]) == region]
        row["dvfs_transition_before_ms"] = sum(before) / 1e6 / transition_factor
    with (result_dir / "region_summary.csv").open("w", newline="") as output:
        fieldnames = list(out[0].keys()) if out else ["workload"]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out)
    raw = rows(result_dir / "raw_runs.csv")
    measured = [row for row in raw if row.get("warmup", "0") in {"0", "False", "false"}]
    times = floats([row["makespan_ms"] for row in measured])
    energies = floats([row["total_gpu_energy_mj"] for row in measured])
    with (result_dir / "plan_summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "workload",
                "plan_id",
                "region_count",
                "gpu_count",
                "makespan_ms_median",
                "energy_mj_median",
                "edp_mj_ms",
                "predicted_p2p_bytes",
                "actual_p2p_bytes",
                "dvfs_transition_count",
                "dvfs_transition_ms",
                "graph_exec_reused",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "workload": workload,
                "plan_id": manifest["plan_id"],
                "region_count": len(properties),
                "gpu_count": len({gpu for gpu, _ in properties.values()}),
                "makespan_ms_median": statistics.median(times) if times else "",
                "energy_mj_median": statistics.median(energies) if energies else "",
                "edp_mj_ms": statistics.median(times) * statistics.median(energies) if times and energies else "",
                "predicted_p2p_bytes": predicted_total,
                "actual_p2p_bytes": summary.get("actual_peer_copy_bytes", ""),
                "dvfs_transition_count": len(transitions) / transition_factor,
                "dvfs_transition_ms": sum((int(row["end_ns"]) - int(row["start_ns"])) / 1e6 for row in transitions) / transition_factor,
                "graph_exec_reused": summary.get("graph_exec_reused", ""),
            }
        )
    emit_timeline(result_dir, workload, manifest["plan_id"])
    return predicted_total, float(summary.get("materialization_ms", 0.0)), float(summary.get("actual_peer_copy_bytes", 0.0)), cross_edges


def aggregate(root: Path, manifest_path: Path, output_dir: Path) -> None:
    manifest_rows = rows(manifest_path)
    gnn_results: list[dict[str, object]] = []
    gnn_regions: list[dict[str, object]] = []
    crossover: list[dict[str, object]] = []
    family: list[dict[str, object]] = []
    for manifest in manifest_rows:
        plan_id = manifest["plan_id"]
        measurement = root / plan_id / "measurement"
        if not (measurement / "summary.txt").exists():
            continue
        raw_destination = output_dir / "raw_telemetry" / "gnn" / plan_id
        raw_destination.mkdir(parents=True, exist_ok=True)
        for name in ("raw_runs.csv", "gpu_telemetry.csv", "region_launches.csv", "dvfs_transitions.csv", "region_handles.csv"):
            if (measurement / name).exists():
                shutil.copy2(measurement / name, raw_destination / name)
        raw = rows(measurement / "raw_runs.csv")
        measured = [row for row in raw if row.get("warmup", "0") in {"0", "False", "false"}]
        times = floats([row["makespan_ms"] for row in measured])
        energy = floats([row["total_gpu_energy_mj"] for row in measured])
        transitions = steady_transitions(measurement)
        transition_factor = replay_batch_factor(measurement)
        transition_ms = sum((int(row["end_ns"]) - int(row["start_ns"])) / 1e6 for row in transitions)
        predicted, materialization, actual_p2p, cross_edges = emit_region_summary(measurement, manifest["workload"], manifest)
        record = {
            **manifest,
            "makespan_ms_median": statistics.median(times) if times else "",
            "makespan_ms_min": min(times) if times else "",
            "energy_mj_median": statistics.median(energy) if energy else "",
            "edp_mj_ms": statistics.median(times) * statistics.median(energy) if times and energy else "",
            "dvfs_transition_count": len(transitions) / transition_factor,
            "dvfs_transition_ms": transition_ms / transition_factor,
            "predicted_p2p_bytes": predicted,
            "actual_p2p_bytes": actual_p2p,
            "p2p_prediction_error_bytes": float(actual_p2p) - predicted,
            "cross_gpu_edge_count": cross_edges,
            "materialization_ms": materialization,
            "status": parse_summary(measurement / "summary.txt").get("status", ""),
        }
        gnn_results.append(record)
        region_rows = rows(measurement / "region_summary.csv")
        gnn_regions.extend(region_rows)
        useful_values = [
            float(row["region_execution_ms"])
            for row in region_rows
            if row.get("region_execution_ms", "") not in {"", "0", "0.0"}
            and row.get("operator_types", "") != "READOUT"
        ]
        useful = statistics.median(useful_values) if useful_values else (statistics.median(times) if times else 0.0)
        crossover.append(
            {
                "workload": manifest["workload"],
                "plan_id": plan_id,
                "partition_count": manifest.get("partition_count", ""),
                "region_duration_ms": useful,
                "plan_makespan_ms": statistics.median(times) if times else "",
                "transition_duration_ms": transition_ms / transition_factor,
                "transition_over_useful": (transition_ms / transition_factor) / useful if useful else "",
                "energy_mj": statistics.median(energy) if energy else "",
                "edp": statistics.median(times) * statistics.median(energy) if times and energy else "",
            }
        )
        family.append(
            {
                "workload": manifest["workload"],
                "partition_count": manifest.get("partition_count", ""),
                "scale": manifest.get("scale", ""),
                "plan_family": manifest.get("structure", ""),
                "gpu_count": manifest.get("gpu_count", ""),
                "frequency_policy": manifest.get("frequency_policy", ""),
                "region_count": manifest.get("region_count", ""),
                "makespan_ms": statistics.median(times) if times else "",
                "energy_mj": statistics.median(energy) if energy else "",
                "edp": statistics.median(times) * statistics.median(energy) if times and energy else "",
                "dvfs_transition_count": len(transitions) / transition_factor,
                "dvfs_transition_ms": transition_ms / transition_factor,
                "p2p_bytes": actual_p2p,
            }
        )
        representative = manifest.get("partition_count") == "8" and manifest.get("structure") == "stage_wave" and manifest.get("gpu_count") == "2" and manifest.get("frequency_policy") == "heterogeneous" and manifest.get("partitions_per_region_wave") == "2"
        if representative:
            representative_dir = output_dir / "figures" / "representative_gnn_8p"
            representative_dir.mkdir(parents=True, exist_ok=True)
            for name in ("logical_dag.dot", "region_plan.dot", "region_timeline.svg", "region_summary.csv"):
                if (measurement / name).exists():
                    shutil.copy2(measurement / name, representative_dir / name)
            try:
                subprocess.run(["dot", "-Tsvg", str(representative_dir / "region_plan.dot"), "-o", str(representative_dir / "region_plan.svg")], check=True)
            except (FileNotFoundError, subprocess.CalledProcessError):
                pass
    def write(path: Path, records: list[dict[str, object]]) -> None:
        if not records:
            return
        with path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
    write(output_dir / "gnn_scaling_results.csv", gnn_results)
    write(output_dir / "gnn_region_results.csv", gnn_regions)
    write(output_dir / "gnn_dvfs_crossover.csv", crossover)
    write(output_dir / "plan_family_summary.csv", family)


def aggregate_dlrm(root: Path, manifest_path: Path, output_dir: Path) -> None:
    manifest_rows = rows(manifest_path)
    plans: list[dict[str, object]] = []
    regions: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    objects: list[dict[str, object]] = []
    family: list[dict[str, object]] = rows(output_dir / "plan_family_summary.csv")
    for manifest in manifest_rows:
        measurement = root / manifest["plan_id"] / "measurement"
        if not (measurement / "summary.txt").exists():
            continue
        raw_destination = output_dir / "raw_telemetry" / "dlrm" / manifest["plan_id"]
        raw_destination.mkdir(parents=True, exist_ok=True)
        for name in ("raw_runs.csv", "gpu_telemetry.csv", "region_launches.csv", "dvfs_transitions.csv", "region_handles.csv"):
            if (measurement / name).exists():
                shutil.copy2(measurement / name, raw_destination / name)
        raw = rows(measurement / "raw_runs.csv")
        measured = [row for row in raw if row.get("warmup", "0") in {"0", "False", "false"}]
        times = floats([row["makespan_ms"] for row in measured])
        energy = floats([row["total_gpu_energy_mj"] for row in measured])
        transitions = steady_transitions(measurement)
        transition_factor = replay_batch_factor(measurement)
        transfer = dlrm_transfer_rows(measurement, manifest)
        summary = parse_summary(measurement / "summary.txt")
        actual = float(summary.get("actual_peer_copy_bytes", 0.0))
        predicted = sum(int(row["predicted_p2p_bytes"]) for row in transfer)
        plans.append(
            {
                **manifest,
                "makespan_ms_median": statistics.median(times) if times else "",
                "energy_mj_median": statistics.median(energy) if energy else "",
                "edp_mj_ms": statistics.median(times) * statistics.median(energy) if times and energy else "",
                "dvfs_transition_count": len(transitions) / transition_factor,
                "dvfs_transition_ms": sum((int(row["end_ns"]) - int(row["start_ns"])) / 1e6 for row in transitions) / transition_factor,
                "predicted_p2p_bytes": predicted,
                "actual_p2p_bytes": actual,
                "p2p_prediction_error_bytes": actual - predicted,
                "graph_exec_reused": summary.get("graph_exec_reused", ""),
            }
        )
        family.append(
            {
                "workload": "dlrm",
                "partition_count": "",
                "scale": "",
                "plan_family": manifest.get("structure", ""),
                "gpu_count": manifest.get("gpu_count", ""),
                "frequency_policy": manifest.get("frequency_policy", ""),
                "region_count": manifest.get("region_count", ""),
                "makespan_ms": statistics.median(times) if times else "",
                "energy_mj": statistics.median(energy) if energy else "",
                "edp": statistics.median(times) * statistics.median(energy) if times and energy else "",
                "dvfs_transition_count": len(transitions) / transition_factor,
                "dvfs_transition_ms": sum((int(row["end_ns"]) - int(row["start_ns"])) / 1e6 for row in transitions) / transition_factor,
                "p2p_bytes": actual,
            }
        )
        for row in transfer:
            row["actual_plan_p2p_bytes"] = actual
            row["prediction_error_bytes"] = actual - predicted
        predictions.extend(transfer)
        object_rows = []
        for object_id, size, producer, consumers in dlrm_objects():
            object_rows.append(
                {
                    "workload": "dlrm",
                    "plan_id": manifest["plan_id"],
                    "object_id": object_id,
                    "shape_bytes": size,
                    "producer_task": producer,
                    "consumer_tasks": consumers,
                    "element_type": "float32",
                }
            )
        objects.extend(object_rows)
        emit_region_summary(measurement, "dlrm", manifest)
        regions.extend(rows(measurement / "region_summary.csv"))
        representative = manifest["plan_id"] == "dlrm_task_level_g4_heterogeneous"
        if representative:
            representative_dir = output_dir / "figures" / "representative_dlrm"
            representative_dir.mkdir(parents=True, exist_ok=True)
            for name in ("logical_dag.dot", "region_plan.dot", "region_timeline.svg", "region_summary.csv"):
                if (measurement / name).exists():
                    shutil.copy2(measurement / name, representative_dir / name)
            try:
                subprocess.run(["dot", "-Tsvg", str(representative_dir / "region_plan.dot"), "-o", str(representative_dir / "region_plan.svg")], check=True)
            except (FileNotFoundError, subprocess.CalledProcessError):
                pass
    def write(path: Path, records: list[dict[str, object]]) -> None:
        if not records:
            return
        with path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
    write(output_dir / "dlrm_plan_results.csv", plans)
    write(output_dir / "dlrm_region_results.csv", regions)
    write(output_dir / "dlrm_communication_predictions.csv", predictions)
    write(output_dir / "dlrm_data_objects.csv", objects)
    write(output_dir / "plan_family_summary.csv", family)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--dlrm-results-root", type=Path)
    args = parser.parse_args()
    aggregate(args.results_root, args.study_dir / "plans_scaling" / "scaling_plan_manifest.csv", args.study_dir)
    if args.dlrm_results_root:
        aggregate_dlrm(args.dlrm_results_root, args.study_dir / "plans_scaling" / "dlrm_plan_manifest.csv", args.study_dir)


if __name__ == "__main__":
    main()
