#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Reproduce focused break-even/P2P analysis; inputs are hashed, never edited."""
import argparse
import csv
import hashlib
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gnn_dlrm_full_dag/scripts"))
import measurement_repair_v2 as repair

NA = "n.a."
read = repair.read
write = repair.write


def med(values):
    return st.median(values) if values else NA


def benefit(uniform, heterogeneous):
    if not isinstance(uniform, (float, int)) or not isinstance(heterogeneous, (float, int)):
        return NA
    return 100 * (uniform - heterogeneous) / uniform


def transition_statistics(root):
    groups = defaultdict(list)
    for path in sorted((root / "runs").glob("*/measurement/dvfs_transitions.csv")):
        for row in read(path):
            if row["warmup"] == "0":
                groups[(int(row["gpu"]), int(row["old_mhz"]), int(row["new_mhz"]))].append(float(row["duration_ms"]))
    result = []
    for (gpu, old, new), values in sorted(groups.items()):
        quartiles = st.quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
        result.append(dict(gpu=gpu, old_mhz=old, new_mhz=new, samples=len(values), median_ms=med(values),
                           min_ms=min(values), max_ms=max(values), iqr_ms=quartiles[2]-quartiles[0],
                           p95_ms=sorted(values)[math.ceil(.95*len(values))-1],
                           timing_semantics="host_clock_API_interval_excludes_preceding_event_wait"))
    return result


def characterize(directory, case):
    info = repair.summary(directory / "summary.txt")
    assert info.get("status") == "PASS" and info.get("graph_exec_reused") == "true" and info.get("clocks_reset") == "true"
    verified = list((directory.parent / "verification").glob("verification_*.txt"))
    assert verified and all(repair.summary(p).get("status") == "PASS" for p in verified)
    symbols, assignment, handles, regions, edges, extra = repair.metadata(directory)
    assert not extra, "island coarsening must not introduce cross-partition barriers"
    assert all(not repair.validation(symbol) for symbol in symbols.values()), "validation work in measured DAG"
    replay = [r for r in read(directory / "replay_accounting.csv") if r["warmup"] == "0"]
    launches, changes = defaultdict(list), defaultdict(list)
    for row in read(directory / "region_launches.csv"):
        if row["warmup"] == "0": launches[int(row["replay_id"])].append(row)
    for row in read(directory / "dvfs_transitions.csv"):
        if row["warmup"] == "0": changes[int(row["replay_id"])].append(row)
    batches = defaultdict(list)
    epochs = []
    for row in replay:
        rid = int(row["replay_id"])
        transitions = changes[rid]
        assert len(transitions) == int(row["dvfs_transition_count"])
        assert all(int(row["wall_start_ns"]) <= int(c["start_ns"]) <= int(c["end_ns"]) <= int(row["wall_end_ns"]) for c in transitions)
        assert math.isclose(sum(float(c["duration_ms"]) for c in transitions), float(row["dvfs_transition_ms"]), rel_tol=1e-5, abs_tol=.001)
        if int(case["gpu_count"]) == 1:
            required = sum(float(r["execution_ms"]) + float(r["peer_copy_ms"]) for r in launches[rid]) + float(row["dvfs_transition_ms"])
            assert required <= float(row["wall_ms"]) + max(.2, .02 * float(row["wall_ms"])), "wall lower bound failed"
        useful = defaultdict(lambda: {"high": 0., "low": 0.})
        for launch in launches[rid]:
            region = regions[int(launch["region_id"])]
            phase = "high" if all("GEMM" in symbols[t] for t in region["tasks"]) else "low"
            useful[region["gpu"]][phase] += float(launch["execution_ms"])
        per_gpu = {}
        for gpu, work in useful.items():
            enter = [float(c["duration_ms"]) for c in transitions if int(c["gpu"]) == gpu and int(c["new_mhz"]) == 2520]
            leave = [float(c["duration_ms"]) for c in transitions if int(c["gpu"]) == gpu and int(c["old_mhz"]) == 2520 and int(c["new_mhz"]) == 720]
            per_gpu[gpu] = dict(**work, into=sum(enter), out=sum(leave))
            epochs.append(dict(plan_id=case["plan_id"], replay_id=rid, iteration=row["iteration"], gpu=gpu,
                               actual_high_useful_ms=work["high"], actual_low_useful_ms=work["low"],
                               transition_into_high_ms=sum(enter), transition_out_of_high_ms=sum(leave),
                               out_semantics="wraparound_at_next_replay_start" if case["low_tail"] == "0" else "trailing_application_low",
                               wall_ms=row["wall_ms"], useful_semantics="per_GPU_region_event_duration_sum"))
        batches[row["iteration"]].append(dict(wall=float(row["wall_ms"]), gpu=per_gpu))
    batch_walls = [med([r["wall"] for r in batch]) for batch in batches.values()]
    assert len(batch_walls) == 5
    energy = repair.energy_statistics(read(directory / "energy_batches.csv"))
    result = dict(case, wall_ms=med(batch_walls), wall_batch_min_ms=min(batch_walls), wall_batch_max_ms=max(batch_walls),
                  energy_j=energy["energy_mj_median"] / 1000 if energy["energy_status"] == "RESOLVED_BATCH_COUNTER" else NA,
                  energy_min_j=energy["energy_mj_min"] / 1000 if energy["energy_status"] == "RESOLVED_BATCH_COUNTER" else NA,
                  energy_max_j=energy["energy_mj_max"] / 1000 if energy["energy_status"] == "RESOLVED_BATCH_COUNTER" else NA,
                  energy_status=energy["energy_status"], materialization_ms=info["materialization_ms"],
                  graph_exec_reused=True, numerical_verification=True, additional_ordering_pairs=len(extra),
                  transition_count_per_replay=med([int(r["dvfs_transition_count"]) for r in replay]))
    result["edp_j_ms"] = result["energy_j"] * result["wall_ms"] if result["energy_j"] != NA else NA
    for field in ("high", "low", "into", "out"):
        gpu_values = {gpu: med([med([r["gpu"][gpu][field] for r in batch]) for batch in batches.values()]) for gpu in range(int(case["gpu_count"]))}
        result[field + "_by_gpu"] = json.dumps(gpu_values)
        # One per-GPU descriptive scalar, never a sum interpreted as wall time.
        result[field + "_per_gpu_median_ms"] = med(list(gpu_values.values()))
    result["application_dag_fingerprint"] = hashlib.sha256(json.dumps([sorted(symbols.items()), sorted(edges)], sort_keys=True).encode()).hexdigest()
    return result, epochs


def comparisons(plans):
    groups = defaultdict(list)
    for p in plans: groups[(p["gpu_count"], p["gemm_tasks"], p["low_tail"])].append(p)
    output = []
    for key, rows in sorted(groups.items(), key=lambda pair: tuple(map(int, pair[0]))):
        assert len(rows) == 4 and len({r["application_fingerprint"] for r in rows}) == 1
        assert len({r["application_dag_fingerprint"] for r in rows}) == 1
        hetero = next(r for r in rows if r["policy"] == "heterogeneous")
        uniforms = [r for r in rows if r["policy"] != "heterogeneous"]
        result = dict(gpu_count=key[0], gemm_tasks=key[1], pattern="LOW_HIGH_LOW" if key[2] == "1" else "LOW_HIGH",
                      actual_high_useful_ms=hetero["high_per_gpu_median_ms"], actual_low_useful_ms=hetero["low_per_gpu_median_ms"],
                      actual_high_by_gpu=hetero["high_by_gpu"], actual_low_by_gpu=hetero["low_by_gpu"],
                      transition_into_high_ms=hetero["into_per_gpu_median_ms"], transition_out_of_high_ms=hetero["out_per_gpu_median_ms"],
                      transition_into_high_by_gpu=hetero["into_by_gpu"], transition_out_of_high_by_gpu=hetero["out_by_gpu"],
                      wall_heterogeneous_ms=hetero["wall_ms"], energy_heterogeneous_j=hetero["energy_j"], edp_heterogeneous=hetero["edp_j_ms"],
                      transition_count_per_replay=hetero["transition_count_per_replay"], energy_status=hetero["energy_status"])
        for objective, field, label in (("time", "wall_ms", "wall_uniform_best_ms"), ("energy", "energy_j", "energy_uniform_best_j"), ("edp", "edp_j_ms", "edp_uniform_best")):
            # Missing candidate energy means the best uniform energy is unresolved.
            if any(u[field] == NA for u in uniforms):
                result.update({label: NA, "delta_"+objective+"_pct": NA, objective+"_uniform_best_policy": NA})
                continue
            best = min(uniforms, key=lambda u:u[field])
            result.update({label: best[field], "delta_"+objective+"_pct": benefit(best[field], hetero[field]),
                           objective+"_uniform_best_policy": best["policy"]})
            if objective == "time":
                robust = hetero["wall_batch_max_ms"] < best["wall_batch_min_ms"]
            elif objective == "energy" and hetero[field] != NA:
                robust = hetero["energy_max_j"] < best["energy_min_j"]
            elif objective == "edp" and hetero[field] != NA:
                robust = hetero["energy_max_j"] * hetero["wall_batch_max_ms"] < best["energy_min_j"] * best["wall_batch_min_ms"]
            else: robust = False
            result[objective+"_range_separated_win"] = robust
            if int(key[0]) == 1 and objective == "time":
                result["application_time_saving_vs_fastest_uniform_ms"] = best["high_per_gpu_median_ms"] + best["low_per_gpu_median_ms"] - hetero["high_per_gpu_median_ms"] - hetero["low_per_gpu_median_ms"]
                result["extra_nonapplication_overhead_ms"] = hetero["wall_ms"] - best["wall_ms"] + result["application_time_saving_vs_fastest_uniform_ms"]
        output.append(result)
    return output


def crossovers(rows):
    result = []
    for gpu, pattern in sorted({(r["gpu_count"], r["pattern"]) for r in rows}):
        group = sorted([r for r in rows if r["gpu_count"] == gpu and r["pattern"] == pattern], key=lambda r:r["actual_high_useful_ms"])
        for objective in ("time", "energy", "edp"):
            valid = [r for r in group if r["delta_"+objective+"_pct"] != NA]
            wins = [r for r in valid if r["delta_"+objective+"_pct"] > 0]
            first = wins[0] if wins else None
            previous = [r for r in valid if first and r["actual_high_useful_ms"] < first["actual_high_useful_ms"]]
            result.append(dict(gpu_count=gpu, pattern=pattern, objective=objective, tested_points=len(valid),
                               first_winning_high_useful_ms=first["actual_high_useful_ms"] if first else NA,
                               previous_nonwinning_high_useful_ms=previous[-1]["actual_high_useful_ms"] if previous else NA,
                               longest_tested_high_useful_ms=max(r["actual_high_useful_ms"] for r in group),
                               range_separated_first_win=first.get(objective+"_range_separated_win", False) if first else False,
                               interpretation="median_crossover_bracket_not_interpolation" if first else "no_crossover_observed" if len(valid) == len(group) else "unresolved_energy"))
    return result


def calibrate(root, dlrm, legacy):
    calibration = []
    for path in sorted((root / "p2p").glob("*.csv")):
        raw = read(path); latency = [r for r in raw if r["kind"] == "latency"]; energy = [r for r in raw if r["kind"] == "energy"]
        assert len(latency) == 25
        first = latency[0]
        gpu_ms = med([float(r["event_ms"]) for r in latency])
        valid = len(energy) == 5 and all(r["status"] == "RESOLVED" and float(r["host_ms"]) >= 1000 for r in energy)
        per_copy_energy = [(int(r["src_energy_after_mj"]) - int(r["src_energy_before_mj"]) + int(r["dst_energy_after_mj"]) - int(r["dst_energy_before_mj"])) / int(r["replays"]) for r in energy]
        calibration.append(dict(src_gpu=int(first["src_gpu"]), dst_gpu=int(first["dst_gpu"]), bytes=int(first["bytes"]),
                                requested_clock_mhz=int(first["requested_clock_mhz"]), median_copy_ms=gpu_ms,
                                host_median_copy_ms=med([float(r["host_ms"]) for r in latency]),
                                effective_GiB_s=int(first["bytes"]) / 2**30 / (gpu_ms / 1000),
                                latency_min_ms=min(float(r["event_ms"]) for r in latency), latency_max_ms=max(float(r["event_ms"]) for r in latency),
                                energy_per_copy_mj=med(per_copy_energy) if valid else NA, energy_status="RESOLVED" if valid else "UNRESOLVED",
                                achieved_src_end_mhz=med([int(r["src_achieved_mhz"]) for r in energy]), achieved_dst_end_mhz=med([int(r["dst_achieved_mhz"]) for r in energy]),
                                energy_semantics="whole_pair_counter_delta_per_repeated_copy", clock_semantics="sampled_at_batch_end_not_sustained_mean"))
    validation = []
    if dlrm and calibration:
        old_lookup = read(legacy) if legacy else []
        for gpus in (1, 2, 4):
            path = dlrm / f"dlrm_task_level_g{gpus}_uniform_mid/measurement"
            copies = [r for r in read(path / "p2p_copies.csv") if r["warmup"] == "0"]
            replay = [r for r in read(path / "replay_accounting.csv") if r["warmup"] == "0"]
            actual = med([float(r["p2p_ms_sum"]) for r in replay])
            predicted, old_sum = 0., 0.
            if copies:
                first_id = copies[0]["replay_id"]
                edges = [r for r in copies if r["replay_id"] == first_id]
                for edge in edges:
                    cost = next(r for r in calibration if r["src_gpu"] == int(edge["src_gpu"]) and r["dst_gpu"] == int(edge["dst_gpu"]) and r["bytes"] == int(edge["bytes"]) and r["requested_clock_mhz"] == 1755)
                    predicted += cost["median_copy_ms"]
                    if old_lookup: old_sum += repair.directional_cost(old_lookup, int(edge["src_gpu"]), int(edge["dst_gpu"]), int(edge["bytes"]))[0]
            expected_bytes = {1:0, 2:128*2**20, 4:192*2**20}[gpus]
            assert all(int(r["p2p_bytes"]) == expected_bytes for r in replay)
            validation.append(dict(gpu_count=gpus, predicted_bytes=expected_bytes, actual_bytes=med([int(r["p2p_bytes"]) for r in replay]),
                                   predicted_additive_edge_ms=predicted, predicted_serial_destination_resource_ms=predicted,
                                   resource_assumption="all_copies_to_GPU0_one_destination_stream_serial",
                                   measured_copy_duration_sum_ms=actual, measured_communication_union_ms=NA,
                                   old_lookup_additive_ms=old_sum if old_lookup else NA,
                                   additive_error_pct=100*(predicted/actual-1) if actual else 0,
                                   independent_compute_prediction=NA, predicted_placement_winner=NA,
                                   measured_total_plan_ms=med([float(r["wall_ms"]) for r in replay])))
    return calibration, validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--select-g2", type=Path); parser.add_argument("--dlrm-raw", type=Path); parser.add_argument("--legacy-p2p", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    input_files = [p for p in args.root.rglob("*.csv") if "runs" in p.parts or "p2p" in p.parts or p.name == "manifest.csv"]
    input_files += [p for p in args.root.rglob("*") if p.is_file() and (p.name == "summary.txt" or p.name.startswith("verification_"))]
    if args.dlrm_raw:
        input_files += [p for p in args.dlrm_raw.glob("dlrm_task_level_g*_uniform_mid/measurement/*.csv")]
    if args.legacy_p2p:
        input_files.append(args.legacy_p2p)
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files}
    plans, epochs = [], []
    for manifest in sorted(args.root.glob("plans_g*/manifest.csv")):
        for case in read(manifest):
            stats, work = characterize(args.root / "runs" / case["plan_id"] / "measurement", case)
            plans.append(stats); epochs.extend(work)
    results = comparisons(plans); summary = crossovers(results)
    write(args.output / "plan_statistics.csv", plans); write(args.output / "per_replay_gpu_islands.csv", epochs)
    write(args.output / "dvfs_break_even_results.csv", results); write(args.output / "dvfs_break_even_summary.csv", summary)
    calibration, validation = calibrate(args.root, args.dlrm_raw, args.legacy_p2p)
    transitions = transition_statistics(args.root)
    if transitions: write(args.output / "transition_statistics.csv", transitions)
    if calibration: write(args.output / "p2p_recalibration_results.csv", calibration)
    if validation: write(args.output / "p2p_plan_validation.csv", validation)
    if validation:
        from report import emit
        emit(args.output, plans, results, summary, calibration, validation, transitions)
    if args.select_g2:
        observed = [int(r["gemm_tasks"]) for r in results if any(isinstance(r["delta_"+o+"_pct"], (int,float)) and r["delta_"+o+"_pct"] > 0 for o in ("time", "energy", "edp"))]
        middle = min(observed) if observed else 8
        if middle in (1, 32): middle = 8
        args.select_g2.write_text(" ".join(map(str, sorted({1, middle, 32}))) + "\n")
    for p, digest in hashes.items(): assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest
    write(args.output / "provenance.csv", [dict(path=p, sha256=d) for p,d in hashes.items()])
    print(f"PASS: {len(plans)} matched policy plans; {len(results)} comparisons; {len(calibration)} P2P points", flush=True)


if __name__ == "__main__":
    main()
