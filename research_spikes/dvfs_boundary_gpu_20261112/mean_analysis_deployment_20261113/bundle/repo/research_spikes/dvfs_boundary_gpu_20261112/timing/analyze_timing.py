#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Analyse a complete five-block timing campaign against its freeze.

First the freeze, the actual run order, all five blocks and every wrapper are
checked; each run's evidence is recomputed with evidence.validate_run from an
expected document rebuilt from the freeze, and must equal the stored receipt.
Only then are the existing paired_stats functions called. There is no benefit
or MAPE gate; late, zero and negative results are reported as measured.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys

import campaign


SCOPE = ("pointwise unadjusted fixed-pair intervals over five paired blocks (3125 resamples); "
         "no familywise or universal-boundary claim; pool winners are descriptive only")


def stop(message):
    raise campaign.FreezeError(message)


def checked_runs(api, context, timing):
    """Return {block: {plan_id: measured}} after full revalidation of every run."""
    process, evidence = api["process"], api["evidence"]
    state = campaign.load_document(api, timing / "timing_status.json", "timing status")
    campaign.require(state.get("status") == "TIMING_COMPLETE_PENDING_ANALYSIS",
                     f"timing campaign is not complete: {state.get('status')}")
    campaign.require(state.get("inputs", {}).get("freeze", {}).get("sha256") == context["sha256"], "timing used another freeze")
    order = campaign.flat_order(context)
    runs = state.get("runs")
    campaign.require(isinstance(runs, list) and len(runs) == len(order), "timing runs do not cover all five blocks")
    observations = {int(block): {} for block in campaign.BLOCKS}
    rows = []
    for record, position in zip(runs, order):
        block, index, identifier = position
        campaign.require((record.get("block"), record.get("position"), record.get("plan_id")) == position,
                         f"actual order differs from the frozen order at block {block} position {index}")
        directory = timing / f"block{block}" / f"{index:03d}"
        campaign.require(Path(record.get("directory", "")).resolve() == directory.resolve(), f"run directory moved: {directory}")
        contract_path, wrapper = directory / "contract_input.json", directory / "run"
        contract = campaign.load_document(api, contract_path, "contract")
        campaign.require(contract.get("campaign_position") == {"block": block, "position": index, "plan_id": identifier}
                         and contract.get("freeze", {}).get("sha256") == context["sha256"]
                         and contract.get("plan", {}).get("sha256") == context["plans"][identifier]["sha256"],
                         f"contract at block {block} position {index} differs from the freeze")
        campaign.require(process.sha(wrapper / "contract.json") == process.sha(contract_path), "wrapper contract copy differs")
        node = campaign.load_document(api, campaign.bound(api, contract.get("node_receipt"), directory, "node receipt"), "node receipt")
        node["devices"] = sorted(node["devices"], key=lambda device: device["cuda_index"])
        expected = campaign.expected_for(api, context, identifier, wrapper, contract_path, node)
        campaign.require(campaign.load_document(api, directory / "expected.json", "expected") == json.loads(json.dumps(expected)),
                         f"stored expected document differs at block {block} position {index}")
        receipt = evidence.validate_run(wrapper, expected)
        campaign.require(receipt.get("status") == "VALID_RUN_EVIDENCE", f"block {block} position {index}: {receipt.get('errors')}")
        campaign.require(campaign.load_document(api, directory / "evidence.json", "evidence") == json.loads(json.dumps(receipt)),
                         f"stored evidence differs from recomputation at block {block} position {index}")
        value = campaign.measured(json.loads(json.dumps(receipt)), context["plans"][identifier]["config"])
        observations[int(block)][identifier] = {"time_ms": value["time_ms"], "energy_j": value["energy_mj"] / 1000}
        rows.append(dict(block=block, position=index, plan_id=identifier, k=context["plans"][identifier]["k"],
                         time_ms=value["time_ms"], energy_mj=value["energy_mj"]))
    return state, observations, rows


def prediction_errors(context, observations):
    """Signed prediction errors per physical plan; reported, never a validity gate."""
    result = {}
    for identifier, plan in sorted(context["plans"].items()):
        time = median(observations[block][identifier]["time_ms"] for block in observations)
        energy = 1000 * median(observations[block][identifier]["energy_j"] for block in observations)
        result[identifier] = dict(k=plan["k"], static=plan["static"], measured_median_time_ms=time, measured_median_energy_mj=energy,
                                  predicted_time_ms=plan["prediction"]["time_ms"], predicted_energy_mj=plan["prediction"]["energy_mj"],
                                  time_error_pct=100 * (time / plan["prediction"]["time_ms"] - 1),
                                  energy_error_pct=100 * (energy / plan["prediction"]["energy_mj"] - 1))
    return result


def pair(stats, observations, dynamic, static, reference, slack, label, missing_reason):
    if dynamic is None or static is None:
        return dict(comparison=label, status="MISSING_ROLE", dynamic=dynamic, static=static, missing_reason=missing_reason)
    return dict(stats.fixed_pair(observations, dynamic, static, reference, slack), comparison=label)


def role_results(api, context, observations):
    stats = api["stats"]
    results = []
    for role in context["roles"]:
        k, slack = role["k"], role["slack"]
        reference = context["reference_by_k"][k]
        statics = sorted(i for i, plan in context["plans"].items() if plan["k"] == k and plan["static"])
        reason = role.get("missing_reason")
        item = dict(k=k, slack=slack, prediction_margin=role["prediction_margin"], primary=role["primary"],
                    analysis_tier="primary" if role["primary"] else "secondary_sensitivity",
                    reference=reference, unlocked=context["unlocked_by_k"][k],
                    roles={field: role[field] for field in campaign.ROLE_IDS},
                    summaries={field: stats.plan_summary(observations, role[field], reference, slack)
                               for field in campaign.ROLE_IDS if role[field] is not None},
                    unlocked_summary=stats.plan_summary(observations, context["unlocked_by_k"][k], reference, slack),
                    fixed_pairs=[pair(stats, observations, role["dynamic_pick"], role["static_pick"], reference, slack,
                                      "dynamic_pick_vs_static_pick", reason),
                                 pair(stats, observations, role["dynamic_pick"], role["mean_control"], reference, slack,
                                      "dynamic_pick_vs_same_cut_mean_control", reason)])
        if role["dynamic_pick"] is None and role.get("dynamic_diagnostic") is not None:
            item["fixed_pairs"].append(dict(pair(stats, observations, role["dynamic_diagnostic"], role["static_pick"], reference, slack,
                                                 "predicted_late_dynamic_diagnostic_vs_static_pick", reason), exploratory=True))
        dynamic = role["dynamic_pick"] if role["dynamic_pick"] is not None else role.get("dynamic_diagnostic")
        item["static_pool"] = (dict(stats.empirical_static_pool(observations, dynamic, statics, reference, slack),
                                    static_pool_scope="every timed static plan of this K, including 1410, unlocked and mu0/mu.02 picks")
                               if dynamic is not None else dict(status="NO_DYNAMIC_PLAN", missing_reason=reason))
        results.append(item)
    return results


def analyse(args, api=None):
    api = api or campaign.tools()
    process = api["process"]
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    context = campaign.load_freeze(api, args.freeze, args.freeze_sha256, allow_synthetic=args.allow_synthetic)
    timing = Path(args.timing).resolve(strict=True)
    state, observations, rows = checked_runs(api, context, timing)
    api["stats"].validate_observations(observations)
    roles = role_results(api, context, observations)
    campaign.recheck(api, context)
    fixed = [p for r in roles for p in r["fixed_pairs"] if p.get("status") != "MISSING_ROLE"]
    document = dict(
        schema_version=1, kind="boundary_timing_analysis",
        status="SYNTHETIC_TIMING_ANALYSIS" if context["synthetic"] else "TIMING_ANALYSIS_COMPLETE",
        formal_result=False, winner_declared=False, synthetic=context["synthetic"],
        inputs=dict(freeze={"path": str(context["path"]), "sha256": context["sha256"]},
                    timing_status=process.reference(timing / "timing_status.json"),
                    analyze_timing=process.reference(Path(__file__).resolve()),
                    campaign=process.reference(Path(campaign.__file__).resolve()),
                    paired_stats=process.reference(Path(api["stats"].__file__).resolve())),
        deadline_rule="D = (1 + slack) * median(measured reference of the same K); feasible iff median time <= D",
        primary_scope="K8/16/32, slack 5%, mu 0; slack 10% and mu .02 are secondary sensitivity analyses",
        multiplicity=dict(fixed_pairs_reported=len(fixed), primary_fixed_pairs=sum(1 for r in roles if r["primary"]
                                                                                   for p in r["fixed_pairs"] if p.get("status") != "MISSING_ROLE"
                                                                                   and not p.get("exploratory")),
                          scope=SCOPE),
        benefit_magnitude_gate=None, prediction_error_gate=None,
        roles=roles, prediction_errors=prediction_errors(context, observations),
        runs_validated=len(rows), blocks=len(campaign.BLOCKS))
    output.mkdir(parents=True)
    with (output / "observations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ("block", "position", "plan_id", "k", "time_ms", "energy_mj"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    document["inputs"]["observations_csv_sha256"] = process.sha(output / "observations.csv")
    process.dump(output / "analysis.json", document)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--timing", type=Path, required=True, help="run_timing.py output directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args()
    try:
        document = analyse(args)
    except (campaign.FreezeError, ValueError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 2
    print(json.dumps({key: document[key] for key in ("status", "runs_validated", "multiplicity")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
