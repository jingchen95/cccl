# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Re-score/select matched boundary plans into a draft for the coordinator's real freeze."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random

from model import Blocked, Inputs, KS, Model, reference


FIELDS = ("task_id", "kind", "batch", "step", "slot", "gpu", "lane", "region_id", "frequency_mhz", "rows", "nnz", "features")


def config_for(shape, k):
    return dict(**shape, propagation_steps=k, dense_steps=2 * k, warmup=1, repeats=1, clock_sample_ms=10,
                trace=False, verify=False, dump_full=False, allow_clocks=True)


def plan_bytes(shape, k, fs, fg):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, FIELDS, lineterminator="\n")
    writer.writeheader()
    # Keep each GPU's sequence unchanged while feeding all device queues.
    for wave in range(shape["batches"] // shape["gpus"]):
        for step in range(3 * k):
            for gpu in range(shape["gpus"]):
                batch = wave * shape["gpus"] + gpu
                sparse = step < k
                writer.writerow(dict(zip(FIELDS, (
                    batch * 3 * k + step, "spmm" if sparse else "gemm", batch, step,
                    gpu * 2 + (batch // shape["gpus"]) % 2, gpu, 0, 2 * batch + int(not sparse),
                    fs[gpu] if sparse else fg[gpu], shape["rows"], shape["nnz_per_row"], shape["features"]))))
    return out.getvalue().encode()


ASSUMPTIONS = {
    "operator": "measured median host_ms/operations and whole-card mJ/operations, including init; GPU0 profiles transfer to homogeneous allocated GPUs",
    "dispatch": "additional dispatch=0 above profiler loop; unmodelled overhead, NOT measured zero",
    "pull": "per-GPU measured1410 pull medians pooled over observed K and transferred across K/clocks; serialized local prologue",
    "request": "per-GPU arithmetic means over all measured up/down request-return calls transferred from one observed K/pair group to all K/pairs; long calls retained",
    "power": "ASSUMED historical-platform transfer: locked112W, unlocked58.8W; not newly measured",
    "auxiliary_energy": "pull and request energy = assumed idle power times observed duration; request interval uses target state",
    "accounting": "all-in operator board energy plus auxiliary intervals plus allocated-GPU idle tails to global completion; no second active idle charge",
    "clock_main": "steady target profile usable on NVML return; frequency transient unmeasured; first-matching-query lag is not blocked GPU time",
    "clock_sensitivity": "optional observed first-match upper-bound lag added as idle; diagnostic only, never primary selection or veto",
    "interpolation": "none: full actual15MHz grid plus independently measured unlocked point",
    "search": "exact restricted static vectors including per-GPU unlocked; all common distinct locked phase pairs; no unrestricted dynamic-vector optimum claim",
    "global_submission_order": "round-robin task enqueue across GPUs at each batch-wave/step; each GPU's batch/step sequence, work, placement, regions and clocks are unchanged",
    "gain_gate": "none; retain infeasible, zero and negative cases",
    "reference_residual": "no automatically fitted residual or energy scale; any later common reference-only calibration requires a new root-approved draft",
}


def prepare(request_path, output, *, allow_synthetic=False):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    inputs = Inputs(request_path, allow_synthetic=allow_synthetic)
    physical, raw, roles, references, unlocked, diagnostics = {}, {}, [], {}, {}, {}
    gpus = inputs.shape["gpus"]

    def add(model, fs, fg, alias):
        content = plan_bytes(inputs.shape, model.k, fs, fg)
        identity = hashlib.sha256(content).hexdigest()
        if identity not in physical:
            raw[identity] = content
            physical[identity] = dict(id=identity, k=model.k, plan={"path": f"plans/{identity}.csv", "sha256": identity},
                                      fs=list(fs), fg=list(fg), static=fs == fg, config=config_for(inputs.shape, model.k),
                                      prediction=model.score(fs, fg), aliases=[])
        if alias not in physical[identity]["aliases"]:
            physical[identity]["aliases"].append(alias)
        return identity

    def rank(identifier):
        return physical[identifier]["prediction"]["energy_mj"], physical[identifier]["prediction"]["time_ms"], identifier

    for k in KS:
        model = Model(inputs, k)
        ref = add(model, [1410] * gpus, [1410] * gpus, "locked1410_reference")
        references[str(k)] = ref
        unlocked[str(k)] = add(model, [0] * gpus, [0] * gpus, "unlocked_control")
        dynamic = model.common_dynamic()
        uniform = [dict(fs=[f] * gpus, fg=[f] * gpus, prediction=model.score([f] * gpus, [f] * gpus)) for f in inputs.grid]
        diagnostics[str(k)] = dict(common_phase_pairs_scored=len(dynamic), uniform_points_scored=len(uniform),
                                   uniform_scores=uniform, static_solver="exact finite-finish enumeration including per-GPU0")
        for slack in (.05, .10):
            deadline = (1 + slack) * physical[ref]["prediction"]["time_ms"]
            for mu in (0.0, .02):
                limit = deadline * (1 - mu)
                name = f"s{int(slack * 100)}_mu{mu}"
                static = model.exact_static(limit)
                static_id = add(model, static["fs"], static["fg"], f"static_{name}") if static else None
                uniform_feasible = [p for p in uniform if p["prediction"]["time_ms"] <= limit]
                uniform_pick = min(uniform_feasible, key=model.rank) if uniform_feasible else None
                uniform_id = add(model, uniform_pick["fs"], uniform_pick["fg"], f"uniform_{name}") if uniform_pick else None
                feasible = [p for p in dynamic if p["prediction"]["time_ms"] <= limit]
                chosen = min(feasible, key=model.rank) if feasible else None
                # Best distinct point is kept even on the static/late side of the boundary.
                diagnostic = chosen or (min(dynamic, key=model.rank) if dynamic else None)
                diagnostic_id = add(model, diagnostic["fs"], diagnostic["fg"], f"dynamic_diagnostic_{name}") if diagnostic else None
                dynamic_id = diagnostic_id if chosen else None
                portfolio = min([p for p in (static_id, dynamic_id) if p], key=rank, default=None)
                mean_id = None
                if diagnostic:
                    means = []
                    for fs, fg in zip(diagnostic["fs"], diagnostic["fg"]):
                        ts, tg = k * inputs.operator["spmm", fs][0], 2 * k * inputs.operator["gemm", fg][0]
                        target = (fs * ts + fg * tg) / (ts + tg)
                        means.append(min((f for f in inputs.grid if f), key=lambda f: (abs(f - target), -f)))
                    mean_id = add(model, means, means, f"same_cut_mean_{name}")
                for identifier in (static_id, uniform_id, mean_id):
                    if identifier:
                        for f in set(physical[identifier]["fs"]):
                            if not f:
                                continue
                            grid = [v for v in inputs.grid if v]
                            index = grid.index(f)
                            for neighbour in grid[max(0, index - 1):index + 2]:
                                add(model, [neighbour] * gpus, [neighbour] * gpus, f"uniform_neighbour_{name}")
                roles.append(dict(k=k, slack=slack, prediction_margin=mu, predicted_deadline_ms=deadline,
                                  prediction_selection_limit_ms=limit, static_pick=static_id, dynamic_pick=dynamic_id,
                                  dynamic_diagnostic=diagnostic_id, dynamic_diagnostic_status="predicted_feasible" if chosen else "predicted_late",
                                  mean_control=mean_id, uniform_pick=uniform_id, portfolio_pick=portfolio,
                                  missing_reason=None if chosen else "no distinct common locked-phase pair meets selection limit; diagnostic retained",
                                  primary=slack == .05 and mu == 0, saving_threshold=None))
    # Sensitivities are CPU diagnostics of the fixed physical pool, not pool-enlarging selectors.
    for plan in physical.values():
        model = Model(inputs, plan["k"])
        sensitivity = {"assumed_auxiliary_power_x0.5": model.score(plan["fs"], plan["fg"], idle_scale=.5),
                       "assumed_auxiliary_power_x1.5": model.score(plan["fs"], plan["fg"], idle_scale=1.5)}
        if all(v is not None for v in inputs.lags.values()):
            sensitivity["observed_lag_as_idle"] = model.score(plan["fs"], plan["fg"], lag_sensitivity=True)
        else:
            sensitivity["observed_lag_as_idle"] = {"status": "UNAVAILABLE_NOT_FULLY_OBSERVED"}
        plan["diagnostic_sensitivities"] = sensitivity
    orders = {}
    for block in range(1, 6):
        order = sorted(physical)
        random.Random(f"boundary-model-v2:{inputs.bindings[inputs.request_path]}:{block}").shuffle(order)
        orders[str(block)] = order
    inputs.recheck()
    document = dict(schema_version=1, kind="boundary_campaign_model_draft", status="DRAFT_NOT_FROZEN", synthetic=inputs.synthetic,
                    created_utc=datetime.now(timezone.utc).isoformat(), frozen=False, formal_result=False,
                    operator_costs_measured=not inputs.synthetic, auxiliary_model_fully_measured=False, assumptions=ASSUMPTIONS,
                    auxiliary_reuse=inputs.auxiliary_reuse, auxiliary_values=dict(
                        pull_ms=inputs.pull, request_ms={f"{g}:{d}": v for (g, d), v in inputs.requests.items()},
                        first_match_lag_upper_ms_diagnostic={f"{g}:{d}": v for (g, d), v in inputs.lags.items()}),
                    inputs={str(p): s for p, s in sorted(inputs.bindings.items())},
                    model_sources={name: reference(Path(__file__).with_name(name)) for name in ("model.py", "prepare.py")},
                    runtime_binding=reference(inputs.bound(inputs.request["runtime_binding"], inputs.request_path.parent)),
                    approved_runtime=reference(inputs.bound(inputs.request["approved_runtime"], inputs.request_path.parent)),
                    blocks=5, plans=list(physical.values()), roles=roles, reference_by_k=references, unlocked_by_k=unlocked,
                    block_orders=orders, scoring_diagnostics=diagnostics,
                    budget=dict(processes=5 * len(physical), replays=10 * len(physical),
                                predicted_warmup_plus_measurement_seconds=10 * sum(p["prediction"]["time_ms"] for p in physical.values()) / 1000,
                                scope="timing only; excludes validation, launch/setup, cleanup and node overhead; not a walltime guarantee"),
                    remaining_root_gates=["actual adapter/data acceptance and runtime/correctness gates", "optional prospective reference-only residual",
                                          "final physical pool/resource budget approval", "real immutable freeze with all input hashes and tiny gates"])
    output.mkdir(parents=False, exist_ok=False)
    (output / "plans").mkdir()
    for identifier, content in raw.items():
        (output / "plans" / f"{identifier}.csv").write_bytes(content)
    path = output / "model_draft.json"
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    (output / "model_draft.sha256").write_text(f"{reference(path)['sha256']}  model_draft.json\n")
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args()
    try:
        document = prepare(args.request, args.output, allow_synthetic=args.allow_synthetic)
    except (ValueError, KeyError, TypeError, OSError) as error:
        raise SystemExit(f"BLOCKED: no freeze written: {error}") from error
    print(json.dumps(dict(status=document["status"], physical_plans=len(document["plans"]), roles=len(document["roles"])), indent=2))


if __name__ == "__main__":
    main()
