# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Narrow model-draft/five-block glue; original modules remain unchanged."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROUNDED_SHA = "b79688f6361fec613406cf63be808db4aba87ebbe887c82f4f8a8e83503a1ca5"
NULL_FIELDS = ("static_pick", "dynamic_pick", "mean_control", "portfolio_pick", "uniform_pick", "dynamic_diagnostic")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha(path)}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def delivered():
    campaign = module("boundary_delivered_campaign", ROOT / "timing/campaign.py")
    previous = sys.modules.get("campaign")
    sys.modules["campaign"] = campaign
    try:
        runner = module("boundary_delivered_timing", ROOT / "timing/run_timing.py")
        analyzer = module("boundary_delivered_analysis", ROOT / "timing/analyze_timing.py")
    finally:
        if previous is None:
            sys.modules.pop("campaign", None)
        else:
            sys.modules["campaign"] = previous
    return campaign, runner, analyzer


def bound(binding, base):
    if not isinstance(binding, dict) or set(binding) != {"path", "sha256"}:
        raise ValueError("path/SHA reference required")
    path = (Path(base) / binding["path"]).resolve(strict=True)
    if sha(path) != binding["sha256"]:
        raise ValueError(f"bound file changed: {path}")
    return path


def read(path):
    return json.loads(Path(path).read_text())


def reasons(role):
    """Fill explanations only; no selected identifier is changed."""
    role = deepcopy(role)
    previous = role.get("missing_reason")
    notes = {}
    for field in NULL_FIELDS:
        if field in role and role[field] is None:
            existing = previous.get(field) if isinstance(previous, dict) else previous if field == "dynamic_pick" else None
            notes[field] = existing if isinstance(existing, str) and existing.strip() else f"model draft returned no {field} for this selection limit"
    role["missing_reason"] = notes or previous
    return role


def implementation():
    return {name: ref(path) for name, path in {
        "integration": Path(__file__), "campaign": ROOT / "timing/campaign.py",
        "runner": ROOT / "timing/run_timing.py", "analyzer": ROOT / "timing/analyze_timing.py",
        "process": ROOT / "runner/process/run_contract.py", "statistics": ROOT / "analysis/paired_stats.py",
    }.items()}


def check_ttl(node, budget_seconds, process, *, now=None):
    """Fresh allocation receipt must cover the real timing budget and cleanup."""
    if node.get("synthetic") is True:
        return {"status": "SYNTHETIC_NO_LIVE_ALLOCATION_CHECK"}
    now = now or datetime.now(timezone.utc)
    start, end = process.parse_time(node.get("valid_from_utc")), process.parse_time(node.get("valid_until_utc"))
    grace = process.TERMINATION_GRACE_SECONDS + process.CLEANUP_TIMEOUT_SECONDS + 1
    remaining = (end - now).total_seconds()
    if not start <= now <= end or budget_seconds + grace > remaining:
        raise ValueError(f"fresh node receipt covers {remaining:.3f}s; declared budget+cleanup needs {budget_seconds + grace}s; shorten the budget within the actual allocation")
    return {"status": "BUDGET_AND_CLEANUP_FIT_NODE_RECEIPT", "remaining_seconds": remaining, "cleanup_grace_seconds": grace}


def check_sources(freeze, base):
    validator = bound(freeze.get("validator"), base)
    if sha(validator) != ROUNDED_SHA:
        raise ValueError("freeze must bind the explicitly accepted timestamp-rounding validator")
    frozen_tools = freeze.get("timing_implementation")
    current = implementation()
    if not isinstance(frozen_tools, dict) or set(frozen_tools) != set(current):
        raise ValueError("timing implementation binding incomplete")
    for name, binding in frozen_tools.items():
        if sha(bound(binding, base)) != current[name]["sha256"]:
            raise ValueError("different timing implementation: " + name)
    model = read(bound(freeze["model"], base))
    for name, digest in model.get("inputs", {}).items():
        bound({"path": name, "sha256": digest}, base)
    for binding in model.get("model_sources", {}).values():
        bound(binding, base)
    return validator


class ProcessProxy:
    def __init__(self, original, validator):
        self.original, self.validator = original, validator

    def __getattr__(self, name):
        return getattr(self.original, name)

    def make_contract(self, *args, **kwargs):
        artifacts = list(kwargs.pop("additional_artifacts", []))
        artifacts += [self.validator, ref(Path(__file__))]
        # CPU preparation can consume some receipt lifetime after preflight.
        # Clip a process timeout to the actual receipt, never extend the lease.
        if not kwargs.get("synthetic") and len(args) > 1:
            node = read(args[1])
            available = (self.original.parse_time(node["valid_until_utc"]) - datetime.now(timezone.utc)).total_seconds()
            available -= self.original.TERMINATION_GRACE_SECONDS + self.original.CLEANUP_TIMEOUT_SECONDS + 1
            if available <= 0:
                raise ValueError("node receipt has no remaining process/cleanup budget")
            kwargs["timeout_seconds"] = min(kwargs["timeout_seconds"], available)
        return self.original.make_contract(*args, additional_artifacts=artifacts, evidence_validator=self.validator, **kwargs)


def timing_api(freeze, base, campaign):
    validator_path = check_sources(freeze, base)
    api = campaign.tools()
    api["evidence"] = module("boundary_explicit_rounded_validator", validator_path)
    api["process"] = ProcessProxy(api["process"], ref(validator_path))
    return api


def compose(request_path, request_sha256, output, *, freeze=False):
    """Actual accepted costs/tiny gates required even for a checked preview."""
    request_path = Path(request_path).resolve(strict=True)
    if sha(request_path) != request_sha256:
        raise ValueError("composer request changed")
    request, base = read(request_path), request_path.parent
    if request.get("schema_version") != 1 or request.get("kind") != "boundary_timing_freeze_request":
        raise ValueError("composer request kind/version differs")
    draft_path = bound(request["model_draft"], base)
    draft = read(draft_path)
    if draft.get("synthetic") is not False or draft.get("status") != "DRAFT_NOT_FROZEN" or draft.get("kind") != "boundary_campaign_model_draft":
        raise ValueError("actual unfrozen model draft required; synthetic data cannot create a real freeze")
    request_model = bound(request["model_request"], base)
    model = module("boundary_composer_model", ROOT / "model_v2/model.py")
    previous = sys.modules.get("model")
    sys.modules["model"] = model
    try:
        generator = module("boundary_composer_generator", ROOT / "model_v2/prepare.py")
    finally:
        if previous is None:
            sys.modules.pop("model", None)
        else:
            sys.modules["model"] = previous
    inputs = model.Inputs(request_model)
    if draft.get("inputs") != {str(p): digest for p, digest in inputs.bindings.items()} or draft.get("assumptions") != generator.ASSUMPTIONS:
        raise ValueError("draft does not use these exact observed costs and declared assumptions")
    for name in ("model.py", "prepare.py"):
        if sha(bound(draft["model_sources"][name], draft_path.parent)) != sha(ROOT / "model_v2" / name):
            raise ValueError("draft used another model source")
    candidate = deepcopy(draft)
    candidate.update(kind="boundary_campaign_freeze", status="DRAFT_NOT_FROZEN", frozen=False,
                     model=ref(draft_path), composer_request=ref(request_path),
                     runtime_binding=ref(bound(draft["runtime_binding"], draft_path.parent)),
                     approved_runtime=ref(bound(draft["approved_runtime"], draft_path.parent)),
                     validator=ref(bound(request["validator"], base)), timing_implementation=implementation())
    candidate["roles"] = [reasons(role) for role in draft["roles"]]
    candidate["tiny_gates_by_k"] = read(bound(request["tiny_gates"], base))
    candidate["clock_coverage_policy"] = {"min_samples_per_gpu": 2, "max_gap_ms": 100}
    for plan in candidate["plans"]:
        path = bound(plan["plan"], draft_path.parent)
        if path.read_bytes() != generator.plan_bytes(inputs.shape, plan["k"], plan["fs"], plan["fg"]) \
                or plan["config"] != generator.config_for(inputs.shape, plan["k"]) \
                or plan["prediction"] != model.Model(inputs, plan["k"]).score(plan["fs"], plan["fg"]):
            raise ValueError("draft plan/config/prediction differs from its actual cost inputs")
        plan["plan"] = ref(path)
    campaign, _, _ = delivered()
    api = timing_api(candidate, draft_path.parent, campaign)
    runtime = campaign.check_runtime(api, candidate, draft_path.parent, False)
    plans = campaign.check_plans(api, candidate, draft_path.parent)
    campaign.check_controls(candidate, plans)
    campaign.check_roles(candidate, plans)
    campaign.check_orders(candidate, plans)
    campaign.tiny_gates(api, candidate, runtime, True)
    budget_seconds = request.get("timing_budget_seconds")
    if isinstance(budget_seconds, bool) or not isinstance(budget_seconds, int) or not 1 <= budget_seconds <= 24 * 3600:
        raise ValueError("positive declared timing_budget_seconds required")
    candidate["timing_budget"] = campaign.budget({"plans": plans}, budget_seconds)
    if not candidate["timing_budget"]["budget_covers_predicted_lower_bound"]:
        raise ValueError("timing budget is below replay/wait lower bound")
    candidate["node_receipt_policy"] = "fresh timing allocation; its valid_until must cover the declared budget plus existing process cleanup grace"
    inputs.recheck()
    check_sources(candidate, draft_path.parent)
    if sha(request_path) != request_sha256:
        raise ValueError("request changed during composition")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if freeze:
        candidate.update(status="FROZEN", frozen=True)
    output.mkdir(parents=True)
    path = output / ("frozen_predictions.json" if freeze else "checked_preview.json")
    path.write_text(json.dumps(candidate, indent=2, allow_nan=False) + "\n")
    path.with_suffix(".sha256").write_text(sha(path) + "  " + path.name + "\n")
    return candidate


def diagnostic_pairs(analyzer, api, context, observations):
    result = analyzer.role_results(api, context, observations)
    for role, item in zip(context["roles"], result):
        if role["dynamic_pick"] is None and role.get("dynamic_diagnostic") is not None:
            paired = analyzer.pair(api["stats"], observations, role["dynamic_diagnostic"], role["mean_control"],
                                   context["reference_by_k"][role["k"]], role["slack"],
                                   "predicted_late_dynamic_diagnostic_vs_same_cut_mean_control", role.get("missing_reason"))
            item["fixed_pairs"].append(dict(paired, exploratory=True, analysis_tier="secondary_diagnostic"))
    return result


def main(mode=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if mode is None:
        parser.add_argument("mode", choices=("compose", "timing", "analyze"))
    parser.add_argument("--output", type=Path, required=True)
    if mode == "compose" or mode is None and "compose" in sys.argv:
        parser.add_argument("--request", type=Path, required=True)
        parser.add_argument("--request-sha256", required=True)
        parser.add_argument("--freeze", action="store_true")
    else:
        parser.add_argument("--freeze", type=Path, required=True)
        parser.add_argument("--freeze-sha256", required=True)
        if mode == "analyze" or mode is None and "analyze" in sys.argv:
            parser.add_argument("--timing", type=Path, required=True)
        else:
            for role in ("node-receipt", "nvidia-smi"):
                parser.add_argument("--" + role, type=Path, required=True)
                parser.add_argument("--" + role + "-sha256", required=True)
            parser.add_argument("--budget-seconds", type=int, required=True)
            parser.add_argument("--process-timeout-seconds", type=int, default=600)
            parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    mode = mode or args.mode
    try:
        if mode == "compose":
            report = compose(args.request, args.request_sha256, args.output, freeze=args.freeze)
        else:
            args.allow_synthetic = False
            freeze_path = Path(args.freeze).resolve(strict=True)
            if sha(freeze_path) != args.freeze_sha256:
                raise ValueError("caller freeze SHA differs")
            document = read(freeze_path)
            campaign, runner, analyzer = delivered()
            api = timing_api(document, freeze_path.parent, campaign)
            if mode == "timing":
                if args.budget_seconds > document["timing_budget"]["budget_seconds"]:
                    raise ValueError("timing budget exceeds the frozen resource ceiling")
                context, _, node, _, budget = runner.prepare(args, api)
                check_ttl(node, args.budget_seconds, api["process"])
                report = runner.execute(args, api) if args.execute else {"status": "PREVIEW_ONLY", "budget": budget, "gpu_execution": False}
            else:
                state = read(Path(args.timing) / "timing_status.json")
                for record in state.get("runs", []):
                    contract = read(Path(record["directory"]) / "contract_input.json")
                    accepted = ref(bound(document["validator"], freeze_path.parent))
                    if contract.get("evidence_validator") != accepted or accepted not in contract.get("additional_artifacts", []):
                        raise ValueError("timing contract did not bind this evidence validator")
                original = analyzer.role_results
                analyzer.role_results = lambda api, context, observations: diagnostic_pairs_proxy(original, analyzer, api, context, observations)
                report = analyzer.analyse(args, api)
        print(json.dumps({key: report[key] for key in ("status", "formal_result", "gpu_execution") if key in report}, indent=2))
        return 0 if report["status"] in ("FROZEN", "DRAFT_NOT_FROZEN", "PREVIEW_ONLY", "TIMING_COMPLETE_PENDING_ANALYSIS", "TIMING_ANALYSIS_COMPLETE") else 1
    except (ValueError, OSError, KeyError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 2


def diagnostic_pairs_proxy(original, analyzer, api, context, observations):
    # Avoid recursion while extending just the delivered role-result function.
    current = analyzer.role_results
    analyzer.role_results = original
    try:
        return diagnostic_pairs(analyzer, api, context, observations)
    finally:
        analyzer.role_results = current


if __name__ == "__main__":
    raise SystemExit(main())
