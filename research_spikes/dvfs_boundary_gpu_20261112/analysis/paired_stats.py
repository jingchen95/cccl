# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Paired statistics preparation, not a formal evidence/identity analyser.

Inputs have one time_ms/energy_j observation per physical plan in each of five
blocks. Any inner replays must already be averaged within their counter window.
This module does not validate binaries, exits, clocks, plans or correctness.
Its output therefore never labels a campaign a formal result.
"""

from itertools import product
from math import isfinite
from statistics import median


BLOCKS = tuple(range(1, 6))


def validate_observations(observations):
    """Require an exact five-block paired set with positive finite counters."""
    if set(observations) != set(BLOCKS):
        raise ValueError("exactly blocks 1..5 are required; no partial-block inference")
    names = set(observations[1])
    if not names:
        raise ValueError("at least one physical plan is required")
    for block in BLOCKS:
        if set(observations[block]) != names:
            raise ValueError(f"block {block} has a missing or extra physical plan")
        for name, row in observations[block].items():
            for field in ("time_ms", "energy_j"):
                value = row.get(field)
                if isinstance(value, bool) or not isinstance(value, (float, int)):
                    raise ValueError(f"{block}/{name}/{field} must be numeric")
                if not isfinite(value) or value <= 0:
                    raise ValueError(f"{block}/{name}/{field} must be finite and positive")
    return names


def validate_slack(slack):
    if isinstance(slack, bool) or not isinstance(slack, (float, int)):
        raise ValueError("slack must be a finite nonnegative fraction")
    if not isfinite(slack) or slack < 0:
        raise ValueError("slack must be a finite nonnegative fraction")


def percentile(sorted_values, fraction):
    """Linear-interpolated quantile at index (n-1)*fraction."""
    position = (len(sorted_values) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (position - low) * (sorted_values[high] - sorted_values[low])


def plan_summary(observations, plan, reference, slack):
    names = validate_observations(observations)
    validate_slack(slack)
    if plan not in names or reference not in names:
        raise ValueError("plan and reference must occur in every block")
    times = [observations[block][plan]["time_ms"] for block in BLOCKS]
    energies = [observations[block][plan]["energy_j"] for block in BLOCKS]
    reference_times = [observations[block][reference]["time_ms"] for block in BLOCKS]
    deadline = (1 + slack) * median(reference_times)
    time = median(times)
    return {
        "time_ms": time,
        "energy_j": median(energies),
        "deadline_ms": deadline,
        "deadline_margin_pct": 100 * (time / deadline - 1),
        "strict_feasible": time <= deadline,
        "paired_blocks_strict": sum(t <= (1 + slack) * r for t, r in zip(times, reference_times)),
        "blocks": len(BLOCKS),
    }


def fixed_pair(observations, dynamic, static, reference, slack):
    """Estimate one prospectively fixed pair, without filtering any blocks.

    Positive energy_difference_pct means dynamic uses less energy. The pointwise
    interval is descriptive with five blocks, not an acceptance/research gate.
    Callers must bind the fixed identities in a real pre-timing role manifest.
    """
    names = validate_observations(observations)
    if dynamic not in names or static not in names or dynamic == static:
        raise ValueError("fixed dynamic/static identities must be distinct present plans")
    dynamic_summary = plan_summary(observations, dynamic, reference, slack)
    static_summary = plan_summary(observations, static, reference, slack)
    dynamic_energies = [observations[block][dynamic]["energy_j"] for block in BLOCKS]
    static_energies = [observations[block][static]["energy_j"] for block in BLOCKS]
    effect = 100 * (1 - median(dynamic_energies) / median(static_energies))
    bootstrap = sorted(
        100 * (1 - median(dynamic_energies[i] for i in sample) / median(static_energies[i] for i in sample))
        for sample in product(range(5), repeat=5)
    )
    return {
        "status": "STATISTICS_ONLY_NOT_FORMAL",
        "comparison": "prospectively_fixed_pair",
        "dynamic": dynamic,
        "static": static,
        "dynamic_summary": dynamic_summary,
        "static_summary": static_summary,
        "energy_difference_pct": effect,
        "feasible_energy_difference_pct": effect
        if dynamic_summary["strict_feasible"] and static_summary["strict_feasible"] else None,
        "pointwise_paired_bootstrap_95_pct": [percentile(bootstrap, 0.025), percentile(bootstrap, 0.975)],
        "bootstrap_resamples": len(bootstrap),
        "interval_scope": "unadjusted fixed-pair interval; no familywise boundary proof; no late-block filtering",
        "benefit_magnitude_gate": None,
        "formal_identity_validation": False,
    }


def empirical_static_pool(observations, dynamic, static_names, reference, slack):
    """Descriptive comparison with every supplied strict-feasible timed static.

    Never supply only a safety-margin-filtered subset. The caller's frozen
    manifest must prove that static_names is the complete declared static set.
    A post-timing winner is not given a fixed-identity confidence interval.
    """
    names = validate_observations(observations)
    static_names = list(static_names)
    if not static_names or len(static_names) != len(set(static_names)):
        raise ValueError("the complete static set must be nonempty and physically deduplicated")
    if dynamic in static_names or not set(static_names).issubset(names):
        raise ValueError("dynamic and static plan identities must be distinct and present")
    dynamic_summary = plan_summary(observations, dynamic, reference, slack)
    static_summaries = {name: plan_summary(observations, name, reference, slack) for name in static_names}
    feasible = [name for name in static_names if static_summaries[name]["strict_feasible"]]
    best = min(feasible, key=lambda name: (static_summaries[name]["energy_j"], name)) if feasible else None
    effect = None if best is None else 100 * (
        1 - dynamic_summary["energy_j"] / static_summaries[best]["energy_j"]
    )
    return {
        "status": "STATISTICS_ONLY_NOT_FORMAL",
        "comparison": "descriptive_measured_strict_static_pool",
        "dynamic": dynamic,
        "dynamic_summary": dynamic_summary,
        "all_static": static_summaries,
        "best_strict_static": best,
        "raw_energy_difference_pct": effect,
        "feasible_energy_difference_pct": effect
        if best is not None and dynamic_summary["strict_feasible"] else None,
        "confidence_interval": None,
        "interval_scope": "post-timing comparator selection; descriptive pool minimum only",
        "benefit_magnitude_gate": None,
        "formal_identity_validation": False,
    }
