#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Small companion for six-significant-digit timestamps; changes no raw data."""
import math


def rounding_interval(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("finite nonnegative printed timestamp required")
    quantum = 0.0 if value == 0 else 10.0 ** (math.floor(math.log10(value)) - 5)
    return {"printed_ms": value, "quantum_ms": quantum,
            "possible_true_ms": [max(0.0, value - quantum / 2), value + quantum / 2]}


def switch_precision(start_ms, return_ms, cost_ms):
    start, returned, cost = map(rounding_interval, (start_ms, return_ms, cost_ms))
    slo, shi = start["possible_true_ms"]
    rlo, rhi = returned["possible_true_ms"]
    clo, chi = cost["possible_true_ms"]
    duration = [max(0.0, rlo - shi), rhi - slo]
    return {"request_start": start, "request_return": returned, "call_duration": cost,
            "possible_duration_from_endpoints_ms": duration,
            "consistent_with_printed_precision": max(duration[0], clo) <= min(duration[1], chi),
            "interpretation": "rounding intervals only; no corrected raw timestamps or accepted-run verdict"}


def lag_precision(return_ms, query_start_ms, query_end_ms, *, next_request_ms=None):
    """Bound the existing match; ambiguity means search later samples separately.

    Query brackets already use17-digit host timestamps. A query starting after
    the printed return is not necessarily after the true return. No clock
    residency or instantaneous application is proved here.
    """
    returned = rounding_interval(return_ms)
    start, end = float(query_start_ms), float(query_end_ms)
    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start <= end:
        raise ValueError("finite ordered query bracket required")
    lo, hi = returned["possible_true_ms"]
    certain_post = start >= hi
    certain_before_next = (next_request_ms is None
                           or end <= rounding_interval(next_request_ms)["possible_true_ms"][0])
    return {"printed_return_ms": returned["printed_ms"],
            "possible_true_return_ms": returned["possible_true_ms"],
            "original_nominal_lag_ms": end - returned["printed_ms"],
            "conservative_observed_lag_upper_ms": max(0.0, end - lo),
            "certain_post_return_query": certain_post,
            "certain_before_next_request": certain_before_next,
            "eligible_without_rounding_ambiguity": certain_post and certain_before_next,
            "interpretation": "observed-query bound only; retain original nominal observation; ambiguous queries cannot certify a post-return match"}
