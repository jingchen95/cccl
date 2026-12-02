#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Check an OAR-confirmed reservation end without a background publisher."""

import argparse
from datetime import datetime, timezone
import json
import sys


def checked_deadline(end_utc, job_id, budget_seconds, now):
    if job_id <= 0 or budget_seconds <= 0:
        raise ValueError("positive actual OAR job ID and timing budget required")
    end = datetime.fromisoformat(end_utc.replace("Z", "+00:00"))
    if end.tzinfo is None or end.utcoffset() is None:
        raise ValueError("confirmed reservation end must include its timezone")
    end = end.astimezone(timezone.utc)
    remaining = (end - now).total_seconds()
    if remaining < budget_seconds + 75:
        raise ValueError(f"only {remaining:.1f}s remain; need {budget_seconds + 75}s")
    return end, remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end-utc", required=True,
                        help="absolute end of the accepted OAR reservation, never now plus walltime")
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--budget-seconds", type=int, default=24100)
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    end, remaining = checked_deadline(args.end_utc, args.job_id, args.budget_seconds, now)
    print(json.dumps(dict(status="CONFIRMED_RESERVATION_BUDGET_FITS", job_id=args.job_id,
                          observed_utc=now.isoformat(), reservation_end_utc=end.isoformat(),
                          remaining_seconds=remaining, timing_budget_seconds=args.budget_seconds,
                          cleanup_and_probe_seconds=75)), file=sys.stderr, flush=True)
    print(end.isoformat())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
