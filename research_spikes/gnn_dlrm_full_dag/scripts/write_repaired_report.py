#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Recompute v2 tables, figures and report together from immutable raw inputs.

The old in-place analyzer and unsupported legacy report claims are retired.
Use --results-root ROOT --output NEW_DIRECTORY [--p2p-profile CSV].
"""

from measurement_repair_v2 import main

if __name__ == "__main__":
    main()
