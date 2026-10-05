#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

readonly script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly spike_dir="$(cd "${script_dir}/.." && pwd)"
readonly build_dir="${BUILD_DIR:-${spike_dir}/build-phase3a-host}"
readonly cxx_compiler="${CXX:-c++}"

mkdir -p "${build_dir}"
"${cxx_compiler}" \
  -std=c++20 \
  -Wall \
  -Wextra \
  -Wpedantic \
  -Werror \
  "${spike_dir}/oracle/plan_oracle.cpp" \
  "${spike_dir}/test/phase3a_oracle_validation.cpp" \
  -o "${build_dir}/phase3a_oracle_validation"

echo "Built host-only Phase 3A oracle in ${build_dir}"
