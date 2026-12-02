#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Job-body template only. Root sets queue, host=1 and walltime after the real freeze.
set -euo pipefail
: "${OAR_JOB_ID:?existing OAR allocation required}"
: "${BOUNDARY_ROOT:?immutable deployed boundary source root required}"
: "${FREEZE_PATH:?actual frozen_predictions.json required}"
: "${FREEZE_SHA:?full freeze SHA required}"
: "${TIMING_BUDGET_SECONDS:?frozen budget required}"
: "${ALLOCATION_DEADLINE_UTC:?actual scheduler allocation deadline required}"
: "${OUTPUT_ROOT:?fresh retained output directory required}"
: "${PROBE_BINDING:?existing compiled node probe binding required}"
: "${PROBE_BINDING_SHA:?full node probe binding SHA required}"
: "${PROCESS_TIMEOUT_SECONDS:=600}"
entry_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
module load cuda-toolkit/12.9.1
cuda_root=$(dirname "$(dirname "$(command -v nvcc)")")
library_path="${cuda_root}/lib64:/usr/lib/x86_64-linux-gnu:/usr/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
smi=$(command -v nvidia-smi)
smi_sha=$(sha256sum "$smi" | cut -d' ' -f1)
finish() {
 local rc=$?
 trap - EXIT
 if [[ -d ${OUTPUT_ROOT} ]]; then sudo-g5k chmod -R a+rX "${OUTPUT_ROOT}" || true; fi
 exit "${rc}"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
sudo-g5k env PATH="$PATH" LD_LIBRARY_PATH="$library_path" OAR_JOB_ID="$OAR_JOB_ID" \
 CUDA_VISIBLE_DEVICES=0,1,2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID \
 python3 -B "${entry_dir}/run_allocation.py" \
 --boundary-root "$BOUNDARY_ROOT" --freeze "$FREEZE_PATH" --freeze-sha256 "$FREEZE_SHA" \
 --probe-binding "$PROBE_BINDING" --probe-binding-sha256 "$PROBE_BINDING_SHA" \
 --nvidia-smi "$smi" --nvidia-smi-sha256 "$smi_sha" \
 --budget-seconds "$TIMING_BUDGET_SECONDS" --allocation-deadline-utc "$ALLOCATION_DEADLINE_UTC" \
 --process-timeout-seconds "$PROCESS_TIMEOUT_SECONDS" --output "$OUTPUT_ROOT" --execute
