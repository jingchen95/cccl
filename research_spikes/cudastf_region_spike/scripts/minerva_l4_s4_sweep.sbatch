#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Submit with an explicit node, for example:
#   sbatch --nodelist=ganymede scripts/minerva_l4_s4_sweep.sbatch

#SBATCH --job-name=cudastf-l4-s4
#SBATCH --partition=short
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:L4:2
#SBATCH --output=minerva-l4-s4-%j.stdout.log
#SBATCH --error=minerva-l4-s4-%j.stderr.log

set -euo pipefail

readonly spike_dir="${SLURM_SUBMIT_DIR}"
readonly cccl_dir="$(cd "${spike_dir}/../.." && pwd)"
readonly build_dir="${BUILD_DIR:-${spike_dir}/build-minerva-conda}"
readonly conda_init="${MINERVA_CONDA_INIT:-/data/users/chjing/miniforge3/etc/profile.d/conda.sh}"
readonly conda_env="${MINERVA_CONDA_ENV:-cuda-env}"
readonly repetitions="${S4_REPETITIONS:-20}"

if [[ ! -f "${conda_init}" ]]; then
  echo "Conda initialization script not found: ${conda_init}" >&2
  exit 1
fi
if [[ ! -x "${build_dir}/system_probe" || ! -x "${build_dir}/s4_placement_variants" ]]; then
  echo "Existing spike executables not found in: ${build_dir}" >&2
  exit 1
fi

source "${conda_init}"
conda activate "${conda_env}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

readonly timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
readonly host_name="$(hostname -s)"
readonly visible_devices="${CUDA_VISIBLE_DEVICES:-unset}"
readonly physical_pair="$(printf '%s' "${visible_devices}" | tr ',' '-' | tr -cd '[:alnum:]_.-')"
readonly sweep_root="${spike_dir}/results/l4_node_sweep"
readonly run_dir="${sweep_root}/${timestamp}_${host_name}_${physical_pair}"

mkdir -p "${run_dir}/system" "${run_dir}/s4" "${run_dir}/validation"
exec > >(tee -a "${run_dir}/job.stdout.log") 2> >(tee -a "${run_dir}/job.stderr.log" >&2)

{
  echo "TIMESTAMP_UTC=${timestamp}"
  echo "HOSTNAME=${host_name}"
  echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
  echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST}"
  echo "SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION}"
  echo "CUDA_VISIBLE_DEVICES=${visible_devices}"
  echo "LOGICAL_DEVICE_A=0"
  echo "LOGICAL_DEVICE_B=1"
  echo "S4_REPETITIONS=${repetitions}"
  echo "CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-<unset>}"
  echo "CONDA_PREFIX=${CONDA_PREFIX:-<unset>}"
  echo "NVCC=$(command -v nvcc || true)"
  nvcc --version 2>&1 || true
  echo "HOST_COMPILER=$(command -v c++ || true)"
  c++ --version 2>&1 | sed -n '1,3p' || true
  echo "CCCL_COMMIT=$(git -C "${cccl_dir}" rev-parse HEAD)"
  echo "CCCL_DESCRIBE=$(git -C "${cccl_dir}" describe --tags --always --dirty 2>/dev/null || true)"
  echo "CCCL_STATUS_BEGIN"
  git -C "${cccl_dir}" status --short
  echo "CCCL_STATUS_END"
  if [[ -f "${build_dir}/build_metadata.txt" ]]; then
    echo "BUILD_METADATA_BEGIN"
    sed -n '1,200p' "${build_dir}/build_metadata.txt"
    echo "BUILD_METADATA_END"
  fi
  echo "NVIDIA_SMI_QUERY_BEGIN"
  nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,driver_version --format=csv,noheader || true
  echo "NVIDIA_SMI_QUERY_END"
  echo "NVIDIA_SMI_L_BEGIN"
  nvidia-smi -L || true
  echo "NVIDIA_SMI_L_END"
  echo "SLURM_JOB_DETAIL_BEGIN"
  scontrol show job "${SLURM_JOB_ID}" || true
  echo "SLURM_JOB_DETAIL_END"
} >"${run_dir}/environment.txt"

{
  echo "NVIDIA_SMI_TOPO_M_BEGIN"
  nvidia-smi topo -m || true
  echo "NVIDIA_SMI_TOPO_M_END"
  echo "NVIDIA_SMI_TOPO_P2P_R_BEGIN"
  nvidia-smi topo -p2p r || true
  echo "NVIDIA_SMI_TOPO_P2P_R_END"
  echo "NVIDIA_SMI_TOPO_P2P_W_BEGIN"
  nvidia-smi topo -p2p w || true
  echo "NVIDIA_SMI_TOPO_P2P_W_END"
} >"${run_dir}/topology.txt" 2>&1

{
  echo "logical_id,cuda_visible_token,physical_nvidia_index,pci_bus_id,gpu_uuid,name"
  IFS=',' read -ra devices <<<"${visible_devices}"
  for logical_id in "${!devices[@]}"; do
    token="${devices[${logical_id}]//[[:space:]]/}"
    if [[ "${token}" =~ ^[0-9]+$ ]]; then
      properties="$(nvidia-smi -i "${token}" \
        --query-gpu=index,pci.bus_id,uuid,name --format=csv,noheader,nounits 2>/dev/null || true)"
      echo "${logical_id},${token},${properties}"
    else
      echo "${logical_id},${token},<resolve-from-environment.txt>"
    fi
  done
} >"${run_dir}/logical_physical_map.csv"

system_exit=0
if "${build_dir}/system_probe" --results-dir "${run_dir}/system" \
  >"${run_dir}/system_probe.stdout.log" \
  2>"${run_dir}/system_probe.stderr.log"; then
  system_exit=0
else
  system_exit=$?
fi
if [[ -f "${run_dir}/system/system_probe.json" ]]; then
  cp "${run_dir}/system/system_probe.json" "${run_dir}/system_probe.txt"
fi

s4_exit=0
if "${build_dir}/s4_placement_variants" \
  --results-dir "${run_dir}/s4" \
  --device-a 0 \
  --device-b 1 \
  --repetitions "${repetitions}" \
  >"${run_dir}/s4.stdout.log" \
  2>"${run_dir}/s4.stderr.log"; then
  s4_exit=0
else
  s4_exit=$?
fi

system_status="MISSING"
s4_status="MISSING"
if [[ -f "${run_dir}/system/status.txt" ]]; then
  system_status="$(tr -d '\r\n' <"${run_dir}/system/status.txt")"
fi
if [[ -f "${run_dir}/s4/status.txt" ]]; then
  s4_status="$(tr -d '\r\n' <"${run_dir}/s4/status.txt")"
fi
{
  echo "test,status,exit_code"
  echo "system_probe,${system_status},${system_exit}"
  echo "s4_placement_variants,${s4_status},${s4_exit}"
} >"${run_dir}/run_status.csv"

cp "${run_dir}/s4/summary.jsonl" "${run_dir}/summary.jsonl" 2>/dev/null || true
cp "${run_dir}/s4/placement_variants.csv" "${run_dir}/placement_variants.csv" 2>/dev/null || true
cp "${run_dir}/s4/"*.dot "${run_dir}/" 2>/dev/null || true
cp "${run_dir}/s4/"*_values.csv "${run_dir}/validation/" 2>/dev/null || true
cp "${run_dir}/s4/raw_latency.csv" "${run_dir}/validation/" 2>/dev/null || true

{
  echo "RUN_DIR=${run_dir}"
  echo "SYSTEM_STATUS=${system_status}"
  echo "SYSTEM_EXIT_CODE=${system_exit}"
  echo "S4_STATUS=${s4_status}"
  echo "S4_EXIT_CODE=${s4_exit}"
  if [[ ! -f "${run_dir}/placement_variants.csv" ]]; then
    echo "PLACEMENT_VARIANTS_CSV=not_emitted_by_existing_S4_before_validation_failure"
  fi
} >"${run_dir}/manifest.txt"

echo "L4_SWEEP_RUN_DIR=${run_dir}"
echo "SYSTEM_STATUS=${system_status} SYSTEM_EXIT_CODE=${system_exit}"
echo "S4_STATUS=${s4_status} S4_EXIT_CODE=${s4_exit}"

# A reproduced S4 validation failure is an experimental result, not a batch
# infrastructure failure. Preserve its exit code above and let Slurm complete.
exit 0
