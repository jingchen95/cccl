#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Slurm job (Minerva, one L40S node, long partition): ONE complete tiled-QR campaign run on the L40S (run_qr_chain_minerva.sh):
# reference check -> verified calibration plan -> singleton calibration -> materialization (HEFT family) -> CPU re-score,
# re-selection, freeze -> 5 timing blocks -> analysis. PREPARED 2026-10-30, NOT SUBMITTED: needs (a) planned_cholesky built on
# Minerva from the current source (build-minerva-qr, --qr-buffers region) with its sha exported as QR_BINARY_SHA below,
# (b) the qr_campaign_20261029 directory and the updated region_scheduler_sim synced into the Minerva checkout,
# (c) the A100 chain (2242607) read first. L40S QR is ~8x slower than the A100 (reference 54 s per replay): 3 h budget.
#   sbatch uranus_qr_chain.sbatch
#SBATCH --job-name=qr-chain-l40s
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/qr_campaign_20261029/results/slurm-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/qr_campaign_20261029/results/slurm-%j.stderr.log
set -euo pipefail
export QR_BINARY_SHA=392942367a1d9a7bfa0290016d07d905bb6f718831c6113caaca34447d93764e  # build-minerva-qr, source 19841827 (2026-10-31)
export QR_BUFFERS=region
repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study="${repo_root}/research_spikes/qr_campaign_20261029"
top="${study}/results/chain_${SLURM_JOB_ID}"
cd "${repo_root}"
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
nvidia-smi -L || { echo "NVML unusable on $(hostname)" >&2; exit 3; }
processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z ${processes} ]] || { echo "unexpected GPU processes: ${processes}" >&2; exit 1; }
sudo -n true || { echo "no root for clocks" >&2; exit 5; }
test ! -e "${top}" || { echo "Refusing to overwrite ${top}" >&2; exit 2; }
[[ ${QR_BINARY_SHA} != REPLACE_AFTER_MINERVA_BUILD ]] || { echo "QR_BINARY_SHA not set: build first" >&2; exit 4; }
bash "${study}/run_qr_chain_minerva.sh" "${top}"
