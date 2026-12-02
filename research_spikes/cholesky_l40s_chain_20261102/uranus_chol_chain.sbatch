#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Slurm job (Minerva, one L40S node, long partition): ONE complete tiled-Cholesky 16x16 x 4096 campaign run on the L40S
# (run_chol_chain_minerva.sh; P2 of PROTOCOL_NEXT_ROUND_20261101): reference check (heft_k4_fmax, verify) -> verified one-task
# calibration plan -> singleton calibration (POTRF/TRSM/SYRK/GEMM factors) -> verified materialisation of the admitted HEFT (5)
# and owner-balanced (14) plans, 2 replays, structure exported -> CPU re-score with own structure + calibration, selection per
# deadline from the one pool, freeze -> 5 timing blocks of the selections + controls (default_k4, heft_k4_fmax, own_k4_fmax) ->
# analysis. Executor build-minerva-qr (sha 39294236; --factorization cholesky --inline-capture 1, source-stream transfers), the
# same binary as the L40S QR chain 279919. Memory admission at 45 GiB (nvidia-smi 46068 MiB) minus 2 GiB: every plan fits
# (worst GPU 34.1 GiB = default_k4). Submitted 2026-11-10 as 281769 (stopped, see History), resubmitted as 281794.
#   sbatch uranus_chol_chain.sbatch
# History: 281769 (2026-11-10) stopped at the freeze -- cost_calibration/inputs/dft_16x16_tile4096 had never been synced to
#   Minerva; synced and the freeze dry-run on 281769's data passes locally. No timing run was made.
#SBATCH --job-name=chol-chain-l40s
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/cholesky_l40s_chain_20261102/results/slurm-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/cholesky_l40s_chain_20261102/results/slurm-%j.stderr.log
set -euo pipefail
export QR_BINARY_SHA=392942367a1d9a7bfa0290016d07d905bb6f718831c6113caaca34447d93764e  # build-minerva-qr (the runner's sha check reuses this variable name)
repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study="${repo_root}/research_spikes/cholesky_l40s_chain_20261102"
top="${study}/results/chain_${SLURM_JOB_ID}"
cd "${repo_root}"
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
nvidia-smi -L || { echo "NVML unusable on $(hostname)" >&2; exit 3; }
processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z ${processes} ]] || { echo "unexpected GPU processes: ${processes}" >&2; exit 1; }
sudo -n true || { echo "no root for clocks" >&2; exit 5; }
test ! -e "${top}" || { echo "Refusing to overwrite ${top}" >&2; exit 2; }
bash "${study}/run_chol_chain_minerva.sh" "${top}"
