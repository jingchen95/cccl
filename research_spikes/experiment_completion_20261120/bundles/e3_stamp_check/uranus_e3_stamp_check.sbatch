#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# E3 bounded window-stamp check (option (a), 2026-11-21). See README.md and run_stamp_check.sh. One allocation, 45 min cap, no
# automatic resubmission. Expected ~15 min (24 processes x ~35 s at tile 2048); conservative bound with the 288073 per-process
# time at tile 4096 (~75 s incl. monitor): ~31 min. A guard stops starting new items after 38 min.
#SBATCH --job-name=e3-stamp-check
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e3_stamp_check/slurm-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e3_stamp_check/slurm-%j.stderr.log
set -uo pipefail
bundle=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e3_stamp_check
top="${bundle}/results_${SLURM_JOB_ID}"
test ! -e "${top}" || { echo "Refusing to overwrite ${top}" >&2; exit 2; }
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
nvidia-smi -L || { echo "NVML unusable" >&2; exit 3; }
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || { echo "unexpected GPU processes" >&2; exit 1; }
sudo -n true || { echo "no root" >&2; exit 5; }
python3 -c "import pynvml" || { echo "pynvml missing" >&2; exit 5; }
bash "${bundle}/run_stamp_check.sh" "${top}"
