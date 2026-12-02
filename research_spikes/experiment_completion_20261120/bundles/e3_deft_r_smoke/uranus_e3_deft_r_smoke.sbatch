#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# DEFT-R smoke (2026-11-28). See README.md and run_smoke.sh. One allocation, no requeue. Expected ~40 min
# (13 DEFT processes x ~2.5 min + 2 of ours x ~1.2 min + monitor overhead); limit 1:15.
#SBATCH --job-name=e3-deft-r-smoke
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=01:15:00
#SBATCH --no-requeue
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e3_deft_r_smoke/slurm-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e3_deft_r_smoke/slurm-%j.stderr.log
set -uo pipefail
bundle=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e3_deft_r_smoke
top="${bundle}/results_${SLURM_JOB_ID}"
test ! -e "${top}" || { echo "Refusing to overwrite ${top}" >&2; exit 2; }
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
nvidia-smi -L || { echo "NVML unusable" >&2; exit 3; }
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || { echo "unexpected GPU processes" >&2; exit 1; }
sudo -n true || { echo "no root" >&2; exit 5; }
python3 -c "import pynvml" || { echo "pynvml missing" >&2; exit 5; }
bash "${bundle}/run_smoke.sh" "${top}"
