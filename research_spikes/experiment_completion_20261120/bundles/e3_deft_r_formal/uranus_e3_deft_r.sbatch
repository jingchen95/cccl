#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# E3 formal comparison, DEFT-R version (PREPARED 2026-11-28, NOT SUBMITTED). See README.md and run_e3.sh. Codex submits
# after reading the DEFT-R smoke receipt and writing ../e3_deft_r_smoke/SMOKE_ACCEPTED.txt (run_e3.sh step 0 refuses otherwise).
# Expected: our chain ~35 min + DEFT correctness pass 8 x ~2.5 min + 5 blocks x (8 DEFT x ~2.5 min + <=6 ours x ~1.3 min)
# ~= 3.3 h total (no A0/A1: paper-harness inputs); limit 5 h. One L40S node, 4 GPUs, root for clocks.
#SBATCH --job-name=e3-deft-r-l40s
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e3_deft_r_formal/slurm-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e3_deft_r_formal/slurm-%j.stderr.log
set -uo pipefail
bundle=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e3_deft_r_formal
top="${bundle}/results_${SLURM_JOB_ID}"
test ! -e "${top}" || { echo "Refusing to overwrite ${top}" >&2; exit 2; }
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
nvidia-smi -L || { echo "NVML unusable" >&2; exit 3; }
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || { echo "unexpected GPU processes" >&2; exit 1; }
sudo -n true || { echo "no root" >&2; exit 5; }
python3 -c "import pynvml" || { echo "pynvml missing" >&2; exit 5; }
bash "${bundle}/run_e3.sh" "${top}"
