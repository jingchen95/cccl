#!/usr/bin/env bash

#SBATCH --job-name=measure-gate
#SBATCH --partition=long
#SBATCH --nodelist=uranus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/results/measure-gate-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/results/measure-gate-%j.stderr.log

set -euo pipefail
repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study_dir="${repo_root}/research_spikes/gnn_dlrm_full_dag"
result_dir="${study_dir}/results/measurement_gate_${SLURM_JOB_ID}"
mkdir -p "${result_dir}"
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
python3 "${study_dir}/scripts/generate_crossover_plans.py" --output-dir "${study_dir}/plans_crossover"
export CROSSOVER_PLAN_FILTER='^gnn_4p_target_15_25ms_stage_wave_wave2_g1_heterogeneous$'
export CROSSOVER_ENERGY_BATCH_REPETITIONS=1
export CROSSOVER_REPETITIONS=1
export CROSSOVER_WARMUP=0
bash "${study_dir}/scripts/run_crossover_plans.sh" "${result_dir}/plans"
echo PASS >"${result_dir}/status.txt"
