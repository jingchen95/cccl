#!/usr/bin/env bash

#SBATCH --job-name=lu-qr-dvfs
#SBATCH --partition=debug
#SBATCH --nodelist=uranus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40s:2
#SBATCH --time=00:30:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/lu_qr_dvfs_screening/results/slurm-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/lu_qr_dvfs_screening/results/slurm-%j.stderr.log

set -euo pipefail

repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study_dir="${repo_root}/research_spikes/lu_qr_dvfs_screening"

cd "${repo_root}"
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env

if [[ -z ${CUDA_VISIBLE_DEVICES:-} ]]; then
  echo "Slurm did not provide CUDA_VISIBLE_DEVICES" >&2
  exit 1
fi
export SCREEN_PHYSICAL_GPUS="${CUDA_VISIBLE_DEVICES}"
printf 'slurm_cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES}"

mkdir -p "${study_dir}/results/capture"
printf 'task,tile_size,status\n' >"${study_dir}/results/capture/status.csv"
for tile_size in 1024 2048; do
  for task in LU_GETRF LU_TRSM LU_GEMM QR_GEQRF QR_ORMQR; do
    set +e
    "${study_dir}/build-minerva/lu_qr_graph_capture_smoke" \
      "${task}" 0 "${tile_size}" \
      >"${study_dir}/results/capture/${task}_tile${tile_size}.stdout.log" \
      2>"${study_dir}/results/capture/${task}_tile${tile_size}.stderr.log"
    status=$?
    set -e
    if [[ ${status} -eq 0 ]]; then
      printf '%s,%s,PASS\n' "${task}" "${tile_size}" \
        >>"${study_dir}/results/capture/status.csv"
    else
      printf '%s,%s,UNSUPPORTED\n' "${task}" "${tile_size}" \
        >>"${study_dir}/results/capture/status.csv"
    fi
  done
done

bash "${study_dir}/scripts/run_profiles.sh" \
  screen "${study_dir}/results/tile_screen_1024" 1024
bash "${study_dir}/scripts/run_profiles.sh" \
  screen "${study_dir}/results/tile_screen_2048" 2048
bash "${study_dir}/scripts/run_profiles.sh" full "${study_dir}/results/full" 1024
