#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#SBATCH --job-name=measure-repair-v2
#SBATCH --partition=long
#SBATCH --nodelist=uranus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/results/repair-v2-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/results/repair-v2-%j.stderr.log

set -euo pipefail
repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study_dir="${repo_root}/research_spikes/gnn_dlrm_full_dag"
result_dir="${study_dir}/results/measurement_repair_v2_${SLURM_JOB_ID}"
mkdir "${result_dir}"
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
library_path="${CONDA_PREFIX}/lib:/lib/x86_64-linux-gnu"
reset_clocks() { sudo -n /usr/bin/nvidia-smi -i 0,1,2,3 -rgc >/dev/null 2>&1 || true; }
trap reset_clocks EXIT INT TERM
nvidia-smi --query-gpu=index,name,pci.bus_id,uuid,power.limit,enforced.power.limit --format=csv >"${result_dir}/allocation.csv"
if [[ -n $(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader) ]]; then
  echo 'Refusing contaminated exclusive allocation' >&2
  exit 1
fi
bash "${study_dir}/scripts/build.sh"
bash "${repo_root}/research_spikes/cholesky_phase3b/scripts/audit_uranus_p2p.sh" \
  "${repo_root}/research_spikes/cholesky_phase3b/build-minerva" "${result_dir}/p2p_audit"
python3 -B "${study_dir}/scripts/generate_compact_v2.py" --output "${result_dir}/plans"
# Exercise an error AFTER real clock control and graph replay; executor
# destruction must reset clocks during unwinding, not just on normal exit.
probe_dir=$(sudo -n mktemp -d /tmp/measurement_repair_v2_error.XXXXXX)
set +e
sudo -n env CUDA_VISIBLE_DEVICES=0,1,2,3 LD_LIBRARY_PATH="${library_path}" \
  "${study_dir}/build-minerva/planned_mixed_dags" --workload gnn \
  --plan "${result_dir}/plans/gnn_4p_target_2_5ms_stage_wave_wave2_g1_heterogeneous.csv" \
  --results-dir "${probe_dir}" --transport direct --warmup 0 --repetitions 1 \
  --gnn-partitions 4 --gnn-rows 32768 --gnn-nnz-per-row 32 --gnn-spmm-features 128 \
  --gnn-gemm-output-width 256 --skip-graph-dot --test-fail-after-first-replay \
  >"${result_dir}/error_probe.stdout.log" 2>"${result_dir}/error_probe.stderr.log"
probe_status=$?
set -e
sudo -n chmod -R a+rX "${probe_dir}"
cp -a "${probe_dir}" "${result_dir}/error_probe_raw"
if [[ ${probe_status} -ne 1 ]] || ! grep -q '^clocks_reset=true$' "${result_dir}/error_probe_raw/error_path_clock_reset.txt"; then
  echo 'Error-path clock-reset gate failed' >&2
  exit 1
fi
reset_clocks
while IFS=, read -r plan_id workload plan_file partitions rows nnz features output_width; do
  output_width=${output_width//$'\r'/}
  for mode in verification measurement; do
    destination="${result_dir}/runs/${plan_id}/${mode}"
    mkdir -p "${destination}"
    temporary_dir=$(sudo -n mktemp -d /tmp/measurement_repair_v2.XXXXXX)
    extra=()
    if [[ ${mode} == verification ]]; then extra+=(--verify); fi
    if [[ ${workload} == gnn ]]; then
      extra+=(--gnn-partitions "${partitions}" --gnn-rows "${rows}" --gnn-nnz-per-row "${nnz}" \
        --gnn-spmm-features "${features}" --gnn-gemm-output-width "${output_width}")
    fi
    set +e
    sudo -n env CUDA_VISIBLE_DEVICES=0,1,2,3 LD_LIBRARY_PATH="${library_path}" \
      "${study_dir}/build-minerva/planned_mixed_dags" --workload "${workload}" \
      --plan "${result_dir}/plans/${plan_file}" --results-dir "${temporary_dir}" --transport direct \
      --warmup 1 --repetitions 5 --energy-batch-repetitions 10 --energy-window-ms 1000 \
      --energy-max-window-ms 5000 --skip-graph-dot "${extra[@]}" \
      >"${destination}/stdout.log" 2>"${destination}/stderr.log"
    status=$?
    set -e
    sudo -n chmod -R a+rX "${temporary_dir}"
    cp -a "${temporary_dir}/." "${destination}/"
    # Keep privileged temporary raw files intact; never delete them.
    printf '%s\n' "${temporary_dir}" >"${destination}/raw_temporary_path.txt"
    reset_clocks
    if [[ ${status} -ne 0 ]]; then exit "${status}"; fi
  done
done < <(tail -n +2 "${result_dir}/plans/manifest.csv")
python3 -B "${study_dir}/scripts/analyze_repaired.py" --results-root "${result_dir}/runs" \
  --output "${result_dir}/derived" \
  --p2p-profile "${study_dir}/results/dlrm_p2p_258701/curve/transfer_summary.csv"
python3 -B - "${result_dir}/derived/measurement_repair_v2_audit.csv" <<'PY'
import csv, sys
with open(sys.argv[1], newline="") as source:
    rows = list(csv.DictReader(source))
if not rows or any(row["status"] != "PASS" for row in rows):
    raise SystemExit("Repair audit gate did not pass; inspect raw/derived output")
PY
echo PASS >"${result_dir}/status.txt"
