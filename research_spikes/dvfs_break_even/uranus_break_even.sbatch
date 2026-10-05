#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#SBATCH --job-name=dvfs-break-even
#SBATCH --partition=long
#SBATCH --nodelist=uranus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/dvfs_break_even/results/break-even-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/dvfs_break_even/results/break-even-%j.stderr.log
set -euo pipefail
repo=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study="${repo}/research_spikes/dvfs_break_even"
result="${study}/results/break_even_${SLURM_JOB_ID}"
mkdir "${result}"
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
reset_clocks() { sudo -n /usr/bin/nvidia-smi -i 0,1,2,3 -rgc >/dev/null 2>&1 || true; }
trap reset_clocks EXIT INT TERM
if [[ -n $(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader) ]]; then
  echo 'Refusing contaminated exclusive allocation' >&2; exit 1
fi
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,power.limit,enforced.power.limit --format=csv >"${result}/allocation.csv"
scontrol show job "${SLURM_JOB_ID}" >"${result}/slurm_allocation.txt"
sha256sum "${repo}/research_spikes/gnn_dlrm_full_dag/src/planned_mixed_dags.cu" \
  "${study}/"*.py "${study}/p2p_probe.cu" "${study}/uranus_break_even.sbatch" \
  "${repo}/cudax/include/cuda/experimental/__stf/graph/planned_graph_ctx.cuh" >"${result}/source_sha256.txt"
bash "${repo}/research_spikes/cholesky_phase3b/scripts/audit_uranus_p2p.sh" \
  "${repo}/research_spikes/cholesky_phase3b/build-minerva" "${result}/p2p_audit"
binary="${study}/build-minerva/planned_mixed_dags"
sha256sum "${binary}" "${study}/build-minerva/dvfs_p2p_probe" >"${result}/binary_sha256.txt"
# Default GNN path regression: no new island/application-only options.
legacy_plan="${repo}/research_spikes/gnn_dlrm_full_dag/results/measurement_repair_v2_272179/plans/gnn_4p_target_2_5ms_stage_wave_wave2_g1_heterogeneous.csv"
for mode in default_smoke error_probe; do
  temporary=$(sudo -n mktemp -d /tmp/dvfs-break-even-gate.XXXXXX)
  extra=(--verify)
  if [[ ${mode} == error_probe ]]; then extra=(--test-fail-after-first-replay); fi
  set +e
  sudo -n env CUDA_VISIBLE_DEVICES=0,1,2,3 LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:/lib/x86_64-linux-gnu" \
    "${binary}" --workload gnn --plan "${legacy_plan}" --results-dir "${temporary}" \
    --transport direct --warmup 0 --repetitions 1 --energy-batch-repetitions 10 \
    --energy-window-ms 1000 --energy-max-window-ms 5000 --gnn-partitions 4 --gnn-rows 32768 \
    --gnn-nnz-per-row 32 --gnn-spmm-features 128 --gnn-gemm-output-width 256 --skip-graph-dot "${extra[@]}" \
    >"${result}/${mode}.stdout.log" 2>"${result}/${mode}.stderr.log"
  status=$?
  set -e
  sudo -n chmod -R a+rX "${temporary}"
  cp -a "${temporary}" "${result}/${mode}"
  if [[ ${mode} == error_probe ]]; then
    [[ ${status} -eq 1 ]] && grep -q '^clocks_reset=true$' "${result}/${mode}/error_path_clock_reset.txt"
  else
    [[ ${status} -eq 0 ]] && grep -q '^status=PASS$' "${result}/${mode}/summary.txt"
    grep -q '^clocks_reset=true$' "${result}/${mode}/summary.txt"
  fi
  reset_clocks
done
python3 -B "${study}/generate_plans.py" --output "${result}/plans_g1" --gpus 1
python3 -B "${study}/run_cases.py" --manifest "${result}/plans_g1/manifest.csv" --binary "${binary}" --output "${result}/runs"
# Select only short / crossover-adjacent (or medium if absent) / long.
python3 -B "${study}/analyze.py" --root "${result}" --output "${result}/g1_analysis" --select-g2 "${result}/g2_steps.txt"
read -r -a selected_steps <"${result}/g2_steps.txt"
python3 -B "${study}/generate_plans.py" --output "${result}/plans_g2" --gpus 2 --steps "${selected_steps[@]}"
python3 -B "${study}/run_cases.py" --manifest "${result}/plans_g2/manifest.csv" --binary "${binary}" --output "${result}/runs"
python3 -B "${repo}/research_spikes/gnn_dlrm_full_dag/scripts/analyze_repaired.py" \
  --results-root "${result}/runs" --output "${result}/repair_gate"
python3 -B - "${result}/repair_gate/measurement_repair_v2_audit.csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
if not rows or any(row["status"] != "PASS" for row in rows):
    raise SystemExit("Focused measurement repair gate failed; raw preserved")
PY
mkdir "${result}/p2p"
# Same relevant directions/sizes. Unlocked reproduces the old state; 1755
# matches validation 272179. 1500 matches the new three-state MID.
for clock in 0 1500 1755; do
  for bytes in 33554432 67108864 134217728; do
    for src in 1 2 3; do
      reset_clocks
      stem="s${src}_d0_b${bytes}_f${clock}"
      temporary=$(sudo -n mktemp -d /tmp/dvfs-break-even-p2p.XXXXXX)
      sudo -n env CUDA_VISIBLE_DEVICES=0,1,2,3 LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:/lib/x86_64-linux-gnu" \
        "${study}/build-minerva/dvfs_p2p_probe" "${src}" 0 "${bytes}" "${clock}" "${temporary}/samples.csv" \
        >"${result}/p2p/${stem}.stdout.log" 2>"${result}/p2p/${stem}.stderr.log"
      sudo -n chmod -R a+rX "${temporary}"
      cp -p "${temporary}/samples.csv" "${result}/p2p/${stem}.csv"
      printf '%s\n' "${temporary}" >"${result}/p2p/${stem}.raw_temporary_path.txt"
      grep -q 'content_verified=true clocks_reset=1' "${result}/p2p/${stem}.stdout.log"
      reset_clocks
    done
  done
done
python3 -B "${study}/analyze.py" --root "${result}" --output "${result}/derived" \
  --dlrm-raw "${repo}/research_spikes/gnn_dlrm_full_dag/results/measurement_repair_v2_272179/runs" \
  --legacy-p2p "${repo}/research_spikes/gnn_dlrm_full_dag/results/dlrm_p2p_258701/curve/transfer_summary.csv"
echo PASS >"${result}/status.txt"
