#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# DEFT-R smoke (2026-11-28), one L40S node, 4 GPUs. Validates the DEFT-R build (our adaptation of DEFT Eq. 8) and both
# measurement windows before Codex runs the formal five-block E3 comparison. Not formal data; no plan is selected.
# Case: tiled Cholesky FP64 32768/2048 (16x16 tiles, 816 factorisation tasks). Paper-harness inputs (inputs/, sha-checked).
#   step 0  identities: DEFT-R binary, overlay sources, DEFT tree files, inputs, monitor, estimator, our pinned binary
#   step 1  correctness (CHECK_RESULT=1), every DEFT item in configs.sh VERIFY_ITEMS; the HEFT item also exports the DAG
#           (compared with the paper DOT); energy_aware items write the DEFT-R decision log; oracles write their schedule
#   step 2  timed (CHECK_RESULT=0), TIMED_ITEMS, under the same external monitor
#   step 3  ours: heft_k4_fmax with the pinned window-stamp build (PIN_E3_OUR_SIDE.json), VERIFY=1 then 1 warm-up +
#           1 measured replay with --window-stamps, under the same monitor
#   step 4  analyze_smoke.py (windows through common_window_energy.py, coverage, decision logs, DOT identity)
#   usage: run_smoke.sh TOP      (called by uranus_e3_deft_r_smoke.sbatch)
set -uo pipefail
top=$1
repo=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
spikes="${repo}/research_spikes"
bundle="${spikes}/experiment_completion_20261120/bundles/e3_deft_r_smoke"
deftr="${spikes}/experiment_completion_20261120/e3_deft_r"
bin="${deftr}/build/bin/cudax.cpp17.example.stf.linear_algebra.07-cholesky"
deft=/data/users/chjing/DEFT_paper_071de88
la="${deft}/cudax/examples/stf/linear_algebra"
monitor="${la}/gpu_monitor.py"
runner="${spikes}/cholesky_l40s_chain_20261102/run_chol_minerva.sh"
stamp_bin="${spikes}/experiment_completion_20261120/e3_window_stamps/build/winstamp/planned_cholesky"
our_plans="${spikes}/experiment_completion_20261120/bundles/e3_stamp_check/plans_l40s_heft_fit"
DEFT_R_SHA=2bf32f57a17cb390332797f8c26653ff7860df668dfdf719708c520f43fec73d
STAMP_SHA=a07a51105ac8a8ab245138d30c6240635244e0a1446ef54f3f5567a428747af7
RUNNER_SHA=9cdf22113ef0e0d8b7ec1614aa12f69fff2538a56be6f51211b764f36b3e2af7
MONITOR_SHA=b044f8f769652b9a6663cd588dd97aa20a96d2b5fbac19e48afe9e272104bc15
mkdir -p "${top}"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "${top}/summary.txt"; }
reset_all() { sudo -n nvidia-smi -rgc >/dev/null 2>&1 || true; sudo -n nvidia-smi -rmc >/dev/null 2>&1 || true; sudo -n nvidia-smi -rac >/dev/null 2>&1 || true; }
monitor_start() { MON_PIDS=(); mkdir -p "$1"; for g in 0 1 2 3; do python3 "${monitor}" --monitor --interval 0.01 --output "$1/power_gpu${g}.csv" --gpu-id ${g} > /dev/null 2>> "$1/monitor.err" & MON_PIDS+=($!); done; sleep 2; }
monitor_stop() { sleep 1; for p in "${MON_PIDS[@]}"; do kill -TERM "$p" 2>/dev/null || true; done; sleep 2; for p in "${MON_PIDS[@]}"; do kill -KILL "$p" 2>/dev/null || true; done; sync; }
nl=$(mktemp -d "/tmp/e3_deft_r_${SLURM_JOB_ID:-x}.XXXX"); chmod 0777 "${nl}"
trap 'reset_all; sudo -n rm -rf -- "${nl}" >/dev/null 2>&1 || true' EXIT
reset_all

log "step 0: identities"
[[ $(sha256sum "${bin}" | cut -d' ' -f1) == "${DEFT_R_SHA}" ]] || { log "STOP: DEFT-R binary"; exit 10; }
[[ $(sha256sum "${stamp_bin}" | cut -d' ' -f1) == "${STAMP_SHA}" ]] || { log "STOP: our window-stamp binary"; exit 10; }
[[ $(sha256sum "${runner}" | cut -d' ' -f1) == "${RUNNER_SHA}" ]] || { log "STOP: runner"; exit 10; }
[[ $(sha256sum "${monitor}" | cut -d' ' -f1) == "${MONITOR_SHA}" ]] || { log "STOP: gpu_monitor.py"; exit 10; }
( cd "${deftr}" && sha256sum -c --quiet DEFT_R_MANIFEST.sha256 ) || { log "STOP: DEFT-R sources differ from DEFT_R_MANIFEST.sha256"; exit 10; }
( cd "${bundle}" && sha256sum -c --quiet BUNDLE_MANIFEST.sha256 ) || { log "STOP: bundle files differ from BUNDLE_MANIFEST.sha256"; exit 10; }
[[ $(sha256sum "${la}/07-cholesky.cu" | cut -d' ' -f1) == eafaca10887229b6e16df18e5d4a3e5d2889e6a951975bb148efd1c9dc8e5f80 ]] || { log "STOP: 07-cholesky.cu"; exit 10; }
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,power.limit,clocks.max.sm --format=csv > "${top}/gpus.txt"
source "${bundle}/configs.sh"; declare_configs

run_deft() { # run_deft DIR LABEL CHECK
  local d=$1 label=$2 check=$3 cfgvar="CFG_$2"; mkdir -p "${d}"
  local private="${nl}/$(basename "$(dirname "${d}")")_${label}"; mkdir -p "${private}"; chmod 0777 "${private}"
  local envline=${!cfgvar}; envline=${envline//@IN@/${bundle}/inputs}; envline=${envline//@D@/${private}}
  [[ ${label} == heft && ${check} == 1 ]] && envline="${envline} CUDASTF_DOT_FILE=${private}/dag.dot"
  read -r -a envs <<< "${envline}"
  echo "label=${label} check_result=${check} env=${envline}" > "${d}/item.txt"
  monitor_start "${d}"
  date +%s.%N > "${d}/process_start_epoch.txt"
  ( cd "${la}" && sudo -n env LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES=0,1,2,3 CHECK_RESULT=${check} USER_ALLOC_POOLS_MEM_CAP=0.80 "${envs[@]}" \
      timeout 600s "${bin}" 32768 2048 > "${d}/stdout.txt" 2> "${d}/stderr.txt" ); local rc=$?
  date +%s.%N > "${d}/process_end_epoch.txt"
  monitor_stop
  echo "${rc}" > "${d}/rc.txt"
  sudo -n chmod -R a+rX "${private}" 2>/dev/null || true
  cp -a "${private}/." "${d}/" 2>/dev/null || true
  reset_all
  [[ ${rc} == 0 ]] || log "FAILED ${label} check=${check} rc=${rc}"
}

log "step 1: correctness (CHECK_RESULT=1): ${VERIFY_ITEMS}"
for label in ${VERIFY_ITEMS}; do run_deft "${top}/verify/${label}" "${label}" 1; done
log "step 2: timed (CHECK_RESULT=0): ${TIMED_ITEMS}"
for label in ${TIMED_ITEMS}; do run_deft "${top}/timed/${label}" "${label}" 0; done

log "step 3: ours heft_k4_fmax, pinned window-stamp build"
for kind in verify timed; do
  d="${top}/ours/${kind}"; mkdir -p "${d}"
  monitor_start "${d}/monitor"
  date +%s.%N > "${d}/process_start_epoch.txt"
  PLANNED_CHOLESKY_BINARY="${stamp_bin}" QR_BINARY_SHA="${STAMP_SHA}" EXTRA_ARGS="--window-stamps" PLAN_FILTER='/heft_k4_fmax\.csv$' \
    VERIFY=$([[ ${kind} == verify ]] && echo 1) bash "${runner}" "${d}" "${our_plans}" 1 > "${d}.log" 2>&1
  echo $? > "${d}/rc.txt"
  date +%s.%N > "${d}/process_end_epoch.txt"
  monitor_stop; reset_all
  [[ $(cat "${d}/rc.txt") == 0 ]] || log "FAILED ours ${kind}"
done

log "step 4: analysis"
python3 -I "${bundle}/analyze_smoke.py" "${top}" --bundle "${bundle}" --out "${top}/analysis" > "${top}/analysis.txt" 2>&1; rc=$?
cat "${top}/analysis.txt" | tee -a "${top}/summary.txt"
log "smoke done rc=${rc}"
exit ${rc}
