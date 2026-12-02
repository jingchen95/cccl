#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# E3 formal comparison, DEFT-R version (PREPARED 2026-11-28, NOT SUBMITTED; Codex submits after reading the DEFT-R smoke
# receipt). Rebuilt from ../e3_deft_formal (kept unchanged, on hold) with:
#   - DEFT side: DEFT-R build (our adaptation of DEFT Eq. 8, ../../e3_deft/deft_r, binary 2bf32f57) for EVERY DEFT item,
#     paper-harness inputs (inputs/; no A0 calibration and no A1 idle profiling), the 8 paper configurations (configs.sh):
#     native DEFT-R objectives R_time, R_energy, R_edp, R_ed2p, R_e2dp; controls heft, HEFT-G, HEFT-PT (energy)
#   - our side: the pinned window-stamp build (../../e3_window_stamps/PIN_E3_OUR_SIDE.json: a07a5110, --window-stamps) for
#     EVERY run of ours (reference, calibration, materialisation, timing)
#   - both sides: every timed item under the same external gpu_monitor.py (10 ms, 4 GPUs); energy from the same estimator
#     tools/common_window_energy.py (B primary, A sensitivity) over DEFT [KERNEL_START, +ELAPSED] and our stamped window
#   - correctness separate from timing: DEFT CHECK_RESULT=1 pass per configuration before the blocks; timed CHECK_RESULT=0
#   - unchanged protocol: 5 blocks, one single-execution measured window per configuration per block (r = 1)
# Shared case: tiled Cholesky FP64 N=32768, NB=2048 (16x16 tiles, 816 tasks), 4 L40S GPUs. Steps:
#   0 identities   2 DEFT correctness (calibration + checks)   1 our chain at 2048 (281794 protocol) -> freeze
#   3 block order
#   4 five blocks  5 analyze_e3.py
#   usage: run_e3.sh TOP      (called by uranus_e3_deft_r.sbatch)
set -uo pipefail
top=$1
repo=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
spikes="${repo}/research_spikes"
bundle="${spikes}/experiment_completion_20261120/bundles/e3_deft_r_formal"
runner="${spikes}/cholesky_l40s_chain_20261102/run_chol_minerva.sh"
scripts="${spikes}/qr_campaign_20261029"
deftr="${spikes}/experiment_completion_20261120/e3_deft_r"
bin="${deftr}/build/bin/cudax.cpp17.example.stf.linear_algebra.07-cholesky"
deft=/data/users/chjing/DEFT_paper_071de88
la="${deft}/cudax/examples/stf/linear_algebra"
monitor="${la}/gpu_monitor.py"
export PLANNED_CHOLESKY_BINARY="${spikes}/experiment_completion_20261120/e3_window_stamps/build/winstamp/planned_cholesky"
export QR_BINARY_SHA=a07a51105ac8a8ab245138d30c6240635244e0a1446ef54f3f5567a428747af7
export EXTRA_ARGS="--window-stamps"
DEFT_R_SHA=2bf32f57a17cb390332797f8c26653ff7860df668dfdf719708c520f43fec73d
RUNNER_SHA=9cdf22113ef0e0d8
FREEZE_SHA=2a822475bbfd4642
CALIB_SHA=66ca7f01ce277baa
MONITOR_SHA=b044f8f769652b9a6663cd588dd97aa20a96d2b5fbac19e48afe9e272104bc15
BLOCKS=5
mkdir -p "${top}"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "${top}/summary.txt"; }
export PYTHONPATH="${spikes}/region_scheduler_sim"
py() { python3 -I "${scripts}/$1" "${@:2}"; }
reset_all() { sudo -n nvidia-smi -rgc >/dev/null 2>&1 || true; sudo -n nvidia-smi -rmc >/dev/null 2>&1 || true; sudo -n nvidia-smi -rac >/dev/null 2>&1 || true; }
monitor_start() { MON_PIDS=(); mkdir -p "$1"; for g in 0 1 2 3; do python3 "${monitor}" --monitor --interval 0.01 --output "$1/power_gpu${g}.csv" --gpu-id ${g} > /dev/null 2>> "$1/monitor.err" & MON_PIDS+=($!); done; sleep 2; }
monitor_stop() { sleep 1; for p in "${MON_PIDS[@]}"; do kill -TERM "$p" 2>/dev/null || true; done; sleep 2; for p in "${MON_PIDS[@]}"; do kill -KILL "$p" 2>/dev/null || true; done; sync; }
nl=$(mktemp -d "/tmp/e3_deft_r_${SLURM_JOB_ID:-x}.XXXX") || exit 10
trap 'reset_all; sudo -n rm -rf -- "${nl}" >/dev/null 2>&1 || true' EXIT
reset_all

log "step 0: identities"
[[ $(sha256sum "${bin}" | cut -d' ' -f1) == "${DEFT_R_SHA}" ]] || { log "STOP: DEFT-R binary"; exit 10; }
[[ $(sha256sum "${PLANNED_CHOLESKY_BINARY}" | cut -d' ' -f1) == "${QR_BINARY_SHA}" ]] || { log "STOP: our window-stamp binary"; exit 10; }
[[ $(sha256sum "${monitor}" | cut -d' ' -f1) == "${MONITOR_SHA}" ]] || { log "STOP: gpu_monitor.py"; exit 10; }
[[ $(sha256sum "${la}/07-cholesky.cu" | cut -d' ' -f1) == eafaca10887229b6e16df18e5d4a3e5d2889e6a951975bb148efd1c9dc8e5f80 ]] || { log "STOP: DEFT 07-cholesky.cu differs"; exit 10; }
( cd "${deftr}" && sha256sum -c --quiet DEFT_R_MANIFEST.sha256 ) || { log "STOP: DEFT-R sources differ from DEFT_R_MANIFEST.sha256"; exit 10; }
[[ $(sha256sum "${runner}" | cut -c1-16) == "${RUNNER_SHA}" ]] || { log "STOP: runner"; exit 10; }
[[ $(sha256sum "${scripts}/freeze_qr.py" | cut -c1-16) == "${FREEZE_SHA}" ]] || { log "STOP: freeze_qr.py"; exit 10; }
[[ $(sha256sum "${scripts}/calibrate_qr.py" | cut -c1-16) == "${CALIB_SHA}" ]] || { log "STOP: calibrate_qr.py"; exit 10; }
( cd "${bundle}" && sha256sum -c --quiet BUNDLE_MANIFEST.sha256 ) || { log "STOP: bundle files differ from BUNDLE_MANIFEST.sha256"; exit 10; }
test -d "${spikes}/cost_calibration/inputs/dft_16x16_tile2048" || { log "STOP: input dft_16x16_tile2048 not synced"; exit 10; }
acceptance="${spikes}/experiment_completion_20261120/bundles/e3_deft_r_smoke/SMOKE_ACCEPTED.txt"
manifest_sha=$(sha256sum "${bundle}/BUNDLE_MANIFEST.sha256" | cut -d' ' -f1)
grep -Fxq "formal_bundle_manifest_sha256=${manifest_sha}" "${acceptance}" || { log "STOP: the smoke acceptance does not name this formal bundle"; exit 10; }
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,power.limit,clocks.max.sm --format=csv > "${top}/gpus.txt"
source "${bundle}/configs.sh"; declare_configs

prepare_ours() {
log "step 1a: our reference heft_k4_fmax, verify"
PLAN_FILTER='/heft_k4_fmax\.csv$' VERIFY=1 bash "${runner}" "${top}/step0_reference" "${bundle}/plans_l40s_heft_fit" 1 || { log "STOP: reference does not verify"; exit 11; }
log "step 1b: calibration plan heft1_k4_fmax, verify then 1 warm-up + 2 measured"
PLAN_FILTER='/heft1_k4_fmax\.csv$' VERIFY=1 bash "${runner}" "${top}/step1a_calibration_verify" "${bundle}/plans_l40s_heft1" 1 || { log "STOP: calibration plan does not verify"; exit 11; }
PLAN_FILTER='/heft1_k4_fmax\.csv$' bash "${runner}" "${top}/step1b_calibration" "${bundle}/plans_l40s_heft1" 2 || { log "STOP: calibration replay"; exit 11; }
py calibrate_qr.py --factorization cholesky "${top}/step1b_calibration/runs/heft1_k4_fmax" --platform L40S --plan "${bundle}/plans_l40s_heft1/heft1_k4_fmax.csv" --tile 2048 \
   --out "${top}/calibration.json" > "${top}/calibration.log" 2>&1 || { log "STOP: calibration"; exit 12; }
log "step 1c: materialization of both families (verified, 2 replays, structure exported)"
families=""
for fam in heft own; do
  if VERIFY=1 bash "${runner}" "${top}/materialize/${fam}" "${bundle}/plans_l40s_${fam}_fit" 2; then families="${families} ${fam}"
  elif [[ ${fam} == heft ]]; then log "STOP: main family heft failed to materialize"; exit 13
  else log "WARNING: family ${fam} failed to materialize: dropped from the freeze (kept in the record)"; fi
done
log "step 1d: freeze (own structure + calibration)"
view="${top}/campaign_view"; mkdir -p "${view}"
for fam in ${families}; do ln -sfn "${bundle}/plans_l40s_${fam}_fit" "${view}/plans_l40s_${fam}"; done
py freeze_qr.py --factorization cholesky --campaign "${view}" --materialize "${top}/materialize" --platform L40S --input dft_16x16_tile2048 \
   --families ${families} --calibration "${top}/calibration.json" --blocks "${BLOCKS}" --binary-sha "${QR_BINARY_SHA:0:16}" --out "${top}/freeze" > "${top}/freeze.log" 2>&1 \
   || { log "STOP: freeze refused"; cat "${top}/freeze.log"; exit 14; }
test -f "${top}/freeze/frozen_predictions.json" || { log "STOP: no frozen predictions"; exit 14; }
log "   freeze sha256 $(sha256sum "${top}/freeze/frozen_predictions.json" | cut -d' ' -f1)"
}

run_deft() { # run_deft DIR LABEL CHECK   (LABEL is a configs.sh name: heft R_time ... PT_energy)
  local d=$1 label=$2 check=$3 cfgvar="CFG_$2"; mkdir -p "${d}"
  local private="${nl}/$(echo "${d#${top}/}" | tr '/' '_')"; mkdir -p "${private}"
  local envline=${!cfgvar}; envline=${envline//@IN@/${bundle}/inputs}; envline=${envline//@D@/${private}}
  if [[ ${check} == 1 && -n ${VERIFY_STATS:-} ]]; then  # correctness pass: CHECK_RESULT=1 statistics and DAG from step 2a
    envline=${envline//"${bundle}/inputs/cholesky_heft_calibration_l40s.csv"/${VERIFY_STATS}}
    envline=${envline//"${bundle}/inputs/cholesky_32768_2048.dot"/${VERIFY_DAG}}
  fi
  read -r -a envs <<< "${envline}"
  echo "label=${label} check_result=${check} env=${envline}" > "${d}/item.txt"
  monitor_start "${d}"
  date +%s.%N > "${d}/process_start_epoch.txt"
  ( cd "${la}" && sudo -n env LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES=0,1,2,3 CHECK_RESULT=${check} USER_ALLOC_POOLS_MEM_CAP=0.80 "${envs[@]}" \
      timeout 600s "${bin}" 32768 2048 > "${d}/stdout.txt" 2> "${d}/stderr.txt" ); local rc=$?
  date +%s.%N > "${d}/process_end_epoch.txt"
  monitor_stop
  echo "${rc}" > "${d}/rc.txt"
  sudo -n chown -hR "$(id -u):$(id -g)" "${private}" && cp -a "${private}/." "${d}/" || { log "STOP: could not retain DEFT outputs for ${label}"; exit 20; }
  reset_all
}

verify_passed() {
  local dir=$1
  [[ -r ${dir}/rc.txt && $(cat "${dir}/rc.txt") == 0 ]] &&
    grep -qE '^\[PDPOTRF\] ELAPSED: [0-9]' "${dir}/stdout.txt" &&
    [[ -r ${dir}/stderr.txt ]] && ! grep -qF '[POTRS] RESIDUAL' "${dir}/stderr.txt"
}

log "step 2a: DEFT HEFT calibration under CHECK_RESULT=1 (statistics + DAG for the correctness pass only; 281793 A0 step)"
run_deft "${top}/deft_verify/A0_calibration" heft_calib 1
VERIFY_STATS="${top}/deft_verify/A0_calibration/stats.csv"; VERIFY_DAG="${top}/deft_verify/A0_calibration/dag.dot"
verify_passed "${top}/deft_verify/A0_calibration" && [[ -s ${VERIFY_STATS} && -s ${VERIFY_DAG} ]] || { log "STOP: CHECK_RESULT=1 calibration failed or wrote no statistics/DAG"; exit 20; }
log "step 2b: DEFT correctness pass (CHECK_RESULT=1), not timed: ${VERIFY_ITEMS}"
verification_failed=0
for label in ${VERIFY_ITEMS}; do
  run_deft "${top}/deft_verify/${label}" "${label}" 1
  if ! verify_passed "${top}/deft_verify/${label}"; then
    case "$label" in
      G_energy|PT_energy) log "DEFT CONTROL UNVERIFIED ${label}; retain timing for diagnosis only" ;;
      *) log "DEFT VERIFY FAILED ${label}"; verification_failed=1 ;;
    esac
  fi
done
(( verification_failed == 0 )) || { log "STOP: a required DEFT-R/HEFT correctness check failed"; exit 21; }
prepare_ours

log "step 3: freeze the block order"
python3 -I "${bundle}/make_block_orders.py" "${top}/freeze" "${top}/block_orders.json" --blocks "${BLOCKS}" | tee -a "${top}/summary.txt" || { log "STOP: block order"; exit 22; }

log "step 4: ${BLOCKS} blocks"
echo "block,position,item" > "${top}/order_actual.csv"
for b in $(seq 1 "${BLOCKS}"); do
  log "block ${b}"
  pos=0
  for item in $(python3 -c "import json;print(' '.join(json.load(open('${top}/block_orders.json'))['block_orders']['${b}']))"); do
    pos=$((pos + 1)); d="${top}/block_${b}/${pos}_${item}"
    echo "${b},${pos},${item}" >> "${top}/order_actual.csv"
    if [[ ${item} == O_* ]]; then
      plan=${item#O_}
      fam=$(python3 -c "import json;print(json.load(open('${top}/block_orders.json'))['our_plans']['${plan}'])")
      mkdir -p "${d}"; monitor_start "${d}/monitor"
      PLAN_FILTER="/${plan}\\.csv\$" SHUF_SEED=${b} bash "${runner}" "${d}" "${bundle}/plans_l40s_${fam}_fit" 1 > "${d}.log" 2>&1; rc=$?
      monitor_stop; echo "${rc}" > "${d}/rc.txt"; reset_all
      [[ ${rc} == 0 ]] || log "FAILED ${b} ${item}"
    else
      run_deft "${d}" "${item#D_}" 0
      [[ $(cat "${d}/rc.txt") == 0 ]] || log "FAILED ${b} ${item} rc=$(cat "${d}/rc.txt")"
    fi
  done
done

log "step 5: analysis"
python3 -I "${bundle}/analyze_e3.py" "${top}" --estimator "${bundle}/tools/common_window_energy.py" --out "${top}/analysis" > "${top}/analysis.txt" 2>&1; rc=$?
cat "${top}/analysis.txt" | tee -a "${top}/summary.txt"
log "E3 done rc=${rc}"
exit ${rc}
