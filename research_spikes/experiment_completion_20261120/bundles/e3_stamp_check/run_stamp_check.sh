#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# E3 bounded window-stamp check (option (a), 2026-11-21). One L40S node, 4 GPUs. NOT a formal E3 block: no plan selection,
# no comparison with DEFT. Shared case: tiled Cholesky FP64 16x16 tiles of 2048, the E3 pools' plan files.
#   states  F = frozen executor build-minerva-qr (392942367a1d...), as used by 281794/288073
#           N = window-stamp build (e3_window_stamps/build/winstamp), flag OFF
#           S = the same window-stamp build, --window-stamps ON
#   plans   heft_k4_fmax (maximum-clock reference, static) and own_k4_dp_s5 (the E3 pool's most clock-request-intensive
#           plan: 22 per-GPU frequency transitions per replay)
#   step 0  identities (binaries, runner, plans, monitor, estimator, order)
#   step 1  correctness: VERIFY=1 per state x plan (6 processes, own processes, not timed)
#   step 2  3 cycles x 6 items in the frozen ORDER.csv = 18 measured windows (1 warm-up + 1 measured replay per process, as in
#           E3), every item under the same external gpu_monitor.py (10 ms, 4 GPUs) that E3 uses for both systems
#   step 3  analyze_stamp_check.py
# Guard: no new item starts after GUARD_S seconds; unstarted items are reported as NOT_RUN, never silently dropped.
#   usage: run_stamp_check.sh TOP      (called by uranus_e3_stamp_check.sbatch)
set -uo pipefail
top=$1
repo=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
spikes="${repo}/research_spikes"
bundle="${spikes}/experiment_completion_20261120/bundles/e3_stamp_check"
runner="${spikes}/cholesky_l40s_chain_20261102/run_chol_minerva.sh"
frozen_bin="${spikes}/cholesky_phase3b/build-minerva-qr/planned_cholesky"
stamp_bin="${spikes}/experiment_completion_20261120/e3_window_stamps/build/winstamp/planned_cholesky"
monitor=/data/users/chjing/DEFT_paper_071de88/cudax/examples/stf/linear_algebra/gpu_monitor.py
FROZEN_SHA=392942367a1d9a7bfa0290016d07d905bb6f718831c6113caaca34447d93764e
STAMP_SHA=a07a51105ac8a8ab245138d30c6240635244e0a1446ef54f3f5567a428747af7
RUNNER_SHA=9cdf22113ef0e0d8b7ec1614aa12f69fff2538a56be6f51211b764f36b3e2af7
MONITOR_SHA=b044f8f769652b9a6663cd588dd97aa20a96d2b5fbac19e48afe9e272104bc15
GUARD_S=${GUARD_S:-2280} # 38 min after step 0: the last item (~1.5 min worst case) and the analysis still end before 45 min
t_begin=$(date +%s)
mkdir -p "${top}"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "${top}/summary.txt"; }
reset_all() { sudo -n nvidia-smi -rgc >/dev/null 2>&1 || true; }
monitor_start() { MON_PIDS=(); mkdir -p "$1"; for g in 0 1 2 3; do python3 "${monitor}" --monitor --interval 0.01 --output "$1/power_gpu${g}.csv" --gpu-id ${g} > /dev/null 2>> "$1/monitor.err" & MON_PIDS+=($!); done; sleep 2; }
monitor_stop() { sleep 1; for p in "${MON_PIDS[@]}"; do kill -TERM "$p" 2>/dev/null || true; done; sleep 2; for p in "${MON_PIDS[@]}"; do kill -KILL "$p" 2>/dev/null || true; done; sync; }
trap reset_all EXIT
reset_all

log "step 0: identities"
[[ $(sha256sum "${frozen_bin}" | cut -d' ' -f1) == "${FROZEN_SHA}" ]] || { log "STOP: frozen binary"; exit 10; }
[[ $(sha256sum "${stamp_bin}" | cut -d' ' -f1) == "${STAMP_SHA}" ]] || { log "STOP: window-stamp binary"; exit 10; }
[[ $(sha256sum "${runner}" | cut -d' ' -f1) == "${RUNNER_SHA}" ]] || { log "STOP: runner"; exit 10; }
[[ $(sha256sum "${monitor}" | cut -d' ' -f1) == "${MONITOR_SHA}" ]] || { log "STOP: gpu_monitor.py"; exit 10; }
( cd "${bundle}" && sha256sum -c --quiet BUNDLE_MANIFEST.sha256 ) || { log "STOP: bundle files differ from BUNDLE_MANIFEST.sha256"; exit 10; }
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,power.limit,clocks.max.sm --format=csv > "${top}/gpus.txt"
cp "${bundle}/ORDER.csv" "${top}/order_frozen.csv"

# run_item DIR STATE PLAN [VERIFY]
run_item() {
  local d=$1 state=$2 plan=$3 verify=${4:-}
  local fam=heft; [[ ${plan} == own_* ]] && fam=own
  local bin=${frozen_bin} sha=${FROZEN_SHA} extra=""
  [[ ${state} == F ]] || { bin=${stamp_bin}; sha=${STAMP_SHA}; }
  [[ ${state} == S ]] && extra="--window-stamps"
  mkdir -p "${d}"
  echo "state=${state} plan=${plan} binary=${bin} extra_args=${extra} verify=${verify}" > "${d}/item.txt"
  monitor_start "${d}/monitor"
  date +%s.%N > "${d}/process_start_epoch.txt"
  PLANNED_CHOLESKY_BINARY="${bin}" QR_BINARY_SHA="${sha}" EXTRA_ARGS="${extra}" PLAN_FILTER="/${plan}\\.csv\$" VERIFY="${verify}" \
    bash "${runner}" "${d}" "${bundle}/plans_l40s_${fam}_fit" 1 > "${d}.log" 2>&1
  echo $? > "${d}/rc.txt"
  date +%s.%N > "${d}/process_end_epoch.txt"
  monitor_stop
  reset_all
}

log "step 1: correctness (VERIFY=1), every state x plan"
for plan in heft_k4_fmax own_k4_dp_s5; do
  for state in F N S; do
    run_item "${top}/verify/${state}_${plan}" "${state}" "${plan}" 1
    [[ $(cat "${top}/verify/${state}_${plan}/rc.txt") == 0 ]] || log "VERIFY FAILED ${state} ${plan}"
  done
done

log "step 2: 3 cycles x 6 items (frozen ORDER.csv)"
echo "cycle,position,state,plan,status" > "${top}/order_actual.csv"
while IFS=, read -r cycle position state plan; do
  [[ ${cycle} == cycle ]] && continue
  if (( $(date +%s) - t_begin > GUARD_S )); then
    echo "${cycle},${position},${state},${plan},NOT_RUN_GUARD" >> "${top}/order_actual.csv"; log "NOT_RUN (guard) ${cycle} ${position} ${state} ${plan}"; continue
  fi
  run_item "${top}/cycle_${cycle}/${position}_${state}_${plan}" "${state}" "${plan}"
  rc=$(cat "${top}/cycle_${cycle}/${position}_${state}_${plan}/rc.txt")
  echo "${cycle},${position},${state},${plan},rc${rc}" >> "${top}/order_actual.csv"
  [[ ${rc} == 0 ]] || log "FAILED ${cycle} ${position} ${state} ${plan} rc=${rc}"
done < "${bundle}/ORDER.csv"

log "step 3: analysis"
python3 -I "${bundle}/analyze_stamp_check.py" "${top}" --estimator "${bundle}/tools/common_window_energy.py" --out "${top}/analysis" > "${top}/analysis.txt" 2>&1; rc=$?
cat "${top}/analysis.txt" | tee -a "${top}/summary.txt"
log "stamp check done rc=${rc} elapsed_s=$(( $(date +%s) - t_begin ))"
exit ${rc}
