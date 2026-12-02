#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# One complete QR campaign run on a whole chuc node (user order 2026-10-29: reference correctness + memory check -> calibration
# -> candidate verification with structure export -> CPU re-score / re-select / freeze -> formal timing -> analysis), every
# step gated on the previous one. Nothing is read as a result before the freeze; the CPU steps run on the node with the
# shipped simulator tree (~/g5k/cpu_tree/research_spikes).
#   usage: run_qr_chain_g5k.sh OUTPUT_TOP      (env: BLOCKS=5)
set -euo pipefail
top=$1; study="${HOME}/g5k/qr_campaign_20261029"; cpu="${HOME}/g5k/cpu_tree/research_spikes"
blocks=${BLOCKS:-5}
mkdir -p "${top}"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
export PYTHONPATH="${cpu}/region_scheduler_sim"
# the campaign scripts import ../region_scheduler_sim relative to their own location: run them from a copy inside the CPU tree
mkdir -p "${cpu}/qr_campaign_20261029"
cp "${study}"/*.py "${cpu}/qr_campaign_20261029/"
py() { python3 -I "${cpu}/qr_campaign_20261029/$1" "${@:2}"; }

log "step 0: reference plan heft_k4_fmax -- correctness and memory (verify, 1 measured replay)"
PLAN_FILTER='heft_k4_fmax\.csv$' VERIFY=1 bash "${study}/run_qr_g5k.sh" "${top}/step0_reference" "${study}/plans_a100_heft_fit" 1 \
  || { log "STOP: the reference plan does not run (OOM or verification failure): see ${top}/step0_reference"; exit 10; }

log "step 1a: calibration plan heft1_k4_fmax (one task per region) -- verified first (verification adds check-copy tasks to the regions)"
PLAN_FILTER='heft1_k4_fmax\.csv$' VERIFY=1 bash "${study}/run_qr_g5k.sh" "${top}/step1a_calibration_verify" "${study}/plans_a100_heft1" 1 \
  || { log "STOP: the calibration plan does not verify"; exit 11; }
log "step 1b: calibration replay WITHOUT verification (singleton regions), 1 warm-up + 2 measured replays"
PLAN_FILTER='heft1_k4_fmax\.csv$' bash "${study}/run_qr_g5k.sh" "${top}/step1b_calibration" "${study}/plans_a100_heft1" 2 \
  || { log "STOP: calibration replay failed"; exit 11; }
py calibrate_qr.py "${top}/step1b_calibration/runs/heft1_k4_fmax" --platform A100 --plan "${study}/plans_a100_heft1/heft1_k4_fmax.csv" --tile 4096 \
   --out "${top}/calibration.json" 2>&1 | grep -v profiles_chuc_tile4096_trsm || { log "STOP: calibration failed"; exit 12; }
test -f "${top}/calibration.json" || { log "STOP: no calibration.json"; exit 12; }

log "step 2: materialization -- every fitting candidate, verified, 2 measured replays, structure exported"
families=""
for fam in heft ownc ownc1; do
  if VERIFY=1 bash "${study}/run_qr_g5k.sh" "${top}/materialize/${fam}" "${study}/plans_a100_${fam}_fit" 2; then
    families="${families} ${fam}"
  elif [[ ${fam} == heft ]]; then
    log "STOP: materialization of the main family heft failed (see failures.txt)"; exit 13
  else
    log "WARNING: optional control family ${fam} failed to materialize (OOM or verification): dropped from the freeze"
  fi
done
log "families materialized:${families}"

log "step 3: CPU re-score (own structure + calibration), re-selection, freeze"
# freeze_qr expects plans_<platform>_<family>: point it at the fit sets through a campaign view
view="${top}/campaign_view"; mkdir -p "${view}"
for fam in ${families}; do ln -sfn "${study}/plans_a100_${fam}_fit" "${view}/plans_a100_${fam}"; done
py freeze_qr.py --campaign "${view}" --materialize "${top}/materialize" --platform A100 --input qr_12x12_tile4096 \
   --families ${families} --calibration "${top}/calibration.json" --blocks "${blocks}" --binary-sha "${QR_BINARY_SHA:0:16}" --out "${top}/freeze" 2>&1 | grep -v profiles_chuc_tile4096_trsm \
   || { log "STOP: freeze refused"; exit 14; }
test -f "${top}/freeze/frozen_predictions.json" || { log "STOP: no frozen predictions"; exit 14; }

log "step 4: formal timing -- ${blocks} blocks of the selected plans + controls, 1 warm-up + 1 measured, per-block order"
filter="/($(paste -sd'|' "${top}/freeze/timing_plans.txt"))\\.csv\$"  # exact basenames of the frozen timing set
for b in $(seq 1 "${blocks}"); do
  for fam in ${families}; do
    if ls "${study}/plans_a100_${fam}_fit"/*.csv | grep -Eq "${filter}"; then
      SHUF_SEED=${b} PLAN_FILTER="${filter}" bash "${study}/run_qr_g5k.sh" "${top}/block_${b}/${fam}" "${study}/plans_a100_${fam}_fit" 1 || log "BLOCK_FAILED ${b} ${fam}"
    fi
  done
done

log "step 5: analysis"
if py analyze_qr.py "${top}" "${top}/freeze" > "${top}/analysis.txt" 2>&1; then
  cat "${top}/analysis.txt"; log "QR_CHAIN done: ${top}"
else
  cat "${top}/analysis.txt"; log "QR_CHAIN FAILED at the analysis: NOT A FORMAL RESULT (${top})"; exit 15
fi
