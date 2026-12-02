#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Cholesky 16x16 x 4096 on the L40S (2026-11-02, P2 of PROTOCOL_NEXT_ROUND_20261101), derived from run_qr_chain_minerva.sh: one complete QR campaign run on a whole L40S node (user order 2026-10-29: reference correctness + memory check -> calibration
# -> candidate verification with structure export -> CPU re-score / re-select / freeze -> formal timing -> analysis), every
# step gated on the previous one. Nothing is read as a result before the freeze; the CPU steps run on the node with the
# shipped simulator tree (~/g5k/cpu_tree/research_spikes).
#   usage: run_qr_chain_g5k.sh OUTPUT_TOP      (env: BLOCKS=5)
set -euo pipefail
top=$1; repo_root=${QR_REPO_ROOT:-/data/users/chjing/cccl-cudastf-region-spike-d10a88a}; study="${repo_root}/research_spikes/cholesky_l40s_chain_20261102"; cpu="${repo_root}/research_spikes"
blocks=${BLOCKS:-5}
mkdir -p "${top}"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
export PYTHONPATH="${cpu}/region_scheduler_sim"
# on Minerva the campaign directory already sits inside the research_spikes tree (../region_scheduler_sim resolves)
scripts="${repo_root}/research_spikes/qr_campaign_20261029"  # the shared chain scripts (calibrate/freeze/analyze with --factorization)
py() { python3 -I "${scripts}/$1" "${@:2}"; }

log "step 0: reference plan heft_k4_fmax -- correctness and memory (verify, 1 measured replay)"
PLAN_FILTER='heft_k4_fmax\.csv$' VERIFY=1 bash "${study}/run_chol_minerva.sh" "${top}/step0_reference" "${study}/plans_l40s_heft_fit" 1 \
  || { log "STOP: the reference plan does not run (OOM or verification failure): see ${top}/step0_reference"; exit 10; }

log "step 1a: calibration plan heft1_k4_fmax (one task per region) -- verified first (verification adds check-copy tasks to the regions)"
PLAN_FILTER='heft1_k4_fmax\.csv$' VERIFY=1 bash "${study}/run_chol_minerva.sh" "${top}/step1a_calibration_verify" "${study}/plans_l40s_heft1" 1 \
  || { log "STOP: the calibration plan does not verify"; exit 11; }
log "step 1b: calibration replay WITHOUT verification (singleton regions), 1 warm-up + 2 measured replays"
PLAN_FILTER='heft1_k4_fmax\.csv$' bash "${study}/run_chol_minerva.sh" "${top}/step1b_calibration" "${study}/plans_l40s_heft1" 2 \
  || { log "STOP: calibration replay failed"; exit 11; }
py calibrate_qr.py --factorization cholesky "${top}/step1b_calibration/runs/heft1_k4_fmax" --platform L40S --plan "${study}/plans_l40s_heft1/heft1_k4_fmax.csv" --tile 4096 \
   --out "${top}/calibration.json" 2>&1 | grep -v profiles_chuc_tile4096_trsm || { log "STOP: calibration failed"; exit 12; }
test -f "${top}/calibration.json" || { log "STOP: no calibration.json"; exit 12; }

log "step 2: materialization -- every fitting candidate, verified, 2 measured replays, structure exported"
families=""
for fam in heft own; do  # Cholesky L40S: HEFT main family, owner-balanced control family
  if VERIFY=1 bash "${study}/run_chol_minerva.sh" "${top}/materialize/${fam}" "${study}/plans_l40s_${fam}_fit" 2; then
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
for fam in ${families}; do ln -sfn "${study}/plans_l40s_${fam}_fit" "${view}/plans_l40s_${fam}"; done
py freeze_qr.py --factorization cholesky --campaign "${view}" --materialize "${top}/materialize" --platform L40S --input dft_16x16_tile4096 \
   --families ${families} --calibration "${top}/calibration.json" --blocks "${blocks}" --binary-sha "${QR_BINARY_SHA:0:16}" --out "${top}/freeze" 2>&1 | grep -v profiles_chuc_tile4096_trsm \
   || { log "STOP: freeze refused"; exit 14; }
test -f "${top}/freeze/frozen_predictions.json" || { log "STOP: no frozen predictions"; exit 14; }

log "step 4: formal timing -- ${blocks} blocks of the selected plans + controls, 1 warm-up + 1 measured, per-block order"
# per-family timing lists from the freeze: a plan is timed only from the family that materialized it (default_k4 is in
# both sets; filtering by basename over both families timed it twice per block and the analyser rejects that)
for b in $(seq 1 "${blocks}"); do
  for fam in ${families}; do
    list="${top}/freeze/timing_plans_${fam}.txt"
    [[ -s ${list} ]] || continue
    filter="/($(paste -sd'|' "${list}"))\\.csv\$"  # exact basenames of this family's frozen timing plans
    SHUF_SEED=${b} PLAN_FILTER="${filter}" bash "${study}/run_chol_minerva.sh" "${top}/block_${b}/${fam}" "${study}/plans_l40s_${fam}_fit" 1 || log "BLOCK_FAILED ${b} ${fam}"
  done
done

log "step 5: analysis"
if py analyze_qr.py "${top}" "${top}/freeze" > "${top}/analysis.txt" 2>&1; then
  cat "${top}/analysis.txt"; log "CHOL_CHAIN done: ${top}"
else
  cat "${top}/analysis.txt"; log "CHOL_CHAIN FAILED at the analysis: NOT A FORMAL RESULT (${top})"; exit 15
fi
