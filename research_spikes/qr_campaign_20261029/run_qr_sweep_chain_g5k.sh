#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# A100 QR 'uniform sweep + island controls' job (PROTOCOL_NEXT_ROUND_20261101 §3), the same gated chain as
# run_qr_chain_g5k.sh with one family, plans_a100_heft_sweep_fit (14 plans: HEFT k=4 uniform 1410/1335/1275/1260/1200/1140/1005,
# the model's per-GPU static control at 10 % (returned uniform 1290), dp s5/s10/s15 and dpmean s5/s10/s15 byte-identical to
# the 2242607 materialisation):
#   0 reference heft_k4_uniform_1410 (== heft_k4_fmax CSV) verified;  1a/1b singleton calibration (heft1_k4_fmax);
#   2 verified materialisation of the whole pool, 2 measured replays, structure exported;
#   2b island diagnostic: clock_requests/transitions read (island_diagnostic.py) and ONE traced replay of dp_s10 and dp_s5
#      with an nvidia-smi SM-clock sampler at 20 ms (effective clock per GPU over time) -- informative, outside the timing;
#   3 CPU re-score with own structure + calibration, selection per deadline from the ONE pool, freeze with --time-all;
#   4 formal timing of EVERY pool member, 5 blocks, 1 warm-up + 1 measured, per-block order;  5 analysis.
#   usage: run_qr_sweep_chain_g5k.sh OUTPUT_TOP      (env: BLOCKS=5)
set -euo pipefail
top=$1; study="${HOME}/g5k/qr_campaign_20261029"; cpu="${HOME}/g5k/cpu_tree/research_spikes"
blocks=${BLOCKS:-5}; fam=heft_sweep; pool="${study}/plans_a100_${fam}_fit"
mkdir -p "${top}"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
export PYTHONPATH="${cpu}/region_scheduler_sim"
mkdir -p "${cpu}/qr_campaign_20261029"
cp "${study}"/*.py "${cpu}/qr_campaign_20261029/"
py() { python3 -I "${cpu}/qr_campaign_20261029/$1" "${@:2}"; }
test -d "${pool}" || { log "STOP: ${pool} missing"; exit 9; }
[[ $(ls "${pool}"/*.csv | grep -vc manifest) -eq 14 ]] || { log "STOP: pool must hold the 14 declared plans"; exit 9; }

log "step 0: reference plan heft_k4_uniform_1410 -- correctness and memory (verify, 1 measured replay)"
PLAN_FILTER='heft_k4_uniform_1410\.csv$' VERIFY=1 bash "${study}/run_qr_g5k.sh" "${top}/step0_reference" "${pool}" 1 \
  || { log "STOP: the reference plan does not run: see ${top}/step0_reference"; exit 10; }

log "step 1a: calibration plan heft1_k4_fmax (one task per region) -- verified first"
PLAN_FILTER='heft1_k4_fmax\.csv$' VERIFY=1 bash "${study}/run_qr_g5k.sh" "${top}/step1a_calibration_verify" "${study}/plans_a100_heft1" 1 \
  || { log "STOP: the calibration plan does not verify"; exit 11; }
log "step 1b: calibration replay WITHOUT verification, 1 warm-up + 2 measured replays"
PLAN_FILTER='heft1_k4_fmax\.csv$' bash "${study}/run_qr_g5k.sh" "${top}/step1b_calibration" "${study}/plans_a100_heft1" 2 \
  || { log "STOP: calibration replay failed"; exit 11; }
py calibrate_qr.py "${top}/step1b_calibration/runs/heft1_k4_fmax" --platform A100 --plan "${study}/plans_a100_heft1/heft1_k4_fmax.csv" --tile 4096 \
   --out "${top}/calibration.json" 2>&1 | grep -v profiles_chuc_tile4096_trsm || { log "STOP: calibration failed"; exit 12; }
test -f "${top}/calibration.json" || { log "STOP: no calibration.json"; exit 12; }

log "step 2: materialization of the whole pool -- verified, 2 measured replays, structure exported"
VERIFY=1 bash "${study}/run_qr_g5k.sh" "${top}/materialize/${fam}" "${pool}" 2 || { log "STOP: materialization failed (see failures.txt)"; exit 13; }

log "step 2b: island diagnostic (requests vs planned, confirmed/contradicted) and traced replays of dp_s10 / dp_s5"
py island_diagnostic.py "${top}/materialize/${fam}/runs" "${pool}" heft_k4_dp_s5 heft_k4_dp_s10 heft_k4_dp_s15 heft_k4_dpmean_s15 heft_k4_uniform_1260 \
   > "${top}/materialize/island_diagnostic.txt" 2>&1 || log "WARNING: island diagnostic failed (informative only)"
cat "${top}/materialize/island_diagnostic.txt" || true
mkdir -p "${top}/clock_trace"
for dp in heft_k4_dp_s10 heft_k4_dp_s5; do
  nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,power.draw --format=csv,nounits -lms 20 > "${top}/clock_trace/${dp}.smi.csv" 2>/dev/null &
  smi=$!
  sleep 1
  date -u +%FT%T.%NZ > "${top}/clock_trace/${dp}.start_utc"
  PLAN_FILTER="${dp}\\.csv\$" bash "${study}/run_qr_g5k.sh" "${top}/clock_trace/${dp}" "${pool}" 1 || log "WARNING: traced replay of ${dp} failed (informative only)"
  date -u +%FT%T.%NZ > "${top}/clock_trace/${dp}.end_utc"
  sleep 1; kill "${smi}" 2>/dev/null || true; wait "${smi}" 2>/dev/null || true
done

log "step 3: CPU re-score (own structure + calibration), selection per deadline from the one pool, freeze (--time-all)"
view="${top}/campaign_view"; mkdir -p "${view}"; ln -sfn "${pool}" "${view}/plans_a100_${fam}"
py freeze_qr.py --campaign "${view}" --materialize "${top}/materialize" --platform A100 --input qr_12x12_tile4096 \
   --families ${fam} --reference heft_k4_uniform_1410 --calibration "${top}/calibration.json" --blocks "${blocks}" \
   --binary-sha "${QR_BINARY_SHA:0:16}" --time-all --out "${top}/freeze" 2>&1 | grep -v profiles_chuc_tile4096_trsm \
   || { log "STOP: freeze refused"; exit 14; }
test -f "${top}/freeze/frozen_predictions.json" || { log "STOP: no frozen predictions"; exit 14; }
[[ $(wc -l < "${top}/freeze/timing_plans.txt") -eq 14 ]] || { log "STOP: timing set is not the whole pool"; exit 14; }

log "step 4: formal timing -- ${blocks} blocks of all 14 plans, 1 warm-up + 1 measured, per-block order"
for b in $(seq 1 "${blocks}"); do
  SHUF_SEED=${b} bash "${study}/run_qr_g5k.sh" "${top}/block_${b}/${fam}" "${pool}" 1 || log "BLOCK_FAILED ${b} ${fam}"
done

log "step 5: analysis"
if py analyze_qr.py "${top}" "${top}/freeze" > "${top}/analysis.txt" 2>&1; then
  cat "${top}/analysis.txt"; log "QR_SWEEP_CHAIN done: ${top}"
else
  cat "${top}/analysis.txt"; log "QR_SWEEP_CHAIN FAILED at the analysis: NOT A FORMAL RESULT (${top})"; exit 15
fi
