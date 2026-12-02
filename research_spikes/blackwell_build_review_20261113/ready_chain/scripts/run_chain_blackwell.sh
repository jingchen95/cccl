#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# One complete gated Blackwell Cholesky job, v2 (private successor of cholesky_l40s_chain_20261102/run_chol_chain_minerva.sh, base
# hash in ../BASE_SOURCES.sha256; PROTOCOL blackwell_cholesky_20261110_review/PROTOCOL.md). Every step is gated on the previous
# one and recorded in OUTPUT_TOP/steps.csv; nothing is read as a result before the freeze:
#   S  entry snapshot: tools / scripts / plans against SNAPSHOT.sha256, the CPU tree against the generation records, the binary
#      against its build manifest (BUILD_MANIFEST; required unless SYNTHETIC=1) -> snapshot.json, re-checked by every tool
#   0a node record (identities, topology, memory.total, power) -> actual-capacity admission of every generated plan
#   0b fixed reference heft_k2_fmax: correctness / capacity (verify)
#   1  singleton calibration heft1_k2_fmax: verified, then 1 warm-up + 2 measured replays WITHOUT verification -> calibration.json
#   1c same-cut clock controls from the calibration (gen_controls.py) -> their admission
#   2  materialization of heft, own and ctl (verify, 2 measured replays) -> actual copy-source check
#   3  structure re-score / re-selection / same-cut controls / frozen per-block order -> freeze
#   4  five blocks, each ONE runner call over the frozen cross-family order, 1 warm-up + 1 measured, batch 1
#   5  analysis (integrity, including the actual run order, before numbers)
#   usage: run_chain_blackwell.sh OUTPUT_TOP
#   env: PLANNED_CHOLESKY_BINARY, BINARY_SHA (64 hex), BUILD_MANIFEST + BUILD_MANIFEST_SHA (64 hex; blackwell_build_20261113), BW_CPU_TREE (research_spikes copy holding the simulator,
#        inputs and cost files; default: the tree around this directory), SYNTHETIC=1 (CPU self-test only)
set -euo pipefail
top=$1
study=$(cd "$(dirname "$0")/.." && pwd)
export BW_CPU_TREE=${BW_CPU_TREE:-$(cd "${study}/.." && pwd)}
tools="${study}/tools"; runner="${study}/scripts/run_chol_blackwell.sh"; plans="${study}/plans"
: "${PLANNED_CHOLESKY_BINARY:?}" "${BINARY_SHA:?}"
[[ ! -e ${top} ]] || { echo "STOP: ${top} exists (one job per output directory)" >&2; exit 2; }
mkdir -p "${top}"; echo "step,exit_code,utc" >"${top}/steps.csv"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
step() { echo "$1,$2,$(date -u +%FT%TZ)" >>"${top}/steps.csv"; }
synth=${SYNTHETIC:+--allow-synthetic}
py() { python3 -I "${tools}/$1" "${@:2}"; }
stop() { step "$1" "$2"; log "STOP: $3"; exit "$2"; }
has_plans() { awk -F, 'NR > 1 && $13 != "" {n++} END {exit n ? 0 : 1}' "$1/manifest.csv"; }

log "step S: entry snapshot (sources, CPU tree ${BW_CPU_TREE}, binary)"
py snapshot.py verify --binary "${PLANNED_CHOLESKY_BINARY}" --binary-sha "${BINARY_SHA}" ${BUILD_MANIFEST:+--build-manifest "${BUILD_MANIFEST}" --build-manifest-sha "${BUILD_MANIFEST_SHA:-}"} \
   --out "${top}/snapshot.json" ${synth} || stop snapshot 8 "entry snapshot refused"
step snapshot 0
snap="${top}/snapshot.json"

log "step 0a: node record and actual-capacity admission"
mkdir -p "${top}/step0_node"
nvidia-smi --query-gpu=index,name,memory.total --format=csv >"${top}/step0_node/gpu_memory.csv" || stop node 9 "nvidia-smi memory query failed"
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,vbios_version,serial,power.limit,enforced.power.limit,power.default_limit,clocks.max.sm --format=csv \
  >"${top}/step0_node/gpu_identity.csv" || stop node 9 "nvidia-smi identity query failed"
nvidia-smi topo -m >"${top}/step0_node/topology.txt" 2>&1 || stop node 9 "nvidia-smi topo failed"
py admit_memory.py "${plans}/plans_blackwell_heft1" "${plans}/plans_blackwell_heft" "${plans}/plans_blackwell_own" \
   --gpu-memory "${top}/step0_node/gpu_memory.csv" --out "${top}/admitted" >"${top}/step0_node/admission.log" 2>&1 || { cat "${top}/step0_node/admission.log"; stop admission 9 "admission refused (capacity record, GPU count/name, or reference/calibration plan does not fit)"; }
step admission 0
adm="${top}/admitted"

log "step 0b: reference heft_k2_fmax -- correctness and capacity (verify)"
PLAN_FILTER='/heft_k2_fmax\.csv$' VERIFY=1 bash "${runner}" "${top}/step0_reference" "${adm}/plans_blackwell_heft" 1 || stop reference 10 "the reference plan does not run (OOM or verification failure)"
step reference 0

log "step 1: calibration plan heft1_k2_fmax verified, then replayed without verification kernels (1 warm-up + 2 measured)"
PLAN_FILTER='/heft1_k2_fmax\.csv$' VERIFY=1 bash "${runner}" "${top}/step1a_calibration_verify" "${adm}/plans_blackwell_heft1" 1 || stop calibration_verify 11 "the calibration plan does not verify"
PLAN_FILTER='/heft1_k2_fmax\.csv$' bash "${runner}" "${top}/step1b_calibration" "${adm}/plans_blackwell_heft1" 2 || stop calibration_replay 11 "calibration replay failed"
py calibrate_chol.py "${top}/step1b_calibration/runs/heft1_k2_fmax" --plan "${adm}/plans_blackwell_heft1/heft1_k2_fmax.csv" --binary-sha "${BINARY_SHA}" \
   --snapshot "${snap}" --out "${top}/calibration.json" ${synth} || stop calibration 12 "calibration refused"
step calibration 0

log "step 1c: same-cut clock controls from the calibration, then their admission"
py gen_controls.py --campaign "${adm}" --calibration "${top}/calibration.json" --snapshot "${snap}" --out "${top}/controls_generated" ${synth} \
  >"${top}/controls_generated.log" 2>&1 || { cat "${top}/controls_generated.log"; stop controls 17 "same-cut controls not generated"; }
py admit_memory.py "${top}/controls_generated/plans_blackwell_ctl" --gpu-memory "${top}/step0_node/gpu_memory.csv" --out "${top}/admitted_ctl" \
  >>"${top}/controls_generated.log" 2>&1 || { cat "${top}/controls_generated.log"; stop controls 17 "control admission refused"; }
step controls 0
ctl="${top}/admitted_ctl"

log "step 2: materialization of heft, own and ctl (verify, 2 measured replays, structure and copy sources exported)"
for fam in heft own ctl; do
  dir="${adm}/plans_blackwell_${fam}"; [[ ${fam} == ctl ]] && dir="${ctl}/plans_blackwell_ctl"
  if [[ ${fam} == ctl ]] && ! has_plans "${dir}"; then log "ctl: every same-cut control equals an admitted plan; nothing to materialize"; continue; fi
  VERIFY=1 bash "${runner}" "${top}/materialize/${fam}" "${dir}" 2 || stop "materialize_${fam}" 13 "materialization of ${fam} failed (every family carries required controls)"
done
{ py copy_source.py --materialize "${top}/materialize" --campaign "${adm}" --families heft own
  if [[ -d ${top}/materialize/ctl ]]; then py copy_source.py --materialize "${top}/materialize" --campaign "${ctl}" --families ctl; fi; } >"${top}/copy_source_check.txt" 2>&1 \
  || { cat "${top}/copy_source_check.txt"; stop copy_source 16 "copy-source MISSING/MISMATCH: no freeze without an explicit explanation/correction"; }
step materialize 0

log "step 3: re-score (own structure + calibration), re-selection, same-cut controls, frozen block order"
py freeze_chol.py --campaign "${adm}" --controls "${ctl}" --materialize "${top}/materialize" --calibration "${top}/calibration.json" \
   --snapshot "${snap}" --binary-sha "${BINARY_SHA}" --out "${top}/freeze" ${synth} || stop freeze 14 "freeze refused"
test -f "${top}/freeze/frozen_predictions.json" || stop freeze 14 "no frozen predictions"
step freeze 0

log "step 4: formal timing, 5 blocks, each in its frozen cross-family order"
for b in 1 2 3 4 5; do
  PLAN_ORDER="${top}/freeze/timing_order_block_${b}.csv" bash "${runner}" "${top}/block_${b}" - 1 || { log "BLOCK_FAILED ${b}"; step "block_${b}" 1; }
done
step timing 0

log "step 5: analysis"
if py analyze_chol.py "${top}" "${top}/freeze" --snapshot "${snap}" ${synth} >"${top}/analysis.txt" 2>&1; then
  cat "${top}/analysis.txt"; step analysis 0; log "CHOL_CHAIN done: ${top}"
else
  cat "${top}/analysis.txt"; stop analysis 15 "analysis refused: NOT A FORMAL RESULT (${top})"
fi
