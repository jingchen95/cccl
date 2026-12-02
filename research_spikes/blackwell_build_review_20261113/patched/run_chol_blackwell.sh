#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Blackwell Cholesky runner (private copy of cholesky_l40s_chain_20261102/run_chol_minerva.sh, base hash in ../BASE_SOURCES.sha256):
# replays plans with planned_cholesky on both GPUs of a Nancy granite node as root (sudo-g5k and the CUDA/NVML library path of
# qr_campaign_20261029/run_qr_g5k.sh, also in ../base), one results directory per plan under OUTPUT_DIR/runs. Fixed by
# blackwell_cholesky_20261110_review/PROTOCOL.md: --transport staged (STAGED_D2H_H2D; never direct_src), --publish none,
# --switch-mode drain and --inline-capture 1, not overridable, no EXTRA_ARGS; the binary and its FULL sha256 are required.
# Two plan selections:
#   PLAN_DIR mode   every plan of PLAN_DIR matching PLAN_FILTER, in a seeded Python shuffle (SHUF_SEED; token order=seeded:<seed>)
#   PLAN_ORDER mode PLAN_DIR is '-', PLAN_ORDER is the freeze's timing_order_block_<b>.csv (index,family,plan,csv): the plans run
#                   exactly in that order across families (token order=frozen:<sha256 of the order file>)
# run_log.csv records every run: index, plan, family, start/end UTC and exit code. environment.txt records runner_sha256 (this
# file), gpu_count / gpu_names / memory.total / power limits / library path; CUDA_DEVICE_ORDER=PCI_BUS_ID; SYNTHETIC=1 marks
# CPU self-test output.
#   usage: run_chol_blackwell.sh OUTPUT_DIR PLAN_DIR|- REPETITIONS
#   env: PLANNED_CHOLESKY_BINARY, BINARY_SHA (64 hex), PLAN_FILTER, PLAN_ORDER, VERIFY=1, SHUF_SEED, LIBRARY_PATH, SYNTHETIC
set -euo pipefail
output_dir=$1; plan_dir=$2; repetitions=$3
binary=${PLANNED_CHOLESKY_BINARY:?set PLANNED_CHOLESKY_BINARY}
expected_sha=${BINARY_SHA:?set BINARY_SHA to the full sha256 of the executor}
[[ ${#expected_sha} -eq 64 ]] || { echo "BINARY_SHA must be the full 64-hex sha256" >&2; exit 3; }
actual_sha=$(sha256sum "${binary}" | cut -d" " -f1)
[[ ${actual_sha} == "${expected_sha}" ]] || { echo "binary ${actual_sha:0:16} is not the declared executor ${expected_sha:0:16}" >&2; exit 3; }
runner_sha=$(sha256sum "$0" | cut -d" " -f1)
if [[ -n ${LIBRARY_PATH:-} ]]; then
  library_path=${LIBRARY_PATH}
else
  cuda_root=$(dirname "$(dirname "$(which nvcc)")"); libdir=$(ls -d "${cuda_root}"/lib64 2>/dev/null || ls -d "${cuda_root}"/lib)
  nvml_so=$( (ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null) | awk '/libnvidia-ml.so.1/ {print $NF; exit}' || true)
  [[ -z ${nvml_so} ]] && nvml_so=$(find /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu -name "libnvidia-ml.so.1" 2>/dev/null | head -1)
  library_path="${libdir}:$(dirname "${nvml_so}"):${LD_LIBRARY_PATH:-}"
fi
gpus=(); while IFS= read -r g; do gpus+=("${g// /}"); done < <(nvidia-smi --query-gpu=index --format=csv,noheader)
all_gpus=$(IFS=,; echo "${gpus[*]}")
gpu_names=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed 's/^ *//; s/ *$//' | paste -sd';' -)
mkdir -p "${output_dir}/runs" "${output_dir}/plans"
# the ordered list: lines "family,csv path"
entries=()
if [[ ${plan_dir} == - ]]; then
  order_file=${PLAN_ORDER:?PLAN_DIR '-' needs PLAN_ORDER}
  order_token="frozen:$(sha256sum "${order_file}" | cut -d" " -f1)"
  cp "${order_file}" "${output_dir}/timing_order.csv"
  while IFS=, read -r idx fam name path; do [[ ${idx} == index ]] && continue; entries+=("${fam},${path}"); done <"${order_file}"
else
  seed=${SHUF_SEED:-1}; order_token="seeded:${seed}"; family=$(basename "${plan_dir}"); family=${family#plans_blackwell_}
  cp "${plan_dir}"/manifest.csv "${output_dir}/"
  while IFS= read -r line; do entries+=("${family},${line}"); done < <(ls "${plan_dir}"/*.csv | grep -v '/manifest\.csv$' | grep -E "${PLAN_FILTER:-.}" \
    | python3 -I -c 'import random, sys; p = sorted(l.rstrip("\n") for l in sys.stdin if l.strip()); random.Random(int(sys.argv[1])).shuffle(p); sys.stdout.write("".join(x + "\n" for x in p))' "${seed}")
fi
if [[ ${#entries[@]} -eq 0 ]]; then echo "FAIL" >"${output_dir}/status.txt"; echo "status=FAIL no plan selected"; exit 1; fi
first=${entries[0]#*,}; workload=$(dirname "${first}")/workload.txt
ntiles=$(sed -n 's/^ntiles=//p' "${workload}"); tile=$(sed -n 's/^tile=//p' "${workload}"); cp "${workload}" "${output_dir}/"
temporary_dir=$(mktemp -d "${TMPDIR:-/tmp}/planned_cholesky.XXXXXX"); chmod 777 "${temporary_dir}"
reset_clocks() { sudo-g5k nvidia-smi -i "${all_gpus}" -rgc >/dev/null 2>&1 || true; }
# Preserve partial diagnostics before removing the root-owned temporary files.
outputs_preserved=0
preservation_failed=0
preserve_outputs() {
  if ! sudo-g5k chmod -R a+rX "${temporary_dir}" || ! cp -a "${temporary_dir}/." "${output_dir}/runs/"; then
    preservation_failed=1
    echo "Could not preserve all outputs; temporary evidence retained at ${temporary_dir}" >&2
    return 1
  fi
  outputs_preserved=1
}
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  reset_clocks
  if [[ -d ${temporary_dir} ]]; then
    if [[ ${outputs_preserved} -eq 1 ]] || { [[ ${preservation_failed} -eq 0 ]] && preserve_outputs; }; then
      sudo-g5k rm -rf -- "${temporary_dir}" >/dev/null 2>&1 || echo "Temporary evidence remains at ${temporary_dir}" >&2
    else
      echo "Temporary evidence retained at ${temporary_dir}" >&2
    fi
  fi
  exit "${rc}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
{ echo "date_utc=$(date -u +%FT%TZ)"; echo "host=$(hostname)"; echo "oar_job_id=${OAR_JOB_ID:-none}"; echo "binary_sha256=${actual_sha}"; echo "runner_sha256=${runner_sha}"
  echo "plan_dir=${plan_dir} ntiles=${ntiles} tile=${tile} repetitions=${repetitions} energy_batch_repetitions=1 switch_mode=drain verify=${VERIFY:-} factorization=cholesky qr_buffers=none transport=staged capture=inline publish=none order=${order_token}"
  echo "gpu_count=${#gpus[@]}"; echo "gpu_names=${gpu_names}"; echo "cuda_device_order=PCI_BUS_ID"; echo "synthetic=${SYNTHETIC:-0}"; echo "library_path=${library_path}"
  nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,memory.total,power.limit,enforced.power.limit,clocks.max.sm --format=csv; } >"${output_dir}/environment.txt"
echo "${#entries[@]} plans x ${repetitions} repetitions, ntiles=${ntiles} tile=${tile}, GPUs ${all_gpus}, transport staged, order ${order_token}"
echo "index,plan,family,start_utc,end_utc,exit_code" >"${output_dir}/run_log.csv"
index=0
for entry in "${entries[@]}"; do
  family=${entry%%,*}; plan=${entry#*,}; name=$(basename "${plan}" .csv); run_dir="${temporary_dir}/${name}"
  cp "${plan}" "${output_dir}/plans/${name}.csv"
  sudo-g5k mkdir -p "${run_dir}"
  start=$(date -u +%FT%TZ); rc=0
  sudo-g5k env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${all_gpus}" LD_LIBRARY_PATH="${library_path}" "${binary}" \
      --plan "${plan}" --results-dir "${run_dir}" --tile-size "${tile}" --ntiles "${ntiles}" \
      --factorization cholesky --inline-capture 1 --publish none --transport staged --switch-mode drain --warmup 1 --repetitions "${repetitions}" \
      --energy-batch-repetitions 1 --skip-graph-dot ${VERIFY:+--verify} >"${temporary_dir}/${name}.log" 2>&1 || rc=$?
  echo "${index},${name},${family},${start},$(date -u +%FT%TZ),${rc}" >>"${output_dir}/run_log.csv"
  if [[ ${rc} -ne 0 ]]; then
    echo "FAILED ${name}: exit ${rc}: $(tail -1 "${temporary_dir}/${name}.log")" | tee -a "${temporary_dir}/failures.txt"
  else
    echo "PASS ${name}: $(tail -1 "${temporary_dir}/${name}.log" | cut -c1-160)"
  fi
  index=$((index + 1))
  reset_clocks
done
preserve_outputs
# status: PASS only when every selected plan ran with exit 0 and produced its directory
expected=${#entries[@]}; completed=$(ls -d "${output_dir}"/runs/*/ 2>/dev/null | wc -l | tr -d ' ')
if [[ -e "${output_dir}/runs/failures.txt" ]]; then
  echo "failures:"; cat "${output_dir}/runs/failures.txt"; echo "FAIL" >"${output_dir}/status.txt"; echo "status=FAIL failed_plans=$(wc -l <"${output_dir}/runs/failures.txt" | tr -d ' ') completed=${completed}/${expected}"; exit 1
elif [[ ${completed} -ne ${expected} ]]; then
  echo "FAIL" >"${output_dir}/status.txt"; echo "status=FAIL completed=${completed}/${expected}"; exit 1
else
  echo PASS >"${output_dir}/status.txt"; echo "status=PASS plans=${completed}"
fi
