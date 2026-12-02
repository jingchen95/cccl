#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# QR version of planned_gcn_stf/run_cholesky_g5k.sh (2026-10-29): replays every tiled-QR plan of PLAN_DIR with planned_cholesky
# --factorization qr (inline capture is the QR default) and the copy transport direct_src (the executor fix of 2026-10-27:
# per-pair source-device streams; the only transport whose Cholesky predictions were validated), on all GPUs of the node as root
# (sudo-g5k); one results directory per plan under OUTPUT_DIR/runs. The binary is the fair-pool snapshot's planned_cholesky
# executor_g5k/build-g5k7: the d5ac498e source plus raw per-GPU, per-region-position QR buffers (--qr-buffers region, 2026-10-30:
# no logical data, no dependencies; tasks of one region never share a buffer, regions of one GPU never overlap). QR is RE-VERIFIED with this binary
# before any timing is read (VERIFY=1, 2 measured replays, verification records + region_edges.csv per plan = materialization).
#   usage: run_qr_g5k.sh OUTPUT_DIR PLAN_DIR [REPETITIONS]      env: SWITCH_MODE (drain|daemon|daemon-pergpu), ENERGY_BATCH_REPS, PLAN_FILTER (regex), VERIFY=1, SHUF_SEED (plan order)
set -euo pipefail
output_dir=$1; plan_dir=$2; repetitions=${3:-3}
binary="${PLANNED_CHOLESKY_BINARY:-${HOME}/g5k/executor_g5k/build-g5k7/planned_cholesky}"
# build-g5k7 = d5ac498e's source + raw region buffers (2026-10-30); sha set after the build
expected_sha="${QR_BINARY_SHA:-77fd312a54d72bf141b471d320500624c13f665a371041c7226991586bd020e3}"
[[ $(sha256sum "${binary}" | cut -d" " -f1) == "${expected_sha}" ]] || { echo "binary $(sha256sum "${binary}" | cut -c1-16) is not the declared QR executor ${expected_sha:0:16}" >&2; exit 3; }
root=$(dirname "$(dirname "$(which nvcc)")"); libdir=$(ls -d "$root"/lib64 2>/dev/null || ls -d "$root"/lib)
nvml_so=$( (ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null) | awk '/libnvidia-ml.so.1/ {print $NF; exit}' || true)
[ -z "${nvml_so}" ] && nvml_so=$(find /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu -name "libnvidia-ml.so.1" 2>/dev/null | head -1)
library_path="${libdir}:$(dirname "${nvml_so}"):${LD_LIBRARY_PATH:-}"
mapfile -t gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader); all_gpus=$(IFS=,; echo "${gpus[*]}")
ntiles=$(sed -n 's/^ntiles=//p' "${plan_dir}/workload.txt"); tile=$(sed -n 's/^tile=//p' "${plan_dir}/workload.txt")
mkdir -p "${output_dir}/runs"
temporary_dir=$(mktemp -d /tmp/planned_cholesky.XXXXXX); chmod 777 "${temporary_dir}"
reset_clocks() { sudo-g5k nvidia-smi -i "${all_gpus}" -rgc >/dev/null 2>&1 || true; }
cleanup() { reset_clocks; sudo-g5k rm -rf -- "${temporary_dir}" >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM
{ echo "date_utc=$(date -u +%FT%TZ)"; echo "host=$(hostname)"; echo "oar_job_id=${OAR_JOB_ID:-none}"; echo "binary_sha256=$(sha256sum "${binary}" | cut -d' ' -f1)"
  echo "plan_dir=${plan_dir} ntiles=${ntiles} tile=${tile} repetitions=${repetitions} energy_batch_repetitions=${ENERGY_BATCH_REPS:-1} switch_mode=${SWITCH_MODE:-drain} verify=${VERIFY:-} factorization=qr qr_buffers=${QR_BUFFERS:-region} transport=direct_src shuf_seed=${SHUF_SEED:-1}"
  echo "plans_sha256=$(cat "${plan_dir}"/*.csv | sha256sum | cut -d" " -f1)"
  nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,power.limit,clocks.max.sm --format=csv; } >"${output_dir}/environment.txt"
cp "${plan_dir}"/manifest.csv "${plan_dir}"/workload.txt "${output_dir}/"; mkdir -p "${output_dir}/plans" && cp "${plan_dir}"/*.csv "${output_dir}/plans/"
mapfile -t plans < <(ls "${plan_dir}"/*.csv | grep -v manifest | grep -E "${PLAN_FILTER:-.}" | shuf --random-source=<(yes "${SHUF_SEED:-1}"))  # SHUF_SEED: per-block order
echo "${#plans[@]} plans x ${repetitions} repetitions, ntiles=${ntiles} tile=${tile}, GPUs ${all_gpus}, switch_mode=${SWITCH_MODE:-drain}"
for plan in "${plans[@]}"; do
  name=$(basename "${plan}" .csv); run_dir="${temporary_dir}/${name}"; sudo-g5k mkdir -p "${run_dir}"
  if ! sudo-g5k env CUDA_VISIBLE_DEVICES="${all_gpus}" LD_LIBRARY_PATH="${library_path}" "${binary}" \
      --plan "${plan}" --results-dir "${run_dir}" --tile-size "${tile}" --ntiles "${ntiles}" \
      --factorization qr --qr-buffers "${QR_BUFFERS:-region}" --transport direct_src --switch-mode "${SWITCH_MODE:-drain}" --warmup 1 --repetitions "${repetitions}" --energy-batch-repetitions "${ENERGY_BATCH_REPS:-1}" --skip-graph-dot ${VERIFY:+--verify} ${EXTRA_ARGS:-} \
      >"${temporary_dir}/${name}.log" 2>&1; then
    echo "FAILED ${name}: $(tail -1 "${temporary_dir}/${name}.log")" | tee -a "${temporary_dir}/failures.txt"
  else
    echo "PASS ${name}: $(tail -1 "${temporary_dir}/${name}.log" | cut -c1-160)"
  fi
  reset_clocks
done
sudo-g5k chmod -R a+rX "${temporary_dir}"; cp -a "${temporary_dir}/." "${output_dir}/runs/"
# status: PASS only when every plan ran and no plan failed (the earlier runner wrote PASS unconditionally -- review 2026-10-29)
expected=${#plans[@]}; completed=$(ls -d "${output_dir}"/runs/*/ 2>/dev/null | wc -l)
if [[ -e "${output_dir}/runs/failures.txt" ]]; then
  echo "failures:"; cat "${output_dir}/runs/failures.txt"; echo "FAIL" >"${output_dir}/status.txt"; echo "status=FAIL failed_plans=$(wc -l <"${output_dir}/runs/failures.txt") completed=${completed}/${expected}"; exit 1
elif [[ ${completed} -ne ${expected} ]]; then
  echo "FAIL" >"${output_dir}/status.txt"; echo "status=FAIL completed=${completed}/${expected}"; exit 1
else
  echo PASS >"${output_dir}/status.txt"; echo "status=PASS plans=${completed}"
fi
