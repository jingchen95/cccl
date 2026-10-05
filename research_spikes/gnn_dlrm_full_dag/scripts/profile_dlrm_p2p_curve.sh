#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 2
fi

output_dir=$1
phase3b_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../cholesky_phase3b" && pwd)
profiler="${phase3b_dir}/build-minerva/cholesky_transfer_profiler"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"
worker_dir=$(mktemp -d "/tmp/dlrm_p2p_curve.XXXXXX")
mkdir -p "${output_dir}"
trap 'rm -rf -- "${worker_dir}"' EXIT INT TERM

# The 4-128 MiB points cover DLRM interaction/embedding cuts. Direction is
# retained because the measured Uranus topology is not assumed symmetric.
for bytes in 4096 65536 1048576 4194304 16777216 67108864 134217728; do
  for pair in "0 1" "1 0" "0 2" "2 0" "0 3" "3 0" "1 2" "2 1" "1 3" "3 1" "2 3" "3 2"; do
    read -r source destination <<<"${pair}"
    stem="direct_${source}_${destination}_${bytes}"
    sudo -n env CUDA_VISIBLE_DEVICES=0,1,2,3 LD_LIBRARY_PATH="${library_path}" "${profiler}" \
      --source "${source}" --destination "${destination}" --bytes "${bytes}" --transport direct \
      --latency-samples 15 --energy-batches 3 --target-batch-ms 150 \
      --output "${worker_dir}/${stem}.csv" >"${worker_dir}/${stem}.stdout.log" 2>"${worker_dir}/${stem}.stderr.log"
  done
done

cp -a "${worker_dir}/." "${output_dir}/"
python3 "${phase3b_dir}/scripts/analyze_transfers.py" \
  --inputs "${output_dir}"/direct_*.csv --output "${output_dir}/transfer_summary.csv"
