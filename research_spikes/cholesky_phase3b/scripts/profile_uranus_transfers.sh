#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 OUTPUT_DIR [direct|staged]" >&2
  exit 2
fi

output_dir=$1
transport=${2:-direct}
if [[ ${transport} != direct && ${transport} != staged ]]; then
  echo "error: transport must be direct or staged" >&2
  exit 2
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
phase3b_dir=$(cd -- "${script_dir}/.." && pwd)
profiler="${phase3b_dir}/build-minerva/cholesky_transfer_profiler"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"
worker_dir=$(mktemp -d "/tmp/phase3b_${transport}_transfers.XXXXXX")
mkdir -p "${output_dir}"

for bytes in 8388608 33554432; do
  for source in 0 1 2 3; do
    for destination in 0 1 2 3; do
      if [[ ${source} -eq ${destination} ]]; then
        continue
      fi
      stem="${transport}_${source}_${destination}_${bytes}"
      sudo -n env \
        CUDA_VISIBLE_DEVICES=0,1,2,3 \
        LD_LIBRARY_PATH="${library_path}" \
        "${profiler}" \
          --source "${source}" \
          --destination "${destination}" \
          --bytes "${bytes}" \
          --transport "${transport}" \
          --latency-samples 30 \
          --energy-batches 5 \
          --target-batch-ms 500 \
          --output "${worker_dir}/${stem}.csv" \
          >"${worker_dir}/${stem}.stdout.log" \
          2>"${worker_dir}/${stem}.stderr.log"
    done
  done
done

sudo -n chown -R "$(id -u):$(id -g)" "${worker_dir}"
cp -a "${worker_dir}/." "${output_dir}/"
python3 "${script_dir}/analyze_transfers.py" \
  --inputs "${output_dir}"/"${transport}"_*.csv \
  --output "${output_dir}/transfer_summary.csv"
