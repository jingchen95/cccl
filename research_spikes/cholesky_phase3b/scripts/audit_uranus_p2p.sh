#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 BUILD_DIR OUTPUT_DIR" >&2
  exit 2
fi

build_dir=$1
output_dir=$2
mkdir -p "${output_dir}"

if [[ -n ${CONDA_PREFIX:-} ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,driver_version \
  --format=csv,noheader >"${output_dir}/nvidia_smi_gpus.csv"
nvidia-smi topo -m >"${output_dir}/nvidia_smi_topo_m.txt"
nvidia-smi topo -p2p r >"${output_dir}/nvidia_smi_topo_p2p_read.txt"
nvidia-smi topo -p2p w >"${output_dir}/nvidia_smi_topo_p2p_write.txt"

CUDA_VISIBLE_DEVICES=0,1,2,3 \
  "${build_dir}/cholesky_p2p_audit" \
  --bytes 8388608 \
  --output "${output_dir}/p2p_content_audit.csv" \
  >"${output_dir}/p2p_content_audit.stdout.log" \
  2>"${output_dir}/p2p_content_audit.stderr.log"

echo PASS >"${output_dir}/status.txt"
