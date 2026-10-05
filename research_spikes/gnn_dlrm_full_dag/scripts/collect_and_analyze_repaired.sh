#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 GNN_ROOT DLRM_ROOT P2P_PROFILE NEW_OUTPUT_DIR" >&2
  exit 2
fi

gnn_root=$1
dlrm_root=$2
p2p_profile=$3
output_dir=$4
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python3 -B "${script_dir}/analyze_repaired.py" \
  --results-root "${gnn_root}" \
  --results-root "${dlrm_root}" \
  --p2p-profile "${p2p_profile}" \
  --output "${output_dir}"
