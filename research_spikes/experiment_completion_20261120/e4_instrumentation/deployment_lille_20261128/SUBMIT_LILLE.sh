#!/bin/bash
set -euo pipefail
umask 077
study="$HOME/g5k/e4_probe_20261128_042155a6d3af"
cd "$study"
sha256sum -c SOURCE_MANIFEST.sha256
cd short_run
(cd prepared_build && sha256sum -c binaries.sha256)
test -x chuc_e4_probe.oar
jobs=$(oarstat -u "$(id -un)")
printf '%s\n' "$jobs"
if printf '%s\n' "$jobs" | grep -F 'e4-phase-probe' >/dev/null; then
  printf '%s\n' 'An E4 phase probe is already in-flight.' >&2
  exit 3
fi
oarnodes --sql "cluster='chuc'" -J | python3 -c '
import json, sys
rows=json.load(sys.stdin)
states={}
for row in rows.values() if isinstance(rows,dict) else rows:
    states.setdefault(row["network_address"],set()).add(row["state"])
available=sorted(host for host,state in states.items() if state=={"Alive"})
print("chuc Alive:",", ".join(available))
if not available: sys.exit("No healthy chuc hosts")
'
python3 -B - <<'PY'
import json
import socket
from pathlib import Path
data = {"host": socket.gethostname(), "gpu_work": False, "bundle": "042155a6d3af",
        "binaries": Path("prepared_build/binaries.sha256").read_text().splitlines()}
Path("frontend_check.json").write_text(json.dumps(data, indent=2) + "\n")
PY
oarsub -O 'OAR_%jobid%.out' -E 'OAR_%jobid%.err' -S ./chuc_e4_probe.oar
