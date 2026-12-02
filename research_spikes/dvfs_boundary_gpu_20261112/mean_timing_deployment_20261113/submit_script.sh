set -euo pipefail
cd "$1"
python3 -B - <<'CHECK'
from pathlib import Path
import hashlib,json
r=json.loads(Path('frontend_check.json').read_text())
assert hashlib.sha256(Path('timing_job.oar').read_bytes()).hexdigest()==r['job_script_sha256']
assert hashlib.sha256(Path(r['freeze']['path']).read_bytes()).hexdigest()==r['freeze']['sha256']
assert r['physical_plans']==66 and r['blocks']==5
CHECK
oarsub -S ./timing_job.oar
