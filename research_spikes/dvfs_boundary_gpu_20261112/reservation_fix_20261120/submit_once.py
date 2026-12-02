#!/usr/bin/env python3
"""Submit the single authorised Monday reservation once its 48h window opens."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, re, subprocess
ROOT = Path(__file__).resolve().parent
EXPECTED = {'reservation_deadline.py': 'acce7d559fe5a162a24b67512f16300bb5513d16e8d7283ea2b16072082e3466', 'timing_nov23_0930.oar': 'f541e948045e9d11c0f708293725985f6f090eb21a74689756b28d3a778fd26a'}
for name, digest in EXPECTED.items():
    if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
        raise SystemExit('submission input changed: ' + name)
started = ROOT / 'submission_started.json'
fd = os.open(started, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, 'w') as stream:
    json.dump({'utc': datetime.now(timezone.utc).isoformat(), 'scope': 'single reservation; no automatic retry'}, stream)
argv = ['/usr/bin/oarsub', '-p', "cluster='chuc'", '-r', '2026-11-23 09:30:00', '-S', './timing_nov23_0930.oar']
result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=150)
match = re.search(r'OAR_JOB_ID=(\d+)', result.stdout)
accepted = result.returncode == 0 and match is not None and 'Reservation valid --> OK' in result.stdout
receipt = {'utc': datetime.now(timezone.utc).isoformat(), 'argv': argv, 'returncode': result.returncode,
           'stdout': result.stdout, 'stderr': result.stderr,
           'status': 'RESERVATION_ACCEPTED' if accepted else 'SUBMISSION_REQUIRES_REVIEW',
           'job_id': int(match.group(1)) if match else None,
           'reservation_start_cet': '2026-11-23 09:30:00', 'reservation_end_cet': '2026-11-23 16:30:00',
           'files': EXPECTED, 'scientific_parameters_unchanged': True}
(ROOT / 'scheduled_submission.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2), flush=True)
raise SystemExit(0 if accepted else 1)
