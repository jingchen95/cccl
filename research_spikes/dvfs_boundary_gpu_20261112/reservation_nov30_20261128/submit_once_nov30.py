#!/usr/bin/env python3
"""Submit the single Boundary five-block reservation for Mon 2026-11-30 10:00-18:00 CET once (2026-11-28).
Same entry as 2251061 (timing_fixed_end template, reservation_deadline.py acce7d55); only the window and walltime 8:00:00
differ. No automatic retry. After acceptance, the accepted slot and resources are read back with oarstat and recorded."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, re, subprocess
ROOT = Path(__file__).resolve().parent
EXPECTED = {'reservation_deadline.py': 'acce7d559fe5a162a24b67512f16300bb5513d16e8d7283ea2b16072082e3466',
            'timing_nov30_1000.oar': 'd5be27ac4ffde394b02e19a8f4156d4e178ad3bfec1a66e62d0b1af94ddf9c86'}
for name, digest in EXPECTED.items():
    if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
        raise SystemExit('submission input changed: ' + name)
listing = subprocess.run(['oarstat', '-u', 'jchen', '-J'], capture_output=True, text=True, timeout=60)
active = [j for j in json.loads(listing.stdout or '{}').values() if 'boundary' in (j.get('name') or '')]
if active:
    raise SystemExit('a boundary job is already queued or running: ' + ', '.join(str(j.get('id')) for j in active))
started = ROOT / 'submission_started.json'
fd = os.open(started, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, 'w') as stream:
    json.dump({'utc': datetime.now(timezone.utc).isoformat(), 'scope': 'single reservation; no automatic retry'}, stream)
argv = ['/usr/bin/oarsub', '-p', "cluster='chuc'", '-r', '2026-11-30 10:00:00', '-S', './timing_nov30_1000.oar']
result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=150)
match = re.search(r'OAR_JOB_ID=(\d+)', result.stdout)
accepted = result.returncode == 0 and match is not None and 'Reservation valid --> OK' in result.stdout
record = None
if match:
    q = subprocess.run(['oarstat', '-fj', match.group(1), '-J'], capture_output=True, text=True, timeout=60)
    try:
        j = json.loads(q.stdout)[match.group(1)]
        record = {k: j.get(k) for k in ('state', 'reservation', 'start_time', 'walltime', 'message', 'properties')}
        rr = j.get('reserved_resources') or {}
        record['reserved_hosts'] = sorted({v.get('network_address') for v in rr.values() if isinstance(v, dict)})
        record['reserved_resource_states'] = sorted({v.get('current_state') for v in rr.values() if isinstance(v, dict)})
    except Exception as error:  # keep the raw answer for review
        record = {'parse_error': repr(error), 'stdout': q.stdout[-2000:], 'stderr': q.stderr[-2000:]}
receipt = {'utc': datetime.now(timezone.utc).isoformat(), 'argv': argv, 'returncode': result.returncode,
           'stdout': result.stdout, 'stderr': result.stderr,
           'status': 'RESERVATION_ACCEPTED' if accepted else 'SUBMISSION_REQUIRES_REVIEW',
           'job_id': int(match.group(1)) if match else None,
           'reservation_start_cet': '2026-11-30 10:00:00', 'reservation_end_cet': '2026-11-30 18:00:00',
           'embedded_end_utc': '2026-11-30T17:00:00+00:00', 'walltime': '8:00:00',
           'oar_record_after_acceptance': record, 'files': EXPECTED, 'scientific_parameters_unchanged': True}
(ROOT / 'scheduled_submission.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2), flush=True)
raise SystemExit(0 if accepted else 1)
