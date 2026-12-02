#!/usr/bin/env python3
"""Local read-only observer for OAR 2253960 (Mon 2026-11-30 10:00-18:00 CET). Waits until 09:50 CET, then runs the existing
query/fetch-only watch_boundary.py (never submits, resubmits, cancels or analyzes)."""
from datetime import datetime
from pathlib import Path
import json, subprocess, sys, time
ROOT = Path(__file__).resolve().parent
start = datetime.fromisoformat('2026-11-30T09:50:00+01:00').timestamp()
(ROOT / 'WATCHER_STATE.json').write_text(json.dumps({'status': 'WAITING_UNTIL_2026-11-30T09:50+01:00', 'job_id': 2253960}) + '\n')
while time.time() < start:
    time.sleep(min(300, max(1, start - time.time())))
cmd = [sys.executable, '-B', str(ROOT.parent / 'reservation_fix_20261120' / 'watch_boundary.py'), '--job-id', '2253960',
       '--output', str(ROOT / 'watch_2253960'), '--interval-seconds', '300']
(ROOT / 'WATCHER_STATE.json').write_text(json.dumps({'status': 'WATCHING', 'job_id': 2253960, 'command': cmd}) + '\n')
rc = subprocess.run(cmd).returncode
(ROOT / 'WATCHER_STATE.json').write_text(json.dumps({'status': 'WATCH_BOUNDARY_EXITED', 'rc': rc, 'job_id': 2253960}) + '\n')
