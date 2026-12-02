#!/usr/bin/env python3
"""Observe the authorised one-time submission and retrieve its eventual results."""
from datetime import datetime, timezone
from pathlib import Path
import json, shlex, subprocess, sys, time
ROOT=Path(__file__).resolve().parent
REMOTE='/home/jchen/g5k/boundary_fixed_end_20261120_acce7d559fe5'
SSH=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=20','-J','jchen@access.grid5000.fr','jchen@lille.grid5000.fr']
def save(value):
    value['observed_utc']=datetime.now(timezone.utc).isoformat()
    q=ROOT/'DEFERRED_WATCH_STATUS.json';tmp=q.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(q)
def wait_until(stamp):
    while time.time()<stamp:time.sleep(min(60,stamp-time.time()))
check_at=datetime.fromisoformat('2026-11-21T09:40:00+01:00').timestamp()
save({'status':'WAITING_FOR_FRONTEND_SUBMISSION_TIMER','at_job_id':62,'timer_cet':'2026-11-21 09:35:00+01:00','scope':'read-only; no submit/resubmit/cancel'})
wait_until(check_at)
script="from pathlib import Path; p=Path("+repr(REMOTE+"/scheduled_submission.json")+"); print(p.read_text() if p.exists() else '{}')"
for attempt in range(13):
    try:
        x=subprocess.run(SSH+['python3 -B -c '+shlex.quote(script)],capture_output=True,text=True,timeout=75)
        if x.returncode:raise RuntimeError(x.stderr.strip())
        receipt=json.loads(x.stdout)
        if receipt:
            (ROOT/'SCHEDULED_SUBMISSION_FETCHED.json').write_text(json.dumps(receipt,indent=2)+'\n')
            if receipt.get('status')!='RESERVATION_ACCEPTED':
                save({'status':'SUBMISSION_REQUIRES_REVIEW','receipt':receipt});raise SystemExit(1)
            job=int(receipt['job_id']);save({'status':'RESERVATION_ACCEPTED_WAITING_FOR_START','job_id':job,'receipt':receipt})
            break
        save({'status':'FRONTEND_TIMER_RESULT_NOT_YET_AVAILABLE','attempt':attempt+1})
    except Exception as exc:save({'status':'SUBMISSION_QUERY_RETRY_PENDING','attempt':attempt+1,'error':str(exc)})
    time.sleep(900)
else:
    save({'status':'SUBMISSION_STATUS_REQUIRES_REVIEW'});raise SystemExit(1)
wait_until(datetime.fromisoformat('2026-11-23T09:25:00+01:00').timestamp())
command=[sys.executable,'-B',str(ROOT/'watch_boundary.py'),'--job-id',str(job),'--output',str(ROOT/f'watch_{job}'),'--interval-seconds','300']
raise SystemExit(subprocess.run(command).returncode)
