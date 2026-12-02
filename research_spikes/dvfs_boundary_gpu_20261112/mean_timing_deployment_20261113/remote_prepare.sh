set -euo pipefail
cd "$1"
printf '%s  bundle.tar.gz\n' "$2" | sha256sum -c -
tar xzf bundle.tar.gz
python3 -B - "$3" <<'PY'
from pathlib import Path
import json,hashlib,sys,shlex
base=Path.cwd();b=base/'bundle';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(b/'manifest.json')==sys.argv[1]
m=json.loads((b/'manifest.json').read_text())
for n,d in m['files'].items():assert sha(b/n)==d,n
freeze=Path(m['freeze_path']);assert sha(freeze)==m['freeze_sha256']
f=json.loads(freeze.read_text());assert f['status']=='FROZEN' and f['synthetic'] is False and len(f['plans'])==66
root=Path('/home/jchen/g5k/boundary_mean_cost_20261113_0acd8f3cef3d/bundle/repo/research_spikes/dvfs_boundary_gpu_20261112')
job='''#!/usr/bin/env bash
#OAR -n boundary-formal-fiveblocks
#OAR -q default
#OAR -t night
#OAR -p cluster='chuc'
#OAR -l host=1,walltime=7:00:00
#OAR -O __BASE__/OAR_%jobid%.out
#OAR -E __BASE__/OAR_%jobid%.err
set -euo pipefail
: "${OAR_JOB_ID:?actual OAR allocation required}"
study=__BASE__
python3 -B - "$study" <<'VERIFY'
from pathlib import Path
import json,hashlib,sys
base=Path(sys.argv[1]);bundle=base/'bundle'
m=json.loads((bundle/'manifest.json').read_text())
for n,d in m['files'].items():
 assert hashlib.sha256((bundle/n).read_bytes()).hexdigest()==d,n
assert hashlib.sha256(Path(m['freeze_path']).read_bytes()).hexdigest()==m['freeze_sha256']
VERIFY
oarstat -fj "$OAR_JOB_ID" -J > "${study}/scheduler_${OAR_JOB_ID}.json"
ALLOCATION_DEADLINE_UTC=$(python3 -B - "${study}/scheduler_${OAR_JOB_ID}.json" "$OAR_JOB_ID" <<'DEADLINE'
from datetime import datetime,timezone
import json,sys
x=json.load(open(sys.argv[1]));r=x.get(sys.argv[2])
if r is None and x.get('id')==int(sys.argv[2]):r=x
assert isinstance(r,dict) and int(r['id'])==int(sys.argv[2])
start=int(r['start_time']);wall=int(r['walltime'])
assert start>0 and wall==25200 and r['state'] in ['Running','Launching']
print(datetime.fromtimestamp(start+wall,timezone.utc).isoformat())
DEADLINE
)
export ALLOCATION_DEADLINE_UTC
export BOUNDARY_ROOT=__ROOT__
export FREEZE_PATH=__FREEZE__
export FREEZE_SHA=__FREEZESHA__
export TIMING_BUDGET_SECONDS=24100
export OUTPUT_ROOT="${study}/results_${OAR_JOB_ID}"
export PROBE_BINDING=/home/jchen/g5k/boundary_node_probe_20261112_34e536046904/build/binding.json
export PROBE_BINDING_SHA=d5f7dc1bb5595492457994713efe9e6292257ecfbc73b73deb36059b0c08bb57
export PROCESS_TIMEOUT_SECONDS=600
exec bash "${study}/bundle/launch/run_oar_entry.sh"
'''
for a,v in {'__BASE__':str(base),'__ROOT__':str(root),'__FREEZE__':str(freeze),'__FREEZESHA__':m['freeze_sha256']}.items():job=job.replace(a,v)
(base/'timing_job.oar').write_text(job);(base/'timing_job.oar').chmod(0o700)
receipt={'status':'FRONTEND_CPU_READY_NO_GPU_EXECUTION','freeze':{'path':str(freeze),'sha256':sha(freeze)},'launch_manifest_sha256':sha(b/'manifest.json'),'job_script_sha256':sha(base/'timing_job.oar'),'physical_plans':66,'blocks':5,'processes':330,'replays':660,'timing_budget':f['timing_budget'],'allocation_request_seconds':25200,'startup_diagnostics':'K8,K32 trace outsideformalblocks; checkparallelstart, nofit/reselect','gpu_executed':False,'job_submitted':False}
(base/'frontend_check.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
PY
bash -n timing_job.oar
bash -n bundle/launch/run_oar_entry.sh
python3 - <<'SYNTAX'
import ast
from pathlib import Path
for p in Path('bundle/launch').glob('*.py'):ast.parse(p.read_text(),filename=str(p))
print('Launch syntax checked; no GPU invoked')
SYNTAX
