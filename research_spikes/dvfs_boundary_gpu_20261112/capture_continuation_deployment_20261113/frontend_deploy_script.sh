set -euo pipefail
cd "$1"
printf '%s  bundle.tar.gz\n' "$2" > archive.sha256
sha256sum -c archive.sha256
tar xzf bundle.tar.gz
python3 -B - "$3" <<'CHECK'
from pathlib import Path
from types import SimpleNamespace
import hashlib,importlib.util,json,sys
base=Path.cwd();bundle=base/'bundle';root=bundle/'repo/research_spikes/dvfs_boundary_gpu_20261112'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref=lambda p:{'path':str(p),'sha256':sha(p)}
if sha(bundle/'manifest.json')!=sys.argv[1]:raise ValueError('manifest differs')
for name,want in json.loads((bundle/'manifest.json').read_text())['files'].items():
 if sha(bundle/name)!=want:raise ValueError('bundle source differs: '+name)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
entry=module('continuation_entry',root/'capture/run_capture.py');api=entry.tools();process=api['driver']
old=Path('/home/jchen/g5k/boundary_capture_first_20261113_ac3fb560e8a7');analysis=Path('/home/jchen/g5k/boundary_capture_analysis_2248600_b79688f6')
args=SimpleNamespace(prior_capture_status=old/'results_2248600/capture_status.json',prior_revalidation=analysis/'revalidation_2248600/REVALIDATION.json',prefix_revalidator=analysis/'revalidate_frontend.py',profiler_root=old/'bundle/repo/research_spikes/dvfs_boundary_gpu_20261112/profiler_integration_20261113/runtime_v2')
for key in ('prior_capture_status','prior_revalidation','prefix_revalidator'):setattr(args,key+'_sha256',sha(getattr(args,key)))
oldcheck=json.loads((old/'frontend_check.json').read_text());driver=process.check_binding(oldcheck['driver_binding'],base,False);profiler=api['profiler'].check_binding(oldcheck['profiler_binding'],base,False)
prior,receipt,bindings=entry.read_prior_prefix(args,process)
output=base/'frontend_prefix_check';output.mkdir()
wrappers,gates,records=entry.reuse_prefix(args,api,profiler,output,prior,receipt,driver)
assert len(wrappers)==2 and set(gates)=={(8,'static'),(8,'dynamic')} and len(entry.schedule())==9
check={'status':'FRONTEND_REUSED_TINY_REVALIDATED_NO_NEW_GPU','driver_binding':oldcheck['driver_binding'],'profiler_binding':oldcheck['profiler_binding'],'probe_binding':oldcheck['probe_binding'],'profiler_root':str(args.profiler_root),'prior_inputs':bindings,'new_processes':9,'reused_processes':4,'gpu_executed':False,'gpu_queried':False,'new_entry':ref(root/'capture/run_capture.py'),'new_validator':ref(root/'runner/evidence/validate_evidence.py')}
(base/'frontend_check.json').write_text(json.dumps(check,indent=2)+'\n')
print(json.dumps(check,indent=2))
job='''#!/usr/bin/env bash
#OAR -n boundary-remaining-capture
#OAR -q default
#OAR -t day
#OAR -p cluster='chuc'
#OAR -l host=1,walltime=2:00:00
#OAR -O {base}/OAR_%jobid%.out
#OAR -E {base}/OAR_%jobid%.err
set -euo pipefail
: "${{OAR_JOB_ID:?OAR allocation required}}"
study={base}
root={root}
output="${{study}}/results_${{OAR_JOB_ID}}"
module load cuda-toolkit/12.9.1
cuda_root=$(dirname "$(dirname "$(command -v nvcc)")")
library_path="${{cuda_root}}/lib64:/usr/lib/x86_64-linux-gnu:/usr/lib64${{LD_LIBRARY_PATH:+:${{LD_LIBRARY_PATH}}}}"
finish() {{
 local rc=$?
 trap - EXIT
 if [[ -d ${{output}} ]]; then sudo-g5k chmod -R a+rX "${{output}}" || true; fi
 exit "${{rc}}"
}}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python3 -B - "$study" <<'VERIFY'
from pathlib import Path
import hashlib,json,sys
base=Path(sys.argv[1]);bundle=base/'bundle'
for name,want in json.loads((bundle/'manifest.json').read_text())['files'].items():
 if hashlib.sha256((bundle/name).read_bytes()).hexdigest()!=want:raise ValueError('snapshot changed: '+name)
VERIFY
smi=$(command -v nvidia-smi)
smi_sha=$(sha256sum "$smi" | cut -d' ' -f1)
sudo-g5k env PATH="$PATH" LD_LIBRARY_PATH="$library_path" OAR_JOB_ID="$OAR_JOB_ID" CUDA_VISIBLE_DEVICES=0,1,2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID \\
 python3 -B "${{root}}/capture/run_capture.py" --execute --output "${{output}}" \\
 --driver-binding {driver} --driver-binding-sha256 {driver_sha} \\
 --profiler-binding {profiler} --profiler-binding-sha256 {profiler_sha} \\
 --profiler-root {profiler_root} \\
 --probe-binding {probe} --probe-binding-sha256 {probe_sha} \\
 --prior-capture-status {prior} --prior-capture-status-sha256 {prior_sha} \\
 --prior-revalidation {revalidation} --prior-revalidation-sha256 {revalidation_sha} \\
 --prefix-revalidator {revalidator} --prefix-revalidator-sha256 {revalidator_sha} \\
 --nvidia-smi "$smi" --nvidia-smi-sha256 "$smi_sha" --allocation-budget-seconds 7100
'''.format(base=base,root=root,driver=check['driver_binding']['path'],driver_sha=check['driver_binding']['sha256'],profiler=check['profiler_binding']['path'],profiler_sha=check['profiler_binding']['sha256'],profiler_root=args.profiler_root,probe=check['probe_binding']['path'],probe_sha=check['probe_binding']['sha256'],prior=args.prior_capture_status,prior_sha=args.prior_capture_status_sha256,revalidation=args.prior_revalidation,revalidation_sha=args.prior_revalidation_sha256,revalidator=args.prefix_revalidator,revalidator_sha=args.prefix_revalidator_sha256)
(base/'capture_job.oar').write_text(job);(base/'capture_job.oar').chmod(0o700)
CHECK
bash -n capture_job.oar
