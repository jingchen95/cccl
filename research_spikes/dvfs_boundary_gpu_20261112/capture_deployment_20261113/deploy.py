#!/usr/bin/env python3
"""One private snapshot deployment and frontend checks; submit is separate."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
intent = json.loads((HERE / "DEPLOYMENT_INTENT.json").read_text())
remote = intent["remote"]
spec = importlib.util.spec_from_file_location("capture_transport", ROOT / "compile_frontend.py")
transport = importlib.util.module_from_spec(spec); spec.loader.exec_module(transport)


def call(argv, name, payload=None):
    with (HERE / name).open("wb") as stream:
        result = subprocess.run(argv, input=payload, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise SystemExit(f"{name}: exit{result.returncode}; no later stage executed")


call(transport.SSH + [shlex.join(["mkdir", "-m", "700", remote])], "mkdir.log")
call(transport.SCP + [str(HERE / "bundle.tar.gz"), f"jchen@lille.grid5000.fr:{remote}/bundle.tar.gz"], "upload.log")
script = r"""set -euo pipefail
cd "$1"
printf '%s  bundle.tar.gz\n' "$2" > archive.sha256
sha256sum -c archive.sha256
tar xzf bundle.tar.gz
python3 - "$3" <<'PY'
from pathlib import Path
import hashlib,importlib.util,json,sys
base=Path.cwd();bundle=base/'bundle';root=bundle/'repo/research_spikes/dvfs_boundary_gpu_20261112';artifacts=bundle/'artifacts'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
if sha(bundle/'manifest.json')!=sys.argv[1]:raise ValueError('snapshot manifest mismatch')
for name,want in json.loads((bundle/'manifest.json').read_text())['files'].items():
    if sha(bundle/name)!=want:raise ValueError('snapshot file mismatch: '+name)
def ref(p):return {'path':str(p),'sha256':sha(p)}
bindings=base/'bindings';bindings.mkdir()
driver_remote=Path('/home/jchen/g5k/dvfs_boundary_driver_20261112_codex_f17d07cdee27')
driver_files=json.loads((artifacts/'driver_dependencies.json').read_text())['files']
driver={'schema_version':1,'kind':'boundary_runtime_binding','synthetic':False,
 'binary':ref(driver_remote/'build-sm80/phase_boundary'),'driver_source':ref(root/'executor/phase_boundary.cu'),
 'build_receipt':ref(artifacts/'driver_build.json'),'dependency_manifest':ref(artifacts/'driver_dependencies.json'),
 'approved_runtime':ref(artifacts/'driver_approved.json'),
 'path_map':{name:str(artifacts/'driver_includes'/digest) for name,digest in driver_files.items()}}
profiler_remote=Path('/home/jchen/g5k/operator_profiler_20261113_codex_bceb21b89c58')
profile_files=json.loads((artifacts/'profiler_dependencies.json').read_text())['files']
profiler={'schema_version':1,'kind':'profiler_runtime_binding','synthetic':False,
 'binary':ref(profiler_remote/'build/operator_profiler'),
 'source':ref(root/'profiler_integration_20261113/runtime_v2/src/operator_profiler.cu'),
 'build_receipt':ref(artifacts/'profiler_build.json'),'dependency_manifest':ref(artifacts/'profiler_dependencies.json'),
 'approved_identity':ref(artifacts/'profiler_approved.json'),
 'dependency_paths':{name:str(profiler_remote/'build/include_snapshot'/digest) for name,digest in profile_files.items()}}
for name,doc in [('driver.json',driver),('profiler.json',profiler)]:
    (bindings/name).write_text(json.dumps(doc,indent=2)+'\n')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
process=module('capture_frontend_process',root/'runner/process/run_contract.py')
profile=module('capture_frontend_profiler',root/'profiler_integration_20261113/collection/collect_profile.py')
node=module('capture_frontend_node',root/'runner/node/node_preflight.py')
probe=Path('/home/jchen/g5k/boundary_node_probe_20261112_34e536046904/build/binding.json')
process.check_binding(ref(bindings/'driver.json'),base,False)
profile.check_binding(ref(bindings/'profiler.json'),base,False)
node.check_binding(probe)
result={'status':'FRONTEND_IDENTITY_CHECKED_NOT_GPU_VALIDATED','snapshot_files':len(json.loads((bundle/'manifest.json').read_text())['files']),
 'driver_binding':ref(bindings/'driver.json'),'profiler_binding':ref(bindings/'profiler.json'),'probe_binding':ref(probe),
 'gpu_queries':False,'applications_run':False}
(base/'frontend_check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
PY
root="$PWD/bundle/repo/research_spikes/dvfs_boundary_gpu_20261112"
python3 -B "${root}/capture/run_capture.py" > capture_preview.json
python3 -B - "$PWD" <<'PY'
from pathlib import Path
import hashlib,json,sys
base=Path(sys.argv[1]);r=json.loads((base/'frontend_check.json').read_text());root=base/'bundle/repo/research_spikes/dvfs_boundary_gpu_20261112'
source=Path('capture_job.oar')
text='''#!/usr/bin/env bash
#OAR -n boundary-first-capture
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
python3 -B - "$study" <<'CHECK'
from pathlib import Path
import hashlib,json,sys
base=Path(sys.argv[1]);bundle=base/'bundle'
for name,want in json.loads((bundle/'manifest.json').read_text())['files'].items():
 if hashlib.sha256((bundle/name).read_bytes()).hexdigest()!=want:raise ValueError('snapshot changed: '+name)
CHECK
smi=$(command -v nvidia-smi)
smi_sha=$(sha256sum "$smi" | cut -d' ' -f1)
sudo-g5k env PATH="$PATH" LD_LIBRARY_PATH="$library_path" OAR_JOB_ID="$OAR_JOB_ID" \\
  CUDA_VISIBLE_DEVICES=0,1,2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID \\
  python3 -B "${{root}}/capture/run_capture.py" --execute --output "${{output}}" \\
  --driver-binding {driver} --driver-binding-sha256 {driver_sha} \\
  --profiler-binding {profiler} --profiler-binding-sha256 {profiler_sha} \\
  --probe-binding {probe} --probe-binding-sha256 {probe_sha} \\
  --nvidia-smi "$smi" --nvidia-smi-sha256 "$smi_sha" --allocation-budget-seconds 7100
'''.format(base=base,root=root,driver=r['driver_binding']['path'],driver_sha=r['driver_binding']['sha256'],
profiler=r['profiler_binding']['path'],profiler_sha=r['profiler_binding']['sha256'],
probe=r['probe_binding']['path'],probe_sha=r['probe_binding']['sha256'])
source.write_text(text);source.chmod(0o700)
print('Prepared '+str(source.resolve()))
PY
bash -n capture_job.oar
"""
call(transport.SSH + [shlex.join(["bash", "-l", "-s", "--", remote, intent["archive_sha256"], intent["bundle_manifest_sha256"]])],
     "frontend_check.log", script.encode())
call(transport.SCP + [f"jchen@lille.grid5000.fr:{remote}/frontend_check.json", str(HERE / "frontend_check.json")], "fetch_check.log")
call(transport.SCP + [f"jchen@lille.grid5000.fr:{remote}/capture_job.oar", str(HERE / "capture_job.oar")], "fetch_job.log")
intent.update(status="DEPLOYED_FRONTEND_CHECKED_NOT_SUBMITTED", gpu_execution=False,
              job_script_sha256=hashlib.sha256((HERE / "capture_job.oar").read_bytes()).hexdigest())
(HERE / "DEPLOYMENT_INTENT.json").write_text(json.dumps(intent,indent=2)+'\n')
print(json.dumps(intent,indent=2))
