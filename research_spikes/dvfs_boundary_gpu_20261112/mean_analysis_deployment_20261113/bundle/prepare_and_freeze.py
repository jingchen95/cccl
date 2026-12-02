from pathlib import Path
import hashlib,importlib.util,json,sys
BASE=Path(__file__).resolve().parent.parent
ROOT=BASE/'bundle/repo/research_spikes/dvfs_boundary_gpu_20261112'
OLD=Path('/home/jchen/g5k/boundary_actual_2248621_20261113_2a227fa4b6af/actual_costs')
CAP=Path('/home/jchen/g5k/boundary_capture_remaining_20261113_3129b7981756/results_2248621')
OUT=BASE/'prospective'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref=lambda p:{'path':str(Path(p).resolve()),'sha256':sha(p)}
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
assert not OUT.exists()
OUT.mkdir()
request=json.loads((OLD/'model_request.json').read_text())
request['historical_idle_source']=ref(ROOT.parent/'region_scheduler_sim/platforms.py')
(OUT/'model_request.json').write_text(json.dumps(request,indent=2)+'\n')
model=load('model',ROOT/'model_v2/model.py');prepare=load('actual_interleaved_prepare',ROOT/'model_v2/prepare.py')
draft=prepare.prepare(OUT/'model_request.json',OUT/'draft')
# Correct the additive request service statistic using all observed calls; no makespan fitting.
gates={str(k):json.loads((CAP/f'reference_trace_k{k}/expected.json').read_text())['tiny_gate'] for k in [8,16,32]}
(OUT/'tiny_gates.json').write_text(json.dumps(gates,indent=2)+'\n')
check=json.loads((CAP.parent/'frontend_check.json').read_text())
request_f={'schema_version':1,'kind':'boundary_timing_freeze_request',
 'model_draft':ref(OUT/'draft/model_draft.json'),'model_request':ref(OUT/'model_request.json'),
 'tiny_gates':ref(OUT/'tiny_gates.json'),'validator':check['new_validator'],'timing_budget_seconds':24100}
(OUT/'freeze_request.json').write_text(json.dumps(request_f,indent=2)+'\n')
glue=load('actual_interleaved_glue',ROOT/'timing_integration_20261113/glue.py')
freeze=glue.compose(OUT/'freeze_request.json',sha(OUT/'freeze_request.json'),OUT/'freeze',freeze=True)
plans={p['id']:p for p in freeze['plans']}
selected=[]
for r in freeze['roles']:
 q={k:r[k] for k in ['k','slack','prediction_margin','predicted_deadline_ms','dynamic_diagnostic_status']}
 for field in ['static_pick','dynamic_pick','mean_control','uniform_pick','portfolio_pick']:
  p=plans.get(r.get(field));q[field]=None if p is None else {'id':p['id'],'fs':p['fs'],'fg':p['fg'],'prediction':p['prediction']}
 selected.append(q)
summary={'status':'FROZEN_BEFORE_FORMAL_TIMING','formal_result':False,'freeze':ref(OUT/'freeze/frozen_predictions.json'),
 'plans':len(plans),'budget':freeze['timing_budget'],'roles':selected,
 'global_order_amendment':'per-GPU sequence unchanged; matched wave/step/GPU interleaving',
 'request_statistic_amendment':'all measured directional request-call arithmetic means; oldmedianfreeze746873fb retained and2248645cancelledbeforestart; no outcome fitting',
 'startup_check':'same allocation first runs K8 and K32 interleaved reference diagnostics; require all GPUs start during first batch; no MAPE/gain cutoff, no fitting/reselection'}
(OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='roles'},indent=2))
