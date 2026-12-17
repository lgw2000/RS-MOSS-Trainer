"""Read the existing experiment results. No training or writes to reference data."""
from pathlib import Path
import json, sys, hashlib
from statistics import mean
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import verify_low6 as v6, verify_low7 as v7, verify_split_replay as vs
from summarize import tensor_pair, load
def read(n): return json.loads((ROOT/(n+'.json')).read_text())
lo6,lo7,sp,hi,bw=map(read,['low6','low7','split_replay','comparison','backward'])
ref=v7.reference_run()
checks={}
for run in lo7['cases'].values():
    name=run['run']
    raw=load(name)
    assert raw['mean']==run['mean_s']
    assert all(run[k]==v for k,v in v7.verify(ref,raw).items())
    checks[name]=tensor_pair('low7_norm0',name,'verify.safetensors')
    assert run['final_tensors']==checks[name]
for run in lo6['runs']:
    assert v6.audit(ref,run['run'])==run
    checks[run['run']]=run['final_tensors']
assert v6.epoch_check()==lo6['epoch']
assert v6.scratch()==lo6['dq_scratch']
for mode in ('reuse','packet'):
    assert mean(r['mean_s'] for r in lo6['runs'] if r['mode']==mode)==lo6['loop_average_s'][mode]
for e in sp['epochs']:
    args=e['label'],e['route'],e['split_requested']
    if e['status']=='saved': assert vs.completed(*args,e['limit_MiB'],e['host_budget_GiB'])==e
    elif e['limit_MiB']==7168: assert vs.failed(*args)==e
for name in ('refhost4','tunedraw4','selective4','proj_ref','proj_pick'):
    d=(bw if name.startswith('proj_') else hi)['runs'][name]
    assert d['mean_seconds']==load(name)['mean']
    checks[name]=tensor_pair('low7_norm0',name,'verify.safetensors')
assert len({r['sha256'] for r in checks.values()})==1
assert '1014.00 MiB' in (ROOT/'logs/tiledstock4.log').read_text()
assert lo6['epoch']['vs_reference']==next(x for x in sp['epochs'] if x['label']=='epoch7_a0')['vs_reference']
print('Verified short runs, OOM controls and saved runs.',len(checks),next(iter(checks.values())),lo6['epoch']['vs_reference'])
