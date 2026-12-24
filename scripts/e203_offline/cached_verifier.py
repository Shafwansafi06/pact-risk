"""Evaluate existing E202 verifier responses without any inference.
Uses the same CLI args as run_followup.py plus --e202-inputs and --e202-responses.
Fixed alpha fusion; no label-based alpha selection. Conditional on historical cache coverage.
"""
import argparse,sys,zipfile,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(add_help=False);p.add_argument('--e202-inputs',required=True,type=Path);p.add_argument('--e202-responses',required=True,type=Path);ex,remaining=p.parse_known_args();sys.argv=[sys.argv[0]]+remaining
import run_followup as F
import numpy as np
from pact.rare_verifier import fuse,band_key
from pact.local_backend import digest
with zipfile.ZipFile(ex.e202_inputs) as z:plan=json.loads(z.read('plan.json'))
b=F.read(ex.e202_responses);assert digest(plan)==b['plan_sha256'];assert b['model_identity'] in plan['models'].values();assert plan['policy_sha256']==F.plan['policy_sha256'];assert b['model_identity']['model']==F.plan['model']['model_id'];assert digest(b['model_identity'])==F.plan['model']['identity_sha256']
requests={(r['task'],r['example_id']):r['request_sha256'] for r in plan['requests']};assert len(requests)==249
assert len(b['records'])==249 and len({(r['task'],r['example_id']) for r in b['records']})==249
verify={}
tp=plan['targets']
for r in b['records']:
    assert requests[r['task'],r['example_id']]==r['request_sha256'];assert digest(r['output'])==r['response_sha256']
    if r['task']=='verify':
        out=r['output'];assert set(out['severity_band'])=={band_key(b) for b in tp['bands']};assert all(np.isfinite(v) and 0<=v<=1 for k in ['severity_band','domains','drivers'] for v in out[k].values());assert abs(sum(out['severity_band'].values())-1)<1e-9;verify[r['example_id']]=out
assert len(verify)==99
seed=F.a.seed;outer=np.array(F.orig['per_seed'][str(seed)]['folds']);risk=[np.empty_like(x) for x in [F.S,F.D,F.R]]
for f in sorted(set(outer)):
    tr=np.flatnonzero(outer!=f);te=np.flatnonzero(outer==f);assert not set(F.groups[tr])&set(F.groups[te]);rs=F.cal(tr,te,.1)
    for dst,src in zip(risk,rs):dst[te]=src
_,_,base=F.decode(*risk);previous=F.read(F.a.out/f'seed-{seed}.json');assert np.array_equal(base,previous['predictions']['cal/0.1/1.0/map'])
# For all seeds, route by independently held-out symbolic-selector probabilities. Same ranking recipe as summarize.py.
p=np.array(previous['routing']['symbolic-calibration']['probabilities']);margin=np.sort(p,axis=1)[:,-1]-np.sort(p,axis=1)[:,-2];rank=np.argsort(margin,kind='stable')[:100];ids=[r['example_id'] for r in F.rows];all_ix=np.array([i for i,x in enumerate(ids) if x in verify]);route_ix=np.array([i for i in rank if ids[i] in verify]);
res={'seed':seed,'baseline':F.metric(F.y,base),'source_plan_sha256':b['plan_sha256'],'new_calls':0,'verified_record_count':len(verify),'overlap_top100':len(route_ix),'arms':{}}
for label,ix in [('all_cached_99',all_ix),('route_cached',route_ix)]:
    for alpha in [.25,.5,.75,1.]:
        new=[x.copy() for x in risk]
        for i in ix:
            vals=fuse(*(v[i] for v in risk),verify[ids[i]],tp,alpha)
            for dst,src in zip(new,vals):dst[i]=src
        _,_,q=F.decode(*new);assert np.array_equal(q[np.setdiff1d(np.arange(len(base)),ix)],base[np.setdiff1d(np.arange(len(base)),ix)])
        stats=F.metric(F.y,q);stats.update({'selected':len(ix),'corrected':int(((q==F.y)&(base!=F.y)).sum()),'introduced':int(((q!=F.y)&(base==F.y)).sum()),'changed':int((q!=base).sum())});res['arms'][f'{label}/alpha={alpha}']=stats
(F.a.out/f'cached-verifier-{seed}.json').write_text(json.dumps(res,indent=1));print(seed,'overlap',len(route_ix),'baseline',res['baseline']['macro_f1'],[(k,round(v['macro_f1'],4),v['corrected'],v['introduced']) for k,v in res['arms'].items()])
