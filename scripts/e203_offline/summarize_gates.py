"""Aggregate same-protocol seed reports, and paired conditional group bootstrap."""
import argparse, json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--results',type=Path,required=True);a=p.parse_args()
rs=[json.loads((a.results/f'seed-{s}.json').read_text()) for s in [42,123,2027]]
assert all(r['source_hashes']==rs[0]['source_hashes'] and r['text_inputs']==rs[0]['text_inputs'] for r in rs)
keys=list(rs[0]['metrics']);assert all(set(r['metrics'])==set(keys) for r in rs)
s={k:{m:float(np.mean([r['metrics'][k][m] for r in rs])) for m in ['macro_f1','accuracy','under','over']}|{'class_f1':{c:float(np.mean([r['metrics'][k]['per_class'][c]['f1'] for r in rs])) for c in rs[0]['classes']},'per_seed':{str(r['seed']):r['metrics'][k]['macro_f1'] for r in rs}} for k in keys}
best=max((k for k in keys if not k.startswith('nested')),key=lambda k:s[k]['macro_f1'])
rows=json.loads((a.bundle/'train-labels.json').read_text())['rows'];names=rs[0]['classes'];y=np.array([names.index(x['policy_derived_target']) for x in rows]);g=np.array([x['scenario_group'] for x in rows]);groups=[np.flatnonzero(g==x) for x in sorted(set(g))];rng=np.random.default_rng(2027)
x=np.array(rs[0]['predictions'][best]);z=np.array(rs[0]['predictions']['fixed/calibrated-map'])
def f(t,p):
    cm=np.bincount(4*t+p,minlength=16).reshape(4,4);n=cm.sum(1);return (2*cm.diagonal()/np.maximum(n+cm.sum(0),1))[n>0].mean()
draw=[]
for _ in range(5000):
    ii=np.concatenate([groups[k] for k in rng.integers(0,len(groups),len(groups))]);draw.append(f(y[ii],x[ii])-f(y[ii],z[ii]))
r={'experiment':'E203 follow-up: policy-aware conditional gates','scope':'568 historically exposed train examples; no independent test claim','new_model_calls':0,'text_inputs':rs[0]['text_inputs'],'seeds':[42,123,2027],'summary':s,'best_retrospective':best,'bootstrap_seed42_vs_calibrated_map':{'draws':5000,'delta':f(y,x)-f(y,z),'ci95':np.quantile(draw,[.025,.975]).tolist(),'conditional_oof_predictions_no_refitting':True,'unadjusted_for_multiple_comparisons':True},'source_hashes':rs[0]['source_hashes'],'limitations':['All candidate selection is exploratory on previously exposed training data. Fixed best is retrospectively selected; nested model and bias selection uses inner group folds.','No raw trajectories supplied in current numeric run; optional text branch requires authorized local raw train data.','New gate model specializes to illustrative-v1, not arbitrary policy transfer.','Under-intervention constraint is enforced on inner OOF only, not guaranteed on outer folds.','Seek Information has nine examples; independent evaluation needed.']}
(a.results/'summary.json').write_text(json.dumps(r,indent=2));print('BEST:',best,s[best]);print('NESTED:',s['nested']);print('SAFETY CONSTRAINED:',s['nested-under-constrained']);print('BOOTSTRAP:',r['bootstrap_seed42_vs_calibrated_map'])
