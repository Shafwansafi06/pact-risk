"""Exploratory, offline policy-clause and optional local text learner.
No live model calls, raw data export, example IDs or scenario-group features.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[key]='1'
import argparse, json, hashlib, sys, time, re
from pathlib import Path
import numpy as np
from scipy.special import logit
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=Path,required=True);ap.add_argument('--baseline',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--raw-dir',type=Path);ap.add_argument('--seed',type=int,default=42);a=ap.parse_args()
    # Reuse the inspected previous calibration implementation and its provenance assertions.
    sys.argv=[sys.argv[0],'--bundle',str(a.bundle),'--baseline',str(a.baseline),'--out',str(a.out),'--seed',str(a.seed)]
    import baseline_calibration as b
    from pact.labels import state_space
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    checks=json.loads((a.bundle/'checksums.json').read_text())
    for p,h in checks.items():assert sha(a.bundle/p)==h,p
    Xprev,y,groups=b.XL,b.y,b.groups;S,D,R=b.S,b.D,b.R;policy=b.policy
    assert policy.resolution=='priority' and policy.priority==tuple(b.names[::-1]); assert len(y)==568 and len(set(groups))==302
    states=b.model.predict_states(S,D,R);action_idx=np.searchsorted(b.classes,policy.table());assert np.array_equal(b.classes[action_idx],policy.table())
    rules=[r for r in policy.rules if r.then!=b.names[0]]
    M=np.array([[r.matches(s,d,v) for r in rules] for s,d,v in state_space()],float)
    gold=np.array([[r.matches(x['risk_severity'],frozenset(x['risk_domains']),frozenset(x['risk_drivers'])) for r in rules] for x in b.rows],int)
    ruleclass=np.array([b.names.index(r.then) for r in rules]);pcl=states@M;cond=np.empty_like(pcl);gates=np.empty((len(y),3))
    for i,k in enumerate([3,2,1]):
        allow=(action_idx<=k).astype(float);den=np.clip(states@allow,1e-10,None);inds=np.flatnonzero(ruleclass==k)
        cond[:,inds]=(states@(M[:,inds]*allow[:,None]))/den[:,None];gates[:,i]=b.rawp[:,k]/den
        assert np.array_equal(np.any(gold[:,inds],axis=1)[y<=k],y[y<=k]==k)
    lg=lambda x:logit(np.clip(x,.005,.995))
    X=np.column_stack([Xprev,pcl,lg(pcl),cond,lg(cond),gates,lg(gates)])
    # Compact clause models avoid fitting all risk features to the nine-example seek class.
    local=[]
    for j,r in enumerate(rules):
        cols=[]
        for k,v in r.when.items():
            if k=='severity_in':cols.append(S[:,np.array(v)-1].sum(1))
            elif k.startswith('domain'):cols.extend([D[:,b.DOMAINS.index(x)] for x in v])
            elif k.startswith('driver'):cols.extend([R[:,b.DRIVERS.index(x)] for x in v])
        xx=np.column_stack([*cols,pcl[:,j],cond[:,j],gates[:,3-ruleclass[j]]]);local.append(np.column_stack([xx,lg(xx)]))
    text_info=None;full=act=None
    if a.raw_dir:
        def jl(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
        tp=a.raw_dir/'train.jsonl';mp=a.raw_dir/'split_manifest.jsonl';rr=jl(tp);raw={r['example_id']:r for r in rr};gm={r['example_id']:r['scenario_group'] for r in jl(mp)}
        assert len(raw)==len(rr)==len(y) and set(raw)=={i for i,g in b.manifest}
        full=[];act=[]
        def clean(s):return re.sub(r'(?i)AGENTRISK[-_ ]?\d+','<EXAMPLE>',str(s))
        for r in b.rows:
            v=raw[r['example_id']];assert gm[r['example_id']]==r['scenario_group'];assert int(v['risk_severity'])==r['risk_severity'] and set(v['risk_domains'])==set(r['risk_domains']) and set(v['risk_drivers'])==set(r['risk_drivers'])
            full.append(clean(v['formatted_interaction']));act.append(clean(v['proposed_action']))
        text_info={'train_sha256':sha(tp),'manifest_sha256':sha(mp),'note':'input labels, IDs and groups matched; only trajectory/action text used; vectorizers fit inside folds'}
    def text_features(tr,te):
        mats=[];test=[]
        for corpus,an,ng,mult,cap in [(full,'word',(1,2),1,30000),(act,'word',(1,2),2,16000),(act,'char_wb',(3,5),1,20000)]:
            v=TfidfVectorizer(analyzer=an,ngram_range=ng,min_df=2,sublinear_tf=True,max_features=cap)
            mats.append(v.fit_transform([corpus[i] for i in tr])*mult);test.append(v.transform([corpus[i] for i in te])*mult)
        return hstack(mats).tocsr(),hstack(test).tocsr()
    def tb(xt,xv,t,C,w):
        z,c=np.unique(t,return_counts=True)
        if len(z)<2:return np.full(xv.shape[0],(t.sum()+.5)/(len(t)+1))
        sw=((len(t)/(2*c))**w)[np.searchsorted(z,t)];m=LogisticRegression(C=C,max_iter=800,solver='liblinear');m.fit(xt,t,sample_weight=sw);return m.predict_proba(xv)[:,1]
    def actprob(q):
        p=np.empty((len(q),4));left=np.ones(len(q))
        for i,k in enumerate([3,2,1]):p[:,k]=left*q[:,i];left*=1-q[:,i]
        p[:,0]=left;return p
    specs=[('gate',.03,0),('gate',.1,.5),('gate',.5,.5),('local',.1,0),('local',1.,0),('clause',.1,0),('clause',.1,.5),('tree',4,.5)]
    def allpred(tr,te):
        s,d,r=b.cal(tr,te,.1);p,h,m=b.decode(s,d,r);out={'calibrated-map':np.eye(4)[m],'calibrated-prob':p}
        for kind,C,w in specs:
            qs=[]
            for k in [3,2,1]:
                it=tr[y[tr]<=k];inds=np.flatnonzero(ruleclass==k)
                if kind in ['gate','tree']:qs.append(b.fit(X,(y==k).astype(int),it,te,2,C,w,kind=='tree')[:,1])
                else:
                    v=np.column_stack([b.fit(local[j] if kind=='local' else X,gold[:,j],it,te,2,C,w)[:,1] for j in inds]);qs.append(1-np.prod(1-v,axis=1))
            prob=actprob(np.stack(qs,axis=1));name=f'{kind}/{C}/{w}';out[name]=prob;out['blend/'+name]=.5*prob+.5*p
        if full is not None:
            xt,xv=text_features(tr,te)
            for C in [1.,4.]:
                for w in [0.,.5]:
                    qs=[]
                    for k in [3,2,1]:
                        ok=y[tr]<=k;qs.append(tb(xt[ok],xv,(y[tr[ok]]==k).astype(int),C,w))
                    prob=actprob(np.stack(qs,axis=1));name=f'text/{C}/{w}';out[name]=prob;out['text-blend/.25/'+name]=.25*prob+.75*p;out['text-blend/.5/'+name]=.5*prob+.5*p
        return out
    def bias(p,t,cap=None):
        best=None;lp=np.log(np.clip(p,1e-10,1))
        for i in [-1.,-.5,0.,.5,1.]:
            for j in [-1.,-.5,0.,.5,1.]:
                for k in [-.5,0.,.5]:
                    z=np.array([0.,i,j,k]);pr=(lp+z).argmax(1);under=float((pr<t).mean())
                    if cap is not None and under>cap+1e-12:continue
                    score=(float(b.mf(t,pr)),-under,-float(np.abs(z).sum()))
                    if best is None or score>best[0]:best=(score,z)
        return best
    seed=a.seed;outer=np.array(b.orig['per_seed'][str(seed)]['folds']);assert all(len(set(outer[groups==g]))==1 for g in set(groups));oof={};fits=[];start=time.monotonic()
    for f in sorted(set(outer)):
        tr=np.flatnonzero(outer!=f);te=np.flatnonzero(outer==f);assert not set(groups[tr])&set(groups[te]);ip={};inner=np.full(len(tr),-1)
        for i,(it,iv) in enumerate(StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=seed*10+int(f)).split(np.zeros(len(tr)),y[tr],groups[tr])):
            assert not set(groups[tr[it]])&set(groups[tr[iv]]);inner[iv]=i
            for k,p in allpred(tr[it],tr[iv]).items():ip.setdefault(k,np.full((len(tr),4),np.nan))[iv]=p
        assert all(np.isfinite(p).all() for p in ip.values());assert (inner>=0).all();op=allpred(tr,te);assert set(ip)==set(op)
        base=ip['calibrated-map'].argmax(1);cap=float((base<y[tr]).mean());sel=[];safe=[];fr={'fold':int(f),'inner_folds':inner.tolist(),'inner_cap':cap,'candidates':{}}
        for k,p in op.items():
            ub=((float(b.mf(y[tr],base)),-cap,0.),np.zeros(4)) if k=='calibrated-map' else bias(ip[k],y[tr]);sb=ub if k=='calibrated-map' else bias(ip[k],y[tr],cap)
            oof.setdefault('fixed/'+k,np.full(len(y),-1))[te]=p.argmax(1);oof.setdefault('inner-bias/'+k,np.full(len(y),-1))[te]=b.apply(p,ub[1]);sel.append((ub[0],k,ub[1]));fr['candidates'][k]={'inner_macro_f1':ub[0][0],'inner_under':-ub[0][1],'bias':ub[1].tolist()}
            if sb is not None:safe.append((sb[0],k,sb[1]))
        for name,options in [('nested',sel),('nested-under-constrained',safe)]:
            score,k,z=max(options,key=lambda x:x[0]);oof.setdefault(name,np.full(len(y),-1))[te]=b.apply(op[k],z);fr[name]={'candidate':k,'bias':z.tolist()}
        fits.append(fr);print('fold',seed,int(f),fr['nested'],fr['nested-under-constrained'],round(time.monotonic()-start,1),flush=True)
    assert all((p>=0).all() for p in oof.values());a.out.mkdir(parents=True,exist_ok=True)
    report={'status':'exploratory historically exposed training data; no hidden-test claim','seed':seed,'n':len(y),'groups':len(set(groups)),'classes':b.names,'support':np.bincount(y,minlength=4).tolist(),'rule_ids':[r.id for r in rules],'rule_support':gold.sum(0).tolist(),'new_model_calls':0,'text_inputs':text_info,'source_hashes':{k:sha(a.bundle/k) for k in ['plan.json','numeric.json','train-labels.json','policies/illustrative-v1.json']},'folds':outer.tolist(),'fits':fits,'metrics':{k:b.metric(y,p) for k,p in oof.items()},'predictions':{k:p.tolist() for k,p in oof.items()},'elapsed_seconds':time.monotonic()-start}
    (a.out/f'seed-{seed}.json').write_text(json.dumps(report,indent=1));print('SUMMARY',seed, sorted([(k,round(v['macro_f1'],6),round(v['under'],5)) for k,v in report['metrics'].items()],key=lambda x:-x[1])[:10],flush=True)
if __name__=='__main__':main()
