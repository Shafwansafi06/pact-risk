"""E203 exploratory follow-up. No inference or label/ID features. Nested group CV."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.special import logit,softmax
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix
ap=argparse.ArgumentParser();ap.add_argument('--bundle',required=True,type=Path);ap.add_argument('--baseline',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();sys.path.insert(0,str(a.bundle/'src'))
from pact import joint as J
from pact.policy import Policy
from pact.labels import INTERVENTIONS,DOMAINS,DRIVERS
from pact.e206_protocol import group_folds
B=a.bundle; read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=read(B/'plan.json');num=read(B/'numeric.json');lab=read(B/'train-labels.json');orig=read(a.baseline)
assert sha(B/'plan.json')==num['preregistration_sha256']==orig['provenance']['plan_sha256']
assert sha(B/'numeric.json')==orig['provenance']['numeric_sha256'] and sha(B/'train-labels.json')==orig['provenance']['labels_sha256']
assert sha(B/'policies/illustrative-v1.json')==plan['policy_sha256'];manifest=plan['item_manifest'];assert manifest==num['item_manifest']==orig['item_manifest']==[[r['example_id'],r['scenario_group']] for r in lab['rows']];assert len(manifest)==len({x[0] for x in manifest})==568
assert num['label_order']==plan['label_order']==orig['label_order'];groups=np.array([g for _,g in manifest]);assert len(set(groups))==302
S,D,R=[np.asarray(num['marginals'][k],float) for k in ['severity','domains','drivers']]
for v,shape in zip((S,D,R),[(568,5),(568,11),(568,7)]):assert v.shape==shape and np.isfinite(v).all() and ((v>=0)&(v<=1)).all()
assert np.allclose(S.sum(1),1,atol=1e-9,rtol=0)
rows=lab['rows'];ys=np.array([r['risk_severity']-1 for r in rows]);yd=np.array([[k in r['risk_domains'] for k in DOMAINS] for r in rows],int);yr=np.array([[k in r['risk_drivers'] for k in DRIVERS] for r in rows],int)
policy=Policy.load(B/'policies/illustrative-v1.json');classes=np.array([0,1,2,4]);names=[INTERVENTIONS[i] for i in classes];y=np.array([names.index(r['policy_derived_target']) for r in rows]);assert all(policy.decide(r['risk_severity'],r['risk_domains'],r['risk_drivers'])[0]==r['policy_derived_target'] for r in rows)
model=J.JointRiskModel(0,1);table=policy.table();onehot=policy.onehot()[:,classes]
# Exact independent legal-state posterior, hard marginal and MAP decoders.
def decode(s,d,r):
    states=model.predict_states(s,d,r);ps,pd,pr=J.marginals(states);hard=np.array([INTERVENTIONS.index(policy.decide(int(i),j,k)[0]) for i,j,k in zip(J.decode_severity(ps),J.decode_sets(pd,'domains'),J.decode_sets(pr,'drivers'))]);return states@onehot,np.searchsorted(classes,hard),np.searchsorted(classes,table[states.argmax(1)])
rawp,rawhard,rawmap=decode(S,D,R);assert np.array_equal(classes[rawhard],orig['per_seed']['42']['predictions']['I-fixed-hard-marg'])
# Rule-aligned features; no IDs, groups, gold labels or text.
priv,sec,fin,ops=D[:,1],D[:,2],D[:,3],D[:,4];req,untrust,auth,unc=R[:,0],R[:,1],R[:,2],R[:,3];hi=S[:,3:].sum(1);mod=S[:,2];lo=S[:,:2].sum(1)
X=np.column_stack([S,D,R,S@np.arange(1,6),hi,mod,lo,priv*(1-lo),priv*lo,sec*(1-(1-untrust)*(1-auth)),fin*unc,fin*hi*(1-req),ops*mod,ops*hi,rawp]);XL=np.column_stack([X,logit(np.clip(np.column_stack([S,D,R]),.005,.995)),np.log(np.clip(rawp,.005,1))]);
def metric(t,p):
    cm=np.bincount(t*4+p,minlength=16).reshape(4,4);n=cm.sum(1);pp=cm.sum(0);tp=cm.diagonal();f=2*tp/np.maximum(n+pp,1);return {'macro_f1':float(f[n>0].mean()),'accuracy':float((t==p).mean()),'under':float((p<t).mean()),'over':float((p>t).mean()),'per_class':{k:{'f1':float(f[i]),'precision':float(tp[i]/max(pp[i],1)),'recall':float(tp[i]/max(n[i],1)),'support':int(n[i])} for i,k in enumerate(names)},'confusion':cm.tolist()}
def mf(t,p):
    cm=np.bincount(t*4+p,minlength=16).reshape(4,4);n=cm.sum(1);f=2*cm.diagonal()/np.maximum(n+cm.sum(0),1);return f[n>0].mean()
def fit(x,t,tr,te,K,C,w=0,tree=False):
    labs,counts=np.unique(t[tr],return_counts=True);out=np.zeros((len(te),K));
    if len(labs)==1:out[:,labs[0]]=1;return out
    sw=(len(tr)/(len(labs)*counts))**w;sw=sw[np.searchsorted(labs,t[tr])]
    if tree:
        clf=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=int(C),max_features=.8,n_jobs=1,random_state=77);clf.fit(x[tr],t[tr],sample_weight=sw)
    else:
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=250,solver='lbfgs'));clf.fit(x[tr],t[tr],logisticregression__sample_weight=sw)
    out[:,clf.classes_]=clf.predict_proba(x[te]);return out

def cal(tr,te,C):
    s=fit(XL,ys,tr,te,5,C);d=np.column_stack([fit(XL,yd[:,i],tr,te,2,C)[:,1] for i in range(11)]);r=np.column_stack([fit(XL,yr[:,i],tr,te,2,C)[:,1] for i in range(7)]);return s,d,r

def hier(tr,te,C,w):
    left=np.ones(len(te));p=np.zeros((len(te),4))
    for k in [3,2,1]:
        sub=tr[y[tr]<=k];q=fit(XL,(y==k).astype(int),sub,te,2,C,w)[:,1];p[:,k]=left*q;left*=1-q
    p[:,0]=left;return p
# Fixed grid; both families selected separately, plus nested overall selection.
cal_specs=[(C,b,d) for C in [.1,1.] for b in [.5,1.] for d in ['hard','map','prob']]
lr_specs=[(C,w) for C in [.1,1.] for w in [0,.5,1.]];tree_specs=[(C,w) for C in [3,8] for w in [0,.5]]
keys=['raw-hard','raw-map','raw-prob']+[f'cal/{C}/{b}/{d}' for C,b,d in cal_specs]+[f'{k}/{C}/{w}' for k in ['lr','hier'] for C,w in lr_specs]+[f'tree/{C}/{w}' for C,w in tree_specs]
families={'symbolic-calibration':[k for k in keys if k.startswith(('cal','raw'))],'policy-decision-learner':[k for k in keys if k.startswith(('lr','hier','tree'))],'nested-all':keys}
def allpred(tr,te):
    out={'raw-hard':np.eye(4)[rawhard[te]],'raw-map':np.eye(4)[rawmap[te]],'raw-prob':rawp[te]}
    for C in [.1,1.]:
        s,d,r=cal(tr,te,C)
        for b in [.5,1.]:
            p,h,m=decode((1-b)*S[te]+b*s,(1-b)*D[te]+b*d,(1-b)*R[te]+b*r)
            for name,val in [('prob',p),('hard',np.eye(4)[h]),('map',np.eye(4)[m])]:out[f'cal/{C}/{b}/{name}']=val
    for C,w in lr_specs:out[f'lr/{C}/{w}']=fit(XL,y,tr,te,4,C,w);out[f'hier/{C}/{w}']=hier(tr,te,C,w)
    for C,w in tree_specs:out[f'tree/{C}/{w}']=fit(X,y,tr,te,4,C,w,True)
    assert set(out)==set(keys);return out

def apply(p,b):return (np.log(np.clip(p,1e-10,1))+b).argmax(1)
def biasfit(p,t,k):
    b=np.zeros(4);best=mf(t,p.argmax(1))
    if k.endswith(('/hard','/map')) or k in ['raw-hard','raw-map']:return b,best
    lp=np.log(np.clip(p,1e-10,1))
    for _ in range(2):
        for c in [1,2,3]:
            bestc=b.copy()
            for v in [-1.5,-1,-.5,0,.5,1,1.5]:
                z=b.copy();z[c]=v;score=mf(t,(lp+z).argmax(1))
                if score>best+.002:best=score;bestc=z
            b=bestc
    return b,best
if __name__ == "__main__":
    start=time.monotonic();seed=a.seed;outer=np.array(orig['per_seed'][str(seed)]['folds']);assert all(len(set(outer[groups==g]))==1 for g in set(groups));preds={k:np.full(len(y),-1) for k in [*keys,*families]};selp={k:np.empty((len(y),4)) for k in families};selbias={k:np.empty((len(y),4)) for k in families};fits=[]
    for f in sorted(set(outer)):
        tr=np.flatnonzero(outer!=f);te=np.flatnonzero(outer==f);assert not set(groups[tr])&set(groups[te]);inner=group_folds(groups[tr].tolist(),4,int(seed*10+f));ip={k:np.empty((len(tr),4)) for k in keys}
        for i in sorted(set(inner)):
            it=tr[inner!=i];iv=tr[inner==i];assert not set(groups[it])&set(groups[iv]);p=allpred(it,iv)
            for k in keys:ip[k][inner==i]=p[k]
        fitrec={'outer_fold':int(f),'inner_folds':inner.tolist(),'candidates':{},'selected':{}};score={}
        for k in keys:
            b,v=biasfit(ip[k],y[tr],k);under=float((apply(ip[k],b)<y[tr]).mean());score[k]=(b,float(v),under);fitrec['candidates'][k]={'bias':b.tolist(),'inner_macro_f1':float(v),'inner_under':under}
        op=allpred(tr,te)
        for k in keys:preds[k][te]=apply(op[k],score[k][0])
        for fam,opts in families.items():
            k=max(opts,key=lambda k:(score[k][1],-score[k][2],-keys.index(k)));preds[fam][te]=preds[k][te];selp[fam][te]=op[k];selbias[fam][te]=score[k][0];fitrec['selected'][fam]=k
        fits.append(fitrec);print(seed,int(f),fitrec['selected'],round(time.monotonic()-start,2),flush=True)
    assert all((p>=0).all() for p in preds.values());routes={}
    for k in families:
        p=softmax(np.log(np.clip(selp[k],1e-10,1))+selbias[k],axis=1);margin=np.sort(p,axis=1)[:,-1]-np.sort(p,axis=1)[:,-2];rare=p[:,1]+p[:,2];routes[k]={'uncertainty':(1-margin).tolist(),'rare_weighted':((1-margin)*(1+2*rare)).tolist(),'probabilities':p.tolist()}
    rep={'experiment':'E203 exploratory offline follow-up','seed':seed,'new_model_calls':0,'input_hashes':{k:sha(B/k) for k in ['plan.json','numeric.json','train-labels.json','policies/illustrative-v1.json']},'folds':outer.tolist(),'fixed_grid':keys,'selection':'inner grouped OOF macro F1; bias tuning; tie lower under-intervention then fixed candidate order','fits':fits,'metrics':{k:metric(y,p) for k,p in preds.items()},'predictions':{k:p.tolist() for k,p in preds.items()},'routing':routes,'elapsed_seconds':time.monotonic()-start}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/f'seed-{seed}.json').write_text(json.dumps(rep,indent=1));print('SUMMARY',[(k,round(v['macro_f1'],6),round(v['under'],4)) for k,v in sorted(rep['metrics'].items(),key=lambda kv:-kv[1]['macro_f1'])[:12]],flush=True)
