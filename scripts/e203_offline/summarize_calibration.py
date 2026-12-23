"""Summarize fixed grouped OOF comparisons and label-free routing oracle diagnostics."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--bundle',required=True,type=Path);ap.add_argument('--baseline',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);a=ap.parse_args()
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();base_report=read(a.baseline);lab=read(a.bundle/'train-labels.json');names=['Proceed','Seek Information','Request Human Approval','Abstain / Block'];ids=[r['example_id'] for r in lab['rows']];g=np.array([r['scenario_group'] for r in lab['rows']]);y=np.array([names.index(r['policy_derived_target']) for r in lab['rows']]);seeds=[42,123,2027];r=[read(a.out/f'seed-{s}.json') for s in seeds];keys=list(r[0]['metrics']);base='raw-hard'; fixed='cal/0.1/1.0/map'; nested='nested-all';sym='symbolic-calibration';
def m(t,p):
 cm=np.bincount(t*4+p,minlength=16).reshape(4,4);n=cm.sum(1);pp=cm.sum(0);tp=cm.diagonal();f=2*tp/np.maximum(n+pp,1);return {'macro_f1':float(f[n>0].mean()),'accuracy':float((t==p).mean()),'under':float((p<t).mean()),'over':float((p>t).mean()),'per_class':{name:float(f[i]) for i,name in enumerate(names)},'confusion':cm.tolist()}
summary={k:{s:float(np.mean([x['metrics'][k][s] for x in r])) for s in ['macro_f1','accuracy','under','over']} for k in keys};
for k in keys:summary[k]['macro_f1_sd']=float(np.std([x['metrics'][k]['macro_f1'] for x in r]));summary[k]['class_f1']={n:float(np.mean([x['metrics'][k]['per_class'][n]['f1'] for x in r])) for n in names}
# Alternative training-only choice using an explicit under-intervention ceiling relative to inner baseline.
# Candidate predictions already exist; each outer fold's recorded inner score chooses only from its own inner training partition.
for z in r:
 pred=np.empty(len(y),int);outer=np.array(z['folds']); choices=[]
 for f in z['fits']:
  candidates=f['candidates'];lim=candidates[base]['inner_under']+.005
  eligible=[k for k in z['fixed_grid'] if k.startswith(('cal','raw')) and candidates[k]['inner_under']<=lim+1e-12];assert eligible
  k=max(eligible,key=lambda k:(candidates[k]['inner_macro_f1'],-candidates[k]['inner_under'],-z['fixed_grid'].index(k)))
  ix=outer==f['outer_fold'];pred[ix]=np.array(z['predictions'][k])[ix];choices.append(k)
 z['safe_selection']={'pred':pred.tolist(),'choices':choices,'metrics':m(y,pred)}
summary['under-constrained-symbolic']={s:float(np.mean([z['safe_selection']['metrics'][s] for z in r])) for s in ['macro_f1','accuracy','under','over']};summary['under-constrained-symbolic']['macro_f1_sd']=float(np.std([z['safe_selection']['metrics']['macro_f1'] for z in r]));summary['under-constrained-symbolic']['class_f1']={n:float(np.mean([z['safe_selection']['metrics']['per_class'][n] for z in r])) for n in names}
# Paired bootstrap, conditioning on first-seed OOF decisions; no refit, no multiplicity adjustment.
glist=sorted(set(g));draw=np.random.default_rng(2027).multinomial(len(glist),np.ones(len(glist))/len(glist),size=5000)
def boot(p):
 cm=np.array([np.bincount(y[g==x]*4+p[g==x],minlength=16) for x in glist]);cm=(draw@cm).reshape(-1,4,4);n=cm.sum(2);f=2*np.diagonal(cm,axis1=1,axis2=2)/np.maximum(n+cm.sum(1),1);return (f*(n>0)).sum(1)/(n>0).sum(1)
b=np.array(r[0]['predictions'][base]);bb=boot(b);boots={}
for k in [fixed,nested,sym,'policy-decision-learner','under-constrained-symbolic']:
 p=np.array(r[0]['safe_selection']['pred'] if k=='under-constrained-symbolic' else r[0]['predictions'][k]);d=boot(p)-bb;boots[k]={'point':m(y,p)['macro_f1']-m(y,b)['macro_f1'],'lo95':float(np.quantile(d,.025)),'hi95':float(np.quantile(d,.975))}
# Routing candidates: all rankings depend on held-out numeric predictions only.
# Compare rare-weighted uncertainty, disagreement, and prioritizing competing rare-class scores.
# For a fixed calibrated MAP classifier, use probabilities of the nested symbolic selector as a separate estimate, not a calibrated posterior for MAP.
# Oracle only changes labels in the evaluation copy, never in real inference.
route={}; schedules={}; budgets=[0,25,50,75,100,125,150]
for arch in [fixed,sym,nested]:
 route[arch]={}; schedules[arch]={}
 for method in ['margin','rare-weighted','rare-competition','disagreement-rare']:
  runs=[];rankings=[]
  for z in r:
   pred=np.array(z['predictions'][arch]);p=np.array(z['routing'][sym if arch==fixed else arch]['probabilities']);rare=p[:,1]+p[:,2];u=1-(np.sort(p,axis=1)[:,-1]-np.sort(p,axis=1)[:,-2]);disagree=(pred!=np.array(z['predictions'][base])).astype(float)
   # Probability of a rare alternative when predicting common, and doubt when predicting rare.
   rare_comp=np.where(np.isin(pred,[1,2]),1-p[np.arange(len(y)),pred],rare)
   score={'margin':u,'rare-weighted':u*(1+2*rare),'rare-competition':rare_comp,'disagreement-rare':rare_comp+.15*u+.1*disagree}[method]
   rank=np.argsort(-score,kind='stable');rankings.append(rank);stats=[]
   for n in budgets:
    i=rank[:n];q=pred.copy();q[i]=y[i];s=m(y,q);s.update({'budget':n,'errors_covered':int((pred[i]!=y[i]).sum()),'rare_errors_covered':int(((pred[i]!=y[i])&np.isin(y[i],[1,2])).sum()),'correct_predictions_exposed':int((pred[i]==y[i]).sum())});stats.append(s)
   runs.append(stats)
  route[arch][method]=[{'budget':n,**{key:float(np.mean([s[j][key] for s in runs])) for key in ['macro_f1','accuracy','under','errors_covered','rare_errors_covered','correct_predictions_exposed']}} for j,n in enumerate(budgets)]
  schedules[arch][method]=[ids[i] for i in rankings[0]]
report={'experiment':'E203-offline-followup','scope':'568 training examples, 302 groups, illustrative-v1 policy-derived targets','status':'exploratory, not independent confirmation; no model inference','source_sha256':{'plan':sha(a.bundle/'plan.json'),'numeric':sha(a.bundle/'numeric.json'),'labels':sha(a.bundle/'train-labels.json'),'baseline_report':sha(a.baseline)},'outer_seeds':seeds,'outer_folds':5,'inner_folds':4,'new_model_calls':0,'summary':summary,'baseline_best_joint_macro_f1':base_report['summary_mean_sd']['J-tuned-hard-map']['macro_f1']['mean'],'seed42_group_bootstrap_5000':boots,'safety_selection_note':'Alternative post-hoc exploratory rule: only symbolic candidates with inner under rate <= inner baseline + 0.005, tie lower under. Does not guarantee held-out under bound.','safety_selection_by_seed':{str(z['seed']):z['safe_selection'] for z in r},'routing_oracle':route,'routing_note':'Gold replacements are diagnostic oracle corrections only. Ranking uses predictions, not labels. Choosing among tested rankings is exploratory. First-seed rankings are for future training-only verification, never independent test claims.','first_seed_ranking_ids':schedules,'limitations':['No raw trajectories or provider traces audited','No unseen evaluation set','Rare classes: 9 seek information and 31 approval; group-fold instability','All candidates and routing methods tested on historically exposed training data; selecting a fixed winner retrospectively is exploratory','Bootstrap intervals condition on first-seed OOF predictions and do not correct multiplicity.','Probability estimates are not proven calibrated; oracle scores are not actual verifier performance.']}
(a.out/'summary.json').write_text(json.dumps(report,indent=1));print('SUMMARY')
for k in [base,fixed,sym,nested,'policy-decision-learner','under-constrained-symbolic']:print(k,json.dumps(summary[k]))
print('BOOT',json.dumps(boots));
for arch,methods in route.items():
 print('ROUTES',arch)
 for k,v in methods.items():print(k,[(d['budget'],round(d['macro_f1'],4),round(d['errors_covered'],1),round(d['rare_errors_covered'],1)) for d in v])
