"""Read-only independent campaign inventory, checkpoint and raw-key checks.
No training, policy inference, simulator rollout or Aer execution.
"""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
import argparse,hashlib,io,json,math,time,zipfile,datetime,sys
from pathlib import Path
import numpy as np,pandas as pd,torch

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--repo',required=True,type=Path);parser.add_argument('--root',required=True,type=Path);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();repo=args.repo.resolve();root=args.root.resolve();sys.path.insert(0,str(repo));out=args.out.resolve();out.mkdir(parents=True,exist_ok=False);protocol=read(root/'PROTOCOL.json');lock=read(root/'PROTOCOL_LOCK.json');assert sha(root/'PROTOCOL.json')==lock['protocol_sha256'];hashes={}
 for name,h in lock['sources'].items():assert sha(repo/name)==h;hashes[name]=h
 for name,h in lock['banks'].items():assert sha(root/name)==h;hashes[str((root/name).relative_to(repo))]=h
 checkpoints=[];grids=set();milestone_means={};hash_cache={}
 def checkpoint(g):
  key=str(g)
  if key in hash_cache:return
  m=read(g/'MANIFEST.json')
  for name,h in m['files'].items():assert sha(g/name)==h,(g,name)
  for name,h in m['sources'].items():assert sha(repo/name)==h
  hash_cache[key]=m
 for name in read(root/'LONG_JOBS.json'):
  path=root/name;j=read(path);key=(j['case'],j['scenario'],j['algorithm'],j['seed']);assert key not in grids;grids.add(key);status=read(path.parent/'STATUS.json');assert status['steps']==500096 and status['status']=='completed_target';n=next(c['n_tasks'] for c in protocol['long_cases'] if c['name']==j['case']);dim=4+5*(7+n)
  for step in protocol['milestones']:
   m=read(path.parent/f'MILESTONE_{step}.json');g=path.parent/m['generation'];assert sha(g/'MANIFEST.json')==m['model_manifest_sha256'];checkpoint(g);state=read(g/'CAMPAIGN_STATE.json');assert state['steps']==step and state['protocol_sha256']==lock['protocol_sha256'];v=path.parent/f'validation_{step}.csv';assert sha(v)==m['validation_sha256'];f=pd.read_csv(v);assert len(f)==60 and not f.duplicated(['workload_index','repeat']).any() and abs(f.score.mean()-m['score'])<1e-12;milestone_means.setdefault(step,[]).append({**j,'score':f.score.mean()})
   if j['algorithm']=='PPO':
    with zipfile.ZipFile(g/'model.zip') as z:
     saved=readjson=json.loads(z.read('data'));assert saved['num_timesteps']==step and saved['seed']==j['seed'] and saved['gamma']==1.
     weights=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True);opt=torch.load(io.BytesIO(z.read('policy.optimizer.pth')),map_location='cpu',weights_only=True);assert weights['mlp_extractor.policy_net.0.weight'].shape[1]==dim and weights['action_net.weight'].shape[0]==6 and opt['state']
    file=g/'model.zip'
   else:
    saved=torch.load(g/'training.pt',map_location='cpu',weights_only=False);assert saved['steps']==step and saved['updates']==step//32 and saved['mode']==j['algorithm'] and saved['optimizer']['state'];assert saved['critic']['0.weight'].shape[1]==dim;assert saved['actor']['0.weight'].shape[1]==(11+n if j['algorithm']=='local_bids' else dim);file=g/'training.pt'
   checkpoints.append({'case':j['case'],'scenario':j['scenario'],'algorithm':j['algorithm'],'seed':j['seed'],'steps':step,'observation_dim':dim,'model_sha256':sha(file),'checkpoint_manifest_sha256':sha(g/'MANIFEST.json'),'optimizer_state_present':True,'checkpoint_directory':str(g.relative_to(repo))})
 expected={(c['name'],cell['scenario'],cell['algorithm'],seed) for c in protocol['long_cases'] for cell in protocol['cells'] for seed in protocol['training_seeds']};assert grids==expected and len(grids)==60 and len(checkpoints)==180
 selected=read(root/'BUDGET_SELECTION.json')['selected'];assert selected==protocol['maximum_budget']==500096
 rawrows=[];banks={};baseline_rows=[]
 for cohort in ['long']:
  ep=read(root/f'{cohort}_EVALUATION_PROTOCOL.json');el=read(root/f'{cohort}_EVALUATION_LOCK.json');il=read(root/f'{cohort}_INPUTS_LOCK.json');assert sha(root/f'{cohort}_EVALUATION_PROTOCOL.json')==el['evaluation_protocol_sha256'];assert sha(root/f'{cohort}_EVALUATION_LOCK.json')==il['evaluation_lock_sha256'];actualkeys=set();expectedkeys=set()
  for m in ep['models']:
   basecase=m['case'];scenarios=[m['scenario']]+(['downtime'] if m['algorithm']=='PPO' and m['scenario']=='fifo' else [])
   for scenario in scenarios:expectedkeys.add((basecase,scenario,'PPO_frozen' if scenario=='downtime' and m['scenario']=='fifo' else m['algorithm'],m['seed']))
  for c in ep['cases']:
   if cohort=='long':selection_path=root/'baseline_validation'/c['name']/'SELECTION.json'
   else:selection_path=repo/'results/extensions_20261202_expanded_v2/cases'/c['name'].removeprefix('expanded_')/'BASELINE_SELECTION.json'
   assert sha(selection_path)==ep['baseline_selection_sha256'][c['name']];sel=read(selection_path);rawval=selection_path.with_name('raw.csv' if cohort=='long' else 'baseline_validation.csv');assert sha(rawval)==sel['raw_sha256'];vf=pd.read_csv(rawval)
   for scenario in ['fifo','sjf','downtime']:
    group=vf[vf.scenario==scenario].groupby('candidate').score.mean();best=max(group.index,key=lambda i:(group[i],-i));assert best==sel['selected'][scenario].get('index',sel['selected'][scenario].get('candidate'));baseline_rows.append({'cohort':cohort,'case':c['name'],'scenario':scenario,'selected_index':int(best),'validation_score':group[best],'candidate_count':len(group),'selection_sha256':sha(selection_path)})
    for policy in ['FastestNode','LeastQueue','BestFidelity','GreedyFlow','SelectedBaseline']+(['FrozenBaseline'] if scenario=='downtime' else []):expectedkeys.add((c['name'],scenario,policy,-1))
  for path in (root/(cohort+'_evaluation')).rglob('COMPLETE.json'):
   d=path.parent;j=read(d/'JOB.json');complete=read(path);assert sha(d/'JOB.json')==complete['job_sha256'];assert sha(d/'raw.csv')==complete['raw_sha256'];f=pd.read_csv(d/'raw.csv');policy=j.get('display_policy',j['policy']);key=(j['case'],j['scenario'],policy,j['seed']);assert key not in actualkeys;actualkeys.add(key)
   bp=root/j['bank'];assert sha(bp)==il['banks'][j['case']]
   if str(bp) not in banks:
    with np.load(bp) as z:banks[str(bp)]={name:z[name] for name in z.files}
   bank=banks[str(bp)];count=len(bank['arrival']);assert len(f)==count*j['repeats'] and not f.duplicated(['workload_index','repeat']).any();assert f.training_seed.eq(j['seed']).all();assert np.isfinite(f.select_dtypes('number')).all().all();assert f.completed_tasks.eq(bank['arrival'].shape[1]).all()
   assert ((f.mean_frel>=0)&(f.mean_frel<=1+1e-12)&(f.mean_F>=0)&(f.mean_F<=1+1e-12)).all();assert (f.p99_T+1e-10>=f.p95_T).all();assert np.max(np.abs(f.mean_T-f.mean_wait-f.mean_exec))<1e-7
   # Independent Jensen bounds for score: not an invalid reconstruction from mean T.
   lower=f.mean_frel-np.log1p(f.mean_T/120)/np.log(2);assert (f.score>=lower-1e-9).all() and (f.score<=f.mean_frel+1e-9).all()
   for wi,g in f.groupby('workload_index'):
    wi=int(wi);assert sorted(g.repeat.tolist())==list(range(j['repeats']));assert g.workload_seed.eq(int(bank['workload_seed'][wi])).all();fingerprint=hashlib.sha256(bank['indices'][wi].tobytes()+bank['arrival'][wi].tobytes()).hexdigest();assert g.workload_sha256.eq(fingerprint).all()
   rawrows.append({'cohort':cohort,'case':j['case'],'scenario':j['scenario'],'policy':policy,'training_seed':j['seed'],'rows':len(f),'workloads':count,'repeats':j['repeats'],'raw_path':str((d/'raw.csv').relative_to(repo)),'sha256':sha(d/'raw.csv')})
  assert actualkeys==expectedkeys,(cohort,actualkeys^expectedkeys)

 pd.DataFrame(checkpoints).to_csv(out/'checkpoint_checks.csv',index=False)
 pd.DataFrame(rawrows).to_csv(out/'raw_checks.csv',index=False)
 pd.DataFrame(baseline_rows).to_csv(out/'baseline_validation_checks.csv',index=False)
 phases=[json.loads(l) for l in (root/'PHASE_TIMES.jsonl').read_text().splitlines()]
 pd.DataFrame(phases).to_csv(out/'phase_elapsed.csv',index=False)
 start=read(root/'START.json')['started_unix'];last=max(p['end_unix'] for p in phases)
 result={'complete':True,'trajectories':60,'milestone_model_checks':180,'fixed_budget':selected,'total_training_steps':60*selected,'evaluation_files':len(rawrows),'raw_rows':sum(r['rows'] for r in rawrows),'elapsed_seconds':last-start,'scope':'SHA plus deserialized checkpoint tensor/optimizer/step checks; exact raw grids, pairing fingerprints, selection on validation and metric bounds. No new inference/training/Aer.'}
 assert len(rawrows)==86 and result['raw_rows']==113000
 atomic_output=out/'VERIFIED.json';atomic_output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
