"""Checkpoint-safe, owned-process campaign controller with a 24h wall deadline."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
import argparse,collections,fcntl,json,signal,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,pandas as pd,psutil
from scripts.extension_v3.common import *
STOP=False

def stop_signal(*_):
 global STOP;STOP=True

def task(root,kind,identity,job,**extra):
 d=root/kind/identity;d.mkdir(parents=True,exist_ok=True);p=d/'JOB.json'
 if p.exists():assert read(p)==job
 else:atomic_json(p,job)
 return {'directory':d,'job':p,**extra}

def run_batch(root,phase,commands,workers,deadline):
 record(root,phase,total=len(commands),completed=0);pending=list(commands);active={};done=0;failed=[];start=time.time()
 while pending or active:
  if STOP or stopped(root) or time.time()>deadline:
   (root/'STOP').touch()
   for process,item in active.items():
    if not item.get('aer'):process.send_signal(signal.SIGTERM)
   pending=[]
  while pending and len(active)<workers and not (STOP or stopped(root)) and time.time()<deadline:
   item=pending.pop(0);d=item['directory']
   if (d/'COMPLETE.json').exists():
    m=read(d/'COMPLETE.json')
    if 'raw_sha256' in m:assert sha(d/'raw.csv')==m['raw_sha256']
    done+=1;continue
   if item.get('milestone') and (d/f"MILESTONE_{item['milestone']}.json").exists():done+=1;continue
   log=(d/(phase+'.log')).open('a');process=subprocess.Popen(item['command'],stdout=log,stderr=subprocess.STDOUT);active[process]={**item,'log':log}
  for process,item in list(active.items()):
   code=process.poll()
   if code is None:continue
   item['log'].close();del active[process]
   if code!=0:
    failures=item.get('attempt',0)+1
    if failures<2 and not (STOP or stopped(root)):pending.append({**item,'attempt':failures})
    else:failed.append({'job':str(item.get('job',item['directory'])),'code':code})
   else:done+=1
  atomic_json(root/'CURRENT.json',{'phase':phase,'completed':done,'total':len(commands),'active_pids':[p.pid for p in active],'pending':len(pending),'failed':failed,'elapsed_phase_seconds':time.time()-start,'updated_unix':time.time()})
  status(root)
  if not active and not pending:break
  time.sleep(1)
 with (root/'PHASE_TIMES.jsonl').open('a') as stream:stream.write(json.dumps({'phase':phase,'start_unix':start,'end_unix':time.time(),'elapsed_seconds':time.time()-start,'workers':workers,'completed':done,'planned':len(commands),'failures':failed})+'\n')
 if failed:atomic_json(root/(phase+'_FAILURES.json'),failed);return False
 return not (STOP or stopped(root))

def eval_command(root,item):return [sys.executable,str(ROOT/'scripts/extension_v3/events.py'),'evaluate','--root',str(root),'--job',str(item['job'])]

def seal_evaluations(root,cohort,cases,models,repeat,bids,arbiter):
 selections={c['name']:sha(EXPANDED/'cases'/c['name'].removeprefix('expanded_')/'BASELINE_SELECTION.json') if cohort=='short' else sha(root/'baseline_validation'/c['name']/'SELECTION.json') for c in cases}
 spec={'baseline_selection_sha256':selections,'cohort':cohort,'models':models,'cases':cases,'repeats':repeat,'bids':bids,'arbiter':arbiter,'retrospective':True};protocol=root/(cohort+'_EVALUATION_PROTOCOL.json');lock=root/(cohort+'_EVALUATION_LOCK.json')
 if protocol.exists():assert read(protocol)==spec
 else:atomic_json(protocol,spec)
 if not lock.exists():atomic_json(lock,{'evaluation_protocol_sha256':sha(protocol),'locked_before_scoring':True,'campaign_protocol_sha256':sha(root/'PROTOCOL.json')})
 return protocol.name,lock.name

def prepare_short(root,p):
 original=read(EXPANDED/'PROTOCOL.json');audit=read(root/'EXPANDED_INPUT_LOCK.json');models=[];cases=[]
 for case in original['cases']:
  label='expanded_'+case['name'];cases.append({**case,'name':label});selection=read(EXPANDED/'cases'/case['name']/'BASELINE_SELECTION.json');models.extend([{**m,'case':label,'training_case_original':case['name']} for m in audit['models'] if m['case']==case['name']])
 proto,lock=seal_evaluations(root,'short',cases,models,1,'threshold','first');commands=[]
 for c in cases:make_bank(root,c,'confirmation',p['expanded_short']['workloads'])
 atomic_json(root/'short_INPUTS_LOCK.json',{'evaluation_lock_sha256':sha(root/lock),'banks':{c['name']:sha(root/'banks'/c['name']/'confirmation.npz') for c in cases},'bound_before_first_evaluation':True})
 for m in models:
  for scenario in [m['scenario']]+(['downtime'] if m['algorithm']=='PPO' and m['scenario']=='fifo' else []):
   label='PPO_frozen' if scenario=='downtime' and m['scenario']=='fifo' else m['algorithm'];identity=f"{m['case']}/{scenario}/{label}/{m['seed']}";job={'cohort':'short','case':m['case'],'policy':label,'algorithm':m['algorithm'],'scenario':scenario,'seed':m['seed'],'model_directory':m['directory'],'training_scenario':m['scenario'],'training_bank':str(root/'banks'/m['case']/'train.npz'),'bank':f"banks/{m['case']}/confirmation.npz",'repeats':1,'bids':'threshold','arbiter':'first','evaluation_protocol':proto,'evaluation_lock':lock,'model_generation':m['generation']};item=task(root,'short_evaluation',identity,job);item['command']=eval_command(root,item);commands.append(item)
 for c in cases:
  name=c['name'].removeprefix('expanded_');selections=read(EXPANDED/'cases'/name/'BASELINE_SELECTION.json')['selected'];commands+=heuristics(root,'short',c,selections,proto,lock)
 return commands

def heuristics(root,cohort,c,selections,proto,lock):
 output=[]
 for scenario in ['fifo','sjf','downtime']:
  controls=[{'label':x['name'],'policy':x} for x in __import__('extensions.heuristics',fromlist=['candidates']).candidates()[:4]]+[{'label':'SelectedBaseline','policy':selections[scenario]['policy']}]
  if scenario=='downtime':controls.append({'label':'FrozenBaseline','policy':selections['fifo']['policy']})
  for item in controls:
   job={'cohort':cohort,'case':c['name'],'policy':item['label'],'algorithm':'heuristic','scenario':scenario,'seed':-1,'policy_spec':item['policy'],'policy':item['policy'],'display_policy':item['label'],'bank':f"banks/{c['name']}/confirmation.npz",'repeats':1,'bids':'threshold','arbiter':'first','evaluation_protocol':proto,'evaluation_lock':lock}
   t=task(root,cohort+'_evaluation',f"{c['name']}/{scenario}/{item['label']}/heuristic",job);t['command']=eval_command(root,t);output.append(t)
 return output

def select_budget(root,p):
 jobs=[root/name for name in read(root/'LONG_JOBS.json')];completed=[m for m in MILESTONES if all((j.parent/f'MILESTONE_{m}.json').exists() for j in jobs)];assert completed,'No common completed budget'
 means={}
 for m in completed:
  rows=[{**read(j),'score':read(j.parent/f'MILESTONE_{m}.json')['score']} for j in jobs];f=pd.DataFrame(rows);means[m]=f.groupby(['case','scenario','algorithm']).score.mean()
 chosen=completed[-1]
 for m in completed:
  if all(((means[h]-means[m])<=.005).all() for h in completed if h>m):chosen=m;break
 atomic_json(root/'BUDGET_SELECTION.json',{'selected':chosen,'common_complete_milestones':completed,'means':{str(k):{'/'.join(i):float(v) for i,v in f.items()} for k,f in means.items()},'selection_split':'validation','criterion':p['budget_selection'],'partial_larger_cohorts_excluded':True});models=[]
 for j in jobs:
  spec=read(j);marker=read(j.parent/f'MILESTONE_{chosen}.json');g=j.parent/marker['generation'];alias=root/'selected_models'/spec['case']/spec['scenario']/spec['algorithm']/str(spec['seed']);alias.mkdir(parents=True,exist_ok=True);atomic_json(alias/'LATEST.json',{'directory':str(g),'manifest_sha256':sha(g/'MANIFEST.json')});models.append({**spec,'directory':str(alias),'generation':str(g),'pointer_sha256':sha(alias/'LATEST.json'),'manifest_sha256':sha(g/'MANIFEST.json'),'selected_steps':chosen})
 return models

def prepare_long_eval(root,p,models):
 cases=p['long_cases'];selections={c['name']:read(root/'baseline_validation'/c['name']/'SELECTION.json')['selected'] for c in cases};proto,lock=seal_evaluations(root,'long',cases,models,3,'bernoulli','uniform');commands=[]
 for c in cases:make_bank(root,c,'confirmation',p['confirmation_workloads'])
 atomic_json(root/'long_INPUTS_LOCK.json',{'evaluation_lock_sha256':sha(root/lock),'banks':{c['name']:sha(root/'banks'/c['name']/'confirmation.npz') for c in cases},'bound_before_first_evaluation':True})
 for m in models:
  for scenario in [m['scenario']]+(['downtime'] if m['algorithm']=='PPO' and m['scenario']=='fifo' else []):
   label='PPO_frozen' if scenario=='downtime' and m['scenario']=='fifo' else m['algorithm'];job={'cohort':'long','case':m['case'],'policy':label,'algorithm':m['algorithm'],'scenario':scenario,'seed':m['seed'],'model_directory':m['directory'],'training_scenario':m['scenario'],'training_bank':str(root/'banks'/m['case']/'train.npz'),'bank':f"banks/{m['case']}/confirmation.npz",'repeats':3,'bids':'bernoulli','arbiter':'uniform','evaluation_protocol':proto,'evaluation_lock':lock,'model_generation':m['generation']};item=task(root,'long_evaluation',f"{m['case']}/{scenario}/{label}/{m['seed']}",job);item['command']=eval_command(root,item);commands.append(item)
 for c in cases:commands+=heuristics(root,'long',c,selections[c['name']],proto,lock)
 return commands

def diagnostic(root,p,models):
 commands=[]
 for m in models:
  if m['algorithm'] not in ['local_bids','global_bids']:continue
  source=bank_arrays(root/'banks'/m['case']/'val.npz');dest=root/'banks'/m['case']/'diagnostic.npz'
  if not dest.exists():np.savez_compressed(dest,**{k:v[:10] for k,v in source.items()})
  for bids,arbiter,repeats in p['arbiter_validation']['conditions']:
   job={'cohort':'validation_diagnostic','case':m['case'],'policy':m['algorithm'],'algorithm':m['algorithm'],'scenario':'fifo','seed':m['seed'],'model_directory':m['directory'],'training_scenario':'fifo','training_bank':str(root/'banks'/m['case']/'train.npz'),'bank':f"banks/{m['case']}/diagnostic.npz",'repeats':repeats,'bids':bids,'arbiter':arbiter,'evaluation_protocol':'long_EVALUATION_PROTOCOL.json','evaluation_lock':'long_EVALUATION_LOCK.json','model_generation':m['generation']};item=task(root,'arbiter_validation',f"{m['case']}/{m['algorithm']}/{m['seed']}/{bids}_{arbiter}",job);item['command']=eval_command(root,item);commands.append(item)
 return commands

def aer_phase(root,workers,deadline):
 record(root,'aer_prepare',total=1,completed=0)
 script=ROOT/'scripts/extension_v3/aer_panel.py';preparecmd=[sys.executable,str(script),'prepare','--root',str(root)];subprocess.run(preparecmd,check=True,stdout=(root/'aer_prepare.log').open('a'),stderr=subprocess.STDOUT);plan=read(root/'aer/PLAN.json')
 for split in ['validation','confirmation']:
  if split=='confirmation' and not (root/'aer/BACKEND_SELECTION_LOCK.json').exists():
   from scripts.extension_v3.aer_panel import expanded_rows
   rows=expanded_rows(root,'validation');f=pd.DataFrame(rows);means=f.groupby(['cluster_id','backend']).state_fidelity_before_readout.mean().groupby('backend').mean();best=means.idxmax();atomic_json(root/'aer/BACKEND_SELECTION_LOCK.json',{'selected_fixed_backend':best,'validation_means':means.to_dict(),'locked_before_confirmation':True,'plan_sha256':sha(root/'aer/PLAN.json')})
  commands=[]
  for job in plan['jobs']:
   if job['split']!=split:continue
   d=root/'aer/jobs'/job['id'];d.mkdir(parents=True,exist_ok=True)
   if (root/'aer/raw'/f"{job['id']}.json").exists():continue
   commands.append({'directory':d,'aer':True,'command':[sys.executable,str(script),'worker','--root',str(root),'--job',json.dumps(job)]})
  if not run_batch(root,'aer_'+split,commands,min(workers,4),deadline):return False
 return True

def status(root):
 p=read(root/'PROTOCOL.json');current=read(root/'CURRENT.json') if (root/'CURRENT.json').exists() else {};start=read(root/'START.json') if (root/'START.json').exists() else {};jobs=[read(j.parent/'STATUS.json') for j in [root/n for n in read(root/'LONG_JOBS.json')] if (j.parent/'STATUS.json').exists()];seconds=max(0,start.get('deadline_unix',time.time())-time.time());text=f"# Campaign status\n\nPhase: {current.get('phase','prepared')}\n\nElapsed: {(time.time()-start.get('started_unix',time.time()))/3600:.2f}h. Deadline remaining: {seconds/3600:.2f}h.\n\nCurrent phase completed {current.get('completed',0)}/{current.get('total',0)}, active {len(current.get('active_pids',[]))}, pending {current.get('pending',0)}.\n\nLong jobs with saved status: {len(jobs)}/180. Steps saved/status: {sum(x.get('steps',0) for x in jobs):,}. Locked max per trajectory: {p['maximum_budget']:,}.\n\nNo final result claim until raw/statistical checks pass. Historical main remains22/20/20/1.\n";(root/'STATUS.md').write_text(text)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);args=parser.parse_args();root=args.root.resolve();lock=(root/'CAMPAIGN.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);p=verify(root);signal.signal(signal.SIGTERM,stop_signal);signal.signal(signal.SIGINT,stop_signal)
 if (root/'STOP').exists():(root/'STOP').unlink()
 if not (root/'START.json').exists():atomic_json(root/'START.json',{'started_unix':time.time(),'deadline_unix':time.time()+24*3600,'budget_hours':24})
 start=read(root/'START.json');atomic_json(root/'RUNNING.json',{'pid':os.getpid(),'create_time':psutil.Process().create_time(),'root':str(root),'command':sys.argv});deadline=start['deadline_unix'];workers=p['workers']
 try:
  if not run_batch(root,'expanded120_evaluation',prepare_short(root,p),workers,deadline):return
  if not aer_phase(root,workers,deadline):return
  baselinejobs=[]
  for c in p['long_cases']:
   t=task(root,'baseline_jobs',c['name'],{'case':c['name']});t['command']=[sys.executable,str(ROOT/'scripts/extension_v3/events.py'),'baseline','--root',str(root),'--job',str(t['job'])];baselinejobs.append(t)
  if not run_batch(root,'validation_baselines',baselinejobs,min(workers,3),deadline):return
  for milestone in MILESTONES:
   if milestone>p['maximum_budget']:break
   training=[]
   for name in read(root/'LONG_JOBS.json'):
    jp=root/name;training.append({'directory':jp.parent,'job':jp,'milestone':milestone,'command':[sys.executable,str(ROOT/'scripts/extension_v3/events.py'),'train','--root',str(root),'--job',str(jp),'--target',str(milestone)]})
   cutoff=deadline-max(24*3600*.2,read(root/'RESOURCE_PLAN.json')['estimates'][-1]['long_evaluation_estimate']+3600)
   # A reserve cutoff pauses only training; completion can continue with prior full stage.
   if time.time()>=cutoff:break
   if not run_batch(root,'long_train_'+str(milestone),training,workers,cutoff):
    if STOP: return
    if (root/'STOP').exists():(root/'STOP').unlink()
    break
  models=select_budget(root,p)
  if not run_batch(root,'long_confirmation',prepare_long_eval(root,p,models),workers,deadline-1800):return
  if time.time()<deadline-3600:run_batch(root,'arbiter_validation',diagnostic(root,p,models),workers,deadline-1800)
 except BaseException as error:
  atomic_json(root/'CONTROLLER_ERROR.json',{'error':repr(error),'traceback':traceback.format_exc()});raise
 finally:
  # Audit available outputs even on a safe pause; missing cohorts remain pending.
  if (ROOT/'scripts/extension_v3/summarize.py').exists():
   subprocess.run([sys.executable,str(ROOT/'scripts/extension_v3/summarize.py'),'--root',str(root)],stdout=(root/'summary.log').open('a'),stderr=subprocess.STDOUT)
  final='failed_pending_diagnosis' if (root/'CONTROLLER_ERROR.json').exists() else ('paused' if STOP or stopped(root) else ('completed_results_pending_review' if (root/'RESULTS_CHECK.json').exists() and read(root/'RESULTS_CHECK.json').get('all_planned_results_complete') else 'partial_pending'))
  record(root,final);status(root)
if __name__=='__main__':main()
