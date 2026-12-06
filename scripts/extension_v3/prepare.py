"""Inspect prior checkpoints and freeze a new campaign before any final scoring."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,copy,json,math,resource,sys,time,zipfile,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,pandas as pd,torch
from scripts.extension_v3.common import *

def old_train_bank(root,case):
 child=EXPANDED/'cases'/case;old=read(child/'BANKS.json')['train'];name='expanded_'+case;folder=root/'banks'/name;folder.mkdir(parents=True,exist_ok=True);path=folder/'train.npz'
 arr=np.array([[r['arrival'] for r in ep] for ep in old]);duration=np.array([[r['durations'] for r in ep] for ep in old]);quality=np.array([[r['qualities'] for r in ep] for ep in old]);feas=np.array([[r['feasible'] for r in ep] for ep in old]);np.savez_compressed(path,indices=np.tile(np.arange(arr.shape[1]),(len(arr),1)),arrival=arr,duration=duration,quality=quality,feasible=feas,absolute_F=np.full_like(quality,np.nan),workload_seed=np.array(read(child/'PROTOCOL.json')['train_workloads']));return path

def audit_expanded(root):
 from scripts.extension_expand import check,directory
 master,jobs=check(EXPANDED);assert len(jobs)==120;records=[]
 for job in jobs:
  d=directory(EXPANDED,job);status=read(d/'STATUS.json');assert status['steps']==49152 and status['status']=='completed_training';complete=read(d/'COMPLETE.json');assert complete['job_sha256']==sha(d/'JOB.json') and complete['latest_sha256']==sha(d/'LATEST.json');pointer=read(d/'LATEST.json');g=d/pointer['directory'];m=read(g/'MANIFEST.json');assert sha(g/'MANIFEST.json')==pointer['manifest_sha256']
  for name,h in m['files'].items():assert sha(g/name)==h
  expected=4+5*(7+(60 if job['case'].endswith('tasks60') else 600));algorithm=job['algorithm']
  if algorithm=='PPO':
   with zipfile.ZipFile(g/'model.zip') as archive:
    weights=torch.load(io.BytesIO(archive.read('policy.pth')),map_location='cpu',weights_only=True);optimizer=torch.load(io.BytesIO(archive.read('policy.optimizer.pth')),map_location='cpu',weights_only=True);assert weights['mlp_extractor.policy_net.0.weight'].shape[1]==expected and weights['action_net.weight'].shape[0]==6;assert optimizer['state']
   model_sha=sha(g/'model.zip');updates=None
  else:
   state=torch.load(g/'training.pt',map_location='cpu',weights_only=False);assert state['steps']==49152 and state['updates']==1536 and state['optimizer']['state'];assert state['critic']['0.weight'].shape[1]==expected;assert state['actor']['0.weight'].shape[1]==(11+(60 if job['case'].endswith('tasks60') else 600) if algorithm=='local_bids' else expected);model_sha=sha(g/'training.pt');updates=state['updates']
  records.append({**job,'directory':str(d),'generation':g.name,'pointer_sha256':sha(d/'LATEST.json'),'manifest_sha256':sha(g/'MANIFEST.json'),'model_sha256':model_sha,'observation_dim':expected,'action_space':6,'optimizer_present':True,'optimizer_updates':updates,'model_load_scope':'Tensor/optimizer deserialization, not inference'})
 write_csv(root/'EXPANDED_CHECKPOINT_AUDIT.csv',pd.DataFrame(records));atomic_json(root/'EXPANDED_INPUT_LOCK.json',{'original_protocol_sha256':sha(EXPANDED/'PROTOCOL.json'),'original_prepared_sha256':sha(EXPANDED/'PREPARED.json'),'models':records,'locked_before_scoring':True})
 for case in master['cases']:old_train_bank(root,case['name'])
 return master,records

def plan(root):
 train=pd.read_csv(root/'engineering_v2/PROBE_TRAIN.csv');ev=pd.read_csv(root/'engineering_v2/PROBE_EVALUATION.csv');aer=read(root/'AER_PROBE_TIMING.json');est=[]
 for target in MILESTONES:
  # Resource-only pilot. Scale measured process+constructor/snapshot cost conservatively.
  train_seconds=float((train.training_seconds_this_attempt/4096*target*10).sum()/6*1.2)
  eval_seconds=0.
  for _,r in ev.iterrows():eval_seconds+=float(r.episode_wall_mean)*10*500*3
  # Add frozen FIFO-PPO evaluated in downtime for each case.
  for case,g in ev[ev.algorithm=='PPO'].groupby('case'):eval_seconds+=float(g.episode_wall_mean.max())*10*500*3
  eval_seconds=eval_seconds/6*1.5+600
  validation_seconds=eval_seconds*(20/500)*3
  short_seconds=eval_seconds*(2/3)*(100/500)*(1/3)
  aer_seconds=aer['elapsed_seconds']/max(aer['configs'],1)*800*(3/4)*1.5
  total=train_seconds+eval_seconds+validation_seconds+short_seconds+aer_seconds+3600
  est.append({'target_steps':target,'train_elapsed_estimate':train_seconds,'long_evaluation_estimate':eval_seconds,'validation_estimate':validation_seconds,'expanded_evaluation_estimate':short_seconds,'aer_estimate':aer_seconds,'audit_packaging_reserve':3600,'total_estimate_seconds':total})
 feasible=[e for e in est if e['total_estimate_seconds']<24*3600*.9];chosen=max(feasible,key=lambda e:e['target_steps']) if feasible else est[0]
 # If 500 is infeasible even at smallest budget, reduce only workload count by resource rule.
 workloads=500
 if chosen['total_estimate_seconds']>24*3600*.9:workloads=200;chosen=dict(chosen,resource_reduction='Use200workloads fixed before scoring; no outcome selection')
 peak=max(train.peak_rss_bytes.max(),ev.peak_rss_bytes.max());workers=6 if peak*6<psutil_available()*.7 else 4
 return {'estimates':est,'selected_max_budget':chosen['target_steps'],'confirmation_workloads':workloads,'workers':workers,'threads_per_worker':1,'probe_peak_worker_rss_bytes':int(peak),'safety_multiplier_training':1.2,'safety_multiplier_evaluation':1.5,'reserve_fraction_minimum':.2,'selection_basis':'Resource-only train/validation probes. Not scores. Optional rate1/T600 not added without a measured pilot for that case.'}

def psutil_available():
 import psutil
 return psutil.virtual_memory().available

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
 if (root/'PROTOCOL.json').exists():raise FileExistsError('Protocol already sealed')
 chosen=plan(root);atomic_json(root/'RESOURCE_PLAN.json',chosen);master,records=audit_expanded(root)
 cases=[{**c,'name':'long_'+c['name'],'display_name':c['name']} for c in CASES]
 for c in cases:
  make_bank(root,c,'train',list(range(78000,78128)));make_bank(root,c,'val',list(range(86000,86020)))
 protocol={'version':'extension-v3-20261204','scope':'Post-result exploratory study on historical circuit groups; no claim of blind IID confirmation','long_cases':cases,'training_seeds':list(range(5400,5410)),'cells':CELLS,'milestones':MILESTONES,'maximum_budget':chosen['selected_max_budget'],'workers':chosen['workers'],'train_workloads':list(range(78000,78128)),'validation_workloads':list(range(86000,86020)),'confirmation_workloads':list(range(98000,98000+chosen['confirmation_workloads'])),'primary_inference':{'bids':'bernoulli','arbiter':'uniform','ppo':'stochastic categorical','categorical':'stochastic categorical','repeats':3,'repeat_aggregation':'Mean repeats within seed/workload before inference over training seeds'},'expanded_short':{'root':str(EXPANDED.relative_to(ROOT)),'budget':49152,'models':120,'workloads':list(range(97000,97100)),'bids':'threshold','arbiter':'first','repeats':1,'reason':'Preserve declared historical deterministic inference. New evaluation gate binds all120 checkpoints before scoring.'},'budget_selection':'Among common completed milestones, choose smallest whose mean validation score is within0.005 of EVERY larger completed milestone for EVERY case/cell, averaging10seeds and20validationworkloads and3samplingrepeats. Never use final score. If time halts a stage, exclude incomplete stage entirely, keep prior complete stage.','statistics':{'families_long':{'queue':3,'adaptation':3,'cooperative':6,'baseline':24},'families_short':master['family_sizes'],'ci':'Crossed bootstrap5000 over seed/workload after repeat averaging,95%unadjusted','test':'Paired10seed means conditional on workloads; degenerate t-test undefined, p_for_Holm=1 slot, no valid p or win label','practical_threshold':.005,'threshold_status':'Conventional descriptive threshold on same f_rel-minus-logtime episode-score scale, fixed before final scoring, both signs reported'},'arbiter_validation':{'cases':3,'training_seeds':10,'workloads':10,'conditions':[['threshold','first',1],['threshold','uniform',3],['bernoulli','first',3],['bernoulli','uniform',3]],'mode_selection':'Diagnostic only; no inference reselection'},'deadline_hours':24,'target_training_cutoff_fraction':.8,'hardware_reserve':'Use measured evaluation allowance if greater than20%; hard24h deadline begins when controller actually starts','aer_design':'aer_panel.py: six families, widths3/5/7, four construction seeds, family-specific structural complexity and two physical layouts, three7qubitfakebackends; deduplicate before scoring; gate-only and output targets separate; fixed best backend chosen on validation only','old_main_unchanged':[22,20,20,1]}
 atomic_json(root/'PROTOCOL.json',protocol);sources={str(p.relative_to(ROOT)):sha(p) for p in source_files()};banks={str(p.relative_to(root)):sha(p) for p in (root/'banks').rglob('*.npz')};atomic_json(root/'PROTOCOL_LOCK.json',{'protocol_sha256':sha(root/'PROTOCOL.json'),'sources':sources,'banks':banks,'parent_protocol_sha256':sha(PARENT/'PROTOCOL.json'),'aer_plan_sha256':sha(root/'aer/PLAN.json'),'expanded_input_lock_sha256':sha(root/'EXPANDED_INPUT_LOCK.json'),'report_sha256_at_preparation':sha(ROOT/'docs/current/NT409_Project6_bao_cao_hoan_thien_v2.docx'),'sealed_before_scientific_training_and_confirmation':True})
 for name,h in sources.items():
  dest=root/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes());assert sha(dest)==h
 jobs=[]
 for case in cases:
  for cell in CELLS:
   for seed in protocol['training_seeds']:
    job={'case':case['name'],**cell,'seed':seed};folder=root/'long_training'/case['name']/cell['scenario']/cell['algorithm']/str(seed);folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'JOB.json',job);jobs.append(str((folder/'JOB.json').relative_to(root)))
 atomic_json(root/'LONG_JOBS.json',jobs);print('Sealed',len(jobs),'long jobs,120short models; resource budget',chosen['selected_max_budget'])
if __name__=='__main__':main()
