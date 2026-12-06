"""Read existing artifacts only. Write new inventory tables beside this script.
No simulator, model inference, training or Aer imports/calls.
"""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import collections,datetime,hashlib,json,subprocess,math
import numpy as np
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
PREV=ROOT/'results_summary/report_review_20261202'; BASE=ROOT/'results/rebuild_20261123_mqt_v3'; EXT=ROOT/'results/rebuild_20261123_external_mqt_v2'; AUX=ROOT/'results/rebuild_20261123_mqt_aux_v3'; RED=ROOT/'results/extensions_20261201_reduced_study_v1'
HASHES={}; CHECKS={}; TABLES={}
def readj(p):return json.loads(Path(p).read_text())
def sha(p):
 p=Path(p);h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def csv(name,frame):
 frame.to_csv(OUT/(name+'.csv'),index=False,lineterminator='\n',float_format='%.17g');TABLES[name]=frame;return frame
def holm(x):
 x=np.asarray(x);i=np.argsort(x,kind='stable');o=np.empty_like(x);o[i]=np.minimum(1,np.maximum.accumulate(x[i]*np.arange(len(x),0,-1)));return o
def raw(p,expected=500):
 f=pd.read_csv(p,float_precision='round_trip');assert len(f)==expected and not f.workload_seed.duplicated().any(),str(p)
 HASHES[str(p.relative_to(ROOT))]=sha(p)
 if expected==500:
  start=93000 if 'external_mqt_v2' in str(p) else 90000
  assert f.workload_seed.tolist()==list(range(start,start+500)),str(p)
 return f
# Preserve all inputs and git status: read-only baseline.
(OUT/'GIT_STATUS_BEFORE.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
(OUT/'REPORT_TEXT.txt').write_text(subprocess.check_output(['pdftotext','-layout',str(ROOT/'docs/current/NT409_Project6_bao_cao_chinh_ly_20261202.pdf'),'-'],text=True))
protected=list((ROOT/'docs').rglob('*.docx'))+list((ROOT/'docs/current').glob('*chinh_ly*.pdf'))
csv('documents',pd.DataFrame([{'path':str(p.relative_to(ROOT)),'sha256':sha(p),'bytes':p.stat().st_size} for p in protected]))
old=readj(PREV/'RAW_AUDIT.json');verified=[]
for path,expected in old['input_hashes'].items():
 p=ROOT/path;actual=sha(p);assert actual==expected,path;verified.append({'path':path,'sha256':actual,'matches_prior_audit':True})
csv('prior_audit_inputs_verified',pd.DataFrame(verified));CHECKS['prior_raw_audit_hashed_inputs_unchanged']=len(verified)
print('Prior raw hashes verified',len(verified),flush=True)
# Independent aggregation and seed-conditional t test from primary/external raw.
metrics=[];comparisons=[];panel_counts=[];reuse=[];seed_arrays={}
for panel,root in [('primary',BASE),('external',EXT)]:
 protocol=readj(root/'PROTOCOL.json');lock=readj(root/'FINAL_LOCK.json');jobs={};files=0;rows=0
 for item in lock['models'].values():
  jp=root/item['job'];j=readj(jp);jobs[j['case'],j['algorithm'],j['seed']]=j
  assert sha(jp)==item['job_sha256'];assert sha(root/item['model'])==item['sha256']
 assert len(jobs)==630
 for case in protocol['cases']:
  paths=sorted((root/'confirmation'/case).glob('*/per_workload.csv'));frames={};fingerprints=None
  for path in paths:
   f=raw(path);policy=path.parent.name.rsplit('_seed',1)[0];files+=1;rows+=len(f)
   if 'policy' not in f:
    assert policy=='FrozenBaseline'
    f=f.assign(policy=policy,case=case,train_seed=-1)
   assert f.case.eq(case).all() and f.policy.eq(policy).all()
   if fingerprints is None:fingerprints=f.workload_sha256.tolist()
   assert f.workload_sha256.tolist()==fingerprints,(panel,case,policy)
   frames.setdefault(policy,[]).append(f)
  assert len(frames)==(17 if panel=='external' else 16)
  for policy,fs in frames.items():
   fs.sort(key=lambda f:int(f.train_seed.iloc[0]));is_drl=policy in ['PPO','DQN','DDQN3']
   if is_drl:assert [int(f.train_seed.iloc[0]) for f in fs]==list(range(2000,2010))
   for metric in ['score','mean_T','mean_wait','mean_exec','mean_F','mean_frel','p95_T','p99_T','resched','time_over_scale']:
    a=np.stack([f[metric].to_numpy() for f in fs]);sm=a.mean(1);wm=a.mean(0)
    metrics.append({'panel':panel,'case':case,'policy':policy,'metric':metric,'mean':a.mean(),'sd_seed':float(sm.std(ddof=1)) if len(fs)>1 and np.ptp(sm)>0 else (0. if len(fs)>1 else np.nan),'sd_workload_of_seed_mean':wm.std(ddof=1),'n_training_seeds':len(fs),'n_workloads':500,'raw_rows':a.size})
   if is_drl:seed_arrays[panel,case,policy]=np.stack([f.score.to_numpy() for f in fs])
  for algorithm in ['PPO','DQN','DDQN3']:
   treatment=seed_arrays[panel,case,algorithm]
   for control in ['SelectedBaseline','FastestNode','LeastQueue','BestFidelity']+(['FrozenBaseline'] if panel=='external' else []):
    ref=frames[control][0].score.to_numpy();delta=treatment-ref;means=delta.mean(1);sd=means.std(ddof=1);flat=np.ptp(means)<=32*np.finfo(float).eps*max(1,float(np.max(np.abs(means))))
    p=np.nan if flat else float(2*stats.t.sf(abs(means.mean()/(sd/math.sqrt(10))),9))
    family=('main63' if panel=='primary' else 'external_retuned63') if control=='SelectedBaseline' else ('external_frozen63' if control=='FrozenBaseline' else ('original189' if panel=='primary' else 'external_original189'))
    comparisons.append({'panel':panel,'case':case,'algorithm':algorithm,'baseline':control,'family':family,'mean_score':treatment.mean(),'baseline_score':ref.mean(),'delta':delta.mean(),'seed_sd_delta':0. if flat else sd,'p_seed_conditional':p,'p_for_holm':1. if flat else p,'test_status':('degenerate_equal' if abs(delta.mean())<1e-14 else 'degenerate_nonzero') if flat else 'regular'})
  # Pool size after width filter, without generating workloads.
  cfg=jobs[case,'PPO',2000]['config']['env'];npz=np.load(root/'corpus/confirmation.npz',allow_pickle=False)
  valid=npz['width']<=cfg['max_width'];fam=npz['algo'][valid];reuse.append({'panel':panel,'case':case,'max_width':cfg['max_width'],'n_tasks':cfg['n_tasks'],'circuit_records_after_filter':int(valid.sum()),'families_after_filter':len(set(fam.tolist())),'total_requested_task_slots_per_model':cfg['n_tasks']*500,'slots_divided_by_pool_size_not_unique_count':cfg['n_tasks']*500/int(valid.sum())})
 panel_counts.append({'panel':panel,'raw_files':files,'raw_rows':rows,'models':630,'workloads_per_model':500,'pairing_sha_lists_equal':True})
 print(panel,files,rows,'raw read',flush=True)
csv('metrics_all',pd.DataFrame(metrics));csv('raw_panel_counts',pd.DataFrame(panel_counts));csv('corpus_filtered_counts',pd.DataFrame(reuse))
c=pd.DataFrame(comparisons)
for family,idx in c.groupby('family').groups.items():c.loc[idx,'p_holm']=holm(c.loc[idx,'p_for_holm'])
c['label']=np.where(c.test_status!='regular','not_testable',np.where(c.p_holm<.05,np.where(c.delta>0,'higher','lower'),'not_rejected'))
# CI reused only after checking source raw hashes. Not recomputed in this inventory.
prior=pd.concat([pd.read_csv(PREV/'recomputed/primary/comparison.csv').assign(panel='primary'),pd.read_csv(PREV/'recomputed/external/comparison.csv').assign(panel='external'),pd.read_csv(PREV/'recomputed/external/comparison_frozen_external63.csv').assign(panel='external')],ignore_index=True)
keys=['panel','case','algorithm','baseline','family'];m=c.merge(prior,on=keys,suffixes=('_new','_prior'),validate='one_to_one')
for field in ['mean_score','baseline_score','delta','seed_sd_delta','p_seed_conditional','p_holm']:
 err=(m[field+'_new']-m[field+'_prior']).abs().max();assert err<1e-11,(field,err)
assert (m.label_new==m.label_prior).all()
c=c.merge(prior[keys+['ci_lo','ci_hi']],on=keys,validate='one_to_one');c['ci_source']='Previous independent crossed bootstrap5000; input raw hashes reverified, not rerun here'
csv('comparisons_all',c)
counts=[]
for (panel,family,algo),g in c.groupby(['panel','family','algorithm']):
 counts.append({'panel':panel,'family':family,'algorithm':algo,**{k:int((g.label==k).sum()) for k in ['higher','lower','not_rejected','not_testable']},'significant_positive_and_delta_ge_005':int(((g.label=='higher')&(g.delta>=.005)).sum()),'significant_negative_and_delta_le_minus005':int(((g.label=='lower')&(g.delta<=-.005)).sum())})
csv('significance_counts',pd.DataFrame(counts));csv('degenerate_tests',c[c.test_status!='regular'])
csv('priority_metrics',pd.DataFrame(metrics).query("panel=='primary' and case in ['base','rate_r0.5','tasks_t600','interaction_overload'] and policy in ['PPO','DQN','DDQN3','SelectedBaseline','GreedyFlow']"))
csv('external_priority_comparisons',c.query("panel=='external' and family in ['external_retuned63','external_frozen63']"))
# Auxiliary: independently read paired scores; use existing CI only with raw hash parity.
lock=readj(AUX/'AUX_LOCK.json');cache={};aux=[];budget=[]
def auxraw(identity):
 if identity not in cache:cache[identity]=raw(AUX/'confirmation'/identity/'per_workload.csv')
 return cache[identity]
for spec in lock['comparisons']:
 treat=[auxraw(i) for i in spec['treatment']];refs=[auxraw(i) for i in spec['reference']]
 assert all(f.workload_sha256.tolist()==treat[0].workload_sha256.tolist() for f in treat+refs)
 x=np.stack([f.score.to_numpy() for f in treat]);y=np.stack([f.score.to_numpy() for f in refs]);d=x-y;sm=d.mean(1);sd=sm.std(ddof=1);flat=np.ptp(sm)<=32*np.finfo(float).eps*max(1,float(np.max(np.abs(sm))))
 p=np.nan if flat else float(2*stats.t.sf(abs(sm.mean()/(sd/math.sqrt(10))),9))
 aux.append({k:v for k,v in spec.items() if k not in ['treatment','reference']}|{'mean_score':x.mean(),'control_score':y.mean(),'delta':d.mean(),'p_seed_conditional':p,'p_for_holm':1. if flat else p,'test_status':'degenerate' if flat else 'regular','n_training_seeds':10,'n_workloads':500,'retraining':spec['study']!='stress','treatment_raw_ids':';'.join(spec['treatment']),'reference_raw_ids':';'.join(spec['reference'])})
a=pd.DataFrame(aux)
for family,idx in a.groupby('study').groups.items():a.loc[idx,'p_holm']=holm(a.loc[idx,'p_for_holm'])
pa=pd.read_csv(PREV/'recomputed/auxiliary/comparison.csv');keys=['algorithm','case','control','study','variant'];q=a.merge(pa,on=keys,suffixes=('_new','_prior'),validate='one_to_one')
for name in ['mean_score','control_score','delta','p_seed_conditional','p_holm']:assert (q[name+'_new']-q[name+'_prior']).abs().max()<1e-11,name
a=a.merge(pa[keys+['ci_lo','ci_hi','label']],on=keys,validate='one_to_one');csv('auxiliary_comparisons',a);csv('auxiliary_noise_speed',a[a.study.isin(['estimate_noise','speed_retraining'])]);csv('auxiliary_family_counts',a.groupby('study').agg(contrasts=('delta','size'),min_delta=('delta','min'),max_delta=('delta','max')).reset_index());CHECKS['auxiliary_raw_files_reaggregated']=len(cache)
print('Auxiliary',len(cache),'raw files reaggregated',flush=True)
# Aer raw tables. No simulation run.
q360=pd.read_csv(ROOT/'results/official/quantum_validation_repaired/quantum_validation.csv');q72=pd.read_csv(ROOT/'results/post_submission_20261113_054813/quantum/per_circuit.csv');q36=pd.read_csv(ROOT/'results/rebuild_mqt_aer_probe_20261123/results.csv')
assert len(q360)==360 and len(q72)==72 and len(q36)==36
q72['canonical_topology']=np.where(q72.n==2,'bell',q72.topology);q60=q72.drop_duplicates(['backend','n','canonical_topology','level','seed']);assert len(q60)==60
# n=2 chain and star construct the same single CX circuit, validated source and metrics.
duplicates=q72[q72.n==2].pivot(index=['backend','n','level','seed'],columns='topology',values=['proxy_layout','proxy_median','noisy_Z_success','state_fidelity']);assert np.max(np.abs(duplicates.xs('chain',axis=1,level=1).to_numpy()-duplicates.xs('star',axis=1,level=1).to_numpy()))<1e-12
csv('aer72_raw',q72);csv('aer60_unique',q60);csv('aer36_raw',q36)
for label,frame,keys,met in [('aer360',q360,['backend','n'],['proxy_layout','proxy_median','noisy_success','success_ci_lo','success_ci_hi','simulation_seconds']),('aer60',q60,['backend','n'],['proxy_layout','proxy_median','noisy_Z_success','state_fidelity']),('aer36',q36,['family','backend','logical_qubits'],['proxy_gate_only','proxy_with_readout','state_fidelity_before_readout','TV_output_including_readout'])]:
 out=[]
 for key,g in frame.groupby(keys):
  if not isinstance(key,tuple):key=(key,)
  for metric in met:
   vals=g[metric];out.append(dict(zip(keys,key))|{'metric':metric,'mean':vals.mean(),'sd_config':vals.std(ddof=1),'min':vals.min(),'max':vals.max(),'n_config':len(g)})
 csv(label+'_summary',pd.DataFrame(out))
# Preserve individual Wilson intervals, don't average them into a population CI.
csv('aer360_zsuccess_intervals',q360[['backend','n','topology','level','seed','shots','noisy_success','success_ci_lo','success_ci_hi']])
rank=[]
for (family,width),g in q36.groupby(['family','logical_qubits']):
 proxy=g.loc[g.proxy_with_readout.idxmax(),'backend'];fid=g.loc[g.state_fidelity_before_readout.idxmax(),'backend'];rank.append({'family':family,'logical_qubits':width,'proxy_best':proxy,'state_fidelity_best':fid,'match':proxy==fid,**{f'{b}_{m}':float(g.set_index('backend').loc[b,m]) for b in ['perth','lagos'] for m in ['proxy_with_readout','proxy_gate_only','state_fidelity_before_readout','TV_output_including_readout']}})
csv('aer36_backend_rank_pairs',pd.DataFrame(rank));CHECKS['aer_rank_matches']=sum(x['match'] for x in rank);CHECKS['aer_rank_mismatches']=[x for x in rank if not x['match']]
# Raw-vs-checkpoint JSON of legacy360 (not just summary).
errs=[]
for _,row in q360.iterrows():
 stem='_'.join(str(int(row[k])) if k in ['n','level','seed'] else str(row[k]) for k in ['backend','n','topology','level','seed']);j=readj(ROOT/'results/official/quantum_validation_repaired/checkpoints'/f'{stem}.json')
 for k in ['proxy_layout','proxy_median','noisy_success','success_ci_lo','success_ci_hi']:errs.append(abs(j[k]-row[k]))
CHECKS['aer360_checkpoint_json_max_error']=max(errs);CHECKS['aer_missing_error_ops']={'360':int(q360.missing_error_ops.sum()),'72':int(q72.missing_error_ops.sum())}
# Corpus counts and source hashes.
manifest=readj(EXT/'corpus/MANIFEST.json')
for name,h in manifest['files'].items():assert sha(EXT/'corpus'/name)==h
CHECKS['external_corpus_manifest_hashes_verified']=len(manifest['files']);CHECKS['external_group_overlap']=len(set(map(tuple,manifest['groups']['val']))&set(map(tuple,manifest['groups']['confirmation'])))
records=[]
for split in ['val','confirmation']:
 z=np.load(EXT/f'corpus/{split}.npz')
 for family in sorted(set(z['algo'].tolist())):
  widths=z['width'][z['algo']==family];records.append({'split':split,'family':family,'n_circuits':len(widths),'logical_widths':','.join(map(str,widths))})
csv('external_corpus_by_family',pd.DataFrame(records))
# Budgets from actual metadata; do not count resumed attempts as new scientific trajectories.
cost=[];jobrows=[]
for version,root in [('rebuild',BASE),('auxiliary',AUX)]:
 for statuspath in (root/'jobs').rglob('STATUS.json'):
  s=readj(statuspath);j=readj(statuspath.with_name('JOB.json'));stage=statuspath.relative_to(root/'jobs').parts[0]
  jobrows.append({'version':version,'stage':stage,'job':str(statuspath.parent.relative_to(ROOT)),'algorithm':j.get('algorithm'),'case':j.get('case'),'steps':s.get('steps'),'requested_steps':j['config']['train']['timesteps'],'status':s['status'],'worker_wall_seconds':s.get('wall_seconds',np.nan),'cpu_seconds':s.get('cpu_seconds',np.nan),'measurement_scope':s.get('measurement_scope','unspecified')})
for p in (ROOT/'results/official/ladder').glob('*/*/run_meta.json'):
 j=readj(p);jobrows.append({'version':'historical','stage':'main','job':str(p.parent.relative_to(ROOT)),'algorithm':j['algo'],'steps':j['actual_timesteps'],'requested_steps':j['timesteps'],'status':'run_meta_present','worker_wall_seconds':j.get('train_seconds',np.nan),'measurement_scope':'historical run_meta.train_seconds, not directly comparable to new constructor/validation/snapshot wall'})
for p in (ROOT/'results/official/tuning').rglob('validation_meta.json'):
 j=readj(p);jobrows.append({'version':'historical','stage':'tune','job':str(p.parent.relative_to(ROOT)),'algorithm':j['algo'],'steps':j['actual_timesteps'],'status':'validation_meta_present','measurement_scope':'no timing field'})
for p in (RED/'jobs').rglob('STATUS.json'):
 s=readj(p);jobrows.append({'version':'reduced_extension','stage':'train','job':str(p.parent.relative_to(ROOT)),'steps':s['steps'],'status':s['status'],'worker_wall_seconds':np.nan,'measurement_scope':'wall_seconds_this_attempt only; not accumulated, omitted from cost total'})
jobs=pd.DataFrame(jobrows);csv('training_job_costs',jobs)
for (v,stage),g in jobs.groupby(['version','stage']):
 cost.append({'version':v,'stage':stage,'jobs':len(g),'environment_steps':g.steps.sum(),'million_steps':g.steps.sum()/1e6,'worker_wall_hours_sum':g.worker_wall_seconds.sum(min_count=1)/3600,'cpu_hours_sum':g.cpu_seconds.sum(min_count=1)/3600,'wall_records':g.worker_wall_seconds.notna().sum(),'scope':';'.join(g.measurement_scope.unique())})
csv('training_cost_by_scope',pd.DataFrame(cost))
# Retrospective extension raw reuse and arbiter raw, not replay.
rraw=[]
for p in (RED/'evaluation').glob('*.csv'):
 f=pd.read_csv(p);assert len(f)==100;parts=p.stem.split('__');assert len(parts)==3
 for _,row in f.iterrows():rraw.append(dict(row)|{'scenario':parts[0],'policy':parts[1],'seed_label':parts[2],'raw_file':str(p.relative_to(ROOT))})
r=pd.DataFrame(rraw);csv('extension_metrics_from_raw',r.groupby(['scenario','policy']).agg(score_mean=('score','mean'),score_sd_rows=('score','std'),T_mean=('mean_T','mean'),wait_mean=('mean_wait','mean'),exec_mean=('mean_exec','mean'),rows=('score','size')).reset_index())
csv('extension_comparisons_existing',pd.read_csv(ROOT/'results_summary/extensions_20261201_reduced_study_v1/analysis_v1/comparisons.csv'))
ff=pd.read_csv(RED/'evaluation/downtime__FrozenBaseline__heuristic.csv');rr=pd.read_csv(RED/'evaluation/downtime__SelectedBaseline__heuristic.csv');CHECKS['downtime_baseline_dataframes_equal']=ff.equals(rr)
for m in ['local_bids','global_bids']:
 g=r[(r.policy==m)&(r.scenario=='fifo')];print(m,'columns',g.columns.tolist(),flush=True)
 ar=pd.read_csv(PREV/'ARBITER_VALIDATION.csv');csv('arbiter_raw_reaggregated',ar.groupby(['mode','condition']).agg(score_mean=('score','mean'),rows=('score','size')).reset_index());CHECKS['arbiter_rows']=len(ar)
# Width7 raw and existing diagnostic hash binding. No new inference.
w=readj(PREV/'WIDTH7_BEHAVIOR.json');assert len(w['models'])==10
for m in w['models']:
 p=BASE/f"confirmation/width_w07/PPO_seed{m['seed']}/per_workload.csv";assert sha(p)==m['raw_sha256']
CHECKS['width7']={'common_states':w['states'],'models':len(w['models']),'model_state_comparisons':w['states']*len(w['models']),'reference_episodes':w['workloads'],'model_episode_equivalents':w['workloads']*len(w['models']),'new_inference_this_inventory':False,'prior_artifact_script_matches':sha(ROOT/'scripts/audit_width7_behavior.py')==w['script_sha256']}
# Current demo aggregate values vs corrected main, no browser/inference run.
demo=readj(ROOT/'docs/current/demo/replay.json');CHECKS['demo_top_keys']=list(demo);CHECKS['demo_statistics_overlay']=readj(PREV/'DEMO_STATISTICS_OVERLAY.json')
# Environment-sensitive inputs untouched; preserve hash evidence for all sources read.
for p in [ROOT/'src/env.py',ROOT/'src/heuristics.py',ROOT/'scripts/quantum_state_check.py',ROOT/'scripts/repair_quantum.py',ROOT/'scripts/rebuild_mqt_aer_probe.py',ROOT/'extensions/cooperative.py',ROOT/'extensions/online.py',ROOT/'extensions/gym_env.py',BASE/'PROTOCOL.json',BASE/'FINAL_LOCK.json',EXT/'FINAL_LOCK.json',AUX/'AUX_LOCK.json',ROOT/'data/calibration.json',PREV/'WIDTH7_BEHAVIOR.json']:
 HASHES[str(p.relative_to(ROOT))]=sha(p)
csv('inputs_read_hashes',pd.DataFrame([{'path':k,'sha256':v} for k,v in sorted(HASHES.items())]))
CHECKS['no_training_no_aer_no_evaluation']=True;CHECKS['CI_scope']='Reused prior independent raw audit after matching input hashes, not recomputed in this inventory';CHECKS['timestamp_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(OUT/'CHECKS.json').write_text(json.dumps(CHECKS,ensure_ascii=False,indent=2,default=lambda x:int(x) if isinstance(x,np.integer) else str(x))+'\n')
print('All tables written',len(TABLES),flush=True)
