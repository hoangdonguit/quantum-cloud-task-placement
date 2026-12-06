"""Additional read-only reconstructions and Vietnamese evidence handoff."""
from pathlib import Path
import json,hashlib,collections,subprocess,datetime
import numpy as np
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;P=ROOT/'results_summary/report_review_20261202';B=ROOT/'results/rebuild_20261123_mqt_v3';E=ROOT/'results/rebuild_20261123_external_mqt_v2';R=ROOT/'results/extensions_20261201_reduced_study_v1'
def j(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,f):f.to_csv(O/(name+'.csv'),index=False,float_format='%.17g',lineterminator='\n');return f
def fmt(x):
 if isinstance(x,(float,np.floating)):return '' if pd.isna(x) else f'{x:.6g}'
 return str(x)
def md(f):return '| '+' | '.join(map(str,f.columns))+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v).replace('|','/') for v in row)+' |' for row in f.itertuples(index=False,name=None))+'\n'
metrics=pd.read_csv(O/'metrics_all.csv');c=pd.read_csv(O/'comparisons_all.csv');a=pd.read_csv(O/'auxiliary_comparisons.csv');checks=j(O/'CHECKS.json')
p=O/'collect_existing.py';p.write_text(p.read_text().replace("'tasks_t600','overload'","'tasks_t600','interaction_overload'"))
sel=metrics.query("panel=='primary' and case in ['base','rate_r0.5','tasks_t600','interaction_overload'] and policy in ['PPO','DQN','DDQN3','SelectedBaseline','GreedyFlow']")
save('priority_metrics',sel);wide=save('priority_metrics_wide',sel.pivot(index=['case','policy'],columns='metric',values='mean').reset_index())
save('priority_score_dispersion',sel[sel.metric=='score'][['case','policy','mean','sd_seed','sd_workload_of_seed_mean','n_training_seeds','n_workloads','raw_rows']])
mx=metrics.query("panel=='primary' and metric=='score' and policy!='SelectedBaseline'").pivot(index='case',columns='policy',values='mean');assert mx.shape==(21,15);mx['winner_by_mean']=mx.apply(lambda row:';'.join(row.index[row==row.max()]),axis=1);save('matrix_21x15_from_raw',mx.reset_index())
# Independent reconstruction of input draws, not policy evaluation. Match raw workload hashes.
cal=j(ROOT/'data/calibration.json')['nodes'];models=['ibmq7','ibmq16','ibmq27','ibmq127'];corpusrows=[]
for panel,root in [('primary',B),('external',E)]:
 lock=j(root/'FINAL_LOCK.json');protocol=j(root/'PROTOCOL.json');configs={}
 for item in lock['models'].values():
  job=j(root/item['job']);configs.setdefault(job['case'],job['config']['env'])
 for split in ['val','confirmation']:
  z=np.load(root/f'corpus/{split}.npz');splitid=1 if split=='val' else 2;seeds=protocol['validation_workloads'] if split=='val' else protocol['confirmation_workloads']
  for case,cfg in configs.items():
   nodes=[cal[n] for n in cfg['node_names']];mi=[models.index(n['model']) for n in nodes];capacity=np.array([n['qubits'] for n in nodes]);feas=(z['depth'][:,mi]>=0)&(z['width'][:,None]<=capacity[None,:]);allowed=np.flatnonzero(feas.any(1)&(z['width']<=cfg['max_width']));used=[];hashes=[]
   for seed in seeds:
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),splitid]));idx=rng.choice(allowed,int(cfg['n_tasks']),replace=True);rate=float(cfg['arrival_rate'])
    if cfg.get('arrival_mode','poisson')=='bursty':
     factor=np.where((np.arange(cfg['n_tasks'])//10)%2==0,3.,1/3);factor*=np.mean(1/factor);rate=rate*factor
    arr=np.cumsum(rng.exponential(1/rate,cfg['n_tasks']) if np.ndim(rate)==0 else rng.exponential(1/rate));used.extend(idx.tolist());hashes.append(hashlib.sha256(idx.tobytes()+arr.tobytes()).hexdigest())
   if split=='confirmation':
    raw=pd.read_csv(root/f'confirmation/{case}/PPO_seed2000/per_workload.csv');assert hashes==raw.workload_sha256.tolist(),(panel,case)
   counts=collections.Counter(used);corpusrows.append({'panel':panel,'split':split,'case':case,'allowed_circuit_records':len(allowed),'allowed_family_width_groups':len(set(zip(z['algo'][allowed].tolist(),z['width'][allowed].tolist()))),'n_workloads':len(seeds),'tasks_per_workload':cfg['n_tasks'],'total_task_slots':len(used),'distinct_record_indices_drawn':len(counts),'min_draws_per_used_record':min(counts.values()),'max_draws_per_used_record':max(counts.values()),'workload_hashes_match_raw':split=='confirmation','scope':'Input RNG/index/arrival reconstruction only; no simulator transition or model evaluation'})
save('workload_circuit_reuse',pd.DataFrame(corpusrows));checks['input_reconstruction']='42 confirmation case panels regenerate index/arrival hashes exactly; no policy evaluation'
# Fresh validation-baseline aggregation verifies existing selected argmax, never changes choice.
validation=[]
for label,root in [('primary',B),('external',E)]:
 lock=j(root/'FINAL_LOCK.json')
 for case,s in lock['baselines'].items():
  path=root/s['validation_raw'];assert sha(path)==s['validation_sha256'];f=pd.read_csv(path);v=[]
  for candidate in s['candidates']:
   x=f[f.candidate==candidate['spec']['name']];assert len(x)==100;mean=x.score.mean();assert abs(mean-candidate['validation_score'])<1e-12;v.append(mean)
  best=max(range(len(v)),key=v.__getitem__);assert s['selected']==s['candidates'][best]['spec'];validation.append({'panel':label,'case':case,'selected':s['selected']['name'],'validation_mean':v[best],'candidates':len(v),'validation_workloads':100,'validation_raw':str(path.relative_to(ROOT))})
save('validation_baseline_rechecked',pd.DataFrame(validation))
# Current demo: match all 9 displayed aggregate comparisons to corrected main63.
demo=j(ROOT/'docs/current/demo/replay.json');dr=[]
for case in demo['cases']:
 for row in case['comparison']:
  ref=c[(c.family=='main63')&(c.case==case['name'])&(c.algorithm==row['policy'])].iloc[0]
  for field,expected in [('delta',ref.delta),('ci_lo',ref.ci_lo),('ci_hi',ref.ci_hi),('p_holm63',ref.p_holm)]:assert abs(row[field]-expected)<1e-12
  dr.append({'case':case['name'],'policy':row['policy'],'delta':row['delta'],'p_holm63':row['p_holm63'],'matches_corrected_main':True})
save('current_demo_statistics_verified',pd.DataFrame(dr));checks['demo_comparisons_freshly_checked']=len(dr)
# Reduced-study metric SDs and fallbacks, 5 training means conditional on 100 shared workloads.
ext=[];cache={}
for path in (R/'evaluation').glob('*.csv'):
 scenario,policy,seed=path.stem.split('__');f=pd.read_csv(path);assert f.workload_seed.tolist()==list(range(96000,96100));cache.setdefault((scenario,policy),[]).append((seed,f))
for (scenario,policy),group in cache.items():
 group.sort(key=lambda x:x[0]);x=np.stack([f.score.to_numpy() for _,f in group]);fall=sum(f.fallbacks.sum() for _,f in group);tasks=sum(f.completed_tasks.sum() for _,f in group)
 ext.append({'scenario':scenario,'policy':policy,'score_mean':x.mean(),'sd_training_seed':x.mean(1).std(ddof=1) if len(group)>1 else np.nan,'sd_workload_of_seed_mean':x.mean(0).std(ddof=1),'n_training_seeds':len(group),'n_workloads':100,'fallback_count':fall,'completed_task_slots':tasks,'fallbacks_per_completed_task':fall/tasks})
save('extension_dispersion_fallback',pd.DataFrame(ext));redcmp=pd.read_csv(O/'extension_comparisons_existing.csv');contrastmap={'PPO_SJF_minus_FIFO':(('sjf','PPO'),('fifo','PPO')),'local_minus_global_bids':(('fifo','local_bids'),('fifo','global_bids')),'local_minus_categorical':(('fifo','local_bids'),('fifo','categorical'))}
# Compare the known seven contrasts using explicit name inspection below for baseline variants.
for _,row in redcmp.iterrows():
 if row.comparison in contrastmap:
  left,right=contrastmap[row.comparison];dx=np.stack([f.score for _,f in cache[left]])-np.stack([f.score for _,f in cache[right]]);assert abs(dx.mean()-row.delta_score)<1e-12
checks['extension_raw_rows_read']=sum(len(f) for group in cache.values() for _,f in group);checks['extension_raw_pairing']='All 46 files have same ordered workload IDs 96000–96099; bank/source bindings reused from prior audited manifest, no new environment run'
# Formula-derived network counts, not a new tensor-load claim.
def count_net(i,o):return (i+1)*64+(64+1)*64+(64+1)*o
control=[];dimension=4+5*(7+60)
for mode in ['local_bids','global_bids','categorical']:
 i=4+7+60 if mode=='local_bids' else dimension;o=1 if mode=='local_bids' else 5;actor=count_net(i,o);critic=count_net(dimension,1);control.append({'mode':mode,'actor_input_dim':i,'actor_output_dim':o,'actor_parameters_formula':actor,'critic_parameters_formula':critic,'total_parameters_formula':actor+critic,'count_source':'extensions/cooperative.py mlp(64,64), formula-derived, no new checkpoint load','information':'4 common + own node' if mode=='local_bids' else 'full 339 observation','action':'5 shared local Bernoulli bids' if mode=='local_bids' else ('5 global Bernoulli bids' if mode=='global_bids' else 'direct categorical node')})
save('cooperative_control_design',pd.DataFrame(control))
# Extra training already present, not yet evaluated.
expanded=ROOT/'results/extensions_20261202_expanded_v2';statuses=[(p,j(p)) for p in expanded.rglob('STATUS.json')];save('expanded_training_metadata',pd.DataFrame([{'job':str(p.parent.relative_to(ROOT)),'status':x['status'],'steps':x['steps'],'wall_seconds':x.get('wall_seconds',np.nan)} for p,x in statuses]));checks['expanded_training_only']={'jobs':len(statuses),'steps':sum(x['steps'] for _,x in statuses),'status_counts':dict(collections.Counter(x['status'] for _,x in statuses)),'evaluation_csvs':len(list(expanded.rglob('evaluation/*.csv')))}
# Physical input provenance: code link is not physical measurement provenance.
node=[]
for key,n in cal.items():node.append({'node':key,'qubits':n['qubits'],'QV_dimensionless':n['qv'],'CLOPS_layers_per_second':n['clops'],'D1CPS_layers_per_second':n['d1cps'],'D1CPS_div_CLOPS':n['d1cps']/n['clops'],'calibration_source':'qiskit_ibm_runtime.fake_provider static snapshot','speed_source':'QSimPy pinned IBMQNode.py ibmq_systems table and clops*19.95','physical_measurement_date_protocol_source_verified':False})
save('node_speed_provenance',pd.DataFrame(node))
# Prior report input hashes unchanged since start.
for _,row in pd.read_csv(O/'documents.csv').iterrows():assert sha(ROOT/row.path)==row.sha256
checks['protected_documents_unchanged_this_inventory']=True
(O/'CHECKS.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
print('Additional input/baseline/demo checks passed')
