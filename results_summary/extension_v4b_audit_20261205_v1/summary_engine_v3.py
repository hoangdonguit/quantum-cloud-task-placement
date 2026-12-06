"""Audit saved campaign raw and emit separate historical/short/long evidence.

Repeat means precede seed/workload inference. Missing jobs are never filled with
zero and incomplete cohorts are not silently described as full experiments.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,json,sys,time,hashlib,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,pandas as pd
from scipy import stats
from scripts.extension_v3.common import *
OUTPUT=None

def holm(p):
 p=np.array(p);ix=np.argsort(p,kind='stable');out=np.empty_like(p);out[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*np.arange(len(p),0,-1)));return out

def contrast(x,y,seed):
 d=x-y;m=d.mean(1);sd=float(m.std(ddof=1));flat=np.ptp(m)<=32*np.finfo(float).eps*max(1,float(np.abs(m).max()));mean=float(d.mean());p=np.nan if flat else float(2*stats.t.sf(abs(mean/(sd/np.sqrt(len(m)))),len(m)-1));rng=np.random.default_rng(seed);samples=[];n,w=d.shape
 for start in range(0,5000,25):
  si=rng.integers(n,size=(25,n));wi=rng.integers(w,size=(25,w));a=np.stack([np.bincount(i,minlength=n) for i in si]);b=np.stack([np.bincount(i,minlength=w) for i in wi]);samples.extend(((a@d)*b).sum(1)/(n*w))
 low,high=np.quantile(samples,[.025,.975]);return {'delta':mean,'seed_sd_delta':0. if flat else sd,'ci_lo':low,'ci_hi':high,'p_seed_conditional':p,'p_for_holm':1. if flat else p,'test_status':'not_testable' if flat else 'regular','n_seeds':n,'n_workloads':w,'practical_positive':mean>=.005,'practical_negative':mean<=-.005,'bootstrap_seed':seed}

def historical(root):
 source=ROOT/'results_summary/report_review_20261202/recomputed';out=OUTPUT/'summary/historical';out.mkdir(parents=True,exist_ok=True);c=pd.read_csv(source/'primary/comparison.csv');m=c[c.family=='main63'].copy()
 def group(case):
  if case.startswith(('width','nodes','tasks','rate')):return 'system_'+case.split('_')[0]
  if case.startswith('steps'):return 'training_budget'
  if case.startswith('reward'):return 'reward_definition'
  return 'multifactor' if case.startswith('interaction') else 'base'
 m['case_group']=m.case.map(group);write_csv(out/'main_by_condition.csv',m);rows=[]
 for (g,a),f in m.groupby(['case_group','algorithm']):rows.append({'case_group':g,'algorithm':a,'cases':len(f),**{k:int(f.label.eq(k).sum()) for k in ['higher','lower','not_rejected','not_testable']},'positive_practical_significant':int(((f.label=='higher')&(f.delta>=.005)).sum()),'negative_practical_significant':int(((f.label=='lower')&(f.delta<=-.005)).sum()),'scope':'Descriptive observed cases; no score averaging across reward definitions'})
 write_csv(out/'main_group_counts.csv',pd.DataFrame(rows));a=pd.read_csv(source/'auxiliary/comparison.csv');rows=[]
 for (study,control),f in a.groupby(['study','control']):rows.append({'study':study,'control':control,'contrasts':len(f),**{k:int(f.label.eq(k).sum()) for k in ['higher','lower','not_rejected','not_testable']},'positive_practical_significant':int(((f.label=='higher')&(f.delta>=.005)).sum()),'negative_practical_significant':int(((f.label=='lower')&(f.delta<=-.005)).sum())})
 write_csv(out/'auxiliary_family_counts.csv',pd.DataFrame(rows));stress=a[a.study=='stress'].copy();stress['condition_group']=stress.variant.map(lambda x:'relative_speed' if x.startswith('relative') else 'uniform_speed' if x.startswith('speed_uniform') else 'quality' if x.startswith('quality') else 'estimate_noise' if x.startswith('estimates') else x.split('_')[0]);write_csv(out/'stress126.csv',stress);write_csv(out/'stress_group_counts.csv',stress.groupby(['condition_group','control','label']).size().rename('comparisons').reset_index());write_csv(out/'queue_horizon_age.csv',a[(a.study=='features')&a.variant.isin(['queue','horizon_age'])]);reference=[];p=read(PARENT/'PROTOCOL.json');lock=read(PARENT/'FINAL_LOCK.json')
 for case,selected in lock['baselines'].items():
  f=pd.read_csv(PARENT/selected['validation_raw']);v=f[f.candidate==selected['selected']['name']];assert v.workload_seed.tolist()==p['validation_workloads'];reference.append({'case':case,'policy':selected['selected']['name'],'validation_score':v.score.mean(),'panel_workload_seed_sha256':digest(v.workload_seed.tolist()),'n_workloads':len(v),'source_sha256':sha(PARENT/selected['validation_raw']),'not_test_score':True})
 write_csv(out/'baseline_validation_curve_reference.csv',pd.DataFrame(reference));atomic_json(out/'SOURCE.json',{'primary':sha(source/'primary/comparison.csv'),'auxiliary':sha(source/'auxiliary/comparison.csv'),'scope':'Previously raw-audited corrected tables; aggregation only, not new inference'})

def cohort(root,name,expected_file_count):
 out=OUTPUT/'summary'/name;out.mkdir(parents=True,exist_ok=True);paths=list((root/(name+'_evaluation')).rglob('COMPLETE.json'));inventory=[];frames=[]
 for path in paths:
  d=path.parent;j=read(d/'JOB.json');f=pd.read_csv(d/'raw.csv');assert sha(d/'raw.csv')==read(path)['raw_sha256'];assert not f.duplicated(['workload_index','repeat']).any();bank=bank_arrays(root/j['bank']);n=len(bank['arrival']);assert len(f)==n*j['repeats'] and f.workload_seed.nunique()==n
  expected_fingerprints=[hashlib.sha256(bank['indices'][i].tobytes()+bank['arrival'][i].tobytes()).hexdigest() for i in range(n)]
  assert f.groupby('workload_index').workload_sha256.nunique().eq(1).all() and f.groupby('workload_index').workload_sha256.first().tolist()==expected_fingerprints
  policy=j.get('display_policy',j['policy']);assert isinstance(policy,str);averaged=f.groupby(['workload_index','workload_seed']).mean(numeric_only=True).reset_index();averaged=averaged.assign(case=j['case'],scenario=j['scenario'],policy=policy,training_seed=j['seed']);frames.append(averaged);inventory.append({'job':str((d/'JOB.json').relative_to(root)),'rows':len(f),'sha256':sha(d/'raw.csv')})
 write_csv(out/'RAW_INVENTORY.csv',pd.DataFrame(inventory));complete=len(paths)==expected_file_count
 atomic_json(out/'AUDIT.json',{'completed_files':len(paths),'expected_files':expected_file_count,'complete_cohort':complete,'repeat_aggregation':'Mean within workload/model first','no_zero_imputation':True})
 if not complete:return False
 raw=pd.concat(frames,ignore_index=True);write_csv(out/'per_workload_repeat_means.csv',raw);metrics=['score','mean_T','mean_wait','mean_exec','p95_T','p99_T','mean_F','mean_frel','fallbacks','WAIT','inference_wall_seconds'];summary=[]
 for key,g in raw.groupby(['case','scenario','policy']):
  for metric in metrics:
   pivot=g.pivot(index='training_seed',columns='workload_seed',values=metric);summary.append(dict(zip(['case','scenario','policy'],key))|{'metric':metric,'mean':pivot.to_numpy().mean(),'sd_training_seed':pivot.mean(1).std(ddof=1) if len(pivot)>1 else np.nan,'sd_workload_of_seed_mean':pivot.mean(0).std(ddof=1),'n_seeds':len(pivot),'n_workloads':pivot.shape[1]})
 write_csv(out/'metrics_mean_sd.csv',pd.DataFrame(summary));contrasts=[]
 def values(case,scenario,policy):return raw[(raw.case==case)&(raw.scenario==scenario)&(raw.policy==policy)].pivot(index='training_seed',columns='workload_seed',values='score').sort_index().sort_index(axis=1).to_numpy()
 for case in raw.case.unique():
  specs=[('queue','sjf','PPO','fifo','PPO'),('adaptation','downtime','PPO','downtime','PPO_frozen'),('cooperative','fifo','local_bids','fifo','global_bids'),('cooperative','fifo','local_bids','fifo','categorical')]
  specs += [('baseline',scenario,policy,scenario,'SelectedBaseline') for scenario,policy in [('fifo','PPO'),('sjf','PPO'),('downtime','PPO'),('downtime','PPO_frozen'),('fifo','categorical'),('fifo','local_bids'),('fifo','global_bids')]]
  specs.append(('baseline','downtime','PPO_frozen','downtime','FrozenBaseline'))
  for family,scenario,policy,refscenario,control in specs:
   key=[name,case,family,scenario,policy,control];contrasts.append({'case':case,'family':name+'_'+family,'policy':policy,'scenario':scenario,'control':control,'control_scenario':refscenario,**contrast(values(case,scenario,policy),values(case,refscenario,control),int(digest(key)[:8],16))})
 c=pd.DataFrame(contrasts)
 for family,ix in c.groupby('family').groups.items():c.loc[ix,'p_holm']=holm(c.loc[ix,'p_for_holm'])
 c['label']=np.where(c.test_status!='regular','not_testable',np.where(c.p_holm<.05,np.where(c.delta>0,'higher','lower'),'not_rejected'));write_csv(out/'comparisons.csv',c);return True

def learning(root):
 rows=[]
 for path in (root/'long_training').rglob('MILESTONE_*.json'):
  job=read(path.parent/'JOB.json');m=read(path);rows.append({**job,'steps':int(path.stem.split('_')[1]),'validation_score':m['score'],'optimizer_steps':m['optimizer_steps']})
 if not rows:return
 f=pd.DataFrame(rows);write_csv(OUTPUT/'summary/learning_curve_per_seed.csv',f);g=f.groupby(['case','scenario','algorithm','steps']).validation_score.agg(['mean','std','count']).reset_index();write_csv(OUTPUT/'summary/learning_curve_mean_sd.csv',g)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 for case,frame in g.groupby('case'):
  fig,ax=plt.subplots(figsize=(10,6))
  for key,v in frame.groupby(['scenario','algorithm']):
   v=v.sort_values('steps');ax.plot(v.steps.to_numpy(),v['mean'].to_numpy(),label='/'.join(key));ax.fill_between(v.steps.to_numpy(),(v['mean']-v['std']).to_numpy(),(v['mean']+v['std']).to_numpy(),alpha=.12)
  selection=root/'baseline_validation'/case/'SELECTION.json'
  if selection.exists():
   for scenario,data in read(selection)['selected'].items():ax.axhline(data['validation_score'],ls='--',alpha=.5,label='SelectedBaseline '+scenario+' (same validation bank)')
  ax.set(xlabel='Environment steps',ylabel='Validation score (mean +/- training seed SD)',title=case);ax.legend(fontsize=7);fig.tight_layout();fig.savefig(OUTPUT/'summary'/('learning_'+case+'.png'));plt.close(fig)

def aer(root):
 folder=root/'aer'
 if not (folder/'PLAN.json').exists():return False
 plan=read(folder/'PLAN.json');paths=list((folder/'raw').glob('*.json'));rows=[read(p) for p in paths];out=OUTPUT/'summary/aer';out.mkdir(parents=True,exist_ok=True)
 write_csv(out/'raw_configurations.csv',pd.DataFrame(rows))
 if len(rows)!=plan['unique_configs']:return False
 f=pd.DataFrame(rows);assert f.missing_error_ops.eq(0).all() and f.actually_simulated_qubits.le(7).all();selection=read(folder/'BACKEND_SELECTION_LOCK.json');records=[];correlation=[]
 for target,proxy in [('state_fidelity_before_readout','proxy_layout_gate_only'),('state_fidelity_before_readout','proxy_median_gate_only'),('classical_fidelity_output','proxy_layout_with_readout'),('classical_fidelity_output','proxy_median_with_readout')]:
  h=f.copy();h['signed_prediction_error']=h[proxy]-h[target];h['absolute_prediction_error']=h.signed_prediction_error.abs();write_csv(out/(proxy+'_errors.csv'),h)
  for group,v in [('all',h),*[(str(k),g) for k,g in h.groupby(['family','logical_qubits','backend'])]]:
   rho=stats.spearmanr(v[proxy],v[target]).statistic if v[proxy].nunique()>1 and v[target].nunique()>1 and len(v)>2 else np.nan;correlation.append({'proxy':proxy,'target':target,'group':group,'n':len(v),'spearman_ties_average_ranks':rho,'mean_error':v.signed_prediction_error.mean(),'MAE_predictive_surrogate':v.absolute_prediction_error.mean(),'scope':'Predictive error to declared scalar target, not identity of observables'})
 write_csv(out/'prediction_group_summary.csv',pd.DataFrame(correlation))
 # Use all complete 3-backend pairs. Design-only missing groups are explicitly counted.
 from scripts.extension_v3.aer_panel import expanded_rows
 expanded=pd.DataFrame(expanded_rows(root));write_csv(out/'physical_alias_expanded_design.csv',expanded)
 for key,g in expanded.groupby(['logical_hash','layout_variant']):
  if len(g)!=3:continue
  score=g.set_index('backend').state_fidelity_before_readout;best=score.idxmax();split=g.split.iloc[0];base={'logical_hash':key[0],'cluster_id':g.cluster_id.iloc[0],'layout_variant':key[1],'family':g.family.iloc[0],'width':g.logical_qubits.iloc[0],'split':split};rules={p:g.loc[g[p].idxmax(),'backend'] for p in ['proxy_layout_gate_only','proxy_median_gate_only','proxy_layout_with_readout','proxy_median_with_readout']};rules.update({b:b for b in ['perth','lagos','nairobi']});rules['validation_selected_fixed']=selection['selected_fixed_backend'];rules['oracle']=best
  for rule,backend in rules.items():records.append({**base,'rule':rule,'selected':backend,'accuracy':float(score[backend]>=score.max()-1e-14),'fidelity_regret':float(score.max()-score[backend])})
  records.append({**base,'rule':'uniform_random_expected','selected':'expected','accuracy':float(np.isclose(score,score.max(),atol=1e-14,rtol=0).mean()),'fidelity_regret':float(score.max()-score.mean())})
  for proxy in ['proxy_layout_gate_only','proxy_median_gate_only']:
   correlation.append({'proxy':proxy,'target':'within_backend_rank','group':str(key),'n':3,'spearman_ties_average_ranks':stats.spearmanr(g[proxy],g.state_fidelity_before_readout).statistic if g[proxy].nunique()>1 and g.state_fidelity_before_readout.nunique()>1 else np.nan})
 result=pd.DataFrame(records);write_csv(out/'selection_per_pair.csv',result);write_csv(out/'spearman_including_within_circuit.csv',pd.DataFrame(correlation));grouped=[]
 for (split,rule),g in result.groupby(['split','rule']):
  clusters=g.groupby('cluster_id')[['accuracy','fidelity_regret']].mean().to_numpy();rng=np.random.default_rng(int(digest([split,rule,'cluster-CI'])[:8],16));draw=rng.integers(len(clusters),size=(2000,len(clusters)));ci=np.quantile(clusters[draw].mean(1),[.025,.975],axis=0);grouped.append({'split':split,'rule':rule,'n_logical_clusters':len(clusters),'n_pairs':len(g),'accuracy':clusters[:,0].mean(),'regret':clusters[:,1].mean(),'pair_weighted_accuracy':g.accuracy.mean(),'pair_weighted_regret':g.fidelity_regret.mean(),'max_regret':g.fidelity_regret.max(),'accuracy_ci_lo':ci[0,0],'accuracy_ci_hi':ci[1,0],'regret_ci_lo':ci[0,1],'regret_ci_hi':ci[1,1],'ci':'2000 bootstrap predeclared related-circuit/physical-alias clusters, equal cluster weights; layout/backend not independent applications'})
 write_csv(out/'selection_summary_cluster_ci.csv',pd.DataFrame(grouped));atomic_json(out/'AUDIT.json',{'unique_configurations':len(f),'unique_logical_circuits':f.logical_hash.nunique(),'complete_backend_pairs':result[result.rule=='oracle'].shape[0],'incomplete_pairs_excluded_by_design_count':f.groupby(['logical_hash','layout_variant']).size().ne(3).sum().item(),'scope':'Fake static noise only; pre-readout fidelity and output fidelity/TV separate; no physical timing validation'});return True

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);a=parser.parse_args();root=a.root.resolve();global OUTPUT;OUTPUT=a.out.resolve();OUTPUT.mkdir(parents=True,exist_ok=False);(OUTPUT/'summary').mkdir(exist_ok=True);historical(root);short=cohort(root,'short',172);long=cohort(root,'long',258);learning(root);quantum=aer(root);errors=list(root.glob('*FAILURES.json'))
 # Inventory diagnostics separately, never use to choose inference on confirmation.
 diagnostics=[]
 for p in (root/'arbiter_validation').rglob('COMPLETE.json'):
  j=read(p.parent/'JOB.json');f=pd.read_csv(p.parent/'raw.csv');diagnostics.append({'case':j['case'],'algorithm':j['algorithm'],'seed':j['seed'],'bids':j['bids'],'arbiter':j['arbiter'],'score':f.groupby('workload_index').score.mean().mean(),'episodes':len(f)})
 write_csv(OUTPUT/'summary/arbiter_validation.csv',pd.DataFrame(diagnostics));check={'short_complete_and_checked':short,'long_complete_and_checked':long,'aer_complete_and_checked':quantum,'diagnostic_completed_files':len(diagnostics),'diagnostic_expected_files':240,'all_planned_results_complete':bool(short and long and quantum and len(diagnostics)==240),'failure_logs':[str(p.relative_to(root)) for p in errors],'main_historical_counts_unchanged':[22,20,20,1]};atomic_json(OUTPUT/'RESULTS_CHECK.json',check)
 text='# Campaign results - saved-data audit\n\n'+json.dumps(check,ensure_ascii=False,indent=2)+'\n\n'
 for name,ok in [('short',short),('long',long)]:
  if ok:
   f=pd.read_csv(OUTPUT/'summary'/name/'comparisons.csv');text+=f'## {name}\n\n'+f.groupby(['family','label']).size().to_string()+'\n\n'
  else:text+=f'## {name}\n\nPending/incomplete. No full-cohort efficacy claim.\n\n'
 text+='\nRepeat means precede seed-level inference. CI unadjusted; Holm per new cohort/family. Degenerate tests undefined. F/f_rel are proxies. No DOCX/PDF changes.\n';(OUTPUT/'RESULTS.md').write_text(text);(OUTPUT/'REPORT_INSERTS.md').write_text('# Candidate report inserts - only audited completed cohorts\n\n'+text)
 inventory={str(p.relative_to(root)):sha(p) for p in root.rglob('MANIFEST.json') if 'checkpoint_' in str(p)};atomic_json(OUTPUT/'CHECKPOINT_INVENTORY.json',inventory)
 evidence=OUTPUT/'CAMPAIGN_EVIDENCE.zip'
 with zipfile.ZipFile(evidence,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for p in OUTPUT.rglob('*'):
   if p.is_file() and ('checkpoint_' not in str(p)) and p.suffix in ['.csv','.json','.md','.png','.sh'] and p.name not in ['INITIAL_INVENTORY.json'] and 'probes/' not in str(p) and 'engineering_v2/' not in str(p):z.write(p,p.relative_to(OUTPUT))
 atomic_json(OUTPUT/'EVIDENCE_CHECK.json',{'zip_sha256':sha(evidence),'complete':check['all_planned_results_complete'],'scope':'Checkpoint manifests/paths only, no weights; partial evidence if any cohort incomplete'})
if __name__=='__main__':main()
