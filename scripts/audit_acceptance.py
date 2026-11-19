"""Final acceptance evidence from code/config/raw CSV/archive, without training/evaluation.
Existing CI/reload evidence is reused only after matching its input/model fingerprints.
"""
import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.config import build_ladder
from src.heuristics import REGISTRY
from src.provenance import run_fingerprint

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def adjusted(p):
 p=np.asarray(p);idx=np.argsort(p);out=np.empty(len(p));out[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)));return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT/'results_summary/acceptance_20261118');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 base=ROOT/'results/official/ladder';final=ROOT/'results_summary/finalization_20261118';cfg=json.loads((ROOT/'results_summary/selected_config.json').read_text());expected={x['name'] for x in build_ladder(cfg)};cases={p.name for p in base.iterdir() if (p/'case_config.json').exists()};assert cases==expected and len(cases)==21
 comparison=pd.read_csv(ROOT/'results_summary/comparison.csv');matrix=pd.read_csv(final/'tables/matrix_21x15.csv').set_index('case');rows=[];frames={};checks=[];steps=0;seconds=0.;pvalues=[];main_counts={'drl':0,'heuristic':0};fallback=[]
 from src.env import QCloudSim
 for case in sorted(cases):
  path=base/case;c=json.loads((path/'case_config.json').read_text());assert c==json.loads((ROOT/'results_summary/cases'/case/'case_config.json').read_text());fp=run_fingerprint(c);assert (path/'fingerprint.txt').read_text()==fp
  selection=json.loads((path/'baseline_selection.json').read_text());assert len(selection['validation_scores'])==42 and selection['selected']==max(selection['validation_scores'],key=selection['validation_scores'].get)
  ref=pd.read_csv(path/'selected_baseline_test.csv');assert ref.workload_seed.tolist()==list(range(30000,30200));h=ref.set_index('workload_seed').score
  heur=pd.read_csv(path/'heuristics_per_workload.csv');assert len(heur)==2400 and set(heur.policy)==set(REGISTRY) and not heur.duplicated(['policy','workload_seed']).any();main_counts['heuristic']+=len(heur)
  for pol,g in heur.groupby('policy'):assert g.workload_seed.tolist()==list(range(30000,30200));assert abs(g.score.mean()-matrix.loc[case,pol])<1e-12
  expected_keys={(al,s) for al in ['PPO','DQN','DDQN3'] for s in range(10)};actual=set()
  for al in ['PPO','DQN','DDQN3']:
   mats=[]
   for seed in range(10):
    run=path/f'{al}_seed{seed}';meta=json.loads((run/'run_meta.json').read_text());assert meta['algo']==al and meta['seed']==seed and meta['fingerprint']==fp;actual.add((al,seed))
    d=pd.read_csv(run/'eval_per_workload.csv');assert len(d)==200 and set(d.policy)=={al} and set(d.train_seed)=={seed} and d.workload_seed.tolist()==list(range(30000,30200));assert np.isfinite(d.select_dtypes(include='number')).all().all();frames[(case,al,seed)]=d
    log=pd.read_csv(run/'train_log.csv');assert not log.timesteps.duplicated().any() and log.timesteps.is_monotonic_increasing and log.timesteps.iloc[-1]==meta['actual_timesteps'];assert np.isfinite(log.select_dtypes(include='number')).all().all();steps+=meta['actual_timesteps'];seconds+=meta['train_seconds'];mats.append(d.score.values);main_counts['drl']+=len(d)
    weight=run/('model.zip' if al=='PPO' else 'model.pt');checks.append({'case':case,'algorithm':al,'train_seed':seed,'checkpoint':str(weight.relative_to(ROOT)),'sha256':sha(weight),'fingerprint':fp,'validation_points':len(log)})
   mat=np.stack(mats);row=comparison[(comparison.case==case)&(comparison.algo==al)].iloc[0];delta=mat-h.values
   assert abs(mat.mean()-matrix.loc[case,al])<1e-12 and row.baseline==selection['selected'] and abs(delta.mean()-row['diff'])<1e-12
   p=float(stats.ttest_1samp(delta.mean(1),0).pvalue);assert abs(p-row.p_seed_conditional)<1e-11;pvalues.append((case,al,p));rows.append(dict(case=case,algorithm=al,baseline=selection['selected'],baseline_mean=ref.score.mean(),drl_mean=mat.mean(),delta=delta.mean()))
  assert actual==expected_keys
  sim=QCloudSim(c['env'],'test');assert sim.feas[sim.allowed,sim.biggest].all();fallback.append(case)
 p=pd.DataFrame(pvalues,columns=['case','algo','p']).merge(comparison,on=['case','algo'],validate='one_to_one');assert np.allclose(adjusted(p.p),p.p_holm_seed_conditional,atol=1e-12)
 inventory=pd.DataFrame(checks);old=pd.read_csv(final/'tables/checkpoint_inventory.csv');merged=inventory.merge(old,on=['case','checkpoint'],suffixes=('','_old'),validate='one_to_one');assert (merged.sha256==merged.sha256_old).all()
 # Reuse prior main bootstrap proof only with immutable raw/hash chain and unchanged core.
 for path,h in json.loads((ROOT/'results_summary/review_20261117/input_hashes.json').read_text()).items():assert sha(ROOT/path)==h
 ci=json.loads((ROOT/'results_summary/review_20261117/additional_verification.json').read_text());assert ci['bootstrap63_max_ci_error']<1e-12
 # Genuine reload evidence:120 main models from four cases,24000 DRL episodes.
 model_inputs=json.loads((ROOT/'results_summary/supplementary/model_inputs.json').read_text());loaded_weights=set()
 for item in model_inputs:
  path=ROOT/'results/official'/item['path'];assert sha(path)==item['sha256']
  if path.suffix in ['.pt','.zip']:loaded_weights.add(str(path.relative_to(ROOT)))
 diag=pd.read_csv(ROOT/'results/supplementary_20261109_135101/diagnostics_per_workload.csv');dx=diag[diag.policy.isin(['PPO','DQN','DDQN3'])];assert len(loaded_weights)==120 and len(dx)==24000 and not dx.duplicated(['case','policy','train_seed','workload_seed']).any();maxerr=0.
 for (cs,al,s),d in dx.groupby(['case','policy','train_seed']):
  old=frames[(cs,al,int(s))].set_index('workload_seed').loc[d.workload_seed];maxerr=max(maxerr,float(np.max(np.abs(d[['score','mean_T','mean_F','mean_frel']].values-old[['score','mean_T','mean_F','mean_frel']].values))))
 assert maxerr<1e-9
 # All curated supplement input hashes still hold; no re-evaluation/bootstrap repeats.
 sup=ROOT/'results_summary/post_submission_full_20261113'
 for path,h in json.loads((sup/'input_hashes.json').read_text()).items():assert sha(ROOT/path)==h
 def paired_verify(df,index,ref,contrasts,saved,pcol):
  computed=[]
  h=df[df[index]==ref].pivot(index='train_seed',columns='workload_seed',values='score') if ref=='full' else None
  for label in contrasts:
   mat=df[df[index]==label].pivot(index='train_seed',columns='workload_seed',values='score');delta=mat-h;computed.append((label,float(delta.values.mean()),float(stats.ttest_1samp(delta.mean(axis=1),0).pvalue)))
  p=adjusted([x[2] for x in computed])
  for (label,d,praw),ph in zip(computed,p):
   r=saved[saved[index]==label].iloc[0];assert abs(d-r['diff'])<1e-12 and abs(praw-r.p_seed_conditional)<1e-12 and abs(ph-r[pcol])<1e-12
  return computed
 ab=pd.read_csv(sup/'ablation_per_workload.csv');assert len(ab)==6000;ablation=paired_verify(ab,'variant','full',['no_queue','no_estimates'],pd.read_csv(sup/'ablation_comparison.csv'),'p_holm2')
 od=pd.read_csv(ROOT/'results/post_submission_20261113_054813/ood04/per_workload.csv');oc=pd.read_csv(sup/'ood04_comparison.csv');assert len(od)==6400 and not od.duplicated(['policy','train_seed','workload_seed']).any();ps=[]
 for rr in oc.itertuples():
  m=od[od.policy==rr.algo].pivot(index='train_seed',columns='workload_seed',values='score');h=od[od.policy==rr.baseline].set_index('workload_seed').score;delta=m-h;assert abs(delta.values.mean()-rr.diff)<1e-12;ps.append(stats.ttest_1samp(delta.mean(1),0).pvalue)
 assert np.allclose(adjusted(ps),oc.p_holm6,atol=1e-12)
 bs=json.loads((sup/'ood04/baseline_selection.json').read_text());assert bs['retuned_validation']==max(bs['validation_scores'],key=bs['validation_scores'].get)
 # Beta20 runs: rebuild paired differences per level, Holm2 only.
 beta=pd.read_csv(ROOT/'results_summary/beta/tables/comparison.csv');bp=[];bmetrics=[]
 for rr in beta.itertuples():
  path=ROOT/'results/beta_study_20261109_152008'/rr.case;h=pd.read_csv(path/'selected_baseline_test.csv').score.values;mats=[pd.read_csv(path/f'DQN_seed{s}/eval_per_workload.csv') for s in range(10)];delta=np.stack([d.score.values for d in mats])-h
  assert abs(delta.mean()-rr.diff)<1e-12;bp.append(stats.ttest_1samp(delta.mean(1),0).pvalue);bmetrics.append(dict(case=rr.case,mean_T=float(np.mean([d.mean_T.mean() for d in mats])),mean_frel=float(np.mean([d.mean_frel.mean() for d in mats]))))
 assert np.allclose(adjusted(bp),beta.p_holm_seed_conditional,atol=1e-12)
 gamma=pd.read_csv(ROOT/'results/gamma_test_gamma099_vs_090/per_workload.csv');assert len(gamma)==1200 and not gamma.duplicated(['gamma','train_seed','workload_seed']).any();gv=pd.read_csv(ROOT/'results/gamma_t600_pilot/validation_summary.csv');assert gv.loc[gv.validation_score.idxmax(),'gamma']==.99
 gs=gamma.groupby('gamma').score.mean();gd=gs.loc[.99]-gs.loc[.9];assert np.isclose(gd,-.01661667556037516)
 for item in json.loads((ROOT/'results/gamma_test_gamma099_vs_090/protocol.json').read_text())['checkpoints'].values():assert sha(ROOT/item['path'])==item['sha256']
 q=pd.read_csv(sup/'quantum_per_circuit.csv');assert len(q)==72 and len(q[~((q.n==2)&(q.topology=='star'))])==60
 qp=pd.read_csv(ROOT/'results_summary/quantum_validation.csv');assert len(qp)==360
 speed=final/'speed_sensitivity';pr=json.loads((speed/'protocol.json').read_text());assert pr['split']=='val' and not pr['retraining'] and not pr['test_evaluated'];assert sha(ROOT/'scripts/check_speed_sensitivity.py')==pr['script_sha256']
 for path,h in pr['checkpoints'].items():assert sha(ROOT/path)==h
 sr=pd.read_csv(speed/'per_workload.csv');assert len(sr)==150 and not sr.duplicated(['case','speed_multiplier','policy','train_seed','workload_seed']).any();ss=sr.groupby(['case','speed_multiplier','policy'])[pr['primary_metrics']].mean();saved=pd.read_csv(speed/'summary.csv').set_index(['case','speed_multiplier','policy']);assert np.allclose(ss,saved.loc[ss.index,ss.columns])
 tuning=list((ROOT/'results/official/tuning').glob('*/validation_meta.json'));assert len(tuning)==108 and sum(json.loads(p.read_text())['actual_timesteps'] for p in tuning)==2160000
 # Inspect archives and every archived file against the manifest, without extracting over project.
 package=Path('/tmp/nt409_delivery_20261118');manifest=json.loads((package/'MANIFEST.json').read_text());archives={}
 for kind in ['source','evidence']:
  archive=package/f'nt409_{kind}.tar.gz';assert sha(archive)==manifest['archives'][archive.name]['sha256'];expected_files=manifest['files'][kind]
  with tarfile.open(archive,'r:gz') as t:
   members=t.getmembers();assert len(members)==len(expected_files)
   for m in members:
    assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts
    assert hashlib.sha256(t.extractfile(m).read()).hexdigest()==expected_files[m.name]['sha256']
  archives[kind]={'files':len(expected_files),'bytes':archive.stat().st_size,'weights':sum(p.endswith(('model.pt','model.zip')) for p in expected_files),'unsafe_paths':False,'missing_project_artifacts':[]}
 assert all(str(x) in manifest['files']['evidence'] for x in old_path_weights(inventory))
 result={'main_cases':21,'main_policy_cells':315,'main_checkpoints':630,'checkpoint_grid_exact':True,'hash_checked_all630':True,'new_load_or_inference_in_this_audit':False,'reused_inference_models':len(loaded_weights),'reused_inference_drl_episodes':len(dx),'reused_inference_max_metric_error':maxerr,'main_rows':main_counts,'main_training_steps':steps,'main_training_seconds':seconds,'tuning_runs':108,'tuning_steps':2160000,'main_p_Holm63_recomputed':True,'main_bootstrap63_evidence_reused':ci['bootstrap63_max_ci_error'],'fallback_largest_feasible_for_current_allowed_tasks_all21':True,'ood_Holm6_recomputed':True,'ablation_Holm2_recomputed':True,'beta_Holm2_recomputed':True,'beta_metrics':bmetrics,'gamma_delta_099_minus090':gd,'gamma_selected_on_validation':.99,'aer_configurations':[360,72,60],'speed_validation_episodes':150,'speed_scope':'fixed checkpoints,not retraining or physical calibration','archives':archives,'package_external_dependencies':['Python3.12.16 and exact installed package builds','optional report-only dependencies for DOCX validation/render','Word/LibreOffice for PDF render; not bundled'],'restore_scope':'prior restored artifacts passed630hashes+15tests using the existing nt409-v2 environment; not a clean-environment installation proof'}
 (a.out/'artifact_acceptance.json').write_text(json.dumps(result,indent=2,ensure_ascii=False));print(json.dumps(result,indent=2,ensure_ascii=False))
def old_path_weights(d):return [Path(x) for x in d.checkpoint]
if __name__=='__main__':main()
