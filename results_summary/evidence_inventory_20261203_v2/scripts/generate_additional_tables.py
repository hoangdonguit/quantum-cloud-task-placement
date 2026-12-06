"""Read saved NT409 raw/config only; generate supplementary editorial tables.

No production simulator, policy, training, inference or Aer imports. A full repo
with original artifacts is required. Output must be a new directory.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def readj(path):return json.loads(Path(path).read_text())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--base-tables',type=Path,required=True,help='Previous inventory CSV directory or extracted bundle tables/')
    parser.add_argument('--out',type=Path,required=True,help='New output directory, never overwrite an existing export')
    args=parser.parse_args();root=args.repo.resolve();out=args.out.resolve()
    if out.exists():raise FileExistsError('Choose a fresh output directory: '+str(out))
    out.mkdir(parents=True);tables=out/'tables';tables.mkdir();inputs={}
    def csv(name,frame):frame.to_csv(tables/(name+'.csv'),index=False,float_format='%.17g',lineterminator='\n');return frame
    def track(path):inputs[str(path.relative_to(root))]=sha(path)
    for path in args.base_tables.glob('*.csv'):shutil.copy2(path,tables/path.name)
    auxroot=root/'results/rebuild_20261123_mqt_aux_v3';lockpath=auxroot/'AUX_LOCK.json';track(lockpath);lock=readj(lockpath);specs=lock['comparisons'];evaluations=lock['evaluations'];cache={}
    def getraw(identity):
        if identity not in cache:
            path=auxroot/'confirmation'/identity/'per_workload.csv';track(path);f=pd.read_csv(path,float_precision='round_trip');complete=readj(path.with_name('COMPLETE.json'));assert sha(path)==complete['sha256'];assert len(f)==500 and not f.workload_seed.duplicated().any();cache[identity]=f
        return cache[identity]
    def model(job):
        origin_root=root/'results/rebuild_20261123_mqt_v3' if job['job'].startswith('jobs/main/') else auxroot
        path=(origin_root/job['job']).resolve();track(path);assert sha(path)==job['job_sha256'];actual=readj(path);assert actual['seed']==job['seed'] and actual['algorithm']==job['algorithm'];assert actual['config']==job['config'];return str(path.relative_to(root))
    # Gamma: actual auxiliary gamma0.90 reference, not main gamma0.99.
    gamma=[]
    for spec in specs:
        if spec['study']!='gamma':continue
        assert spec['control']=='gamma0.9_same_seed'
        for left_id,right_id in zip(spec['treatment'],spec['reference']):
            le,re=evaluations[left_id],evaluations[right_id];lm,rm=le['model'],re['model'];lf,rf=getraw(left_id),getraw(right_id);algorithm=spec['algorithm'];lg=lm['config']['algos'][algorithm]['gamma'];rg=rm['config']['algos'][algorithm]['gamma'];assert float(lg)==float(spec['variant']) and float(rg)==.9;assert le['env']==re['env'] and lm['seed']==rm['seed'];assert lf.workload_sha256.tolist()==rf.workload_sha256.tolist()
            gamma.append({'case':spec['case'],'algorithm':algorithm,'treatment_gamma':lg,'reference_gamma':rg,'training_seed':lm['seed'],'treatment_raw_id':left_id,'reference_raw_id':right_id,'treatment_job':model(lm),'reference_job':model(rm),'treatment_model':lm['model'],'reference_model':rm['model'],'treatment_budget':lm['config']['train']['timesteps'],'reference_budget':rm['config']['train']['timesteps'],'workload_seed_first':int(lf.workload_seed.iloc[0]),'workload_seed_last':int(lf.workload_seed.iloc[-1]),'n_workloads':len(lf),'workload_fingerprint_sequence_sha256':digest(lf.workload_sha256.tolist()),'paired_delta_seed_mean':float((lf.score-rf.score).mean()),'family':'gamma6'})
    csv('gamma_contrast_provenance',pd.DataFrame(gamma));assert len(gamma)==60
    # Aer: same 18 pairs, four selection rules, best state-fidelity reference.
    path=root/'results/rebuild_mqt_aer_probe_20261123/results.csv';track(path);aer=pd.read_csv(path,float_precision='round_trip');pairs=[];rules=[]
    for (family,width),group in aer.groupby(['family','logical_qubits']):
        g=group.set_index('backend');assert set(g.index)=={'perth','lagos'};f=g.state_fidelity_before_readout;best=f.idxmax();gap=float(f['perth']-f['lagos']);record={'family':family,'logical_qubits':int(width),'state_fidelity_perth':f['perth'],'state_fidelity_lagos':f['lagos'],'fidelity_gap_perth_minus_lagos':gap,'absolute_gap_best_minus_worst':abs(gap),'best_backend_state_fidelity':best,'best_fidelity':float(f.max())}
        for name,selected in [('proxy_with_readout',g.proxy_with_readout.idxmax()),('proxy_gate_only',g.proxy_gate_only.idxmax()),('always_perth','perth'),('always_lagos','lagos')]:
            loss=float(f.max()-f[selected]);record[name+'_selected']=selected;record[name+'_fidelity_loss']=loss;rules.append({'family':family,'logical_qubits':int(width),'rule':name,'selected_backend':selected,'best_backend_state_fidelity':best,'selected_state_fidelity':float(f[selected]),'best_fidelity':float(f.max()),'matches_best':bool(np.isclose(f[selected],f.max(),rtol=0,atol=1e-14)),'fidelity_loss':loss})
        for backend in ['perth','lagos']:
            for metric in ['proxy_gate_only','proxy_with_readout','TV_output_including_readout']:record[backend+'_'+metric]=float(g.loc[backend,metric])
        pairs.append(record)
    csv('aer36_selection_pairs',pd.DataFrame(pairs));rules=pd.DataFrame(rules);csv('aer36_selection_rules_long',rules);summary=[]
    for name,g in rules.groupby('rule'):
        summary.append({'rule':name,'pairs':len(g),'matches':int(g.matches_best.sum()),'match_rate':g.matches_best.mean(),'mean_fidelity_loss':g.fidelity_loss.mean(),'max_fidelity_loss':g.fidelity_loss.max(),'mean_selected_fidelity':g.selected_state_fidelity.mean(),'tie_tolerance':1e-14})
    csv('aer36_selection_summary',pd.DataFrame(summary))
    # Tail comparison directly from 4x(30 DRL + 1 heuristic) saved raw files.
    base=root/'results/rebuild_20261123_mqt_v3';metricnames=['score','mean_T','p95_T','p99_T','mean_F','mean_frel'];tail=[]
    for case in ['base','rate_r0.5','tasks_t600','interaction_overload']:
        path=base/'confirmation'/case/'SelectedBaseline_seed-1/per_workload.csv';track(path);reference=pd.read_csv(path,float_precision='round_trip')
        for algorithm in ['PPO','DQN','DDQN3']:
            frames=[]
            for seed in range(2000,2010):
                path=base/'confirmation'/case/f'{algorithm}_seed{seed}'/'per_workload.csv';track(path);f=pd.read_csv(path,float_precision='round_trip');assert f.workload_sha256.tolist()==reference.workload_sha256.tolist();frames.append(f)
            for metric in metricnames:
                x=np.stack([f[metric].to_numpy() for f in frames]);control=reference[metric].mean();mean=x.mean();delta=mean-control
                tail.append({'case':case,'algorithm':algorithm,'baseline':'SelectedBaseline','metric':metric,'unit':'simulated_seconds' if metric in ['mean_T','p95_T','p99_T'] else 'dimensionless','drl_mean':mean,'baseline_mean':control,'delta_drl_minus_baseline':delta,'relative_delta_percent':100*delta/control if metric not in ['score'] and control>0 else np.nan,'relative_delta_definition':'Not reported for score (signed composite, percent ambiguous)' if metric=='score' else '(DRL-baseline)/baseline*100; descriptive only','sd_training_seed':x.mean(1).std(ddof=1),'sd_workload_of_seed_mean':x.mean(0).std(ddof=1),'n_seeds_drl':10,'n_workloads':500,'n_rows_drl':5000,'n_rows_baseline':500,'aggregation':'Tails: percentile within each episode, then equal mean over workload and training seed','test_status':'No metric-specific test or statistical significance claim here'})
    csv('priority_tails_comparison_long',pd.DataFrame(tail));wide=[]
    for (case,algorithm),g in pd.DataFrame(tail).groupby(['case','algorithm']):
        r={'case':case,'algorithm':algorithm}
        for _,row in g.iterrows():
            for key in ['drl_mean','baseline_mean','delta_drl_minus_baseline','relative_delta_percent']:r[row['metric']+'_'+key]=row[key]
        wide.append(r)
    csv('priority_tails_comparison_wide',pd.DataFrame(wide))
    # 12 paired retraining contrasts: provenance per model pair and workload.
    contrast=[];perseed=[];fingerprints=[];provenance=[]
    for spec in specs:
        if spec['study'] not in ['estimate_noise','speed_retraining']:continue
        first=evaluations[spec['treatment'][0]];env=first['env'];algorithm=spec['algorithm'];matches=[s for s in specs if s['study']=='stress' and s['algorithm']==algorithm and s['control']=='retuned' and evaluations[s['treatment'][0]]['env']==env];assert len(matches)==1;control=matches[0];left=[];right=[];key='/'.join(str(spec[k]) for k in ['study','variant','algorithm']);cid=hashlib.sha256(key.encode()).hexdigest()[:16];condition_hash=digest(env)
        for left_id,right_id in zip(spec['treatment'],control['treatment']):
            le,re=evaluations[left_id],evaluations[right_id];lm,rm=le['model'],re['model'];assert le['env']==re['env'] and lm['seed']==rm['seed'];assert lm['config']['algos'][algorithm]==rm['config']['algos'][algorithm];assert lm['config']['train']==rm['config']['train'];lf,rf=getraw(left_id),getraw(right_id);assert lf.workload_sha256.tolist()==rf.workload_sha256.tolist() and lf.workload_seed.tolist()==rf.workload_seed.tolist();left.append(lf.score.to_numpy());right.append(rf.score.to_numpy());lpath,rpath=model(lm),model(rm);seqhash=digest(lf.workload_sha256.tolist());trainenv_left,trainenv_right=lm['config']['env'],rm['config']['env'];diff={k:{'retrained':trainenv_left.get(k),'frozen':trainenv_right.get(k)} for k in sorted(set(trainenv_left)|set(trainenv_right)) if trainenv_left.get(k)!=trainenv_right.get(k)}
            row={'contrast_id':cid,'case':spec['case'],'algorithm':algorithm,'study':spec['study'],'condition':spec['variant'],'training_seed':lm['seed'],'retrained_raw_id':left_id,'frozen_raw_id':right_id,'retrained_raw_sha256':sha(auxroot/'confirmation'/left_id/'per_workload.csv'),'frozen_raw_sha256':sha(auxroot/'confirmation'/right_id/'per_workload.csv'),'retrained_job':lpath,'frozen_job':rpath,'retrained_model_path':lm['model'],'frozen_model_path':rm['model'],'retrained_model_sha256':lm['sha256'],'frozen_model_sha256':rm['sha256'],'n_workloads':len(lf),'workload_seeds':lf.workload_seed.tolist(),'workload_fingerprint_sequence_sha256':seqhash,'evaluation_environment':env,'evaluation_environment_sha256':condition_hash,'observation_version':env['observation_version'],'environment_version_from_raw':lf.environment_version.unique().tolist() if 'environment_version' in lf else None,'environment_version_binding':{'aux_protocol_sha256':sha(auxroot/'AUX_PROTOCOL.json'),'base_protocol_version':readj(root/'results/rebuild_20261123_mqt_v3/PROTOCOL.json').get('version'),'implementation_files_sha256':{name:sha(root/name) for name in ['rebuild/factory.py','rebuild/research_environment.py','rebuild/variants.py','src/env.py']}},'retrained_model_project_path':str((auxroot/lm['model']).resolve().relative_to(root)),'frozen_model_project_path':str((root/'results/rebuild_20261123_mqt_v3'/rm['model']).resolve().relative_to(root)),'raw_schema_note':'Auxiliary raw has no environment_version column; linked AUX_LOCK and COMPLETE.lock bind evaluator/config','reward':{k:env[k] for k in ['reward_mode','beta','t_max','fail_penalty','max_resched','resched_delay']},'budget_retrained':lm['config']['train']['timesteps'],'budget_frozen':rm['config']['train']['timesteps'],'active_hyperparameters':lm['config']['algos'][algorithm],'train_configuration':lm['config']['train'],'training_environment_differences':diff,'training_origins':{'retrained':lm['origin'],'frozen':rm['origin']},'driver_caveat':'Retrained: VariantTrainer/ResearchEnv in auxiliary worker; frozen: primary CompactTrainer/CompactEnv. Same active HP and configured budget. Different training run/driver origin, not proof bit-identical random streams or optimizer history.','estimate_generation':'sigma>0: hash(i, circuit row index, original arrival) -> local RNG; exec_obs=exec_true*exp(sigma*Z-sigma^2/2); logF_obs=min(0,logF_true+sigma*Z), normalize f_rel. True runtime/reward unchanged. ResearchSim exposes same estimated view to agent and heuristic.' if spec['study']=='estimate_noise' else 'Uniform factor multiplies all D1CPS via node_mods.slow reciprocal; service times divide factor, arrivals/time_scale/quality unchanged; queue/actions may change.'}
            provenance.append(row);perseed.append({k:v for k,v in row.items() if not isinstance(v,(dict,list))}|{'environment_version':'AUX_LOCK.env + source hash; raw column absent','active_hyperparameters_json':json.dumps(row['active_hyperparameters'],sort_keys=True),'reward_json':json.dumps(row['reward'],sort_keys=True),'training_environment_differences_json':json.dumps(diff,sort_keys=True),'workload_seed_first':int(lf.workload_seed.iloc[0]),'workload_seed_last':int(lf.workload_seed.iloc[-1]),'retrained_seed_mean':lf.score.mean(),'frozen_seed_mean':rf.score.mean(),'delta_seed_mean':float((lf.score-rf.score).mean())})
            if len(left)==1:
                fingerprints.extend({'contrast_id':cid,'workload_seed':int(s),'workload_sha256':h,'applies_to_training_seeds':'2000..2009, both branches'} for s,h in zip(lf.workload_seed,lf.workload_sha256))
        assert len(left)==10;dx=np.stack(left)-np.stack(right);seed=int(hashlib.sha256(('inventory-descriptive-v1/'+key).encode()).hexdigest()[:8],16);rng=np.random.default_rng(seed);samples=[]
        for start in range(0,5000,25):
            si=rng.integers(10,size=(25,10));wi=rng.integers(500,size=(25,500));sr=np.stack([np.bincount(v,minlength=10) for v in si]);sw=np.stack([np.bincount(v,minlength=500) for v in wi]);samples.extend(((sr@dx)*sw).sum(1)/5000)
        lo,hi=np.quantile(samples,[.025,.975]);contrast.append({'contrast_id':cid,'study':spec['study'],'variant':spec['variant'],'algorithm':algorithm,'case':spec['case'],'retrained_mean':np.mean(left),'frozen_mean_same_condition':np.mean(right),'delta_retrained_minus_frozen':dx.mean(),'sd_paired_seed_means':dx.mean(1).std(ddof=1),'ci95_lo_unadjusted':lo,'ci95_hi_unadjusted':hi,'bootstrap_replicates':5000,'bootstrap_rng_seed':seed,'training_seeds':'2000..2009','workload_seeds':'90000..90499','n_seeds':10,'n_workloads':500,'observation_version':env['observation_version'],'reward_mode':env['reward_mode'],'evaluation_environment_sha256':condition_hash,'workload_fingerprint_sequence_sha256':provenance[-1]['workload_fingerprint_sequence_sha256'],'budget_each_branch':1000000,'same_active_hyperparameters':True,'same_configured_training_budget_and_cadence':True,'scope':'Post-hoc descriptive, no p/Holm or win label; training driver differs; see paired provenance','treatment_raw_ids':';'.join(spec['treatment']),'reference_raw_ids':';'.join(control['treatment'])})
    csv('retrained_vs_frozen_existing_raw',pd.DataFrame(contrast));csv('retrained_frozen_seed_provenance',pd.DataFrame(perseed));csv('retrained_frozen_workload_fingerprints',pd.DataFrame(fingerprints));dump(out/'RETRAINED_FROZEN_PROVENANCE.json',provenance)
    # Old cost blanks are not all zeros or evidence no auxiliary work existed.
    cost=pd.read_csv(tables/'cost_same_scope.csv').iloc[:,:5];status=[]
    for _,r in cost.iterrows():
        scope=r['Phạm vi'];oldstatus='Đã kiểm kê' if scope in ['Main','Tuning DRL','Main + tuning'] else ('Không áp dụng: thiết kế mở rộng của rebuild, không phải cùng thí nghiệm bộ cũ' if scope.startswith(('Mở rộng rút gọn','Expanded')) else 'Chưa kiểm kê đầy đủ cùng phạm vi bộ cũ; không suy là chưa từng thực hiện')
        status.append({'Phạm vi':scope,'Trạng thái số liệu bộ cũ':oldstatus,'Nguồn/giới hạn':'Official run_meta/validation_meta cho main+tuning. Bộ cũ có OOD/ablation/gamma/speed/Aer, tách khỏi tổng67,26M; không điền thiếu bằng0.'})
    cost=cost.merge(pd.DataFrame(status),on='Phạm vi',validate='one_to_one');csv('cost_same_scope',cost)
    # Metadata-only scan, DOCX read via XML strings and PDF text not changed.
    dump(out/'SOURCE_INPUTS.json',{'sources_sha256':inputs,'raw_read_only':True,'no_training_no_aer_no_inference':True,'delta_definition':'retrained minus frozen; same evaluated condition; post-hoc descriptive CI','gamma_reference':.9})
    print('Created supplementary tables:',out)
if __name__=='__main__':main()
