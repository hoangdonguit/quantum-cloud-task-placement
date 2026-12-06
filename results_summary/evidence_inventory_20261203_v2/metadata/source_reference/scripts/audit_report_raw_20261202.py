"""Independent raw-to-summary audit and conservative degenerate-test correction.

Never changes original raw, locks, training code or historical summaries. For a
nonzero constant seed contrast the seed t-test is undefined, not p=0. Reserve its
predefined Holm slot using p_for_holm=1 and label it not_testable explicitly.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import collections
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy import stats
import torch
from rebuild.io import sha,atomic_json
from rebuild.factory import simulator

OUT=ROOT/'results_summary/report_review_20261202'
SOURCE=ROOT/'results_summary/rebuild_20261123_mqt_v3'
AUDIT={'scope':'Independent raw aggregation/statistics/fingerprint regeneration; metadata/weight-shape checks are not full model replay',
       'input_hashes':{},'selection_checks':[],'raw_checks':{},'statistic_differences':[],'corrections':[]}


def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def mean(x):return float(np.asarray(x).mean())
def stable_sd(x):
    x=np.asarray(x,dtype=float)
    return 0. if np.ptp(x)==0 else float(x.std(ddof=1))

def holm(values):
    x=np.asarray(values);order=np.argsort(x,kind='stable');out=np.empty_like(x)
    out[order]=np.minimum(1.,np.maximum.accumulate(x[order]*np.arange(len(x),0,-1)))
    return out


def crossed(delta,replicates,seed):
    # Same preregistered resampling stream, independent weighted-mean computation.
    x=np.asarray(delta);n,w=x.shape;rng=np.random.default_rng(seed);samples=[]
    for begin in range(0,replicates,25):
        count=min(25,replicates-begin)
        si=rng.integers(n,size=(count,n));wi=rng.integers(w,size=(count,w))
        sr=np.stack([np.bincount(row,minlength=n) for row in si])
        sw=np.stack([np.bincount(row,minlength=w) for row in wi])
        samples.extend(np.sum((sr@x)*sw,axis=1)/(n*w))
    return np.quantile(samples,[.025,.975])


def contrast(values,controls,reps,seed):
    delta=np.asarray(values)-np.asarray(controls);m=delta.mean(axis=1);average=mean(delta);sd=stable_sd(m)
    tolerance=32*np.finfo(float).eps*max(1.,float(np.max(np.abs(m))))
    flat=bool(np.ptp(m)<=tolerance)
    status='regular'
    if flat:
        status='degenerate_equal' if abs(average)<=tolerance else 'degenerate_nonzero'
        p=np.nan;used=1.;t=np.nan;sd=0.
    else:
        t=mean(m)/(sd/math.sqrt(len(m)));p=float(2*stats.t.sf(abs(t),len(m)-1));used=p
    low,high=crossed(delta,reps,seed)
    return {'mean_score':mean(values),'baseline_score':mean(controls),'delta':average,'seed_sd_delta':sd,
            'effect_dz':average/sd if sd else np.nan,'ci_lo':float(low),'ci_hi':float(high),
            'p_seed_conditional':p,'p_for_holm':used,'test_status':status,'t_statistic':t,
            'practical_positive':average>=.005,'practical_negative':average<=-.005,'abs_delta_below_005':abs(average)<.005}


def read_raw(path,workloads):
    frame=pd.read_csv(path,float_precision='round_trip');meta=json.loads(path.with_name('COMPLETE.json').read_text())
    assert sha(path)==meta['sha256'];assert frame.workload_seed.tolist()==workloads
    assert not frame.workload_seed.duplicated().any();assert np.isfinite(frame.select_dtypes('number').to_numpy()).all()
    AUDIT['input_hashes'][str(path.relative_to(ROOT))]=sha(path)
    return frame


def finish(frame,family_column):
    for family,indices in frame.groupby(family_column).groups.items():frame.loc[indices,'p_holm']=holm(frame.loc[indices,'p_for_holm'].values)
    frame['label']=np.where(frame.test_status!='regular','not_testable',np.where(frame.p_holm<.05,np.where(frame.delta>0,'higher','lower'),'not_rejected'))
    return frame


def compare_old(new,old,keys,label):
    merged=new.merge(old,on=keys,suffixes=('_audit','_original'),validate='one_to_one')
    assert len(merged)==len(old)
    columns=['mean_score','baseline_score','delta','seed_sd_delta','ci_lo','ci_hi']
    errors={}
    for key in columns:
        if key+'_original' in merged:
            error=float(np.max(np.abs(merged[key+'_audit']-merged[key+'_original'])))
            errors[key]=error;assert error<2e-12,(label,key,error)
    regular=merged.test_status=='regular'
    for key in ['p_seed_conditional']:
        errors[key]=float(np.max(np.abs(merged.loc[regular,key+'_audit']-merged.loc[regular,key+'_original'])))
        assert errors[key]<1e-12
    AUDIT['statistic_differences'].append({'panel':label,'max_absolute_errors':errors,'regular_rows':int(regular.sum()),'degenerate_rows':int((~regular).sum())})
    for row in merged[~regular].to_dict('records'):
        AUDIT['corrections'].append({'panel':label,**{k:row[k] for k in keys},'old_p':row.get('p_seed_conditional_original'),'old_label':row.get('label_original'),
                                    'test_status':row['test_status'],'new_label':'not_testable','delta':row['delta_audit']})


def validate_baselines(root,lock,workloads):
    for case,selected in lock['baselines'].items():
        path=root/selected['validation_raw'];raw=pd.read_csv(path,float_precision='round_trip')
        assert sha(path)==selected['validation_sha256']
        scores=[]
        for candidate in selected['candidates']:
            rows=raw[raw.candidate==candidate['spec']['name']]
            assert rows.workload_seed.tolist()==workloads and len(rows)==100
            value=float(rows.score.mean());assert abs(value-candidate['validation_score'])<1e-12;scores.append(value)
        best=max(range(len(scores)),key=lambda i:scores[i]);assert selected['selected']==selected['candidates'][best]['spec']
    AUDIT['selection_checks'].append({'root':root.name,'baselines':len(lock['baselines']),'candidates_each':68,'workloads_each':100,'argmax_validation_recomputed':True})


def panel(label,root):
    p=json.loads((root/'PROTOCOL.json').read_text());lock=json.loads((root/'FINAL_LOCK.json').read_text())
    validate_baselines(root,lock,p['validation_workloads'])
    records={};shapes=[];seen_jobs=set()
    if label=='primary':
        for key,item in lock['models'].items():
            path=root/item['job'];job=json.loads(path.read_text());status=json.loads(path.with_name('STATUS.json').read_text())
            assert sha(path)==item['job_sha256'] and sha(root/item['model'])==item['sha256']
            assert status['status']=='completed' and status['identity']==job['identity']
            assert status['steps']==job['config']['train']['timesteps'];assert job['config']['env']['observation_version']=='compact58-v1'
            identity=(job['case'],job['algorithm'],job['seed']);assert identity not in seen_jobs;seen_jobs.add(identity);records[identity]=job
            expected=8+10*len(job['config']['env']['node_names'])
            if job['algorithm']=='PPO':
                with zipfile.ZipFile(root/item['model']) as archive:state=torch.load(io.BytesIO(archive.read('policy.pth')),map_location='cpu',weights_only=True)
                actual=state['mlp_extractor.policy_net.0.weight'].shape[1]
            else:actual=torch.load(root/item['model'],map_location='cpu',weights_only=False)['obs_dim']
            assert actual==expected
            shapes.append({'case':job['case'],'algorithm':job['algorithm'],'seed':job['seed'],'input_dim':int(actual)})
        assert len(seen_jobs)==630
        pd.DataFrame(shapes).to_csv(OUT/'CHECKPOINT_DIMENSIONS.csv',index=False)
    else:
        for key,item in lock['models'].items():
            job=json.loads((root/item['job']).read_text());records[job['case'],job['algorithm'],job['seed']]=job
    if label=='external':
        primary_lock=json.loads((ROOT/'results/rebuild_20261123_mqt_v3/FINAL_LOCK.json').read_text())
        assert all(item['sha256']==primary_lock['models'][key]['sha256'] for key,item in lock['models'].items())
        assert all(selection['frozen']==primary_lock['baselines'][case]['selected'] for case,selection in lock['baselines'].items())
        manifest=json.loads((root/'corpus/MANIFEST.json').read_text())
        assert not set(map(tuple,manifest['groups']['val'])) & set(map(tuple,manifest['groups']['confirmation']))
        for name,digest_value in manifest['files'].items():assert sha(root/'corpus'/name)==digest_value
        AUDIT['selection_checks'].append({'external_model_files_match_primary':630,'frozen_baseline_matches_primary':21,'external_group_overlap':0,'circuit_counts':manifest['counts']})
    comparisons=[];metric_rows=[];matrices=[];frozen_rows=[];fingerprints=0
    for case in p['cases']:
        frames={};cfg=records[case,'PPO',2000]['config']['env']
        sim=simulator(cfg,'confirmation',root/'corpus',True)
        generated=[]
        for seed in p['confirmation_workloads']:
            indices,arrivals=sim.make_workload(seed);generated.append(hashlib.sha256(indices.tobytes()+arrivals.tobytes()).hexdigest())
        policies=list(lock['baselines'][case]['candidates'][i]['spec']['name'] for i in range(12))+['SelectedBaseline']
        for policy in policies:
            f=read_raw(root/'confirmation'/case/f'{policy}_seed-1'/'per_workload.csv',p['confirmation_workloads'])
            assert f.workload_sha256.tolist()==generated;frames[policy]=[f];fingerprints+=len(f)
        for algorithm in ['PPO','DQN','DDQN3']:
            frames[algorithm]=[]
            for seed in p['main_seeds']:
                f=read_raw(root/'confirmation'/case/f'{algorithm}_seed{seed}'/'per_workload.csv',p['confirmation_workloads'])
                assert f.workload_sha256.tolist()==generated
                if 'case' in f:assert f.case.eq(case).all() and f.policy.eq(algorithm).all() and f.train_seed.eq(seed).all()
                frames[algorithm].append(f);fingerprints+=len(f)
            values=np.stack([f.score.to_numpy() for f in frames[algorithm]])
            for baseline in ['SelectedBaseline','FastestNode','LeastQueue','BestFidelity']:
                control=frames[baseline][0].score.to_numpy()[None,:]
                seed=int(hashlib.sha256(f'{case}/{algorithm}/{baseline}/40991'.encode()).hexdigest()[:8],16)
                data=contrast(values,control,p['bootstrap_replicates'],seed)
                family=('main63' if baseline=='SelectedBaseline' else 'original189') if label=='primary' else ('external_retuned63' if baseline=='SelectedBaseline' else 'external_original189')
                comparisons.append({'case':case,'algorithm':algorithm,'baseline':baseline,'family':family,**data})
        for policy,group in frames.items():
            matrices.append({'case':case,'policy':policy,'score':mean([f.score.to_numpy() for f in group])})
            for metric in ['score','mean_T','mean_wait','mean_exec','mean_F','mean_frel']:
                values=np.stack([f[metric].to_numpy() for f in group]);seed_means=values.mean(axis=1);work_means=values.mean(axis=0)
                metric_rows.append({'case':case,'policy':policy,'metric':metric,'mean':mean(values),
                    'sd_training_seed':stable_sd(seed_means) if len(group)>1 else np.nan,
                    'sd_workload_of_seed_mean':stable_sd(work_means),'n_training_seeds':len(group),'n_workloads':values.shape[1],'raw_rows':values.size})
        if label=='external':
            f=read_raw(root/'confirmation'/case/'FrozenBaseline_seed-1'/'per_workload.csv',p['confirmation_workloads']);assert f.workload_sha256.tolist()==generated
            for algorithm in ['PPO','DQN','DDQN3']:
                values=np.stack([x.score.to_numpy() for x in frames[algorithm]])
                seed=int(hashlib.sha256(f'{case}/{algorithm}'.encode()).hexdigest()[:8],16)
                frozen_rows.append({'case':case,'algorithm':algorithm,'baseline':'FrozenBaseline','family':'external_frozen63',**contrast(values,f.score.to_numpy()[None,:],p['bootstrap_replicates'],seed)})
        print(label,case,'raw/fingerprint/statistics done',flush=True)
    result=finish(pd.DataFrame(comparisons),'family');old=pd.read_csv(SOURCE/label/'comparison.csv')
    compare_old(result,old,['case','algorithm','baseline','family'],label)
    dest=OUT/'recomputed'/label;dest.mkdir(parents=True,exist_ok=True)
    result.to_csv(dest/'comparison.csv',index=False,float_format='%.17g',lineterminator='\n')
    metric=pd.DataFrame(metric_rows);metric.to_csv(dest/'metrics_mean_sd.csv',index=False,float_format='%.17g')
    old_metric=pd.read_csv(SOURCE/label/'metrics_mean_sd.csv');merged=metric.merge(old_metric,on=['case','policy','metric'],suffixes=('_a','_b'),validate='one_to_one')
    for name in ['mean','sd_training_seed','sd_workload_of_seed_mean']:
        assert (merged[name+'_a']-merged[name+'_b']).abs().dropna().max()<2e-12
    matrix=pd.DataFrame(matrices).pivot(index='case',columns='policy',values='score');matrix.to_csv(dest/'matrix_with_selected_baseline.csv',float_format='%.17g')
    fixed=matrix.drop(columns='SelectedBaseline');fixed['winner_by_mean']=fixed.apply(lambda row:';'.join(row.index[row==row.max()]),axis=1);fixed.to_csv(dest/'matrix_21x15.csv',float_format='%.17g')
    if frozen_rows:
        resultf=finish(pd.DataFrame(frozen_rows),'family');compare_old(resultf,pd.read_csv(SOURCE/label/'comparison_frozen_external63.csv'),['case','algorithm','baseline'],'external_frozen')
        resultf.to_csv(dest/'comparison_frozen_external63.csv',index=False,float_format='%.17g')
    AUDIT['raw_checks'][label]={'expected_case_algorithm_seed':630,'workloads_per_model':500,'records_checked':fingerprints,
                              'workload_hashes_regenerated_from_generator':True,'checkpoint_input_shapes_checked':630 if label=='primary' else 'agentfilesfrozeninexternallock;primaryshapeaudit'}


def auxiliary():
    root=ROOT/'results/rebuild_20261123_mqt_aux_v3';base=ROOT/'results/rebuild_20261123_mqt_v3'
    protocol=json.loads((root/'AUX_PROTOCOL.json').read_text());original=json.loads((base/'PROTOCOL.json').read_text());lock=json.loads((root/'AUX_LOCK.json').read_text());cache={};generated={};rows=[];mapping=[]
    def read(identity):
        if identity not in cache:
            frame=read_raw(root/'confirmation'/identity/'per_workload.csv',protocol['confirmation_workloads'])
            env=lock['evaluations'][identity]['env'];key=digest(env)
            if key not in generated:
                sim=simulator(env,'confirmation',base/'corpus',True);values=[]
                for seed in protocol['confirmation_workloads']:
                    ix,a=sim.make_workload(seed);values.append(hashlib.sha256(ix.tobytes()+a.tobytes()).hexdigest())
                generated[key]=values
            assert frame.workload_sha256.tolist()==generated[key];cache[identity]=frame
        return cache[identity]
    for spec in lock['comparisons']:
        treat=[read(x) for x in spec['treatment']];ref=[read(x) for x in spec['reference']]
        assert all(f.workload_sha256.tolist()==treat[0].workload_sha256.tolist() for f in treat+ref)
        values=np.stack([x.score.to_numpy() for x in treat]);control=np.stack([x.score.to_numpy() for x in ref]);assert (values-control).shape==(10,500)
        row={k:v for k,v in spec.items() if k not in ['treatment','reference']}
        computed=contrast(values,control,original['bootstrap_replicates'],int(digest(spec)[:8],16))
        row.update(computed);row['control_score']=row.pop('baseline_score');rows.append(row)
        models=[lock['evaluations'][x]['model'] for x in spec['treatment']]
        assert [m['seed'] for m in models]==protocol['seeds']
        references=[lock['evaluations'][x]['model'] for x in spec['reference']]
        if references and all(m is not None for m in references):assert [m['seed'] for m in references]==[m['seed'] for m in models]
        mapping.append({**{k:v for k,v in spec.items() if k not in ['treatment','reference']},
                        'treatment_origin':sorted({m['origin'] for m in models}),
                        'training_seeds':[m['seed'] for m in models],'workloads':500,
                        'training_budget':[m['config']['train']['timesteps'] for m in models],
                        'reference_models':[{k:m[k] for k in ['origin','algorithm','seed']} for m in references if m],
                        'reference_is_heuristic':all(m is None for m in references),
                        'definition':'delta=treatment_score-reference_score;higher does not mean feature/component useful unless direction interpreted',
                        'env':lock['evaluations'][spec['treatment'][0]]['env']})
    result=finish(pd.DataFrame(rows),'study');old=pd.read_csv(SOURCE/'auxiliary/comparison.csv')
    # Same values, alternative column naming for common audit routine.
    compare_old(result.rename(columns={'control_score':'baseline_score'}),old.rename(columns={'control_score':'baseline_score'}),['algorithm','case','control','study','variant'],'auxiliary')
    dest=OUT/'recomputed/auxiliary';dest.mkdir(parents=True,exist_ok=True);result.to_csv(dest/'comparison.csv',index=False,float_format='%.17g')
    atomic_json(OUT/'AUXILIARY_CONTRAST_MAP.json',mapping)
    AUDIT['raw_checks']['auxiliary']={'comparisons':195,'raw_evaluations':len(cache),'all_fingerprints_regenerated':True,'distinct_envs':len(generated),'all_comparisons_paired_shape':[10,500]}


def selection():
    root=ROOT/'results/rebuild_20261123_mqt_v3';protocol=json.loads((root/'PROTOCOL.json').read_text());selected=json.loads((root/'MODEL_SELECTION.json').read_text())
    for algorithm,grid in protocol['candidate_grids'].items():
        scores=[]
        for candidate,hp in enumerate(grid):
            values=[]
            for case in protocol['pilot_cases']:
                for seed in protocol['tuning_seeds']:
                    path=root/'jobs/tune'/case/f'{algorithm}_c{candidate}_s{seed}'/'STATUS.json';status=json.loads(path.read_text());assert status['status']=='completed'
                    val_path=path.parent/'validation/steps_001000000.csv';val=pd.read_csv(val_path,float_precision='round_trip')
                    assert val.workload_seed.tolist()==protocol['validation_workloads']
                    assert abs(float(val.score.mean())-status['val_score'])<1e-12
                    AUDIT['input_hashes'][str(val_path.relative_to(ROOT))]=sha(val_path)
                    values.append(float(val.score.mean()))
            scores.append(mean(values))
        assert np.allclose(scores,selected['means'][algorithm],rtol=0,atol=1e-12)
        assert grid[int(np.argmax(scores))]==selected['selected'][algorithm]
    pilot=[]
    for case in protocol['pilot_cases']:
        for algorithm in protocol['config']['algos']:
            for seed in protocol['pilot_seeds']:
                path=root/'jobs/pilot'/case/f'{algorithm}_c0_s{seed}'/'curve.csv';curve=pd.read_csv(path)
                for budget in protocol['budget_milestones']:
                    val_path=path.parent/'validation'/f'steps_{budget:09d}.csv';val=pd.read_csv(val_path,float_precision='round_trip');assert val.workload_seed.tolist()==protocol['validation_workloads']
                    score=float(val.score.mean());assert abs(score-float(curve[curve.steps==budget].val_score.iloc[0]))<1e-12
                    AUDIT['input_hashes'][str(val_path.relative_to(ROOT))]=sha(val_path)
                    pilot.append({'case':case,'algorithm':algorithm,'seed':seed,'budget':budget,'score':score})
    means=pd.DataFrame(pilot).groupby(['algorithm','case','budget']).score.mean();budget=None
    for value in protocol['budget_milestones']:
        if all(max(means.loc[a,c,b] for b in protocol['budget_milestones'] if b>=value)-means.loc[a,c,value]<=protocol['practical_delta'] for a in protocol['config']['algos'] for c in protocol['pilot_cases']):budget=value;break
    assert budget==selected['budget']==1000000
    AUDIT['selection_checks'].append({'budget_recomputed_from_pilot_curves':budget,'hyperparameter_validation_jobs':324,'selection_matches':True,
        'chronology':'Raw COMPLETE binds immutable lock;source gates validated;filesystemmtime alone not treated as independent immutable chronology proof',
        'historical_exposure':'Historical test was inspected before rebuild;newworkloadseeds are not new independenttest'})


def main():
    os.nice(5);torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    selection();panel('primary',ROOT/'results/rebuild_20261123_mqt_v3');panel('external',ROOT/'results/rebuild_20261123_external_mqt_v2');auxiliary()
    AUDIT['script_sha256']=sha(Path(__file__));AUDIT['correction_policy']='Degenerate seed contrast:undefined t-test,p_for_Holm=1 conservatively preserves all originally planned family slots;explicit not_testable label. Raw/legacyoutputs untouched.'
    atomic_json(OUT/'RAW_AUDIT.json',AUDIT)
    for label in ['primary','external']:
        d=pd.read_csv(OUT/'recomputed'/label/'comparison.csv');print(label,d.groupby(['family','label']).size().to_dict())


if __name__=='__main__':main()
