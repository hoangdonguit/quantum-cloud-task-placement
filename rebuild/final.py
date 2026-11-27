"""Validation-only baseline locks, gated confirmation and paired raw statistics.
No confirmation policy calls are possible without a complete input selection lock.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from algorithms.dqn import DQNAgent
from experiments.baseline_tuning import GreedyScoreTuned, holm
from experiments.evaluate import run_episode
from rebuild.factory import simulator as PlacementSim
from rebuild.io import atomic_json, sha
from src.heuristics import REGISTRY


def baseline_specifications(protocol):
    items=[{'name':name,'kind':'fixed'} for name in REGISTRY]
    for m in protocol['baseline_grid']['m']:
        for lam in protocol['baseline_grid']['lambda']:
            items.append({'name':f'GreedyScoreTuned_m{m}_l{lam}','kind':'tuned','m':m,'lambda':lam})
    return items


def policy(spec):
    return REGISTRY[spec['name']]() if spec['kind']=='fixed' else GreedyScoreTuned(spec['m'],spec['lambda'])


def validation_baselines(root, protocol, tasks, stop=lambda:False):
    """Select on validation once; keep paired raw rather than only winning means."""
    destination = root/'BASELINE_SELECTION.json'
    configs = {job['case']:job['config']['env'] for _,job in tasks}
    identity = hashlib.sha256(json.dumps({'configs':configs, 'grid':baseline_specifications(protocol),
                                         'protocol':sha(root/'PROTOCOL.json')}, sort_keys=True).encode()).hexdigest()
    if destination.exists():
        record = json.loads(destination.read_text())
        if record['identity'] != identity:
            raise RuntimeError('Validation baseline inputs changed')
        for selected in record['baselines'].values():
            if sha(root/selected['validation_raw']) != selected['validation_sha256']:
                raise RuntimeError('Validation baseline raw changed')
        return record['baselines']
    selections = {}
    directory = root/'baseline_validation'
    directory.mkdir(exist_ok=True)
    for case,config in configs.items():
        cache = directory/f'{case}.json'
        if cache.exists():
            cached = json.loads(cache.read_text())
            if cached['identity'] != identity or sha(root/cached['selection']['validation_raw']) != cached['selection']['validation_sha256']:
                raise RuntimeError('Cached baseline validation changed')
            selections[case] = cached['selection']
            continue
        sim = PlacementSim(config, 'val', root/'corpus')
        candidates, raw = [], []
        for spec in baseline_specifications(protocol):
            scores = []
            for seed in protocol['validation_workloads']:
                if stop():raise InterruptedError('Baseline selection paused; completed case caches retained')
                result = run_episode(sim, sim.make_workload(seed), policy=policy(spec), pol_seed=seed)
                scores.append(result['score'])
                raw.append({'candidate':spec['name'], 'workload_seed':seed, **result})
            candidates.append({'spec':spec, 'validation_score':float(np.mean(scores))})
        selected = max(range(len(candidates)), key=lambda i:candidates[i]['validation_score'])
        csv = directory/f'{case}.csv'
        temporary = csv.with_suffix('.csv.tmp')
        pd.DataFrame(raw).to_csv(temporary,index=False,lineterminator='\n')
        os.replace(temporary,csv)
        selections[case] = {'selected':candidates[selected]['spec'], 'candidates':candidates,
                            'validation_only':True, 'validation_raw':str(csv.relative_to(root)),
                            'validation_sha256':sha(csv)}
        atomic_json(cache, {'identity':identity,'selection':selections[case]})
    atomic_json(destination, {'identity':identity,'baselines':selections,'protocol_sha256':sha(root/'PROTOCOL.json')})
    return selections


def baseline_lock(root, protocol, tasks, stop=lambda:False):
    auxiliary = None
    if protocol.get('required_external_gate'):
        gate = root/'EXTERNAL_LOCK.json'
        if not gate.exists():
            raise RuntimeError('External MQT model/baseline choices must be sealed before opening any final scores')
        for name,digest in json.loads(gate.read_text())['files'].items():
            if sha(root/name) != digest:raise RuntimeError('External confirmation input changed')
    if protocol.get('required_auxiliary_gate'):
        gate = root/'AUXILIARY_LOCK.json'
        if not gate.exists():
            raise RuntimeError('Auxiliary selections must be locked before any final evaluation')
        auxiliary = json.loads(gate.read_text())
        for name,digest in auxiliary['files'].items():
            if sha(root/name) != digest:
                raise RuntimeError('Auxiliary lock input changed')
    for path,job in tasks:
        status=json.loads((path.parent/'STATUS.json').read_text())
        if status['status']!='completed' or status.get('identity')!=job['identity'] or status.get('steps')!=job['config']['train']['timesteps']:
            raise RuntimeError('All main training must complete before locking final confirmation')
    selections=validation_baselines(root, protocol, tasks, stop);models={}
    for path,job in tasks:
        pointer=json.loads((path.parent/'checkpoints/LATEST.json').read_text())
        if pointer['identity'] != job['identity'] or pointer['step'] != job['config']['train']['timesteps']:
            raise RuntimeError('Main checkpoint/job progress mismatch')
        file=path.parent/'checkpoints'/pointer['directory']/('model.zip' if job['algorithm']=='PPO' else 'model.pt')
        if sha(file)!=pointer['files'][file.name]:raise RuntimeError('Model generation hash changed')
        models[job['id']]={'job':str(path.relative_to(root)),'job_sha256':sha(path),'model':str(file.relative_to(root)),'sha256':sha(file),'identity':job['identity']}
    record={'protocol_sha256':sha(root/'PROTOCOL.json'),'model_selection_sha256':sha(root/'MODEL_SELECTION.json'),
            'models':models,'baselines':selections,'source_fingerprint':protocol['execution_fingerprint'],
            'families':protocol['families'],'confirmation_workloads':protocol['confirmation_workloads'],'sealed':True,
            'auxiliary_lock_sha256':sha(root/'AUXILIARY_LOCK.json') if auxiliary else None}
    record['external_lock_sha256'] = sha(root/'EXTERNAL_LOCK.json') if protocol.get('required_external_gate') else None
    if (root/'FINAL_LOCK.json').exists():
        if json.loads((root/'FINAL_LOCK.json').read_text())!=record:raise RuntimeError('Cannot replace a prior final selection')
    else:
        atomic_json(root/'FINAL_LOCK.json',record)
        (root/'FINAL_LOCK.sha256').write_text(sha(root/'FINAL_LOCK.json')+'\n')
    return record


def load_lock(root,protocol):
    record=json.loads((root/'FINAL_LOCK.json').read_text())
    if sha(root/'FINAL_LOCK.json')!=(root/'FINAL_LOCK.sha256').read_text().strip():raise RuntimeError('Final lock changed')
    if record['protocol_sha256']!=sha(root/'PROTOCOL.json') or record['model_selection_sha256']!=sha(root/'MODEL_SELECTION.json'):raise RuntimeError('Final inputs changed')
    if record.get('auxiliary_lock_sha256'):
        if sha(root/'AUXILIARY_LOCK.json') != record['auxiliary_lock_sha256']:
            raise RuntimeError('Auxiliary lock changed after final selection')
        for name,digest in json.loads((root/'AUXILIARY_LOCK.json').read_text())['files'].items():
            if sha(root/name) != digest:raise RuntimeError('Locked auxiliary input changed')
    if record.get('external_lock_sha256'):
        if sha(root/'EXTERNAL_LOCK.json') != record['external_lock_sha256']:
            raise RuntimeError('External confirmation lock changed')
        for name,digest in json.loads((root/'EXTERNAL_LOCK.json').read_text())['files'].items():
            if sha(root/name) != digest:raise RuntimeError('Locked external input changed')
    for model in record['models'].values():
        if sha(root/model['model'])!=model['sha256']:raise RuntimeError('Locked model changed')
        if model.get('job_sha256') and sha(root/model['job'])!=model['job_sha256']:
            raise RuntimeError('Locked evaluation config changed')
    for selected in record['baselines'].values():
        if selected.get('validation_raw') and sha(root/selected['validation_raw'])!=selected['validation_sha256']:
            raise RuntimeError('Locked baseline validation evidence changed')
    return record


def infer(root,protocol,stop=lambda:False):
    lock=load_lock(root,protocol)
    for case,baseline in lock['baselines'].items():
        first=next(model for model in lock['models'].values() if json.loads((root/model['job']).read_text())['case']==case)
        job=json.loads((root/first['job']).read_text())
        specs=[{'name':name,'kind':'fixed'} for name in REGISTRY]+[dict(baseline['selected'],name=baseline['selected']['name'])]
        requested=[(spec['name'] if index<len(REGISTRY) else 'SelectedBaseline',-1,spec,None) for index,spec in enumerate(specs)]
        for model in lock['models'].values():
            model_job=json.loads((root/model['job']).read_text())
            if model_job['case']==case:requested.append((model_job['algorithm'],model_job['seed'],None,model))
        for name,seed,spec,model in requested:
            if stop():return
            out=root/'confirmation'/case/f'{name}_seed{seed}';out.mkdir(parents=True,exist_ok=True)
            csv=out/'per_workload.csv';complete=out/'COMPLETE.json';lock_hash=sha(root/'FINAL_LOCK.json')
            if complete.exists():
                meta=json.loads(complete.read_text());assert meta['selection_lock']==lock_hash and sha(csv)==meta['sha256'];continue
            rows=pd.read_csv(csv).to_dict('records') if csv.exists() else []
            assert [row['workload_seed'] for row in rows]==protocol['confirmation_workloads'][:len(rows)]
            sim=PlacementSim(job['config']['env'],'confirmation',root/'corpus',True)
            if model:
                if name=='PPO':
                    from sb3_contrib import MaskablePPO
                    actor=MaskablePPO.load(root/model['model'],device='cpu')
                    action=lambda observation,mask:int(actor.predict(observation,action_masks=mask,deterministic=True)[0])
                else:action=DQNAgent.load(root/model['model']).predict
            for workload_seed in protocol['confirmation_workloads'][len(rows):]:
                if stop():break
                indices,arrivals=sim.make_workload(workload_seed)
                metrics=run_episode(sim,(indices,arrivals),act_fn=action if model else None,policy=None if model else policy(spec),pol_seed=workload_seed)
                rows.append({'case':case,'policy':name,'train_seed':seed,'workload_seed':workload_seed,
                             'environment_version':protocol['version'],'selection_lock':lock_hash,
                             'workload_sha256':hashlib.sha256(indices.tobytes()+arrivals.tobytes()).hexdigest(),**metrics})
                if len(rows)%20==0 or len(rows)==len(protocol['confirmation_workloads']) or stop():
                    temporary=out/'per_workload.csv.tmp';pd.DataFrame(rows).to_csv(temporary,index=False,lineterminator='\n');os.replace(temporary,csv)
            # Flush even if stopped between batch boundaries.
            if rows:
                temporary=out/'per_workload.csv.tmp';pd.DataFrame(rows).to_csv(temporary,index=False,lineterminator='\n');os.replace(temporary,csv)
            if len(rows)==len(protocol['confirmation_workloads']):
                frame=pd.DataFrame(rows);assert not frame.duplicated(['train_seed','workload_seed']).any();assert np.isfinite(frame.select_dtypes('number').values).all()
                atomic_json(complete,{'rows':len(rows),'selection_lock':lock_hash,'sha256':sha(csv),'scope':'Actual saved-model or heuristic inference on locked confirmation corpus'})
            print('CONFIRM',case,name,seed,len(rows),flush=True)


def crossed_ci(delta,replicates,seed):
    rng=np.random.default_rng(seed);n,w=delta.shape;samples=[]
    for begin in range(0,replicates,25):
        size=min(25,replicates-begin)
        si=rng.integers(n,size=(size,n));wi=rng.integers(w,size=(size,w))
        samples.extend(delta[si[:,:,None],wi[:,None,:]].mean((1,2)))
    return list(map(float,np.quantile(samples,[.025,.975])))


def summarize(root,protocol,out):
    lock=load_lock(root,protocol);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rows=[];inputs={}
    for case in protocol['cases']:
        expected=[(name,-1) for name in list(REGISTRY)+['SelectedBaseline']]+[(name,seed) for name in ['PPO','DQN','DDQN3'] for seed in protocol['main_seeds']]
        for name,seed in expected:
            directory=root/'confirmation'/case/f'{name}_seed{seed}';csv=directory/'per_workload.csv';meta=json.loads((directory/'COMPLETE.json').read_text())
            assert sha(csv)==meta['sha256'] and meta['selection_lock']==sha(root/'FINAL_LOCK.json')
            frame=pd.read_csv(csv);assert len(frame)==len(protocol['confirmation_workloads']);rows.extend(frame.to_dict('records'));inputs[str(csv.relative_to(root))]=sha(csv)
    raw=pd.DataFrame(rows);assert not raw.duplicated(['case','policy','train_seed','workload_seed']).any()
    # Each policy/seed within a case must have the identical workload fingerprint sequence.
    for case,frame in raw.groupby('case'):
        assert frame.groupby('workload_seed').workload_sha256.nunique().eq(1).all()
    raw.groupby(['case','policy']).score.mean().unstack().to_csv(out/'matrix_with_selected_baseline.csv',float_format='%.17g')
    matrix=raw[raw.policy.isin(list(REGISTRY)+['PPO','DQN','DDQN3'])].groupby(['case','policy']).score.mean().unstack()
    assert matrix.shape==(21,15)
    matrix['winner_by_mean']=matrix.apply(lambda row:';'.join(row.index[row==row.max()]),axis=1);matrix.to_csv(out/'matrix_21x15.csv',float_format='%.17g')
    metric_rows=[]
    for (case,name),frame in raw.groupby(['case','policy']):
        for metric in ['score','mean_T','mean_wait','mean_exec','mean_F','mean_frel']:
            seed_means=frame.groupby('train_seed')[metric].mean();workload_means=frame.groupby('workload_seed')[metric].mean()
            metric_rows.append({'case':case,'policy':name,'metric':metric,'mean':float(frame[metric].mean()),'sd_training_seed':float(seed_means.std(ddof=1)) if len(seed_means)>1 else None,'sd_workload_of_seed_mean':float(workload_means.std(ddof=1)),'n_training_seeds':len(seed_means),'n_workloads':len(workload_means),'raw_rows':len(frame)})
    pd.DataFrame(metric_rows).to_csv(out/'metrics_mean_sd.csv',index=False,float_format='%.17g')
    comparisons=[]
    for case,frame in raw.groupby('case'):
        for algorithm in ['PPO','DQN','DDQN3']:
            values=frame[frame.policy==algorithm].pivot(index='train_seed',columns='workload_seed',values='score').sort_index().sort_index(axis=1)
            assert values.shape==(10,len(protocol['confirmation_workloads']))
            for baseline in ['SelectedBaseline','FastestNode','LeastQueue','BestFidelity']:
                control=frame[frame.policy==baseline].set_index('workload_seed').score.reindex(values.columns).to_numpy()
                delta=values.to_numpy()-control;seed_means=delta.mean(axis=1);sd=float(seed_means.std(ddof=1));mean=float(delta.mean())
                p=float(stats.ttest_1samp(seed_means,0).pvalue) if sd>0 else (1. if mean==0 else 0.)
                seed=int(hashlib.sha256(f'{case}/{algorithm}/{baseline}/40991'.encode()).hexdigest()[:8],16)
                low,high=crossed_ci(delta,protocol['bootstrap_replicates'],seed)
                comparisons.append({'case':case,'algorithm':algorithm,'baseline':baseline,'mean_score':float(values.values.mean()),'baseline_score':float(control.mean()),'delta':mean,'seed_sd_delta':sd,'effect_dz':mean/sd if sd>0 else None,'ci_lo':low,'ci_hi':high,'p_seed_conditional':p,'practical_delta':protocol['practical_delta'],'crosses_practical_threshold':mean>=protocol['practical_delta'],'family':'main63' if baseline=='SelectedBaseline' else 'original189'})
    comparison=pd.DataFrame(comparisons)
    for family,indices in comparison.groupby('family').groups.items():comparison.loc[indices,'p_holm']=holm(comparison.loc[indices,'p_seed_conditional'].values)
    comparison['label']=np.where(comparison.p_holm<.05,np.where(comparison.delta>0,'higher','lower'),'not_rejected')
    comparison.to_csv(out/'comparison.csv',index=False,float_format='%.17g')
    atomic_json(out/'INPUT_MANIFEST.json',{'raw_files':inputs,'selection_lock':sha(root/'FINAL_LOCK.json'),'protocol':sha(root/'PROTOCOL.json'),'statistics':'paired seed t-test conditional on fixed workloads; crossed seed/workload bootstrap CI unadjusted; separate Holm63 and Holm189'})
    atomic_json(out/'COMPLETE.json',{'cases':21,'policies':15,'main_comparisons':63,'original_comparisons':189,'report_updated':False,'auxiliary_studies_complete':False})
