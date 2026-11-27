"""Validation selection and sealed auxiliary evaluation, separate Holm families.

No training or hyperparameter selection occurs here. OOD baselines frozen from
base and retuned on condition validation are explicitly different controls.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from algorithms.dqn import DQNAgent
from experiments.baseline_tuning import holm
from experiments.evaluate import run_episode
from rebuild.factory import simulator
from rebuild.final import baseline_specifications, crossed_ci, load_lock, policy, validation_baselines
from rebuild.io import atomic_json, sha
from src.config import deep_update


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def model_record(path, origin, base):
    job = json.loads(path.read_text())
    status = json.loads((path.parent/'STATUS.json').read_text())
    pointer = json.loads((path.parent/'checkpoints/LATEST.json').read_text())
    target = job['config']['train']['timesteps']
    if status['status'] != 'completed' or status['steps'] != target or status['identity'] != job['identity']:
        raise RuntimeError(f'Incomplete auxiliary/reference training: {path}')
    if pointer['identity'] != job['identity'] or pointer['step'] != target:
        raise RuntimeError('Checkpoint identity/progress mismatch')
    file = path.parent/'checkpoints'/pointer['directory']/('model.zip' if job['algorithm']=='PPO' else 'model.pt')
    if sha(file) != pointer['files'][file.name]:
        raise RuntimeError('Model hash mismatch')
    return {'origin':origin, 'job':os.path.relpath(path,base), 'job_sha256':sha(path),
            'model':os.path.relpath(file,base), 'sha256':sha(file), 'config':job['config'],
            'algorithm':job['algorithm'], 'seed':job['seed']}


def lock(root, protocol, base, original, stop=lambda:False):
    if (base/'FINAL_LOCK.json').exists():
        raise RuntimeError('Cannot select auxiliary controls after opening primary final')
    if (root/'AUX_LOCK.json').exists():
        record = json.loads((root/'AUX_LOCK.json').read_text())
        if record['aux_protocol_sha256']!=sha(root/'AUX_PROTOCOL.json') or record['model_selection_sha256']!=sha(base/'MODEL_SELECTION.json'):
            raise RuntimeError('Cannot recover a changed auxiliary selection')
        register_gate(root,protocol,base,record)
        return
    from scripts.rebuild import plan
    main_tasks = plan(base, original, 'main')
    main = {(job['case'],job['algorithm'],job['seed']):model_record(path,'main',base) for path,job in main_tasks}
    main_baselines = validation_baselines(base, original, main_tasks, stop)
    aux = {}
    for path in sorted((root/'jobs').rglob('JOB.json')):
        job = json.loads(path.read_text())
        aux[(job['study'],job['variant'],job['case'],job['algorithm'],job['seed'])] = model_record(path,'aux',base)
    evaluations, comparisons, tuned = {}, [], {}

    def request(env, model=None, spec=None):
        item = {'env':env, 'model':model, 'baseline':spec}
        identity = digest(item)
        evaluations[identity] = item
        return identity

    def baseline(env):
        key = digest(env)
        if key not in tuned:
            cache = root/'baseline_validation'/f'{key}.json'
            if cache.exists():
                saved = json.loads(cache.read_text())
                if saved['protocol'] != sha(root/'AUX_PROTOCOL.json') or sha(base/saved['result']['raw']) != saved['result']['sha256']:
                    raise RuntimeError('Cached auxiliary validation changed')
                tuned[key] = saved['result']
                return tuned[key]['selected']
            sim = simulator(env,'val',base/'corpus')
            scores, raw = [], []
            for spec in baseline_specifications(original):
                values = []
                for seed in protocol['validation_workloads']:
                    if stop():raise InterruptedError('Auxiliary selection paused; completed condition caches retained')
                    result = run_episode(sim,sim.make_workload(seed),policy=policy(spec),pol_seed=seed)
                    values.append(result['score'])
                    raw.append({'candidate':spec['name'],'workload_seed':seed,**result})
                scores.append({'spec':spec,'score':float(np.mean(values))})
            selected = max(range(len(scores)),key=lambda i:scores[i]['score'])
            path = root/'baseline_validation'/f'{key}.csv'
            path.parent.mkdir(exist_ok=True)
            temporary = path.with_suffix('.csv.tmp')
            pd.DataFrame(raw).to_csv(temporary,index=False,lineterminator='\n')
            os.replace(temporary,path)
            tuned[key] = {'selected':scores[selected]['spec'],'candidates':scores,
                          'raw':os.path.relpath(path,base),'sha256':sha(path)}
            atomic_json(cache,{'protocol':sha(root/'AUX_PROTOCOL.json'),'result':tuned[key]})
        return tuned[key]['selected']

    def compare(study, variant, case, algorithm, treatment, reference, control):
        comparisons.append({'study':study,'variant':variant,'case':case,'algorithm':algorithm,
                            'control':control,'treatment':treatment,'reference':reference})

    groups = sorted(set(key[:4] for key in aux))
    for study,variant,case,algorithm in groups:
        models = [aux[(study,variant,case,algorithm,seed)] for seed in protocol['seeds']]
        env = models[0]['config']['env']
        treatment = [request(env,model=model) for model in models]
        if study in ['components','features']:
            reference = [request(main[(case,algorithm,seed)]['config']['env'],model=main[(case,algorithm,seed)]) for seed in protocol['seeds']]
            compare(study,variant,case,algorithm,treatment,reference,'full_agent_same_seed')
        elif study == 'gamma':
            if variant == '0.9':
                continue
            reference = [request(aux[(study,'0.9',case,algorithm,seed)]['config']['env'],
                                 model=aux[(study,'0.9',case,algorithm,seed)]) for seed in protocol['seeds']]
            compare(study,variant,case,algorithm,treatment,reference,'gamma0.9_same_seed')
        else:
            compare(study,variant,case,algorithm,treatment,[request(env,spec=baseline(env))],'validation_retuned_baseline')
    frozen = main_baselines['base']['selected']
    for condition,patch in protocol['stress_conditions'].items():
        env = deep_update(original['config']['env'],patch)
        for algorithm in ['PPO','DQN','DDQN3']:
            treatment = [request(env,model=main[('base',algorithm,seed)]) for seed in protocol['seeds']]
            for label,spec in [('frozen',frozen),('retuned',baseline(env))]:
                compare('stress',condition,'base',algorithm,treatment,[request(env,spec=spec)],label)
    expected = {'components':9,'features':36,'gamma':6,'beta':6,'speed_retraining':6,'estimate_noise':6,
                'stress':len(protocol['stress_conditions'])*6}
    actual = pd.Series([item['study'] for item in comparisons]).value_counts().to_dict()
    if actual != expected:
        raise RuntimeError(f'Auxiliary family size mismatch: {actual} vs {expected}')
    record = {'aux_protocol_sha256':sha(root/'AUX_PROTOCOL.json'),
              'base_protocol_sha256':sha(base/'PROTOCOL.json'),
              'model_selection_sha256':sha(base/'MODEL_SELECTION.json'),
              'evaluations':evaluations,'comparisons':comparisons,'retuned_baselines':tuned,
              'families':expected,'confirmation_opened':False}
    atomic_json(root/'AUX_LOCK.json',record)
    register_gate(root,protocol,base,record)


def register_gate(root,protocol,base,record):
    """Idempotently finish the parent gate if interrupted after committing AUX_LOCK."""
    files = {os.path.relpath(root/'AUX_LOCK.json',base):sha(root/'AUX_LOCK.json'),
             os.path.relpath(root/'AUX_PROTOCOL.json',base):sha(root/'AUX_PROTOCOL.json'),
             'BASELINE_SELECTION.json':sha(base/'BASELINE_SELECTION.json')}
    for item in record['evaluations'].values():
        model = item['model']
        if model is None:continue
        if sha(base/model['model'])!=model['sha256'] or sha(base/model['job'])!=model['job_sha256']:
            raise RuntimeError('Previously sealed auxiliary model/config changed')
        files[model['model']] = model['sha256']
        files[model['job']] = model['job_sha256']
    for selected in record['retuned_baselines'].values():
        if sha(base/selected['raw'])!=selected['sha256']:raise RuntimeError('Sealed auxiliary validation raw changed')
        files[selected['raw']] = selected['sha256']
    project = Path(__file__).resolve().parents[1]
    for name,value in protocol['source_hashes'].items():
        files[os.path.relpath(project/name,base)] = value
    from scripts.rebuild import write_once
    write_once(base/'AUXILIARY_LOCK.json',{'files':files,'scope':'All auxiliary choices fixed on validation before primary final'})


def verify_lock(root, protocol, base, original):
    load_lock(base, original)  # verifies every auxiliary file/model via the shared gate
    record = json.loads((root/'AUX_LOCK.json').read_text())
    if record['aux_protocol_sha256'] != sha(root/'AUX_PROTOCOL.json'):
        raise RuntimeError('Auxiliary protocol changed')
    return record


def confirm(root, protocol, base, original, stop=lambda:False):
    record = verify_lock(root,protocol,base,original)
    lock_hash = sha(root/'AUX_LOCK.json')
    for identity,item in record['evaluations'].items():
        if stop():return
        directory = root/'confirmation'/identity
        directory.mkdir(parents=True,exist_ok=True)
        csv,complete = directory/'per_workload.csv',directory/'COMPLETE.json'
        if complete.exists():
            meta = json.loads(complete.read_text())
            if meta['lock'] != lock_hash or sha(csv) != meta['sha256']:
                raise RuntimeError('Auxiliary completed raw changed')
            continue
        rows = pd.read_csv(csv).to_dict('records') if csv.exists() else []
        if [row['workload_seed'] for row in rows] != protocol['confirmation_workloads'][:len(rows)]:
            raise RuntimeError('Auxiliary resume workload prefix mismatch')
        sim = simulator(item['env'],'confirmation',base/'corpus',True)
        if item['model']:
            model = item['model']
            if model['algorithm']=='PPO':
                from sb3_contrib import MaskablePPO
                agent = MaskablePPO.load(base/model['model'],device='cpu')
                action = lambda observation,mask:int(agent.predict(observation,action_masks=mask,deterministic=True)[0])
            else:
                action = DQNAgent.load(base/model['model']).predict
            control = None
        else:
            action,control = None,policy(item['baseline'])
        for seed in protocol['confirmation_workloads'][len(rows):]:
            if stop():return
            indices,arrivals = sim.make_workload(seed)
            result = run_episode(sim,(indices,arrivals),act_fn=action,policy=control,pol_seed=seed)
            rows.append({'workload_seed':seed,'workload_sha256':hashlib.sha256(indices.tobytes()+arrivals.tobytes()).hexdigest(),**result})
            if len(rows)%20==0 or len(rows)==len(protocol['confirmation_workloads']):
                temporary = csv.with_suffix('.csv.tmp')
                pd.DataFrame(rows).to_csv(temporary,index=False,lineterminator='\n')
                os.replace(temporary,csv)
        atomic_json(complete,{'lock':lock_hash,'sha256':sha(csv),'rows':len(rows)})


def summarize(root, protocol, base, original, output):
    record = verify_lock(root,protocol,base,original)
    output.mkdir(parents=True,exist_ok=False)
    cache,inputs = {},{}
    def read(identity):
        if identity not in cache:
            path = root/'confirmation'/identity/'per_workload.csv'
            meta = json.loads(path.with_name('COMPLETE.json').read_text())
            if meta['lock'] != sha(root/'AUX_LOCK.json') or meta['sha256'] != sha(path):
                raise RuntimeError('Auxiliary raw provenance mismatch')
            frame = pd.read_csv(path)
            if frame.workload_seed.tolist()!=protocol['confirmation_workloads']:
                raise RuntimeError('Incomplete auxiliary workloads')
            cache[identity] = frame
            inputs[str(path.relative_to(root))] = sha(path)
        return cache[identity]
    rows = []
    for comparison in record['comparisons']:
        treat = [read(identity) for identity in comparison['treatment']]
        reference = [read(identity) for identity in comparison['reference']]
        fingerprints = treat[0].workload_sha256.tolist()
        if any(frame.workload_sha256.tolist()!=fingerprints for frame in treat+reference):
            raise RuntimeError('Unpaired auxiliary workload fingerprints')
        values = np.array([frame.score for frame in treat])
        controls = np.array([frame.score for frame in reference])
        delta = values-controls  # deterministic heuristic control broadcasts across seeds
        if delta.shape != (len(protocol['seeds']),len(protocol['confirmation_workloads'])):
            raise RuntimeError('Auxiliary seed/workload shape mismatch')
        seed_means = delta.mean(axis=1)
        mean,sd = float(seed_means.mean()),float(seed_means.std(ddof=1))
        p = float(stats.ttest_1samp(seed_means,0.).pvalue) if sd>0 else (1. if mean==0 else 0.)
        low,high = crossed_ci(delta,original['bootstrap_replicates'],int(digest(comparison)[:8],16))
        rows.append({key:value for key,value in comparison.items() if key not in ['treatment','reference']} |
                    {'mean_score':float(values.mean()),'control_score':float(controls.mean()),
                     'delta':mean,'seed_sd_delta':sd,'effect_dz':mean/sd if sd else None,
                     'ci_lo':low,'ci_hi':high,'p_seed_conditional':p})
    table = pd.DataFrame(rows)
    for family,indices in table.groupby('study').groups.items():
        if len(indices)!=record['families'][family]:raise RuntimeError('Incomplete correction family')
        table.loc[indices,'p_holm'] = holm(table.loc[indices,'p_seed_conditional'].values)
    table['label'] = np.where(table.p_holm<.05,np.where(table.delta>0,'higher','lower'),'not_rejected')
    table.to_csv(output/'comparison.csv',index=False,float_format='%.17g',lineterminator='\n')
    atomic_json(output/'INPUT_MANIFEST.json',{'files':inputs,'aux_lock':sha(root/'AUX_LOCK.json'),
                 'primary_lock':sha(base/'FINAL_LOCK.json'),'families':record['families'],
                 'statistics':'paired t-test on training-seed means conditional on workloads; crossed bootstrap CI unadjusted; Holm separately per study',
                 'limits':'Scores are not compared across beta objectives; synthetic speed/noise/drift are not hardware validation.'})
    atomic_json(output/'COMPLETE.json',{'comparisons':len(table),'families':record['families']})
