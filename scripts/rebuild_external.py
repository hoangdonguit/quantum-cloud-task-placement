"""Official-MQT external transfer: prepare -> lock -> confirm -> summarize.

Only prepare needs requirements-corpus.txt. Agents are frozen primary models;
external validation selects heuristic controls only. Final policy calls require
both primary and external input locks. This panel is separate from historical
retrospective evaluation and never supplies model/hyperparameter reselection.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')

import numpy as np
import pandas as pd
from scipy import stats

from experiments.baseline_tuning import holm
from experiments.evaluate import run_episode
from rebuild.factory import simulator
from rebuild.final import crossed_ci, infer, load_lock, policy, summarize as main_tables, validation_baselines
from rebuild.io import atomic_json, sha
from scripts.rebuild import checked, plan, write_once

STOP = False


def valid_width(family, width):
    if family == 'graphstate' and width < 3:
        return False
    if family in ['cdkm_ripple_carry_adder','draper_qft_adder']:
        return width%2==0 and width >= (4 if family.startswith('cdkm') else 2)
    return width >= 2


def stopped(signum, frame):
    global STOP
    STOP = True


def prepare(args):
    from importlib import metadata
    from qiskit import qasm3, transpile
    from qiskit.transpiler import CouplingMap
    from scripts.rebuild_mqt_survey import make_circuit
    base,original = checked(args.base)
    if sha(base/'EXTERNAL_PLAN.json') != (base/'EXTERNAL_PLAN.sha256').read_text().strip():
        raise RuntimeError('External design changed')
    design = json.loads((base/'EXTERNAL_PLAN.json').read_text())
    if metadata.version('mqt.bench')!='2.2.1':raise RuntimeError('Use pinned MQT2.2.1 generation environment')
    if design['generator_helper_sha256']!=sha(ROOT/'scripts/rebuild_mqt_survey.py'):
        raise RuntimeError('Generation helper changed; version the design before generating')
    root = Path(args.root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    if (root/'PROTOCOL.json').exists():raise RuntimeError('Prepared external corpus exists; do not overwrite')
    source = {name:sha(ROOT/name) for name in ['scripts/rebuild_external.py','scripts/rebuild_mqt_survey.py','requirements-corpus.txt']}
    write_once(root/'PREPARE.json',{'source':source,'plan':sha(base/'EXTERNAL_PLAN.json'),
               'versions':{p:metadata.version(p) for p in ['mqt.bench','qiskit','numpy']}})
    corpus = root/'corpus'
    corpus.mkdir(exist_ok=True)
    files,groups,counts = {},{},{}
    for split,widths in [('val',design['validation_widths']),('confirmation',design['confirmation_widths'])]:
        arrays = {name:[] for name in ['width','orig_depth','algo','depth','cx','g1','meas']}
        groups[split] = []
        for family in design['families']:
            for width in widths:
                if not valid_width(family,width):
                    continue  # factory support rule fixed in EXTERNAL_PLAN, never score-based
                if STOP:raise InterruptedError('Generation paused; completed circuit caches retained')
                stem = f'{split}_{family}_w{width}'
                cache = corpus/f'{stem}.json'
                qasm = corpus/f'{stem}.qasm'
                if cache.exists():
                    record = json.loads(cache.read_text())
                    if record['qasm_sha256']!=sha(qasm):raise RuntimeError('Cached circuit changed')
                else:
                    qc,_ = make_circuit(family,width,design['generation_seeds']['validation' if split=='val' else 'confirmation'])
                    if qc.num_qubits!=width:raise RuntimeError('Requested width differs from actual logical qubits')
                    qasm.write_text(qasm3.dumps(qc))
                    record = {'width':width,'orig_depth':qc.depth(),'algo':family,
                              'qasm_sha256':sha(qasm),'depth':[],'cx':[],'g1':[],'meas':[]}
                    for capacity in [7,16,27,127]:
                        if width>capacity:
                            values = [-1,0,0,0]
                        else:
                            isa = transpile(qc,basis_gates=['rz','sx','x','cx'],coupling_map=CouplingMap.from_line(capacity),
                                            initial_layout=list(range(width)),layout_method='trivial',routing_method='basic',
                                            optimization_level=1,seed_transpiler=7510,num_processes=1)
                            ops = isa.count_ops()
                            values = [isa.depth(),ops.get('cx',0),ops.get('sx',0)+ops.get('x',0),ops.get('measure',0)]
                        for name,value in zip(['depth','cx','g1','meas'],values):record[name].append(value)
                    atomic_json(cache,record)
                for name in arrays:arrays[name].append(record[name])
                files[qasm.name],files[cache.name] = sha(qasm),sha(cache)
                groups[split].append([family,width])
        path = corpus/f'{split}.npz'
        np.savez_compressed(path,**{name:np.asarray(values) for name,values in arrays.items()})
        files[path.name],counts[split] = sha(path),len(arrays['width'])
    if set(map(tuple,groups['val'])) & set(map(tuple,groups['confirmation'])):
        raise RuntimeError('External family-width split overlap')
    atomic_json(corpus/'MANIFEST.json',{'files':files,'counts':counts,'groups':groups,
                'kind':'official-mqt-external','scope':design['scope'],'plan_sha256':sha(base/'EXTERNAL_PLAN.json')})
    protocol = copy.deepcopy(original)
    protocol.update(version='external-official-mqt-v1',source_files=source,base_root_relative=str(base.relative_to(ROOT)),
                    base_protocol_sha256=sha(base/'PROTOCOL.json'),external_plan_sha256=sha(base/'EXTERNAL_PLAN.json'),
                    corpus_manifest_sha256=sha(corpus/'MANIFEST.json'),
                    validation_workloads=design['workloads']['validation'],confirmation_workloads=design['workloads']['confirmation'],
                    required_auxiliary_gate=False,required_external_gate=False,
                    historical_test_status=design['scope'],families=design['statistics'])
    atomic_json(root/'PROTOCOL.json',protocol)
    (root/'PROTOCOL.sha256').write_text(sha(root/'PROTOCOL.json')+'\n')
    print(json.dumps({'root':str(root),'counts':counts,'policy_confirmation_opened':False},indent=2))


def verify(root):
    root = Path(root).resolve()
    protocol = json.loads((root/'PROTOCOL.json').read_text())
    if sha(root/'PROTOCOL.json')!=(root/'PROTOCOL.sha256').read_text().strip():raise RuntimeError('External protocol changed')
    base,original = checked(ROOT/protocol['base_root_relative'])
    if sha(base/'PROTOCOL.json')!=protocol['base_protocol_sha256'] or sha(base/'EXTERNAL_PLAN.json')!=protocol['external_plan_sha256']:
        raise RuntimeError('External parent/design changed')
    for name,digest in protocol['source_files'].items():
        if sha(ROOT/name)!=digest:raise RuntimeError('External source changed; new version required')
    if sha(root/'corpus/MANIFEST.json')!=protocol['corpus_manifest_sha256']:raise RuntimeError('External manifest changed')
    for name,digest in json.loads((root/'corpus/MANIFEST.json').read_text())['files'].items():
        if sha(root/'corpus'/name)!=digest:raise RuntimeError('External circuit/features changed')
    return root,protocol,base,original


def lock(root,protocol,base,original):
    from rebuild.auxiliary_final import model_record
    if (base/'FINAL_LOCK.json').exists():raise RuntimeError('Cannot select external controls after primary final lock')
    tasks = plan(base,original,'main')
    models = {}
    for path,job in tasks:
        record = model_record(path,'main',root)
        models[job['id']] = {'job':record['job'],'job_sha256':record['job_sha256'],
                             'model':record['model'],'sha256':record['sha256'],'identity':job['identity']}
    historical = validation_baselines(base,original,tasks,lambda:STOP)
    selected = validation_baselines(root,protocol,tasks,lambda:STOP)
    for case in selected:selected[case]['frozen'] = historical[case]['selected']
    write_once(root/'MODEL_SELECTION.json',json.loads((base/'MODEL_SELECTION.json').read_text()))
    record = {'protocol_sha256':sha(root/'PROTOCOL.json'),'model_selection_sha256':sha(root/'MODEL_SELECTION.json'),
              'models':models,'baselines':selected,'families':protocol['families'],'sealed':True}
    write_once(root/'FINAL_LOCK.json',record)
    (root/'FINAL_LOCK.sha256').write_text(sha(root/'FINAL_LOCK.json')+'\n')
    files = {os.path.relpath(root/name,base):sha(root/name) for name in ['PROTOCOL.json','FINAL_LOCK.json','MODEL_SELECTION.json','corpus/MANIFEST.json']}
    for item in selected.values():files[os.path.relpath(root/item['validation_raw'],base)] = item['validation_sha256']
    manifest = json.loads((root/'corpus/MANIFEST.json').read_text())
    for name,digest in manifest['files'].items():files[os.path.relpath(root/'corpus'/name,base)] = digest
    for name,digest in protocol['source_files'].items():files[os.path.relpath(ROOT/name,base)] = digest
    write_once(base/'EXTERNAL_LOCK.json',{'files':files,'scope':protocol['historical_test_status']})


def confirm(root,protocol,base,original):
    load_lock(base,original)  # both external and auxiliary choices sealed before any final call
    infer(root,protocol,lambda:STOP)
    lock_record = load_lock(root,protocol)
    for case,selection in lock_record['baselines'].items():
        if STOP:return
        model = next(item for item in lock_record['models'].values() if json.loads((root/item['job']).read_text())['case']==case)
        job = json.loads((root/model['job']).read_text())
        directory = root/'confirmation'/case/'FrozenBaseline_seed-1'
        directory.mkdir(parents=True,exist_ok=True)
        csv,complete = directory/'per_workload.csv',directory/'COMPLETE.json'
        if complete.exists():
            meta = json.loads(complete.read_text())
            if meta['sha256']!=sha(csv) or meta['lock']!=sha(root/'FINAL_LOCK.json'):raise RuntimeError('Frozen external raw changed')
            continue
        rows = pd.read_csv(csv).to_dict('records') if csv.exists() else []
        if [r['workload_seed'] for r in rows]!=protocol['confirmation_workloads'][:len(rows)]:raise RuntimeError('Invalid external workload prefix')
        sim = simulator(job['config']['env'],'confirmation',root/'corpus',True)
        for seed in protocol['confirmation_workloads'][len(rows):]:
            if STOP:return
            indices,arrivals = sim.make_workload(seed)
            metrics = run_episode(sim,(indices,arrivals),policy=policy(selection['frozen']),pol_seed=seed)
            rows.append({'workload_seed':seed,'workload_sha256':hashlib.sha256(indices.tobytes()+arrivals.tobytes()).hexdigest(),**metrics})
            if len(rows)%20==0 or len(rows)==len(protocol['confirmation_workloads']):
                temp = csv.with_suffix('.csv.tmp')
                pd.DataFrame(rows).to_csv(temp,index=False,lineterminator='\n');os.replace(temp,csv)
        atomic_json(complete,{'sha256':sha(csv),'lock':sha(root/'FINAL_LOCK.json'),'rows':len(rows)})


def summarize(root,protocol,base,original,output):
    load_lock(base,original)
    main_tables(root,protocol,output)
    comparisons = []
    for case in protocol['cases']:
        path = root/'confirmation'/case/'FrozenBaseline_seed-1/per_workload.csv'
        meta = json.loads(path.with_name('COMPLETE.json').read_text())
        if sha(path)!=meta['sha256'] or meta['lock']!=sha(root/'FINAL_LOCK.json'):raise RuntimeError('External frozen provenance mismatch')
        frozen = pd.read_csv(path)
        if frozen.workload_seed.tolist()!=protocol['confirmation_workloads']:raise RuntimeError('Missing external frozen workloads')
        for algorithm in ['PPO','DQN','DDQN3']:
            frames = [pd.read_csv(root/'confirmation'/case/f'{algorithm}_seed{seed}/per_workload.csv') for seed in protocol['main_seeds']]
            if any(frame.workload_sha256.tolist()!=frozen.workload_sha256.tolist() for frame in frames):raise RuntimeError('External unpaired workloads')
            delta = np.array([frame.score.to_numpy()-frozen.score.to_numpy() for frame in frames])
            means = delta.mean(axis=1);mean,sd = float(means.mean()),float(means.std(ddof=1))
            p = float(stats.ttest_1samp(means,0).pvalue) if sd else (1. if mean==0 else 0.)
            low,high = crossed_ci(delta,protocol['bootstrap_replicates'],int(hashlib.sha256(f'{case}/{algorithm}'.encode()).hexdigest()[:8],16))
            comparisons.append({'case':case,'algorithm':algorithm,'baseline':'FrozenBaseline',
                                'mean_score':float(np.mean([f.score.mean() for f in frames])),
                                'baseline_score':float(frozen.score.mean()),'delta':mean,'seed_sd_delta':sd,
                                'effect_dz':mean/sd if sd else None,
                                'ci_lo':low,'ci_hi':high,'p_seed_conditional':p})
    frame = pd.DataFrame(comparisons)
    frame['p_holm'] = holm(frame.p_seed_conditional.values)
    frame['label'] = np.where(frame.p_holm<.05,np.where(frame.delta>0,'higher','lower'),'not_rejected')
    frame.to_csv(output/'comparison_frozen_external63.csv',index=False,float_format='%.17g',lineterminator='\n')
    comparison = pd.read_csv(output/'comparison.csv')
    comparison['family'] = comparison.family.replace({'main63':'external_retuned63','original189':'external_original189'})
    comparison.to_csv(output/'comparison.csv',index=False,float_format='%.17g',lineterminator='\n')
    atomic_json(output/'EXTERNAL_SCOPE.json',{'scope':protocol['historical_test_status'],
                'frozen':63,'retuned':63,'original':189,'separate_Holm_families':True,
                'frozen_raw':{case:sha(root/'confirmation'/case/'FrozenBaseline_seed-1/per_workload.csv') for case in protocol['cases']},
                'limits':'Zero-shot learned agents; retuned heuristic uses external validation. Family and compilation shift combined; no physical hardware validation.'})
    atomic_json(output/'COMPLETE.json',{'cases':21,'policies_in_fixed_matrix':15,
                'external_retuned_comparisons':63,'external_frozen_comparisons':63,'external_original_comparisons':189,
                'report_updated':False,'scope':'External transfer; not historical main Holm family'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','lock','confirm','summarize'])
    parser.add_argument('--root',required=True)
    parser.add_argument('--base')
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM,stopped);signal.signal(signal.SIGINT,stopped)
    if args.command=='prepare':
        if not args.base:parser.error('prepare requires --base')
        prepare(args)
        return
    root,protocol,base,original = verify(args.root)
    import fcntl
    first=(base/'PIPELINE.lock').open('a');fcntl.flock(first,fcntl.LOCK_EX|fcntl.LOCK_NB)
    second=(root/'PIPELINE.lock').open('a');fcntl.flock(second,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.command=='lock':lock(root,protocol,base,original)
    elif args.command=='confirm':confirm(root,protocol,base,original)
    else:
        if args.out is None:parser.error('summarize requires --out')
        summarize(root,protocol,base,original,args.out)


if __name__=='__main__':
    main()
