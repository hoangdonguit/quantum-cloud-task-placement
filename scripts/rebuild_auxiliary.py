"""Pre-register and train auxiliary variants AFTER validation model selection,
BEFORE any main final lock. Each auxiliary run binds its own code hash + base protocol.
No command in this file evaluates confirmation. Final auxiliary evaluation is a separate
required stage; completed training is not completed ablation/OOD evidence.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import pandas as pd
import psutil
from rebuild.io import atomic_json,sha
from rebuild.variants import VariantTrainer
from rebuild.factory import simulator as VariantSim
from scripts.rebuild import checked,write_once
from src.config import build_ladder,deep_update
from experiments.evaluate import run_episode

STOP=threading.Event();CHILDREN={}


def signal_stop(signum,frame):
    STOP.set()
    for child in list(CHILDREN.values()):
        if child.poll() is None:child.send_signal(signal.SIGTERM)


def source_hashes():
    return {name:sha(ROOT/name) for name in ['scripts/rebuild_auxiliary.py','rebuild/variants.py','rebuild/auxiliary_final.py']}


def definitions():
    variants=[];anchors=['base','rate_r0.5','tasks_t600'];algorithms=['PPO','DQN','DDQN3']
    for name,hp in [('without_double',{'double':False}),('without_dueling',{'dueling':False}),('one_step',{'n_step':1})]:
        variants.append({'study':'components','variant':name,'algorithms':['DDQN3'],'cases':anchors,'hp':hp,'env':{}})
    for feature in ['queue','estimates','node_static','horizon_age']:
        variants.append({'study':'features','variant':feature,'algorithms':algorithms,'cases':anchors,'hp':{},'env':{'feature_ablation':feature}})
    for gamma in [.9,.95,.99]:variants.append({'study':'gamma','variant':str(gamma),'algorithms':algorithms,'cases':['tasks_t600'],'hp':{'gamma':gamma},'env':{}})
    for beta in [.5,2.]:variants.append({'study':'beta','variant':str(beta),'algorithms':algorithms,'cases':['base'],'hp':{},'env':{'beta':beta}})
    for speed in [.8,1.25]:
        variants.append({'study':'speed_retraining','variant':f'uniform_{speed}','algorithms':algorithms,'cases':['base'],'hp':{},'env':{'node_mods':{'slow':{node:1/speed for node in ['washington','kolkata','hanoi','perth','lagos']}}}})
    for sigma in [.1,.3]:variants.append({'study':'estimate_noise','variant':str(sigma),'algorithms':algorithms,'cases':['base'],'hp':{},'env':{'estimate_sigma':sigma}})
    return variants


def stress_conditions():
    conditions={f'rate_{rate}':{'arrival_rate':rate} for rate in [.4,.5,1.]}
    conditions.update({f'tasks_{n}':{'n_tasks':n} for n in [120,300,600]})
    conditions.update({f'width_{n}':{'max_width':n} for n in [7,50]})
    conditions['bursty']={'arrival_mode':'bursty'}
    conditions['quality_drift_x2']={'quality_drift_factor':2.}
    for scale in [.8,1.25,2.]:conditions[f'quality_static_{scale}']={'node_mods':{'err_scale':scale}}
    for scale in [.5,.8,1.25,2.]:conditions[f'speed_uniform_{scale}']={'node_mods':{'slow':{node:1/scale for node in ['washington','kolkata','hanoi','perth','lagos']}}}
    conditions['relative_hanoi_slow2']={'node_mods':{'slow':{'hanoi':2.}}}
    conditions['relative_washington_fast2']={'node_mods':{'slow':{'washington':.5}}}
    for sigma in [.1,.3]:conditions[f'estimates_sigma_{sigma}']={'estimate_sigma':sigma}
    return conditions


def plan(args):
    base,protocol=checked(args.base)
    if protocol['smoke'] or (base/'FINAL_LOCK.json').exists():raise RuntimeError('Plan auxiliaries before any main final lock; smoke cannot substitute')
    if protocol['config']['env'].get('observation_version') != 'compact58-v1':
        raise RuntimeError('This auxiliary version supports compact58 only; do not mix with historical full-FIFO pilots')
    selection=json.loads((base/'MODEL_SELECTION.json').read_text())
    if selection['protocol_sha256']!=sha(base/'PROTOCOL.json'):raise RuntimeError('Selection mismatch')
    root=Path(args.root).resolve();root.mkdir(parents=True,exist_ok=False)
    variants=definitions();conditions=stress_conditions()
    record={'base_root':str(base),'base_root_relative':str(base.relative_to(ROOT)),'base_protocol_sha256':sha(base/'PROTOCOL.json'),'model_selection_sha256':sha(base/'MODEL_SELECTION.json'),
            'source_hashes':source_hashes(),'variants':variants,'stress_conditions':conditions,
            'seeds':protocol['main_seeds'],'budget':selection['budget'],'validation_workloads':protocol['validation_workloads'],
            'confirmation_workloads':protocol['confirmation_workloads'],'created_before_main_final':True,
            'families':{'components':'Holm9, leave-one-component-out vs full DDQN3,3anchors',
                        'features':'Holm36,4feature groups×3algorithms×3anchors vs corresponding full agent',
                        'gamma':'Holm6: gamma0.95/0.99 vs0.90 at tasks600 across3algorithms;10paired seeds each',
                        'beta':'Holm6:3algorithms×2beta, each vs own validation-retuned baseline; never compare raw score across beta',
                        'speed_retraining':'Holm6:3algorithms×2speed vs baseline retuned at same speed; compare frozen separately',
                        'estimate_noise':'Holm6:3algorithms×2sigma vs baseline with same observed estimates',
                        'stress':f'Holm{len(conditions)*6}:3algorithms×2baseline(frozen/retuned)×{len(conditions)}conditions; all choices locked before final'},
            'status':'planned; train -> lock -> main lock -> confirm -> summarize; no automatic reselection'}
    atomic_json(root/'AUX_PROTOCOL.json',record);digest=sha(root/'AUX_PROTOCOL.json');(root/'AUX_PROTOCOL.sha256').write_text(digest+'\n')
    count=0
    for variant in variants:
        for case in variant['cases']:
            case_cfg=next(item['cfg'] for item in build_ladder(protocol['config']) if item['name']==case)
            for algorithm in variant['algorithms']:
                config=deep_update(case_cfg,{'algos':{algorithm:{**selection['selected'][algorithm],**variant['hp']}},'env':variant['env'],'train':{'timesteps':selection['budget']}})
                for seed in record['seeds']:
                    job={'study':variant['study'],'variant':variant['variant'],'case':case,'algorithm':algorithm,'seed':seed,'config':config,'aux_protocol_sha256':digest}
                    job['identity']=hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()
                    write_once(root/'jobs'/variant['study']/variant['variant']/case/f'{algorithm}_s{seed}'/'JOB.json',job);count+=1
    atomic_json(root/'PLAN.json',{'training_jobs':count,'stress_conditions':len(conditions),'confirmation_opened':False});print(json.dumps({'root':str(root),'jobs':count,'stress_conditions':len(conditions)},indent=2))


def verify(root):
    root=Path(root).resolve();protocol=json.loads((root/'AUX_PROTOCOL.json').read_text())
    if sha(root/'AUX_PROTOCOL.json')!=(root/'AUX_PROTOCOL.sha256').read_text().strip():raise RuntimeError('Auxiliary protocol changed')
    if source_hashes()!=protocol['source_hashes']:raise RuntimeError('Auxiliary code changed; new version required')
    base,original=checked(ROOT/protocol['base_root_relative'] if 'base_root_relative' in protocol else protocol['base_root'])
    if sha(base/'PROTOCOL.json')!=protocol['base_protocol_sha256'] or sha(base/'MODEL_SELECTION.json')!=protocol['model_selection_sha256']:raise RuntimeError('Base selection changed')
    return root,protocol,base,original


def validation(trainer,protocol,base):
    sim=VariantSim(trainer.config['env'],'val',base/'corpus');rows=[]
    for seed in protocol['validation_workloads']:
        indices,arrivals=sim.make_workload(seed)
        rows.append({'workload_seed':seed,'workload_sha256':hashlib.sha256(indices.tobytes()+arrivals.tobytes()).hexdigest(),**run_episode(sim,(indices,arrivals),act_fn=trainer.predict)})
    return rows


def worker(args):
    root,protocol,base,original=verify(args.root);path=Path(args.job);job=json.loads(path.read_text());directory=path.parent
    assert job['aux_protocol_sha256']==sha(root/'AUX_PROTOCOL.json')
    lock=(directory/'WORKER.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prior=json.loads((directory/'STATUS.json').read_text()) if (directory/'STATUS.json').exists() else {}
    if prior.get('failures',0)>=3:raise RuntimeError('Diagnose after3failed attempts')
    trainer=None
    state={'status':'running','pid':os.getpid(),'steps':0,'failures':prior.get('failures',0),'identity':job['identity']};atomic_json(directory/'STATUS.json',state);begin=time.perf_counter();cpu_begin=time.process_time()
    try:
        trainer=VariantTrainer(job['config'],job['algorithm'],job['seed'],base/'corpus',job['identity'])
        if (directory/'checkpoints/LATEST.json').exists():trainer.restore(directory/'checkpoints')
        target=job['config']['train']['timesteps'];every=job['config']['train']['eval_every']
        while trainer.step<target and not STOP.is_set():
            trainer.advance(min(target,((trainer.step//every)+1)*every),STOP.is_set)
            if STOP.is_set():trainer.snapshot(directory/'checkpoints');break
            rows=validation(trainer,protocol,base);score=float(np.mean([row['score'] for row in rows]));assert np.isfinite(score)
            trainer.curve=[row for row in trainer.curve if row['steps']!=trainer.step]
            trainer.curve.append({'steps':trainer.step,'val_score':score,'train_score_recent':float(np.mean(trainer.train_scores)) if trainer.train_scores else None})
            pointer=trainer.snapshot(directory/'checkpoints');state.update(steps=trainer.step,val_score=score,checkpoint=pointer);atomic_json(directory/'STATUS.json',state)
            directory.joinpath('validation').mkdir(exist_ok=True);temp=directory/'validation/current.csv.tmp';pd.DataFrame(rows).to_csv(temp,index=False,lineterminator='\n');os.replace(temp,directory/'validation'/f'{trainer.step}.csv')
            temp=directory/'curve.csv.tmp';pd.DataFrame(trainer.curve).to_csv(temp,index=False,lineterminator='\n');os.replace(temp,directory/'curve.csv')
        # A signal can arrive exactly at target before validation is committed.
        # Repair that boundary from the same frozen model; never repeat gradients.
        if not STOP.is_set() and (not trainer.curve or trainer.curve[-1]['steps']!=trainer.step or not (directory/'validation'/f'{trainer.step}.csv').exists()):
            rows=validation(trainer,protocol,base)
            trainer.curve=[row for row in trainer.curve if row['steps']!=trainer.step]
            trainer.curve.append({'steps':trainer.step,'val_score':float(np.mean([row['score'] for row in rows])),
                                  'train_score_recent':float(np.mean(trainer.train_scores)) if trainer.train_scores else None})
            trainer.snapshot(directory/'checkpoints')
            (directory/'validation').mkdir(exist_ok=True)
            temp=directory/'validation/current.csv.tmp';pd.DataFrame(rows).to_csv(temp,index=False,lineterminator='\n');os.replace(temp,directory/'validation'/f'{trainer.step}.csv')
            temp=directory/'curve.csv.tmp';pd.DataFrame(trainer.curve).to_csv(temp,index=False,lineterminator='\n');os.replace(temp,directory/'curve.csv')
        state.update(status='paused_signal' if STOP.is_set() else 'completed',steps=trainer.step,wall_seconds=prior.get('wall_seconds',0)+time.perf_counter()-begin,
                     cpu_seconds=prior.get('cpu_seconds',0)+time.process_time()-cpu_begin)
        if not STOP.is_set():
            expected=trainer.curve[-1]['val_score'];trainer.restore(directory/'checkpoints');actual=float(np.mean([row['score'] for row in validation(trainer,protocol,base)]));assert abs(actual-expected)<1e-10;state['reload_validation_error']=abs(actual-expected)
            current=json.loads((directory/'checkpoints/LATEST.json').read_text())['directory']
            import shutil
            for old in (directory/'checkpoints').glob('checkpoint_*'):
                if old.is_dir() and old.name!=current:shutil.rmtree(old)
        atomic_json(directory/'STATUS.json',state)
    except Exception as error:
        state.update(status='failed',failures=state['failures']+1,error=repr(error),steps=trainer.step if trainer else 0);atomic_json(directory/'STATUS.json',state);raise
    finally:
        lock.close()


def run(args):
    root,protocol,base,original=verify(args.root)
    if (root/'AUX_LOCK.json').exists() or (base/'FINAL_LOCK.json').exists():
        raise RuntimeError('Auxiliary training is sealed; cannot resume/reselect after lock')
    lock=(root/'PIPELINE.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic_json(root/'PID.json',{'pid':os.getpid(),'created':psutil.Process().create_time()})
    if args.jobs not in [1,2]:raise ValueError('At most2workers')
    tasks=sorted((root/'jobs').rglob('JOB.json'))
    if args.limit:tasks=tasks[:args.limit]
    def one(path):
        state=json.loads((path.parent/'STATUS.json').read_text()) if (path.parent/'STATUS.json').exists() else {}
        if state.get('status')=='completed' or STOP.is_set():return
        with (path.parent/'worker.log').open('a') as stream:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'_worker','--root',str(root),'--job',str(path)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            CHILDREN[str(path)]=child;code=child.wait();CHILDREN.pop(str(path),None)
        if code and not STOP.is_set():raise RuntimeError(str(path))
    with ThreadPoolExecutor(args.jobs) as executor:
        futures=[executor.submit(one,path) for path in tasks]
        for future in as_completed(futures):
            try:future.result()
            except Exception:signal_stop(None,None);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('plan');p.add_argument('--base',required=True);p.add_argument('--root',required=True)
    p=sub.add_parser('run');p.add_argument('--root',required=True);p.add_argument('--jobs',type=int,default=2);p.add_argument('--limit',type=int)
    p=sub.add_parser('_worker');p.add_argument('--root',required=True);p.add_argument('--job',required=True)
    p=sub.add_parser('status');p.add_argument('--root',required=True)
    for name in ['lock','confirm','summarize']:
        p=sub.add_parser(name);p.add_argument('--root',required=True)
        if name=='summarize':p.add_argument('--out',required=True)
    args=parser.parse_args();signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGINT,signal_stop)
    if args.command=='plan':plan(args)
    elif args.command=='run':run(args)
    elif args.command=='_worker':worker(args)
    elif args.command in ['lock','confirm','summarize']:
        from rebuild.auxiliary_final import lock, confirm, summarize
        root,protocol,base,original=verify(args.root)
        first=(base/'PIPELINE.lock').open('a');fcntl.flock(first,fcntl.LOCK_EX|fcntl.LOCK_NB)
        second=(root/'PIPELINE.lock').open('a');fcntl.flock(second,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command=='lock':lock(root,protocol,base,original,STOP.is_set)
        elif args.command=='confirm':confirm(root,protocol,base,original,STOP.is_set)
        else:summarize(root,protocol,base,original,Path(args.out))
    else:
        counts={};steps=0
        for path in Path(args.root).joinpath('jobs').rglob('JOB.json'):
            sp=path.parent/'STATUS.json';state=json.loads(sp.read_text()) if sp.exists() else {'status':'pending','steps':0};counts[state['status']]=counts.get(state['status'],0)+1;steps+=state.get('steps',0)
        print(json.dumps({'counts':counts,'steps':steps,'scope':'training status; not final inference/statistics'},indent=2))


if __name__=='__main__':main()
