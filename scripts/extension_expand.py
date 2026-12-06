"""Six-worker post-result extension; separate roots, immutable source/banks.

prepare -> check -> probe (six full-bank jobs to4096) -> run (120jobs to49152).
run performs TRAINING ONLY. Evaluation/statistics require a separate locked stage.
One CPU thread per worker; SIGINT/SIGTERM finishes current4096-step chunk and saves.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
import argparse
import copy
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import psutil
from rebuild.io import atomic_json,sha
from scripts.rebuild import checked
from scripts.extension_study import FILES,environment,verify,tune
from scripts.extension_reduced_pilot import bank

STOP=False


def stop(signum,frame):
    global STOP
    STOP=True


def emit(root,message):
    line=time.strftime('%H:%M:%S')+' '+message
    print(line,flush=True)
    with (root/'run.log').open('a') as stream:stream.write(line+'\n')


def prepare(args):
    parent,original=checked(args.parent)
    if json.loads((parent/'FULL_STATUS.json').read_text()).get('status')!='completed_results_pending_review':
        raise ValueError('Parent run must finish before preparing expanded study')
    design=json.loads((ROOT/'configs/extension_expand_20261202.json').read_text())
    template=json.loads((ROOT/'results/extensions_20261201_reduced_study_v1/PROTOCOL.json').read_text())
    args.root.mkdir(parents=True,exist_ok=False)
    names=FILES+['scripts/extension_expand.py','configs/extension_expand_20261202.json']
    sources={name:sha(ROOT/name) for name in names}
    master={'version':'expanded-event-study-v1','scope':'Post-result exploratory historical evaluation; not independent confirmation',
            'parent_relative':os.path.relpath(parent,args.root.resolve()),'parent_protocol_sha256':sha(parent/'PROTOCOL.json'),
            'template_protocol_sha256':sha(ROOT/'results/extensions_20261201_reduced_study_v1/PROTOCOL.json'),
            'sources':sources,'cases':design['case_configs'],'cells':design['cells_per_case'],'seeds':design['training_seeds'],
            'budget':design['training_steps_per_job'],'workers':6,'threads':1,'checkpoint_every':4096,
            'train_workloads':list(range(76000,76128)),'validation_workloads':list(range(85000,85020)),
            'evaluation_workloads':list(range(97000,97100)),
            'family_sizes':{'queue':2,'marl':4,'downtime_retraining':2,'baseline':16},
            'family_definition':'Per case queueSJF−FIFO; MARLlocal−global/local−categorical; downtime trained−frozen;7learned conditions vs retuned selected plus frozenPPO downtime vs frozen baseline',
            'tail_definition':'Per-workload p95/p99 flow; task-length tercile cutoffs from minimum feasible runtime on TRAIN bank; report tail and fallback without selection',
            'inference':'Deterministic, same protocol as reduced study; report arbiter/fallback limitations',
            'resources':'6processes;1torch/BLASthread each;nice5;checkpoint at update boundaries;freeRAM>=10GiB at launch',
            'intent':'No algorithm/hyperparameter changes or tuning after final evaluation. Fixed budget and final checkpoint.',
            'statistics':'Paired10trainingseed means conditional on100fixedworkloads;crossedbootstrap5000/95%unadjusted;Holm per new family;no pooling old p-values'}
    atomic_json(args.root/'PROTOCOL.json',master)
    (args.root/'PROTOCOL.sha256').write_text(sha(args.root/'PROTOCOL.json')+'\n')
    for name,digest in sources.items():
        path=args.root/'source_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((ROOT/name).read_bytes());assert sha(path)==digest
    jobs=[]
    import numpy as np
    for case in master['cases']:
        child=args.root/'cases'/case['name'];child.mkdir(parents=True)
        config=copy.deepcopy(original['config']['env']);config.update({key:case[key] for key in ['n_tasks','arrival_rate']})
        protocol=copy.deepcopy(template)
        protocol.update(version='expanded-event-child-v1',smoke=False,scope=master['scope'],
                        parent_relative=os.path.relpath(parent,child.resolve()),config=config,sources=sources,
                        training_seeds=master['seeds'],training_budget=master['budget'],training_cells=master['cells'],
                        train_workloads=master['train_workloads'],validation_workloads=master['validation_workloads'],
                        evaluation_workloads=master['evaluation_workloads'],statistics={'master_protocol':str(args.root/'PROTOCOL.json')},
                        downtime="Retrained PPO and frozen FIFO PPO; initial all-node[0,10), node0[100,130);nonpreemptive",
                        resources=master['resources'],final_gate="All120master jobs complete;new model/baseline/evaluator lock before scoring")
        atomic_json(child/'PROTOCOL.json',protocol);(child/'PROTOCOL.sha256').write_text(sha(child/'PROTOCOL.json')+'\n')
        inputs={split:[[asdict(r) for r in episode] for episode in bank(parent,config,split,master[key])]
                for split,key in [('train','train_workloads'),('val','validation_workloads')]}
        atomic_json(child/'BANKS.json',inputs)
        atomic_json(child/'INPUT_MANIFEST.json',{'banks_sha256':sha(child/'BANKS.json'),'parent_protocol_sha256':sha(parent/'PROTOCOL.json'),
                    'scope':'Train/validation only;historical confirmation not opened'})
        lengths=[min(d for d,valid in zip(r['durations'],r['feasible']) if valid) for episode in inputs['train'] for r in episode]
        atomic_json(child/'TASK_STRATA.json',{'train_runtime_terciles':np.quantile(lengths,[1/3,2/3]).tolist(),
                    'banks_sha256':sha(child/'BANKS.json'),'units':'simulated seconds,minimum feasible runtime','scope':'Frozen training-derived thresholds'})
        protocol,banks=verify(child)
        tune(child,protocol,banks)
        for cell in master['cells']:
            for seed in master['seeds']:
                jobs.append({'case':case['name'],**cell,'seed':seed,'target':master['budget']})
        emit(args.root,case['name']+' banks/baseline ready')
    atomic_json(args.root/'JOBS.json',jobs)
    bindings={}
    for case in master['cases']:
        child=args.root/'cases'/case['name']
        bindings[case['name']]={name:sha(child/name) for name in ['PROTOCOL.json','PROTOCOL.sha256','BANKS.json','INPUT_MANIFEST.json','TASK_STRATA.json','BASELINE_SELECTION.json','baseline_validation.csv']}
    atomic_json(args.root/'PREPARED.json',{'protocol_sha256':sha(args.root/'PROTOCOL.json'),'jobs_sha256':sha(args.root/'JOBS.json'),'cases':bindings,'jobs':len(jobs)})
    emit(args.root,f'Prepared {len(jobs)} jobs; no scientific training started')


def check(root,case=None):
    p=json.loads((root/'PROTOCOL.json').read_text());ready=json.loads((root/'PREPARED.json').read_text())
    if sha(root/'PROTOCOL.json')!=(root/'PROTOCOL.sha256').read_text().strip() or sha(root/'PROTOCOL.json')!=ready['protocol_sha256']:raise ValueError('Master protocol changed')
    if sha(root/'JOBS.json')!=ready['jobs_sha256']:raise ValueError('Job inventory changed')
    for name,digest in p['sources'].items():
        if sha(ROOT/name)!=digest:raise ValueError(f'Source changed: {name}')
    parent,_=checked(root/p['parent_relative'])
    if sha(parent/'PROTOCOL.json')!=p['parent_protocol_sha256']:raise ValueError('Parent changed')
    for label,files in ready['cases'].items():
        if case is not None and label!=case:continue
        for name,digest in files.items():
            if sha(root/'cases'/label/name)!=digest:raise ValueError(f'Input changed: {label}/{name}')
    return p,json.loads((root/'JOBS.json').read_text())


def directory(root,job):
    return root/'cases'/job['case']/'jobs'/job['scenario']/job['algorithm']/f"seed{job['seed']}"


def worker(args):
    import torch
    from sb3_contrib import MaskablePPO
    from extensions.cooperative import CooperativeTrainer
    from extensions.checkpoint import save_boundary,restore_boundary
    torch.set_num_threads(1);os.nice(5)
    job=json.loads(args.job)
    master,inventory=check(args.root,job['case'])
    if job not in inventory:raise ValueError('Job not in sealed inventory')
    if (args.root/'FINAL_LOCK.json').exists():raise ValueError('Final lock forbids training')
    if args.target is not None and args.target not in [4096,8192]:raise ValueError('Only predeclared engineering probe targets supported')
    child=args.root/'cases'/job['case'];protocol,banks=verify(child)
    dest=directory(args.root,job);dest.mkdir(parents=True,exist_ok=True)
    with (dest/'WORKER.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        binding={'job':job,'protocol_sha256':sha(args.root/'PROTOCOL.json'),'selection_sha256':sha(child/'BASELINE_SELECTION.json')}
        if (dest/'JOB.json').exists():
            if json.loads((dest/'JOB.json').read_text())!=binding:raise ValueError('Job binding changed')
        else:atomic_json(dest/'JOB.json',binding)
        if (dest/'COMPLETE.json').exists():return
        previous=json.loads((dest/'STATUS.json').read_text()) if (dest/'STATUS.json').exists() else {}
        if previous.get('failures',0)>=3:raise ValueError('Three failures; diagnose before retry')
        start=time.perf_counter();model=None
        try:
            env=environment(banks['train'],protocol,job['scenario']);latest=None
            if (dest/'LATEST.json').exists():
                pointer=json.loads((dest/'LATEST.json').read_text());latest=dest/pointer['directory']
                if sha(latest/'MANIFEST.json')!=pointer['manifest_sha256']:raise ValueError('Checkpoint manifest changed')
            if job['algorithm']=='PPO':
                model=restore_boundary(env,latest) if latest else MaskablePPO('MlpPolicy',env,seed=job['seed'],device='cpu',policy_kwargs={'net_arch':protocol['network']},**protocol['ppo'])
            else:
                model=CooperativeTrainer(env,job['algorithm'],job['seed'])
                if latest:model.restore(latest)
            steps=lambda:model.num_timesteps if job['algorithm']=='PPO' else model.steps
            target=min(args.target or job['target'],job['target'])
            while steps()<target and not STOP:
                chunk=min(master['checkpoint_every'],target-steps())
                if job['algorithm']=='PPO':model.learn(chunk,reset_num_timesteps=steps()==0)
                else:model.advance(steps()+chunk)
                generation=dest/f'checkpoint_{steps():09d}_{os.getpid()}'
                if job['algorithm']=='PPO':save_boundary(model,env,generation)
                else:model.save(generation)
                atomic_json(dest/'LATEST.json',{'directory':generation.name,'manifest_sha256':sha(generation/'MANIFEST.json')})
                atomic_json(dest/'STATUS.json',{'status':'running','steps':steps(),'pid':os.getpid(),'failures':previous.get('failures',0)})
                print(f"{job['case']}/{job['scenario']}/{job['algorithm']}_s{job['seed']} {steps()}/{job['target']}",flush=True)
            state={'status':'completed_training' if steps()==job['target'] else ('paused_signal' if STOP else 'paused_budget'),
                   'steps':steps(),'target':job['target'],'failures':previous.get('failures',0),
                   'wall_seconds':previous.get('wall_seconds',0)+time.perf_counter()-start,
                   'peak_rss_bytes':psutil.Process().memory_info().rss,'threads':torch.get_num_threads()}
            atomic_json(dest/'STATUS.json',state)
            if steps()==job['target']:atomic_json(dest/'COMPLETE.json',{'job_sha256':sha(dest/'JOB.json'),'latest_sha256':sha(dest/'LATEST.json'),'steps':steps(),'scope':'Training only;final evaluation pending'})
        except Exception as error:
            atomic_json(dest/'STATUS.json',{'status':'failed','failures':previous.get('failures',0)+1,'error':repr(error),'traceback':traceback.format_exc()})
            raise


def run(args,probe=False):
    p,jobs=check(args.root)
    if (args.root/'FINAL_LOCK.json').exists():raise ValueError('Study finally locked; no training allowed')
    if psutil.virtual_memory().available<10*1024**3:raise ValueError('Six workers need10GiB available RAM')
    if psutil.disk_usage(str(args.root)).free<15*1024**3:raise ValueError('Need15GiB disk reserve')
    lock=(args.root/'RUN.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    probe_target=args.target or 4096
    if probe and probe_target not in [4096,8192]:raise ValueError('Probe targets:4096/8192')
    if probe:jobs=[j for j in jobs if j['case']=='rate05_tasks600' and j['seed']==p['seeds'][0]]
    pending=[]
    for job in jobs:
        dest=directory(args.root,job)
        if (dest/'COMPLETE.json').exists():
            complete=json.loads((dest/'COMPLETE.json').read_text());pointer=json.loads((dest/'LATEST.json').read_text())
            if complete['latest_sha256']!=sha(dest/'LATEST.json') or sha(dest/pointer['directory']/'MANIFEST.json')!=pointer['manifest_sha256']:raise ValueError('Completed job changed')
            manifest=json.loads((dest/pointer['directory']/'MANIFEST.json').read_text())
            for name,digest in manifest['files'].items():
                if sha(dest/pointer['directory']/name)!=digest:raise ValueError('Completed checkpoint bytes changed')
            continue
        if probe and (dest/'STATUS.json').exists() and json.loads((dest/'STATUS.json').read_text()).get('steps',0)>=probe_target:continue
        pending.append(job)
    active=[];index=0;failure=None;start=time.monotonic();samples=[]
    emit(args.root,f"{'probe' if probe else 'train'}: {len(pending)} unfinished jobs;6workers/1thread")
    try:
        while active or index<len(pending):
            if STOP:break
            while len(active)<6 and index<len(pending):
                job=pending[index];index+=1;dest=directory(args.root,job);dest.mkdir(parents=True,exist_ok=True)
                command=[sys.executable,str(Path(__file__).resolve()),'_worker','--root',str(args.root),'--job',json.dumps(job)]
                if probe:command+=['--target',str(probe_target)]
                with (dest/'worker.log').open('a') as stream:child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                active.append((job,child))
            for job,child in active[:]:
                code=child.poll()
                if code is None:continue
                active.remove((job,child))
                if code:failure=f'Worker failed:{job};see worker.log';break
                emit(args.root,f"{job['case']}/{job['scenario']}/{job['algorithm']}_s{job['seed']} {'probe_saved' if probe else 'done'}")
            sample={'elapsed':time.monotonic()-start,'available_ram':psutil.virtual_memory().available,
                    'temperatures':{k:[x.current for x in v] for k,v in psutil.sensors_temperatures().items()}}
            if probe:samples.append(sample)
            atomic_json(args.root/'RUN_STATUS.json',{'status':'running','phase':'probe' if probe else 'training','controller_pid':os.getpid(),
                        'queued':len(pending)-index,'active':len(active),'latest_resource':sample})
            if failure:break
            if sample['available_ram']<2*1024**3:failure='RAM below2GiB;checkpoint-safe pause';break
            time.sleep(1)
    finally:
        for _,child in active:
            if child.poll() is None:child.send_signal(signal.SIGTERM)
        for _,child in active:child.wait()
        state={'status':'failed' if failure else ('paused' if STOP else ('probe_complete' if probe else 'training_complete_pending_evaluation')),
               'phase':'probe' if probe else 'training','elapsed_seconds':time.monotonic()-start,'error':failure}
        atomic_json(args.root/'RUN_STATUS.json',state)
        if probe:
            atomic_json(args.root/f'RESOURCE_PROBE_{probe_target}.json',{**state,'samples':samples,'target':probe_target})
            atomic_json(args.root/'RESOURCE_PROBE.json',{**state,'samples':samples,'target':probe_target})
        emit(args.root,state['status'])
    if failure:raise RuntimeError(failure)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','check','probe','run','status','_worker'])
    parser.add_argument('--root',required=True,type=Path);parser.add_argument('--parent',type=Path)
    parser.add_argument('--job');parser.add_argument('--target',type=int)
    args=parser.parse_args();signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    if args.command=='prepare':
        if args.parent is None:parser.error('--parent required')
        prepare(args)
    elif args.command=='check':p,j=check(args.root);print('Verified',len(j),'jobs, protocol, sources, banks and validation baselines')
    elif args.command=='_worker':worker(args)
    elif args.command in ['run','probe']:run(args,args.command=='probe')
    else:
        counts={};steps=0
        for path in (args.root/'cases').rglob('jobs/*/*/seed*/STATUS.json'):
            state=json.loads(path.read_text());label=state['status'];counts[label]=counts.get(label,0)+1;steps+=state.get('steps',0)
        print(json.dumps({'status_counts':counts,'recorded_steps':steps,'note':'Jobs withoutSTATUS are pending;total120'},indent=2))


if __name__=='__main__':main()
