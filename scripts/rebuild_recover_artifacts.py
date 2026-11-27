"""Repair derived validation/curve artifacts from a verified latest checkpoint.
Never changes weights, optimizer, replay, env or RNG. A missing scheduled validation
point may be recomputed with the frozen model, recorded as an explicit recovery event.
Run before resuming; requires the driver/worker locks, and refuses final-locked studies.
"""
import argparse
import copy
import datetime
import fcntl
import gzip
import json
import os
from pathlib import Path
import random
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from rebuild.io import atomic_json,sha
from rebuild.training import Trainer
from scripts.rebuild import checked,evaluate


def equal(a,b):
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[key],b[key]) for key in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def dataframe(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+'.recovery.tmp')
    pd.DataFrame(rows).to_csv(temporary,index=False,lineterminator='\n');os.replace(temporary,path)


def recover(root):
    root,protocol=checked(root)
    if (root/'FINAL_LOCK.json').exists():raise RuntimeError('No recovery mutation after final selection lock')
    lock=(root/'PIPELINE.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    events=[]
    for jobpath in sorted((root/'jobs').rglob('JOB.json')):
        directory=jobpath.parent;pointer_path=directory/'checkpoints/LATEST.json'
        if not pointer_path.exists():continue
        pointer=json.loads(pointer_path.read_text());generation=pointer_path.parent/pointer['directory'];job=json.loads(jobpath.read_text())
        for name,digest in pointer['files'].items():
            if sha(generation/name)!=digest:raise RuntimeError(f'Checkpoint hash differs: {directory}')
        with gzip.open(generation/'state.pt.gz','rb') as stream:original=torch.load(stream,weights_only=False,map_location='cpu')
        if original['identity']!=job['identity']:raise RuntimeError('Checkpoint/job identity mismatch')
        step=original['step'];curve=original['curve'];curve_path=directory/'curve.csv';val_file=directory/'validation'/f'steps_{step:09d}.csv'
        at_scheduled_boundary=step>0 and step%job['config']['train']['eval_every']==0
        has_point=bool(curve and curve[-1]['steps']==step)
        curve_missing=bool(curve) and (not curve_path.exists() or len(pd.read_csv(curve_path))!=len(curve))
        milestone=directory/'milestones'/str(step)
        milestone_missing=job['stage']=='pilot' and step in protocol['budget_milestones'] and not (milestone/'MANIFEST.json').exists()
        needs_validation=at_scheduled_boundary and (not has_point or not val_file.exists())
        if not (curve_missing or milestone_missing or needs_validation):continue
        worker_lock=(directory/'WORKER.lock').open('a');fcntl.flock(worker_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        trainer=Trainer(job['config'],job['algorithm'],job['seed'],root/'corpus',job['identity']);trainer.restore(directory/'checkpoints')
        if needs_validation:
            rng=(np.random.get_state(),random.getstate(),torch.get_rng_state())
            before_model=copy.deepcopy(trainer.model.policy.state_dict() if job['algorithm']=='PPO' else trainer.agent.net.state_dict())
            rows=evaluate(trainer,protocol,root/'corpus');score=float(np.mean([row['score'] for row in rows]))
            np.random.set_state(rng[0]);random.setstate(rng[1]);torch.set_rng_state(rng[2])
            after_model=trainer.model.policy.state_dict() if job['algorithm']=='PPO' else trainer.agent.net.state_dict()
            assert equal(before_model,after_model)
            if has_point:
                if abs(curve[-1]['val_score']-score)>1e-10:raise RuntimeError('Frozen-model validation no longer matches curve')
            else:
                trainer.curve.append({'steps':step,'val_score':score,'train_score_recent':float(np.mean(trainer.train_scores)) if trainer.train_scores else None,'train_episodes_recent':len(trainer.train_scores),'wall_seconds_this_attempt':None})
                new_pointer=trainer.snapshot(directory/'checkpoints')
                new_generation=directory/'checkpoints'/new_pointer['directory']
                with gzip.open(new_generation/'state.pt.gz','rb') as stream:updated=torch.load(stream,weights_only=False,map_location='cpu')
                assert all(equal(value,updated[key]) for key,value in original.items() if key!='curve'),'Recovery changed actual training state'
                pointer=new_pointer;generation=new_generation
            dataframe(val_file,rows)
        dataframe(curve_path,trainer.curve)
        if milestone_missing:
            milestone.mkdir(parents=True,exist_ok=True);name='model.zip' if job['algorithm']=='PPO' else 'model.pt';shutil.copy2(generation/name,milestone/name)
            atomic_json(milestone/'MANIFEST.json',{'steps':step,'model_sha256':sha(milestone/name),'validation_csv':str(val_file.relative_to(directory)),'validation_sha256':sha(val_file),'identity':job['identity'],'scope':'Recovered inference weights/raw from latest verified training checkpoint'})
        events.append({'job':str(jobpath.relative_to(root)),'step':step,'parent_checkpoint':original['identity'],'scheduled_validation_recomputed':needs_validation,'curve_recovered':True,'weights_optimizer_replay_env_rng_unchanged':True})
        worker_lock.close()
    if events:
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');atomic_json(root/'recovery'/f'{stamp}.json',{'script_sha256':sha(Path(__file__)),'events':events,'protocol_sha256':sha(root/'PROTOCOL.json')})
    print(json.dumps({'root':str(root),'jobs_repaired':len(events),'events':events},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',required=True);recover(parser.parse_args().root)
