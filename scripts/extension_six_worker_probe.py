"""Bounded six-worker engineering resource probe, no scientific selection.

Each worker uses one CPU thread and eight train workloads at tasks600/rate0.5.
No validation/confirmation scoring; 2048 steps/worker. Outputs are not study models.
"""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name] = '1'
import argparse
import copy
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import psutil
from rebuild.io import atomic_json,sha

MODES = ['PPO_fifo','PPO_sjf','PPO_downtime','local_bids','global_bids','categorical']


def worker(args):
    import resource
    import torch
    from sb3_contrib import MaskablePPO
    from scripts.rebuild import checked
    from scripts.extension_reduced_pilot import bank
    from extensions.gym_env import EventPlacementEnv
    from extensions.cooperative import CooperativeTrainer
    torch.set_num_threads(1)
    os.nice(5)
    parent,protocol = checked(args.parent)
    config = copy.deepcopy(protocol['config']['env']);config['n_tasks']=600;config['arrival_rate']=.5
    start = time.perf_counter()
    episodes = bank(parent,config,'train',range(75000,75008))
    downtime = {n:[(0.,10.)] for n in range(5)} if args.worker=='PPO_downtime' else {}
    env = EventPlacementEnv(episodes,5,'sjf' if args.worker=='PPO_sjf' else 'fifo',downtime)
    stopped=False
    def stop(signum,frame):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    if args.worker.startswith('PPO'):
        model=MaskablePPO('MlpPolicy',env,n_steps=128,batch_size=64,n_epochs=4,learning_rate=.0003,
                          gamma=1.,ent_coef=.01,policy_kwargs={'net_arch':[64,64]},seed=4300,device='cpu')
        while model.num_timesteps<2048 and not stopped:
            model.learn(512,reset_num_timesteps=model.num_timesteps==0)
        steps=model.num_timesteps
    else:
        model=CooperativeTrainer(env,args.worker,4300)
        while model.steps<2048 and not stopped:model.advance(model.steps+512)
        steps=model.steps
    atomic_json(args.out/f'{args.worker}.json',{'mode':args.worker,'steps':steps,'wall_seconds':time.perf_counter()-start,
                'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                'status':'paused' if stopped else 'completed_resource_probe','threads':torch.get_num_threads()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--worker',choices=MODES)
    args=parser.parse_args()
    if args.worker:worker(args);return
    if psutil.virtual_memory().available<10*1024**3:raise RuntimeError('Need10GiB available RAM for six-worker probe')
    args.out.mkdir(parents=True,exist_ok=False)
    atomic_json(args.out/'PROTOCOL.json',{'scope':'Engineering only,6x2048train steps;not efficacy','modes':MODES,
                'threads_per_worker':1,'tasks':600,'source_sha256':sha(Path(__file__)),
                'parent_protocol_sha256':sha(args.parent/'PROTOCOL.json')})
    children=[];samples=[];start=time.monotonic();stop=False
    def stopped(signum,frame):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,stopped);signal.signal(signal.SIGINT,stopped)
    try:
        for mode in MODES:
            with (args.out/f'{mode}.log').open('a') as stream:
                children.append(subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--parent',str(args.parent),
                                '--out',str(args.out),'--worker',mode],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in children):
            samples.append({'elapsed':time.monotonic()-start,'ram_available':psutil.virtual_memory().available,
                            'temperatures':{name:[x.current for x in entries] for name,entries in psutil.sensors_temperatures().items()}})
            if stop or time.monotonic()-start>180:break
            time.sleep(1)
    finally:
        for child in children:
            if child.poll() is None:child.send_signal(signal.SIGTERM)
        for child in children:child.wait()
    result={'elapsed_seconds':time.monotonic()-start,'exit_codes':[p.returncode for p in children],
            'workers':[json.loads((args.out/f'{mode}.json').read_text()) for mode in MODES if (args.out/f'{mode}.json').exists()],
            'samples':samples,'scope':'Short resource probe,not sustained thermal or scientific-performance validation'}
    atomic_json(args.out/'RESULT.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))
    if any(p.returncode for p in children):raise RuntimeError('Probe failed; inspect worker logs')


if __name__=='__main__':main()
