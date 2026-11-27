"""Bounded throughput/snapshot probe using real pilot hyperparameters.

Each algorithm/anchor runs in a fresh process for10k steps; validation only.
These engineering runs cannot select hyperparameters or enter main statistics.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key] = '1'

from rebuild.io import atomic_json, code_fingerprint, sha


def worker(args):
    from scripts.rebuild import checked, evaluate
    from src.config import build_ladder
    from rebuild.training import Trainer
    root,protocol = checked(args.root)
    config = next(case['cfg'] for case in build_ladder(protocol['config']) if case['name']==args.case)
    output = args.out/args.case/args.algorithm
    output.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    trainer = Trainer(config,args.algorithm,7210,root/'corpus','resource-probe-not-research')
    initialized = time.monotonic()
    trainer.advance(10000)
    trained = time.monotonic()
    evaluate(trainer,protocol,root/'corpus')
    evaluated = time.monotonic()
    trainer.snapshot(output/'checkpoints')
    finished = time.monotonic()
    row = {'case':args.case,'algorithm':args.algorithm,'steps':10000,
           'constructor_seconds':initialized-start,'training_seconds':trained-initialized,
           'validation_seconds':evaluated-trained,'snapshot_seconds':finished-evaluated,
           'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
           'snapshot_bytes':sum(p.stat().st_size for p in (output/'checkpoints').rglob('*') if p.is_file()),
           'replay_array_payload_bytes':sum(getattr(trainer.replay,key).nbytes for key in ['s','s2','m2','a','r','d','g']) if args.algorithm!='PPO' else None,
           'replay_filled_transitions':trainer.replay.n if args.algorithm!='PPO' else None}
    atomic_json(output/'RESULT.json',row)
    print(json.dumps(row),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--algorithm',choices=['PPO','DQN','DDQN3'])
    parser.add_argument('--case')
    args = parser.parse_args()
    if args.algorithm:
        worker(args)
        return
    args.out.mkdir(parents=True,exist_ok=False)
    fingerprint,source = code_fingerprint()
    atomic_json(args.out/'PROTOCOL.json',{'scope':'engineering resource measurement only',
                'base_protocol_sha256':sha(Path(args.root)/'PROTOCOL.json'),
                'execution_fingerprint':fingerprint,'source':source,
                'script_sha256':sha(Path(__file__)),'steps_per_run':10000,'seed':7210,
                'timeout_per_worker_seconds':180})
    for case in ['base','rate_r0.5','tasks_t600']:
        for algorithm in ['PPO','DQN','DDQN3']:
            command = [sys.executable,str(Path(__file__).resolve()),'--root',args.root,'--out',str(args.out),
                       '--algorithm',algorithm,'--case',case]
            with (args.out/f'{case}_{algorithm}.log').open('w') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
            print(case,algorithm,'complete',flush=True)
    if code_fingerprint()[0]!=fingerprint:
        raise RuntimeError('Source changed during probe; keep outputs as version-mixed diagnostics only')
    atomic_json(args.out/'COMPLETE.json',{'runs':9,'steps':90000,
                'scope':'sequential isolated-process measurements; 10k does not fill50k replay; full replay payload is theoretical allocation, not measured full occupancy peak',
                'files':{str(p.relative_to(args.out)):sha(p) for p in args.out.rglob('*') if p.is_file()}})


if __name__=='__main__':
    main()
