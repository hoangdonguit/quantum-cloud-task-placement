"""Prepare/tune/train the isolated reduced study, never score final workloads.

One case, five training seeds, 25 jobs. One CPU worker, nice+10. Confirmation
requires a separate locked evaluator after parent final lock. Default is not to
train: explicitly choose a subcommand. Smoke roots cannot substitute for study.
"""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
import argparse
import copy
import csv
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from extensions.online import Request
from extensions.gym_env import EventPlacementEnv
from extensions.heuristics import candidates, choose
from extensions.cooperative import CooperativeTrainer
from extensions.checkpoint import save_boundary, restore_boundary
from scripts.extension_reduced_pilot import bank
from scripts.rebuild import checked
from rebuild.io import atomic_json, sha

FILES = ['extensions/event_queue.py', 'extensions/online.py', 'extensions/gym_env.py',
         'extensions/checkpoint.py', 'extensions/cooperative.py', 'extensions/heuristics.py',
         'scripts/extension_reduced_pilot.py', 'scripts/extension_study.py']


def environment(episodes, protocol, scenario):
    count = len(protocol['config']['node_names'])
    downtime = {node: [(0., 10.)] for node in range(count)} if scenario == 'downtime' else {}
    if scenario == 'downtime':downtime[0].append((100., 130.))
    return EventPlacementEnv(episodes, count, 'sjf' if scenario == 'sjf' else 'fifo', downtime,
                             protocol['config']['beta'], protocol['config']['t_max'])


def prepare(args):
    parent, original = checked(args.parent)
    args.out.mkdir(parents=True, exist_ok=False)
    config = copy.deepcopy(original['config']['env'])
    config['arrival_rate'] = .5
    protocol = {'version': 'reduced-event-study-v1', 'smoke': args.smoke,
                'scope': 'Reduced exploratory study; historical held-out groups previously exposed, not independent prospective confirmation',
                'parent_relative': os.path.relpath(parent, args.out.resolve()),
                'parent_protocol_sha256': sha(parent/'PROTOCOL.json'), 'config': config,
                'sources': {name: sha(ROOT/name) for name in FILES},
                'training_seeds': [4100] if args.smoke else list(range(4100, 4105)),
                'training_budget': 1024 if args.smoke else 49152,
                'train_workloads': list(range(73000, 73004 if args.smoke else 73128)),
                'validation_workloads': list(range(84000, 84003 if args.smoke else 84020)),
                'evaluation_workloads': list(range(96000, 96100)),
                'training_cells': [{'algorithm': 'PPO', 'scenario': s} for s in ['fifo', 'sjf']]+[
                    {'algorithm': mode, 'scenario': 'fifo'} for mode in ['local_bids', 'global_bids', 'categorical']],
                'downtime': 'Frozen FIFO PPO only, initial all-node outage[0,10) plus node0[100,130); running tasks finish, no migration',
                'gamma': 1., 'selection': 'Fixed final budget; no checkpoint or hyperparameter selection by final scores',
                'ppo': {'n_steps': 128, 'batch_size': 64, 'n_epochs': 4, 'learning_rate': .0003, 'gamma': 1., 'clip_range': .2, 'ent_coef': .01},
                'network': [64, 64], 'cooperative': 'Custom A2C-style rollout32,lr3e-4,gamma1,entropy.01,value.5,gradclip.5',
                'baseline_candidates': candidates(),
                'metrics': ['score', 'mean_T', 'mean_wait', 'mean_exec', 'max_wait', 'completed_tasks'],
                'inference': 'Primary deterministic as engineering pilot; stochastic arbiter not retained at evaluation; report fallback counts',
                'statistics': {'sampling': '5 paired training-seed means conditional on same100 workloads; no500 independent samples',
                               'ci': 'crossed seed/workload bootstrap5000,95%unadjusted',
                               'families': {'queue': 'single paired FIFO-vs-SJF PPO contrast',
                                            'marl': 'Holm2: local_bids vs global_bids and categorical',
                                            'baseline': 'Holm4: PPO FIFO/SJF and frozen-downtime vs frozen/retuned selected baseline'},
                               'limitations': '5 seeds has low power; no equivalence claim and no generalization beyond this case'},
                'resources': 'One worker/one torch-BLAS thread/nice+10; never starts parent jobs',
                'final_gate': 'All25 jobs complete, baseline selection locked and parent FINAL_LOCK exists before scoring historical confirmation'}
    atomic_json(args.out/'PROTOCOL.json', protocol)
    (args.out/'PROTOCOL.sha256').write_text(sha(args.out/'PROTOCOL.json')+'\n')
    for name, digest in protocol['sources'].items():
        dest = args.out/'source_snapshot'/name
        dest.parent.mkdir(parents=True, exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
        assert sha(dest) == digest
    inputs = {split: [[asdict(r) for r in episode] for episode in bank(parent, config, split, protocol[key])]
              for split, key in [('train', 'train_workloads'), ('val', 'validation_workloads')]}
    atomic_json(args.out/'BANKS.json', inputs)
    atomic_json(args.out/'INPUT_MANIFEST.json', {'banks_sha256': sha(args.out/'BANKS.json'),
                'parent_protocol_sha256': protocol['parent_protocol_sha256'], 'scope': 'Only train and validation feature pools opened'})
    print('Prepared', args.out, 'jobs', len(protocol['training_cells'])*len(protocol['training_seeds']))


def verify(root):
    root = root.resolve()
    protocol = json.loads((root/'PROTOCOL.json').read_text())
    if sha(root/'PROTOCOL.json') != (root/'PROTOCOL.sha256').read_text().strip():raise ValueError('Protocol changed')
    for name, digest in protocol['sources'].items():
        if sha(ROOT/name) != digest:raise ValueError(f'Source changed: {name}')
    parent, _ = checked(root/protocol['parent_relative'])
    if sha(parent/'PROTOCOL.json') != protocol['parent_protocol_sha256']:raise ValueError('Parent changed')
    if sha(root/'BANKS.json') != json.loads((root/'INPUT_MANIFEST.json').read_text())['banks_sha256']:raise ValueError('Banks changed')
    data = json.loads((root/'BANKS.json').read_text())
    banks = {key: [[Request(**r) for r in episode] for episode in episodes] for key, episodes in data.items()}
    return protocol, banks


def tune(root, protocol, banks):
    if (root/'BASELINE_SELECTION.json').exists():
        print('Baseline selection already exists; retained unchanged.');return
    rows = []
    selections = {}
    for scenario in ['fifo', 'sjf', 'downtime']:
        aggregate = []
        for index, candidate in enumerate(protocol['baseline_candidates']):
            scores = []
            for seed, episode in zip(protocol['validation_workloads'], banks['val']):
                env = environment([episode], protocol, scenario);env.reset(seed=0)
                while not env.sim.done:env.step(choose(env.sim, candidate))
                result = env.sim.metrics();scores.append(result['score'])
                rows.append({'scenario': scenario, 'candidate': index, 'workload_seed': seed, **result})
            aggregate.append(float(np.mean(scores)))
        winner = max(range(len(aggregate)), key=lambda i: (aggregate[i], -i))
        selections[scenario] = {'candidate': winner, 'policy': protocol['baseline_candidates'][winner], 'validation_mean': aggregate[winner]}
    with (root/'baseline_validation.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n');writer.writeheader();writer.writerows(rows)
    atomic_json(root/'BASELINE_SELECTION.json', {'protocol_sha256': sha(root/'PROTOCOL.json'),
                'raw_sha256': sha(root/'baseline_validation.csv'), 'selected': selections, 'selection_split': 'val'})
    print('Baseline selection locked from validation, scenarios:', list(selections))


def train(root, protocol, banks, limit):
    selection = json.loads((root/'BASELINE_SELECTION.json').read_text())
    if selection['protocol_sha256'] != sha(root/'PROTOCOL.json') or selection['raw_sha256'] != sha(root/'baseline_validation.csv'):raise ValueError('Selection corrupt')
    if (root/'FINAL_LOCK.json').exists():raise ValueError('Study finally locked; training forbidden')
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGINT, stop);signal.signal(signal.SIGTERM, stop)
    count = 0
    for cell in protocol['training_cells']:
        for seed in protocol['training_seeds']:
            if stopped or (limit is not None and count >= limit):return
            directory = root/'jobs'/cell['scenario']/cell['algorithm']/f'seed{seed}'
            directory.mkdir(parents=True, exist_ok=True)
            if (directory/'COMPLETE.json').exists():continue
            job = {'cell': cell, 'seed': seed, 'protocol_sha256': sha(root/'PROTOCOL.json'), 'baseline_selection_sha256': sha(root/'BASELINE_SELECTION.json')}
            if (directory/'JOB.json').exists():
                if json.loads((directory/'JOB.json').read_text()) != job:raise ValueError('Job/selection binding changed')
            else:atomic_json(directory/'JOB.json', job)
            env = environment(banks['train'], protocol, cell['scenario'])
            pointer = directory/'LATEST.json'
            latest = None
            if pointer.exists():
                record = json.loads(pointer.read_text());latest = directory/record['directory']
                if sha(latest/'MANIFEST.json') != record['manifest_sha256']:raise ValueError('Manifest changed')
            if cell['algorithm'] == 'PPO':
                model = restore_boundary(env, latest) if latest else MaskablePPO('MlpPolicy', env, policy_kwargs={'net_arch': protocol['network']}, seed=seed, device='cpu', **protocol['ppo'])
            else:
                model = CooperativeTrainer(env, cell['algorithm'], seed)
                if latest:model.restore(latest)
            start = time.perf_counter()
            steps = lambda: model.num_timesteps if cell['algorithm'] == 'PPO' else model.steps
            while steps() < protocol['training_budget'] and not stopped:
                chunk = min(512, protocol['training_budget']-steps())
                if cell['algorithm'] == 'PPO':model.learn(chunk, reset_num_timesteps=steps() == 0)
                else:model.advance(steps()+chunk)
                generation = directory/f'checkpoint_{steps():09d}_{os.getpid()}'
                if cell['algorithm'] == 'PPO':save_boundary(model, env, generation)
                else:model.save(generation)
                atomic_json(pointer, {'directory': generation.name, 'manifest_sha256': sha(generation/'MANIFEST.json')})
                atomic_json(directory/'STATUS.json', {'status': 'paused' if stopped else 'running', 'steps': steps(), 'wall_seconds_this_attempt': time.perf_counter()-start})
            if steps() == protocol['training_budget']:
                atomic_json(directory/'COMPLETE.json', {'steps': steps(), 'latest_sha256': sha(pointer), 'scope': 'training complete; final evaluation pending'})
                atomic_json(directory/'STATUS.json', {'status': 'completed_training', 'steps': steps(), 'wall_seconds_this_attempt': time.perf_counter()-start})
                print(cell, seed, 'training complete', flush=True)
                count += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'tune', 'train', 'check'])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    os.nice(10);torch.set_num_threads(1)
    if args.command == 'prepare':
        if args.parent is None:parser.error('--parent required')
        prepare(args);return
    protocol, banks = verify(args.out)
    if args.command == 'check':print('Source/input/protocol verified; smoke=', protocol['smoke']);return
    lock = (args.out/'RUN.lock').open('a');fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.command == 'tune':tune(args.out, protocol, banks)
    else:train(args.out, protocol, banks, args.limit)


if __name__ == '__main__':main()
