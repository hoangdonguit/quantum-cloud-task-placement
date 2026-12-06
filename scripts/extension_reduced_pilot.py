"""Resumable engineering pilot on historical train/validation groups.

Three single-agent environments, one seed, bounded budget. Not a final study or
MARL experiment. One CPU thread, nice +10. Long study remains gated on protocol.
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
import torch
from sb3_contrib import MaskablePPO
from extensions.online import Request
from extensions.gym_env import EventPlacementEnv
from extensions.checkpoint import save_boundary, restore_boundary
from rebuild.factory import simulator
from rebuild.io import atomic_json, sha
from scripts.rebuild import checked


def bank(root, config, split, seeds):
    episodes = []
    for seed in seeds:
        sim = simulator(config, split, root/'corpus')
        sim.reset(sim.make_workload(seed))
        episode = []
        while sim.i < sim.n:
            view = sim.view()
            episode.append(Request(sim.i, float(sim.arrival[sim.i]),
                                   tuple(float(x) if allowed else 1. for x, allowed in zip(view['exec'], view['feas'])),
                                   tuple(float(x) for x in view['frel']), tuple(bool(x) for x in view['feas'])))
            node = min((i for i, allowed in enumerate(view['feas']) if allowed), key=lambda i: (view['exec'][i], i))
            sim.step(node)
        episodes.append(episode)
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--steps', type=int, choices=[2048, 8192], default=2048)
    args = parser.parse_args()
    os.nice(10)
    torch.set_num_threads(1)
    root, original = checked(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out/'RUN.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = copy.deepcopy(original['config']['env'])
    config['arrival_rate'] = .5
    sources = {name: sha(ROOT/name) for name in ['extensions/event_queue.py', 'extensions/online.py', 'extensions/gym_env.py', 'extensions/checkpoint.py', 'scripts/extension_reduced_pilot.py']}
    protocol = {'scope': 'Engineering pilot only; no scientific confirmation; no MARL implementation yet',
                'parent_sha256': sha(root/'PROTOCOL.json'), 'sources': sources, 'steps': args.steps,
                'train_seed': 4100, 'train_workloads': list(range(72000, 72008)), 'val_workloads': list(range(82000, 82003)),
                'config': config, 'scenarios': ['fifo', 'sjf', 'downtime'], 'workers': 1, 'threads': 1,
                'reward': 'completion-time episode-normalized score; gamma1',
                'selection': 'No model/hyperparameter selection from these pilot results; historical groups remain retrospective',
                'hyperparameters': {'n_steps': 128, 'batch_size': 64, 'n_epochs': 4, 'learning_rate': .0003, 'gamma': 1., 'clip_range': .2, 'ent_coef': .01, 'net_arch': [64, 64]}}
    path = args.out/'PROTOCOL.json'
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError('Pilot source/config changed; use a new output version')
    else:
        atomic_json(path, protocol)  # Persist before any policy training/evaluation.
    train = bank(root, config, 'train', protocol['train_workloads'])
    validation = bank(root, config, 'val', protocol['val_workloads'])
    inputs = {'train': [[asdict(r) for r in ep] for ep in train], 'val': [[asdict(r) for r in ep] for ep in validation]}
    input_path = args.out/'INPUTS.json'
    if input_path.exists():
        if json.loads(input_path.read_text()) != json.loads(json.dumps(inputs)):
            raise ValueError('Workload content changed')
    else:atomic_json(input_path, inputs)
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    start = time.perf_counter()
    for name in protocol['scenarios']:
        if stopped:break
        output = args.out/name
        output.mkdir(exist_ok=True)
        if (output/'COMPLETE.json').exists():continue
        downtime = {n: [(0., 10.)] for n in range(len(config['node_names']))} if name == 'downtime' else {}
        env = EventPlacementEnv(train, len(config['node_names']), 'sjf' if name == 'sjf' else 'fifo', downtime, config['beta'], config['t_max'])
        pointer = output/'LATEST.json'
        if pointer.exists():
            generation = json.loads(pointer.read_text())
            model = restore_boundary(env, output/generation['directory'])
        else:
            hp = protocol['hyperparameters'].copy()
            network = hp.pop('net_arch')
            model = MaskablePPO('MlpPolicy', env, policy_kwargs={'net_arch': network}, seed=4100, device='cpu', **hp)
        while model.num_timesteps < args.steps and not stopped:
            chunk = min(512, args.steps-model.num_timesteps)
            model.learn(chunk, reset_num_timesteps=model.num_timesteps == 0)
            generation = output/f'checkpoint_{model.num_timesteps:09d}_{os.getpid()}'
            save_boundary(model, env, generation)
            atomic_json(pointer, {'directory': generation.name, 'manifest_sha256': sha(generation/'MANIFEST.json')})
            atomic_json(output/'STATUS.json', {'status': 'paused' if stopped else 'training', 'steps': model.num_timesteps})
            print(name, model.num_timesteps, flush=True)
        if stopped:break
        rows = []
        evaluator = EventPlacementEnv(validation, env.config['nodes'], env.config['discipline'], downtime, config['beta'], config['t_max'])
        # Explicit bank index evaluated once each, not random seed sampling duplicates.
        for i, episode in enumerate(validation):
            one = EventPlacementEnv([episode], env.config['nodes'], env.config['discipline'], downtime, config['beta'], config['t_max'])
            obs, _ = one.reset(seed=0)
            while not one.sim.done:
                action, _ = model.predict(obs, action_masks=one.action_masks(), deterministic=True)
                obs, _, _, _, _ = one.step(action)
            rows.append({'workload_seed': protocol['val_workloads'][i], **one.sim.metrics()})
        with (output/'validation.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader();writer.writerows(rows)
        atomic_json(output/'COMPLETE.json', {'steps': model.num_timesteps, 'validation_sha256': sha(output/'validation.csv'), 'scope': protocol['scope']})
    atomic_json(args.out/'STATUS.json', {'status': 'paused' if stopped else 'completed_engineering_pilot', 'wall_seconds_this_invocation': time.perf_counter()-start,
                                       'niceness': os.getpriority(os.PRIO_PROCESS, 0), 'protocol_sha256': sha(path), 'inputs_sha256': sha(input_path)})
    print((args.out/'STATUS.json').read_text())


if __name__ == '__main__':
    main()
