"""Low-priority single-thread, bounded cooperative engineering pilot.

One historical train/validation panel, one seed, three actor modes. No inference
on confirmation; no efficacy selection. Long study requires a separate protocol.
"""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
import argparse
import copy
import csv
import fcntl
import json
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from extensions.gym_env import EventPlacementEnv
from extensions.cooperative import CooperativeTrainer, SOURCES
from scripts.extension_reduced_pilot import bank
from scripts.rebuild import checked
from rebuild.io import atomic_json, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    os.nice(10)
    torch.set_num_threads(1)
    root, original = checked(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out/'RUN.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = copy.deepcopy(original['config']['env'])
    config['arrival_rate'] = .5
    protocol = {'scope': 'Engineering pilot; one seed; no efficacy or independent confirmation',
                'parent_sha256': sha(root/'PROTOCOL.json'), 'config': config,
                'actor_modes': ['local_bids', 'global_bids', 'categorical'], 'seed': 4100,
                'budget': 2048, 'rollout': 32, 'gamma': 1., 'learning_rate': .0003,
                'entropy_coefficient': .01, 'value_coefficient': .5, 'gradient_norm': .5,
                'discipline': 'fifo', 'downtime': {}, 'train_seeds': list(range(72000, 72008)),
                'validation_seeds': list(range(82000, 82003)),
                'arbiter': 'uniform feasible offering nodes; uniform feasible fallback; deterministic eval lowest node ID',
                'information': 'local actor: global4+own node; global actor/critic: full observation; shared actor parameters; central arbitration required',
                'selection': 'none; fixed budget and hyperparameters; same transitions and optimizer updates, not equal parameter counts or joint-action dimensions',
                'sources': {name: sha(ROOT/name) for name in SOURCES+['scripts/extension_reduced_pilot.py', 'scripts/extension_cooperative_pilot.py']}}
    path = args.out/'PROTOCOL.json'
    if path.exists():
        if json.loads(path.read_text()) != protocol:raise ValueError('Changed pilot code/config; new root required')
    else:atomic_json(path, protocol)
    for name, digest in protocol['sources'].items():
        snapshot = args.out/'source_snapshot'/name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if snapshot.exists():
            if sha(snapshot) != digest:raise ValueError('Snapshot changed')
        else: snapshot.write_bytes((ROOT/name).read_bytes())
    train = bank(root, config, 'train', protocol['train_seeds'])
    val = bank(root, config, 'val', protocol['validation_seeds'])
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGINT, stop);signal.signal(signal.SIGTERM, stop)
    start = time.perf_counter()
    for mode in protocol['actor_modes']:
        if stopped:break
        output = args.out/mode
        output.mkdir(exist_ok=True)
        if (output/'COMPLETE.json').exists():continue
        env = EventPlacementEnv(train, len(config['node_names']))
        trainer = CooperativeTrainer(env, mode, protocol['seed'])
        pointer = output/'LATEST.json'
        if pointer.exists():
            record = json.loads(pointer.read_text())
            generation = output/record['directory']
            if sha(generation/'MANIFEST.json') != record['manifest_sha256']:raise ValueError('Manifest changed')
            trainer.restore(generation)
        while trainer.steps < protocol['budget'] and not stopped:
            trainer.advance(min(protocol['budget'], trainer.steps+512))
            generation = output/f'checkpoint_{trainer.steps:09d}_{os.getpid()}'
            trainer.save(generation)
            atomic_json(pointer, {'directory': generation.name, 'manifest_sha256': sha(generation/'MANIFEST.json')})
            print(mode, trainer.steps, flush=True)
        if stopped:break
        rows = []
        with torch.no_grad():
            for seed, episode in zip(protocol['validation_seeds'], val):
                evaluator = EventPlacementEnv([episode], env.config['nodes'])
                obs, _ = evaluator.reset(seed=0)
                fallback = 0
                while not evaluator.sim.done:
                    action, _, _, used_fallback = trainer.choose(obs, evaluator.action_masks(), deterministic=True)
                    fallback += used_fallback
                    obs, _, _, _, _ = evaluator.step(action)
                rows.append({'workload_seed': seed, 'fallbacks': fallback, **evaluator.sim.metrics()})
        with (output/'validation.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n');writer.writeheader();writer.writerows(rows)
        atomic_json(output/'COMPLETE.json', {'steps': trainer.steps, 'updates': trainer.updates,
                    'train_fallbacks': trainer.fallbacks, 'train_waits': trainer.waits,
                    'validation_sha256': sha(output/'validation.csv'), 'scope': protocol['scope']})
    atomic_json(args.out/'STATUS.json', {'status': 'paused' if stopped else 'completed_engineering_pilot',
                'wall_seconds_this_invocation': time.perf_counter()-start, 'nice': os.getpriority(os.PRIO_PROCESS, 0),
                'protocol_sha256': sha(path), 'threads': torch.get_num_threads()})
    print((args.out/'STATUS.json').read_text())


if __name__ == '__main__':
    main()
