"""Audit/lock/evaluate reduced extensions separately from historical training.

Never trains or chooses models. Scoring confirmation is blocked until the parent
FINAL_LOCK exists, all reduced jobs are sealed, and evaluator source matches lock.
One CPU thread/nice+10. Interrupted evaluation retains completed workload rows.
"""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
import argparse
import csv
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from extensions.online import Request
from extensions.cooperative import CooperativeTrainer
from extensions.checkpoint import restore_boundary
from extensions.heuristics import choose
from scripts.extension_study import verify, environment
from rebuild.factory import simulator
from rebuild.io import atomic_json, sha

STOP = False


def models(root, protocol):
    result = []
    for cell in protocol['training_cells']:
        for seed in protocol['training_seeds']:
            job = root/'jobs'/cell['scenario']/cell['algorithm']/f'seed{seed}'
            complete = json.loads((job/'COMPLETE.json').read_text())
            if complete['steps'] != protocol['training_budget'] or complete['latest_sha256'] != sha(job/'LATEST.json'):
                raise ValueError(f'Incomplete/mismatched checkpoint: {job}')
            binding = json.loads((job/'JOB.json').read_text())
            if binding != {'cell': cell, 'seed': seed, 'protocol_sha256': sha(root/'PROTOCOL.json'), 'baseline_selection_sha256': sha(root/'BASELINE_SELECTION.json')}:
                raise ValueError('Job binding changed')
            pointer = json.loads((job/'LATEST.json').read_text())
            generation = job/pointer['directory']
            if sha(generation/'MANIFEST.json') != pointer['manifest_sha256']:raise ValueError('Manifest changed')
            manifest = json.loads((generation/'MANIFEST.json').read_text())
            for name, digest in manifest['files'].items():
                if sha(generation/name) != digest:raise ValueError(f'Checkpoint corrupt: {generation/name}')
            result.append({'algorithm': cell['algorithm'], 'scenario': cell['scenario'], 'seed': seed,
                           'generation': str(generation.relative_to(root)),
                           'manifest_sha256': sha(generation/'MANIFEST.json'),
                           'job_sha256': sha(job/'JOB.json'), 'complete_sha256': sha(job/'COMPLETE.json')})
    return result


def load(root, protocol, banks, record):
    env = environment(banks['train'], protocol, record['scenario'])
    folder = root/record['generation']
    if record['algorithm'] == 'PPO':return restore_boundary(env, folder)
    trainer = CooperativeTrainer(env, record['algorithm'], record['seed'])
    trainer.restore(folder)
    return trainer


def action(model, algorithm, env, obs):
    if algorithm == 'PPO':
        result, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        return int(result), False
    result, _, _, fallback = model.choose(obs, env.action_masks(), deterministic=True)
    return result, fallback


def audit(root, protocol, banks):
    records = models(root, protocol)
    for record in records:
        model = load(root, protocol, banks, record)
        env = environment([banks['val'][0]], protocol, record['scenario'])
        obs, _ = env.reset(seed=0)
        with torch.no_grad():
            chosen, _ = action(model, record['algorithm'], env, obs)
        if not env.action_masks()[chosen]:raise ValueError('Reloaded policy emitted masked action')
        next_obs, reward, _, _, _ = env.step(chosen)
        if not np.isfinite(next_obs).all() or not np.isfinite(reward):raise ValueError('Nonfinite smoke')
    result = {'protocol_sha256': sha(root/'PROTOCOL.json'), 'selection_sha256': sha(root/'BASELINE_SELECTION.json'),
              'models': records, 'loaded_and_validation_inference': len(records),
              'scope': 'All checkpoint files hash checked, full state loaded, one legal validation decision/model. Not all-workload reproduction.'}
    atomic_json(root/'TRAINING_AUDIT.json', result)
    return result


def lock(root, protocol, banks):
    selection = json.loads((root/'BASELINE_SELECTION.json').read_text())
    if selection['protocol_sha256'] != sha(root/'PROTOCOL.json') or selection['raw_sha256'] != sha(root/'baseline_validation.csv'):
        raise ValueError('Baseline selection changed')
    audited = audit(root, protocol, banks)
    record = {'protocol_sha256': sha(root/'PROTOCOL.json'), 'selection_sha256': sha(root/'BASELINE_SELECTION.json'),
              'inputs_sha256': sha(root/'BANKS.json'), 'models': audited['models'],
              'evaluator_sha256': sha(Path(__file__)), 'parent_protocol_sha256': protocol['parent_protocol_sha256'],
              'scope': 'Reduced study inputs locked before scoring; historical test remains retrospective'}
    path = root/'FINAL_LOCK.json'
    if path.exists():
        if json.loads(path.read_text()) != record:raise ValueError('Final lock changed')
    else:atomic_json(path, record)
    print('Locked', len(record['models']), 'models and validation-selected baselines; no final scoring.')


def final_bank(parent, protocol):
    episodes = []
    for seed in protocol['evaluation_workloads']:
        sim = simulator(protocol['config'], 'confirmation', parent/'corpus', confirmation_authorized=True)
        sim.reset(sim.make_workload(seed))
        episode = []
        while sim.i < sim.n:
            view = sim.view()
            episode.append(Request(sim.i, float(sim.arrival[sim.i]),
                tuple(float(x) if valid else 1. for x, valid in zip(view['exec'], view['feas'])),
                tuple(float(x) for x in view['frel']), tuple(bool(x) for x in view['feas'])))
            sim.step(min((i for i, valid in enumerate(view['feas']) if valid), key=lambda i: (view['exec'][i], i)))
        episodes.append(episode)
    return episodes


def write_rows(path, rows):
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n');writer.writeheader();writer.writerows(rows)
    os.replace(temp, path)


def evaluate(root, protocol, banks):
    if protocol['smoke']:raise ValueError('Smoke cannot score final confirmation')
    parent = (root/protocol['parent_relative']).resolve()
    if not (parent/'FINAL_LOCK.json').exists():
        raise SystemExit('WAIT: parent FINAL_LOCK.json does not exist yet. No confirmation data opened; rerun after parent locks.')
    record = json.loads((root/'FINAL_LOCK.json').read_text())
    if record['evaluator_sha256'] != sha(Path(__file__)):raise ValueError('Evaluator changed after lock')
    for field, name in [('protocol_sha256','PROTOCOL.json'),('selection_sha256','BASELINE_SELECTION.json'),('inputs_sha256','BANKS.json')]:
        if sha(root/name) != record[field]:raise ValueError(f'Locked input changed: {name}')
    if models(root, protocol) != record['models']:raise ValueError('Locked models changed')
    output = root/'evaluation';output.mkdir(exist_ok=True)
    input_path = output/'BANK.json'
    if input_path.exists():
        manifest = json.loads((output/'INPUT_MANIFEST.json').read_text())
        if sha(input_path) != manifest['sha256'] or manifest['lock_sha256'] != sha(root/'FINAL_LOCK.json'):raise ValueError('Evaluation bank changed')
        episodes = [[Request(**r) for r in episode] for episode in json.loads(input_path.read_text())]
    else:
        episodes = final_bank(parent, protocol)
        atomic_json(input_path, [[asdict(r) for r in episode] for episode in episodes])
        atomic_json(output/'INPUT_MANIFEST.json', {'sha256': sha(input_path), 'lock_sha256': sha(root/'FINAL_LOCK.json'),
                    'parent_final_lock_sha256': sha(parent/'FINAL_LOCK.json'), 'seeds': protocol['evaluation_workloads']})
    selected = json.loads((root/'BASELINE_SELECTION.json').read_text())['selected']
    jobs = []
    for item in record['models']:
        jobs.append((f"{item['scenario']}__{item['algorithm']}__{item['seed']}", item['scenario'], item, None))
        if item['algorithm'] == 'PPO' and item['scenario'] == 'fifo':
            jobs.append((f"downtime__PPO__{item['seed']}", 'downtime', item, None))
    for scenario in ['fifo', 'sjf', 'downtime']:
        policies = [{'name': name} for name in ['FastestNode','LeastQueue','BestFidelity','GreedyFlow']]
        policies += [selected[scenario]['policy']]
        names = ['FastestNode','LeastQueue','BestFidelity','GreedyFlow','SelectedBaseline']
        if scenario == 'downtime':policies.append(selected['fifo']['policy']);names.append('FrozenBaseline')
        jobs += [(f'{scenario}__{name}__heuristic', scenario, None, policy) for name, policy in zip(names, policies)]
    for key, scenario, item, policy in jobs:
        if STOP:break
        csvpath = output/f'{key}.csv'
        complete = output/f'{key}.COMPLETE.json'
        if complete.exists():
            stored = json.loads(complete.read_text())
            if stored['sha256'] != sha(csvpath) or stored['lock_sha256'] != sha(root/'FINAL_LOCK.json'):raise ValueError('Evaluation cache changed')
            continue
        progress = output/f'{key}.PROGRESS.json'
        rows = json.loads(progress.read_text()) if progress.exists() else []
        expected = protocol['evaluation_workloads'][:len(rows)]
        if [row['workload_seed'] for row in rows] != expected:raise ValueError('Progress workload order changed')
        model = load(root, protocol, banks, item) if item else None
        for seed, episode in zip(protocol['evaluation_workloads'][len(rows):], episodes[len(rows):]):
            if STOP:break
            env = environment([episode], protocol, scenario);obs, _ = env.reset(seed=0)
            fallback = 0
            with torch.no_grad():
                while not env.sim.done:
                    if item:chosen, used = action(model, item['algorithm'], env, obs);fallback += used
                    else:chosen = choose(env.sim, policy)
                    obs, _, _, _, _ = env.step(chosen)
            rows.append({'workload_seed': seed, 'fallbacks': fallback, **env.sim.metrics()})
            atomic_json(progress, rows)
        if len(rows) != len(episodes):break
        write_rows(csvpath, rows)
        atomic_json(complete, {'sha256': sha(csvpath), 'lock_sha256': sha(root/'FINAL_LOCK.json'), 'rows': len(rows)})
        print(key, 'evaluated', len(rows), flush=True)
    if not STOP:
        atomic_json(output/'COMPLETE.json', {'files': {f'{key}.csv': sha(output/f'{key}.csv') for key, *_ in jobs},
                    'lock_sha256': sha(root/'FINAL_LOCK.json'), 'scope': 'Historical retrospective evaluation; statistics still pending'})
        print('Evaluation complete; statistical summary remains.')


def main():
    global STOP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['audit','lock','evaluate'])
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    os.nice(10);torch.set_num_threads(1)
    def stop(signum, frame):
        global STOP
        STOP = True
    signal.signal(signal.SIGINT, stop);signal.signal(signal.SIGTERM, stop)
    root = args.root.resolve();protocol,banks = verify(root)
    with (root/'RUN.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == 'audit':print(audit(root, protocol, banks)['scope'])
        elif args.command == 'lock':lock(root, protocol, banks)
        else:evaluate(root, protocol, banks)


if __name__ == '__main__':main()
