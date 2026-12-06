"""Small validation-only parity probe for isolated event-queue foundations.

Uses deterministic FastestNode assignments from the frozen simulator. SJF and
availability rows replay identical assignments: no learned agent, no retraining,
no online placement robustness claim. Output directory must be new.
"""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extensions.event_queue import Task, simulate, metrics
from rebuild.factory import simulator
from rebuild.io import sha, atomic_json
from scripts.rebuild import checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    root, protocol = checked(args.root)
    config = protocol['config']['env']
    seeds = protocol['validation_workloads'][:3]
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    payload = []
    for seed in seeds:
        sim = simulator(config, 'val', root/'corpus')
        workload = sim.make_workload(seed)
        sim.reset(workload)
        tasks = []
        while sim.i < sim.n:
            view = sim.view()
            node = min((i for i, yes in enumerate(view['feas']) if yes), key=lambda i: (view['exec'][i], i))
            tasks.append(Task(sim.i, float(sim.arrival[sim.i]), float(view['exec'][node]), node, float(view['frel'][node])))
            sim.step(node)
        reference = sim.metrics()
        for label, discipline, down in [('fifo', 'fifo', {}), ('sjf', 'sjf', {}),
                                         ('fifo_downtime', 'fifo', {0: [(0., 120.)]})]:
            result = simulate(tasks, sim.M, discipline, down)
            measured = metrics(result, config['beta'], config['t_max'])
            if label == 'fifo':
                for key in ['score', 'mean_T', 'mean_wait', 'mean_exec']:
                    if abs(measured[key]-reference[key]) > 1e-9:
                        raise AssertionError((seed, key, measured[key], reference[key]))
                for item, old in zip(result, sim.rec):
                    if abs(item.flow-old[0]) > 1e-9 or abs(item.wait-old[1]) > 1e-9:
                        raise AssertionError('Per-task FIFO trace mismatch')
            rows.append({'workload_seed': seed, 'scenario': label, **measured})
        payload.append({'seed': seed, 'assigned_tasks': [asdict(task) for task in tasks]})
    with (args.out/'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(args.out/'inputs.json', payload)
    atomic_json(args.out/'MANIFEST.json', {
        'scope': 'Engineering parity only; 3 validation workloads, fixed FastestNode assignments. No RL/MARL evidence.',
        'protocol_sha256': sha(root/'PROTOCOL.json'),
        'sources': {name: sha(ROOT/name) for name in ['extensions/event_queue.py', 'scripts/extension_smoke.py']},
        'outputs': {name: sha(args.out/name) for name in ['metrics.csv', 'inputs.json']},
        'fifo_parity': 'Per-task flow/wait and episode score/time metrics matched within 1e-9',
        'limitations': ['SJF uses exact execution duration as estimate', 'Downtime synthetic and fixed assignments; no online agent observations', 'Not final confirmation or performance study']})
    print(f'FIFO parity passed on {len(seeds)} validation workloads; artifacts: {args.out}')


if __name__ == '__main__':
    main()
