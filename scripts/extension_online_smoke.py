"""Bounded validation-only engineering pilot; no training or confirmation access."""
import argparse
import copy
import csv
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extensions.online import OnlinePlacement, Request
from rebuild.factory import simulator
from rebuild.io import atomic_json, sha
from scripts.rebuild import checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    root, protocol = checked(args.root)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for count in [60, 600]:
        config = copy.deepcopy(protocol['config']['env'])
        config['n_tasks'] = count
        for seed in protocol['validation_workloads'][:3]:
            sim = simulator(config, 'val', root/'corpus')
            sim.reset(sim.make_workload(seed))
            requests = []
            while sim.i < sim.n:
                view = sim.view()
                # Infeasible node runtime may be zero: API requires positive placeholders;
                # mask excludes them. Exact feasible duration/quality is preserved.
                durations = tuple(float(x) if allowed else 1. for x, allowed in zip(view['exec'], view['feas']))
                requests.append(Request(sim.i, float(sim.arrival[sim.i]), durations,
                                        tuple(float(x) for x in view['frel']), tuple(bool(x) for x in view['feas'])))
                node = min((i for i, allowed in enumerate(view['feas']) if allowed), key=lambda i: (view['exec'][i], i))
                sim.step(node)
            for discipline in ['fifo', 'sjf']:
                for down in [False, True]:
                    # Deliberately all-node outage exercises WAIT; synthetic, not a failure trace.
                    calendar = {i: [(0., 30.), (100., 120.)] for i in range(sim.M)} if down else {}
                    env = OnlinePlacement(requests, sim.M, discipline, calendar, config['beta'], config['t_max'])
                    total = 0.
                    decisions = 0
                    waits = 0
                    start = time.perf_counter()
                    while not env.done:
                        obs = env.observe()
                        allowed = [i for i in range(sim.M) if obs['mask'][i]]
                        action = min(allowed, key=lambda i: (obs['durations'][i], i)) if allowed else sim.M
                        waits += action == sim.M
                        _, reward, _ = env.step(action)
                        total += reward
                        decisions += 1
                    measured = env.metrics()
                    assert measured['completed_tasks'] == count
                    assert abs(total-measured['score']) < 1e-9
                    if discipline == 'fifo' and not down:
                        assert abs(measured['score']-sim.metrics()['score']) < 1e-9
                    rows.append({'tasks': count, 'seed': seed, 'discipline': discipline,
                                 'downtime': down, 'policy': 'FastestNode', 'decisions': decisions,
                                 'wait_actions': waits, 'wall_seconds': time.perf_counter()-start, **measured})
    with (args.out/'engineering.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(args.out/'MANIFEST.json', {
        'scope': 'Engineering only; 24 validation episodes; FastestNode only; no training/MARL or final inference',
        'protocol_sha256': sha(root/'PROTOCOL.json'),
        'sources': {name: sha(ROOT/name) for name in ['extensions/event_queue.py', 'extensions/online.py', 'scripts/extension_online_smoke.py']},
        'output_sha256': sha(args.out/'engineering.csv'),
        'peak_process_rss_kib_linux': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'notes': ['Reward timing differs from historical placement-time reward', 'Exact model estimates; no physical validation', 'Online v1 rejects equal arrival timestamps explicitly', 'Snapshot test is in-memory only; disk/optimizer resume not implemented']})
    print(f'{len(rows)} engineering episodes passed; engine wall {sum(x["wall_seconds"] for x in rows):.3f}s; outputs {args.out}')


if __name__ == '__main__':
    main()
