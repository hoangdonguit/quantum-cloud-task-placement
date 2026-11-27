"""Bounded validation-only corpus/replay study; never opens confirmation outcomes.

Run with the supported project Python. Outputs are isolated from the frozen v2 run.
This is a screening experiment, not final model selection or an efficacy claim.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from algorithms.dqn import DQNAgent
from experiments.evaluate import eval_workloads, run_episode
from rebuild.environment import PlacementSim
from src.data import get_pool
from src.env import QCloudGymEnv, QCloudSim
from src.heuristics import REGISTRY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[7100, 7101])
    parser.add_argument('--steps', type=int, default=60000)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT / 'configs/official.json').read_text())
    corpus = ROOT / 'results/rebuild_20261123_v2/corpus'
    protocol = {
        'scope': 'development validation screening, not final confirmation',
        'training_corpus': 'historical MQT circuit train split',
        'observation': 'historical 55 features, unchanged',
        'algorithm': 'DQN', 'case': 'base', 'seeds': args.seeds,
        'steps': args.steps, 'capacities': [10000, 50000],
        'validation_workloads': list(range(61000, 61020)),
        'selection': 'Do not claim superiority from this small screen; retain 50k unless replicated evidence supports reducing it.',
        'hp_except_capacity': cfg['algos']['DQN'],
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out / 'PROTOCOL.json').write_text(json.dumps(protocol, indent=2))
    profiles, heuristic_rows = [], []
    for source in ['MQT', 'synthetic']:
        for split in ['train', 'val']:
            sim = QCloudSim(cfg['env'], split) if source == 'MQT' else PlacementSim(cfg['env'], split, corpus)
            p = sim.pool
            ix = sim.allowed
            signatures = np.column_stack([p.width, p.orig_depth, p.depth, p.cx, p.g1, p.meas])
            profiles.append({
                'source': source, 'split': split, 'rows': p.n,
                'eligible_rows_base': len(ix), 'families': len(set(p.algo)),
                'family_width_groups': len(set(zip(p.algo, p.width))),
                'unique_feature_signatures': len(np.unique(signatures, axis=0)),
                'eligible_depth_median': float(np.median(p.orig_depth[ix])),
                'eligible_depth_p95': float(np.quantile(p.orig_depth[ix], .95)),
            })
        for case, patch in [('base', {}), ('rate_r0.5', {'arrival_rate': .5}), ('tasks_t600', {'n_tasks': 600})]:
            env_cfg = dict(cfg['env'], **patch)
            sim = QCloudSim(env_cfg, 'val') if source == 'MQT' else PlacementSim(env_cfg, 'val', corpus)
            for name in ['FastestNode', 'LeastQueue', 'BestFidelity', 'GreedyScore']:
                for seed in range(61000, 61010):
                    result = run_episode(sim, sim.make_workload(seed), policy=REGISTRY[name](), pol_seed=seed)
                    heuristic_rows.append({'source': source, 'case': case, 'policy': name, 'workload_seed': seed, **result})
    pd.DataFrame(profiles).to_csv(out / 'corpus_profiles.csv', index=False)
    pd.DataFrame(heuristic_rows).to_csv(out / 'corpus_heuristics.csv', index=False)
    print('Corpus profiling complete', flush=True)
    raw, summary = [], []
    for seed in args.seeds:
        for capacity in [10000, 50000]:
            hp = dict(cfg['algos']['DQN'])
            hp.pop('kind')
            hp['buffer_size'] = capacity
            env = QCloudGymEnv(cfg['env'], 'train')
            agent = DQNAgent(env.sim.obs_dim, env.sim.M, hp, seed)
            start = time.monotonic()

            def evaluate(action):
                rows = eval_workloads(cfg['env'], 'val', range(61000, 61020), act_fn=action)
                return rows

            def log(step, rows):
                raw.extend({'train_seed': seed, 'capacity': capacity, 'step': step, **row} for row in rows)
                pd.DataFrame(raw).to_csv(out / 'validation_raw.csv', index=False)
                print(f'seed={seed} capacity={capacity} step={step} score={np.mean([r["score"] for r in rows]):.6f}', flush=True)

            agent.learn(env, args.steps, eval_fn=evaluate, eval_every=10000, log=log)
            summary.append({'seed': seed, 'capacity': capacity, 'steps': args.steps,
                            'wall_seconds': time.monotonic()-start,
                            'replay_array_bytes': capacity*(2*env.sim.obs_dim*4 + env.sim.M + 8 + 3*4)})
            pd.DataFrame(summary).to_csv(out / 'runs.csv', index=False)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    (out / 'COMPLETE.json').write_text(json.dumps({'files': files, 'claim': 'screening only'}, indent=2))


if __name__ == '__main__':
    main()
