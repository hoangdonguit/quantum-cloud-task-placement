"""Bounded compact-state validation screen, paired with replay trial defaults.

Historical 55-dimensional DQN and this 58-dimensional adapter use identical
hyperparameters, training/workload seeds and epsilon decay (24k for 60k steps).
Only the state representation changes. Not a final confirmation experiment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from experiments.evaluate import run_episode
from rebuild.compact import CompactSim, CompactTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--corpus', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[7100, 7101, 7102])
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT / 'configs/official.json').read_text())
    cfg['algos']['DQN']['exploration_steps'] = 24000
    inputs = [ROOT / 'rebuild/compact.py', Path(__file__), Path(args.corpus)/'train.npz', Path(args.corpus)/'val.npz']
    (out / 'PROTOCOL.json').write_text(json.dumps({
        'scope': 'state screening; development validation, no final data',
        'seeds': args.seeds, 'steps': 60000, 'config': cfg,
        'validation_workloads': list(range(61000, 61020)),
        'hashes': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    }, indent=2))
    rows, resources = [], []
    for seed in args.seeds:
        trainer = CompactTrainer(cfg, 'DQN', seed, args.corpus, 'compact-state-screen-v1')
        sim = CompactSim(cfg['env'], 'val', args.corpus)
        start = time.monotonic()
        for step in range(10000, 60001, 10000):
            trainer.advance(step)
            for workload in range(61000, 61020):
                result = run_episode(sim, sim.make_workload(workload), act_fn=trainer.predict)
                rows.append(dict(train_seed=seed, step=step, workload_seed=workload, **result))
            pd.DataFrame(rows).to_csv(out / 'validation_raw.csv', index=False)
            mean = pd.DataFrame(rows).query('train_seed == @seed and step == @step').score.mean()
            print(f'compact seed={seed} step={step} score={mean:.6f}', flush=True)
        trainer.agent.save(out / f'model_{seed}.pt')
        resources.append({'seed': seed, 'wall_seconds': time.monotonic()-start})
        pd.DataFrame(resources).to_csv(out / 'resources.csv', index=False)
    (out / 'COMPLETE.json').write_text(json.dumps({
        'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()},
    }, indent=2))


if __name__ == '__main__':
    main()
