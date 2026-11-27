"""One bounded replay-capacity trial on historical MQT development validation.

No final/test outcomes, no checkpoint selection. This standalone screen does not
modify or resume the frozen v2 pilot. A new output directory is mandatory.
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
from experiments.evaluate import eval_workloads
from src.env import QCloudGymEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--algorithm', choices=['DQN', 'DDQN3'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--capacity', type=int, choices=[10000, 50000], required=True)
    parser.add_argument('--steps', type=int, default=60000)
    args = parser.parse_args()
    if args.steps <= 50000:
        parser.error('Use more than 50000 steps so both capacities fill')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT / 'configs/official.json').read_text())
    hp = dict(cfg['algos'][args.algorithm])
    hp.pop('kind')
    hp['buffer_size'] = args.capacity
    inputs = ['scripts/rebuild_replay_trial.py', 'algorithms/dqn.py', 'src/env.py',
              'src/data.py', 'src/config.py', 'experiments/evaluate.py',
              'configs/official.json', 'data/calibration.json',
              'data/synds_800_sub_60_trainset.csv', 'data/synds_200_sub_60_testset.csv']
    protocol = dict(vars(args), hp=hp, env=cfg['env'],
                    validation_seeds=list(range(61000, 61020)),
                    scope='development validation; final step only; no final test',
                    hashes={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs})
    (out / 'PROTOCOL.json').write_text(json.dumps(protocol, indent=2))
    (out / 'runner_source.py').write_bytes(Path(__file__).read_bytes())
    env = QCloudGymEnv(cfg['env'], 'train')
    agent = DQNAgent(env.sim.obs_dim, env.sim.M, hp, args.seed)
    raw = []

    def evaluate(action):
        return eval_workloads(cfg['env'], 'val', protocol['validation_seeds'], act_fn=action)

    def log(step, rows):
        raw.extend(dict(step=step, **row) for row in rows)
        pd.DataFrame(raw).to_csv(out / 'validation_raw.csv', index=False)
        print(f'{args.algorithm} seed={args.seed} cap={args.capacity} step={step} score={np.mean([r["score"] for r in rows]):.6f}', flush=True)

    start = time.monotonic()
    agent.learn(env, args.steps, eval_fn=evaluate, eval_every=10000, log=log)
    agent.save(out / 'model.pt')
    summary = {'wall_seconds': time.monotonic()-start, 'steps': args.steps,
               'filled_capacity': min(args.steps, args.capacity),
               'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}}
    (out / 'COMPLETE.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
