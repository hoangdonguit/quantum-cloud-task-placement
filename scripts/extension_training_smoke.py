"""Bounded synthetic PPO integration smoke; no scientific tuning/evaluation."""
import argparse
from pathlib import Path
import sys
import time
import os

for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from sb3_contrib import MaskablePPO
from extensions.gym_env import EventPlacementEnv, synthetic_bank
from rebuild.io import atomic_json, sha
from scripts.rebuild import checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    checked('results/rebuild_20261123_mqt_v3')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    records = []
    for discipline, down in [('fifo', False), ('sjf', True)]:
        env = EventPlacementEnv(synthetic_bank(), 3, discipline,
                                {n: [(0., 5.), (15., 20.)] for n in range(3)} if down else {})
        model = MaskablePPO('MlpPolicy', env, n_steps=64, batch_size=32,
                            n_epochs=2, policy_kwargs={'net_arch': [32, 32]}, seed=409,
                            device='cpu', verbose=0)
        start = time.perf_counter()
        model.learn(total_timesteps=1024)
        model_path = args.out/f'{discipline}.zip'
        model.save(model_path)
        loaded = MaskablePPO.load(model_path, device='cpu')
        for key, value in model.policy.state_dict().items():
            assert torch.equal(value, loaded.policy.state_dict()[key])
        # Optimizer tensors are present and exactly restored; this is not a
        # claim that rollout/RNG state supports exact interrupted training resume.
        before = model.policy.optimizer.state_dict()['state']
        after = loaded.policy.optimizer.state_dict()['state']
        assert before.keys() == after.keys()
        for key in before:
            for name, value in before[key].items():
                assert torch.equal(value, after[key][name]) if isinstance(value, torch.Tensor) else value == after[key][name]
        obs, _ = env.reset(seed=123)
        env.save_state(args.out/f'{discipline}_env.json')
        steps = 0
        total = 0.
        while True:
            mask = env.action_masks()
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            repeated, _ = loaded.predict(obs, action_masks=mask, deterministic=True)
            assert int(action) == int(repeated) and mask[int(action)]
            obs, reward, done, _, info = env.step(action)
            total += reward
            steps += 1
            if done:
                assert abs(total-info['metrics']['score']) < 1e-9
                break
        records.append({'discipline': discipline, 'downtime': down, 'train_steps': model.num_timesteps,
                        'inference_decisions': steps, 'wall_seconds': time.perf_counter()-start,
                        'model_sha256': sha(model_path), 'model_parameters_equal': True,
                        'optimizer_state_equal': True, 'masked_predictions_equal': True})
    atomic_json(args.out/'SMOKE.json', {
        'scope': 'Synthetic integration only, 2x1024 steps, one CPU thread. Not efficacy or exact training resume.',
        'records': records,
        'source_hashes': {name: sha(ROOT/name) for name in ['extensions/online.py', 'extensions/gym_env.py', 'scripts/extension_training_smoke.py']},
        'remaining': ['Scientific real-data adapter/protocol', 'Exact trainer rollout/RNG resume', 'Multi-agent learner and counterpart', 'Resource pilot before long runs']})
    print(records)


if __name__ == '__main__':
    main()
