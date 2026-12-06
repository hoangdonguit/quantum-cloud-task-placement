"""PPO checkpoint at completed rollout/update boundaries, single CPU environment.

Only trusted locally generated torch/SB3 files may be restored. Constant learning
rate/clip schedules required by the reduced pilot; mid-rollout interrupts must
finish the current chunk before saving. No claim about arbitrary SB3 configurations.
"""
import json
import random
from pathlib import Path
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from rebuild.io import atomic_json, sha

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ['extensions/event_queue.py', 'extensions/online.py', 'extensions/gym_env.py', 'extensions/checkpoint.py']


def save_boundary(model, environment, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    model.save(directory/'model.zip')
    environment.save_state(directory/'environment.json')
    monitor = model.get_env().envs[0]
    monitor_state = {name: getattr(monitor, name) for name in
                     ['needs_reset', 'rewards', 'total_steps', 'episode_returns',
                      'episode_lengths', 'episode_times', 'current_reset_info']}
    atomic_json(directory/'monitor.json', monitor_state)
    torch.save({'python': random.getstate(), 'numpy': np.random.get_state(),
                'torch': torch.get_rng_state()}, directory/'rng.pt')
    atomic_json(directory/'MANIFEST.json', {
        'steps': model.num_timesteps, 'binding': environment.binding,
        'sources': {name: sha(ROOT/name) for name in SOURCES},
        'files': {name: sha(directory/name) for name in ['model.zip', 'environment.json', 'monitor.json', 'rng.pt']},
        'scope': 'Completed PPO update boundary; one CPU env; constant schedules only'})


def restore_boundary(environment, directory):
    directory = Path(directory)
    record = json.loads((directory/'MANIFEST.json').read_text())
    if environment.binding != record['binding']:
        raise ValueError('Episode bank/config changed')
    for name, digest in record['sources'].items():
        if sha(ROOT/name) != digest:
            raise ValueError(f'Source changed: {name}')
    for name, digest in record['files'].items():
        if sha(directory/name) != digest:
            raise ValueError(f'Checkpoint corrupt: {name}')
    obs = environment.restore_state(directory/'environment.json')
    model = MaskablePPO.load(directory/'model.zip', env=environment, force_reset=False, device='cpu')
    np.testing.assert_array_equal(model._last_obs[0], obs)
    monitor = model.get_env().envs[0]
    for name, value in json.loads((directory/'monitor.json').read_text()).items():
        setattr(monitor, name, value)
    rng = torch.load(directory/'rng.pt', weights_only=False, map_location='cpu')
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'])
    return model
