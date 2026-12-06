"""Exact uninterrupted-vs-split PPO training, not just checkpoint inference."""
import tempfile
from pathlib import Path
import unittest
import torch
from sb3_contrib import MaskablePPO
from extensions.gym_env import EventPlacementEnv, synthetic_bank
from extensions.checkpoint import save_boundary, restore_boundary


class ResumeTests(unittest.TestCase):
    def test_update_boundary_exact(self):
        torch.set_num_threads(1)
        def environment():
            return EventPlacementEnv(synthetic_bank(), 3, 'sjf', {0: [(0, 10)]})
        def model(env):
            return MaskablePPO('MlpPolicy', env, n_steps=64, batch_size=32, n_epochs=2,
                              learning_rate=3e-4, clip_range=.2, seed=91, device='cpu',
                              policy_kwargs={'net_arch': [32, 32]})
        continuous = model(environment())
        continuous.learn(512)
        env = environment()
        split = model(env)
        split.learn(256)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'checkpoint'
            save_boundary(split, env, path)
            restored = restore_boundary(environment(), path)
            restored.learn(256, reset_num_timesteps=False)
        self.assertEqual(restored.num_timesteps, continuous.num_timesteps)
        for name, tensor in continuous.policy.state_dict().items():
            self.assertTrue(torch.equal(tensor, restored.policy.state_dict()[name]), name)
        a = continuous.policy.optimizer.state_dict()['state']
        b = restored.policy.optimizer.state_dict()['state']
        for key in a:
            for name, value in a[key].items():
                if isinstance(value, torch.Tensor):self.assertTrue(torch.equal(value, b[key][name]))
                else:self.assertEqual(value, b[key][name])
