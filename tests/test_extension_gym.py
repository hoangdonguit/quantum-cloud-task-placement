"""Adapter contract and persisted simulator/RNG resume (not training resume)."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from extensions.gym_env import EventPlacementEnv, synthetic_bank


class AdapterTests(unittest.TestCase):
    def make(self):
        return EventPlacementEnv(synthetic_bank(), 3, 'sjf', {0: [(0, 5)], 1: [(0, 5)], 2: [(0, 5)]})

    def test_spaces_reset_and_masked_trajectory(self):
        env = self.make()
        a, _ = env.reset(seed=7)
        b, _ = env.reset(seed=7)
        np.testing.assert_array_equal(a, b)
        reward = 0.
        while not env.sim.done:
            obs, value, done, truncated, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
            self.assertTrue(env.observation_space.contains(obs))
            self.assertFalse(truncated)
            reward += value
        self.assertAlmostEqual(reward, info['metrics']['score'])

    def test_persisted_state_and_episode_rng(self):
        original = self.make()
        original.reset(seed=12)
        for _ in range(4):original.step(int(np.flatnonzero(original.action_masks())[0]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'state.json'
            original.save_state(path)
            restored = self.make()
            np.testing.assert_array_equal(restored.restore_state(path), original._obs())
            while not original.sim.done:
                action = int(np.flatnonzero(original.action_masks())[0])
                a = original.step(action)
                b = restored.step(action)
                np.testing.assert_array_equal(a[0], b[0])
                self.assertEqual(a[1:], b[1:])
            np.testing.assert_array_equal(original.reset()[0], restored.reset()[0])
            wrong = EventPlacementEnv(synthetic_bank(seed=410), 3)
            with self.assertRaises(ValueError):wrong.restore_state(path)
