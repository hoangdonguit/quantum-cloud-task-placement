"""Compact adapter keeps placement dynamics and exposes added state explicitly."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rebuild.compact import CompactEnv
from rebuild.environment import PlacementEnv


class CompactAdapter(unittest.TestCase):
    def test_same_workload_actions_rewards_and_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            arrays = dict(width=np.array([2, 3]), orig_depth=np.array([4, 8]),
                          algo=np.array(['fixture_a', 'fixture_b']),
                          depth=np.array([[4, 5, 6, 7], [8, 9, 10, 11]]),
                          cx=np.ones((2, 4), dtype=int), g1=np.ones((2, 4), dtype=int),
                          meas=np.full((2, 4), 2, dtype=int))
            np.savez_compressed(directory/'train.npz', **arrays)
            config = json.loads((Path(__file__).resolve().parents[1]/'configs/official.json').read_text())['env']
            config['n_tasks'] = 4
            compact = CompactEnv(config, 'train', directory)
            full = PlacementEnv(config, 'train', directory)
            obs, _ = compact.reset(seed=42)
            full.reset(seed=42)
            self.assertEqual(obs.shape, (58,))
            np.testing.assert_array_equal(compact.sim.idx, full.sim.idx)
            np.testing.assert_array_equal(compact.sim.arrival, full.sim.arrival)
            self.assertAlmostEqual(float(obs[-2]), 4/600)
            for step in range(4):
                mask = compact.action_masks()
                np.testing.assert_array_equal(mask, full.action_masks())
                action = int(np.flatnonzero(mask)[step % mask.sum()])
                _, reward, terminal, _, info = compact.step(action)
                _, other_reward, other_terminal, _, other_info = full.step(action)
                self.assertEqual((reward, terminal, info), (other_reward, other_terminal, other_info))
                state = compact.state()
                before = compact.sim.obs().copy()
                compact.restore(state)
                np.testing.assert_array_equal(before, compact.sim.obs())
            self.assertEqual(compact.sim.metrics(), full.sim.metrics())


if __name__ == '__main__':
    unittest.main()
