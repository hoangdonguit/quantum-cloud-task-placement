"""Distinguish queue observation aliasing from FIFO completion/reward dependence."""
import copy
import json
from pathlib import Path
import unittest

import numpy as np

from src.env import QCloudSim


class ControlCore(unittest.TestCase):
    def test_internal_finishes_change_count_but_not_fixed_action_rewards(self):
        config = json.loads((Path(__file__).resolve().parents[1] / 'configs/official.json').read_text())['env']
        first = QCloudSim(config, 'val')
        second = QCloudSim(config, 'val')
        workload = first.make_workload(61000)
        for sim, inner in [(first, 1.), (second, 2.)]:
            sim.reset(copy.deepcopy(workload))
            # Hypothetical prior FIFO history with the same last completion.
            origin = sim.cur_arr
            sim.next_free[0] = origin + 3.
            sim.fin[0] = [origin + inner, origin + 3.]
            sim.cur_arr = origin + 1.5
            sim._prep()
        self.assertNotEqual(first.v['qlen'][0], second.v['qlen'][0])
        expected = []
        while first.v is not None:
            action = int(np.flatnonzero(first.action_masks())[first.i % first.action_masks().sum()])
            # Independent FIFO reference: no call to production time_cost/metrics.
            start = max(first.cur_arr, first.next_free[action])
            duration = first.exec[first.idx[first.i], action]
            flow = start + duration - first.arrival[first.i]
            reward = first.v['frel'][action] - config['beta'] * np.log1p(flow / config['t_max']) / np.log(2.)
            expected.append(reward)
            _, r1, done1, info1 = first.step(action)
            _, r2, done2, info2 = second.step(action)
            self.assertAlmostEqual(r1, reward, places=12)
            self.assertEqual((r1, done1, info1), (r2, done2, info2))
        self.assertAlmostEqual(first.metrics()['score'], np.mean(expected), places=12)
        self.assertEqual(first.metrics(), second.metrics())


if __name__ == '__main__':
    unittest.main()
