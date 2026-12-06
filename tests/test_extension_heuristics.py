import unittest
from extensions.online import Request, OnlinePlacement
from extensions.heuristics import choose, candidates


class HeuristicTests(unittest.TestCase):
    def test_original_three_distinct_choices_and_mask(self):
        sim = OnlinePlacement([Request(0, 0., (3., 1., 2.), (.9, .5, 1.), (True, True, True))], 3)
        self.assertEqual(choose(sim, {'name': 'FastestNode'}), 1)
        self.assertEqual(choose(sim, {'name': 'BestFidelity'}), 2)
        self.assertEqual(choose(sim, {'name': 'LeastQueue'}), 0)
        for policy in candidates():self.assertTrue(sim.action_mask()[choose(sim, policy)])

    def test_wait_and_no_future_information(self):
        request = Request(0, 0., (2., 3.), (.8, .9), (True, True))
        blocked = OnlinePlacement([request], 2, downtime={0: [(0, 10)], 1: [(0, 10)]})
        for policy in candidates():self.assertEqual(choose(blocked, policy), 2)
        one = OnlinePlacement([request], 2)
        two = OnlinePlacement([request], 2, downtime={0: [(1, 100)]})
        for policy in candidates():self.assertEqual(choose(one, policy), choose(two, policy))

    def test_sjf_estimate_excludes_long_queued_job(self):
        # Node0 running until10, waiting20; node1 idle until current arrival2.
        # New job duration1 on node0 vs15 on node1: FIFO selects1, SJF selects0.
        requests = [Request(0, 0., (10., 10.), (1., 1.), (True, True)),
                    Request(1, 1., (20., 20.), (1., 1.), (True, True)),
                    Request(2, 2., (1., 15.), (1., 1.), (True, True))]
        outputs = []
        for discipline in ['fifo', 'sjf']:
            sim = OnlinePlacement(requests, 2, discipline)
            sim.step(0);sim.step(0)
            outputs.append(choose(sim, {'name': 'GreedyFlow'}))
        self.assertEqual(outputs, [1, 0])
