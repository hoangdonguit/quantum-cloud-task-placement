"""Independent hand-calculated fixtures for isolated extension semantics."""
import math
import unittest
from extensions.event_queue import Task, simulate, metrics, resolve_bids


class EventQueueTests(unittest.TestCase):
    def test_fifo_hand_reference(self):
        tasks = [Task(0, 0, 5, 0), Task(1, 1, 5, 0), Task(2, 2, 1, 0)]
        result = simulate(tasks, 1)
        self.assertEqual([(x.start, x.finish, x.wait) for x in result], [(0, 5, 0), (5, 10, 4), (10, 11, 8)])
        measured = metrics(result)
        self.assertAlmostEqual(measured['score'], 1-(math.log1p(5/120)+math.log1p(9/120)+math.log1p(9/120))/(3*math.log(2)))

    def test_sjf_no_preemption_and_no_future_knowledge(self):
        tasks = [Task(0, 0, 5, 0), Task(1, 1, 5, 0), Task(2, 2, 1, 0)]
        result = simulate(tasks, 1, 'sjf')
        self.assertEqual([(x.start, x.finish) for x in result], [(0, 5), (6, 11), (5, 6)])
        self.assertEqual(result[0].start, 0)  # Cannot wait for a future shorter task.

    def test_downtime_nonpreemptive_and_recovery(self):
        result = simulate([Task(0, 0, 5, 0), Task(1, 1, 1, 0)], 1, downtime={0: [(2, 8)]})
        self.assertEqual([(x.start, x.finish) for x in result], [(0, 5), (8, 9)])

    def test_initial_all_nodes_down_and_half_open_boundary(self):
        result = simulate([Task(0, 0, 1, 0), Task(1, 3, 1, 1)], 2, downtime={0: [(0, 3)], 1: [(0, 3)]})
        self.assertEqual([(x.start, x.finish) for x in result], [(3, 4), (3, 4)])

    def test_equal_arrival_ties_and_independent_nodes(self):
        result = simulate([Task(2, 0, 2, 0), Task(0, 0, 2, 0), Task(1, 0, 1, 1)], 2, 'sjf')
        self.assertEqual([(x.start, x.finish) for x in result], [(0, 2), (0, 1), (2, 4)])

    def test_validation_and_bid_mask(self):
        with self.assertRaises(ValueError): simulate([Task(0, 0, -1, 0)], 1)
        with self.assertRaises(ValueError): simulate([], 1, downtime={0: [(0, 4), (3, 5)]})
        self.assertEqual(resolve_bids([10, 3, 3], [False, True, True]), 1)
        self.assertIsNone(resolve_bids([1], [False]))
