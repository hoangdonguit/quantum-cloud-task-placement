"""Online semantics tested against hand answers and separate offline kernel."""
import unittest
from extensions.online import Request, OnlinePlacement
from extensions.event_queue import Task, simulate


class OnlineTests(unittest.TestCase):
    def requests(self):
        return [Request(i, arrival, (duration,), (1.,), (True,))
                for i, arrival, duration in [(0, 0., 5.), (1, 1., 5.), (2, 2., 1.)]]

    def test_fifo_sjf_parity_and_reward_sum(self):
        for discipline in ['fifo', 'sjf']:
            env = OnlinePlacement(self.requests(), 1, discipline)
            reward = 0
            while not env.done:
                _, value, _ = env.step(0)
                reward += value
            expected = simulate([Task(r.identity, r.arrival, r.durations[0], 0) for r in self.requests()], 1, discipline)
            self.assertEqual(sorted(env.completed, key=lambda x: x.identity), expected)
            self.assertAlmostEqual(reward, env.metrics()['score'])

    def test_wait_is_masked_and_task_age_includes_outage(self):
        env = OnlinePlacement(self.requests()[:1], 1, downtime={0: [(0, 3)]})
        self.assertEqual(env.action_mask(), [False, True])
        with self.assertRaises(ValueError): env.step(0)
        obs, reward, done = env.step(1)
        self.assertEqual((obs['task_age'], reward, done), (3, 0., False))
        self.assertEqual(env.action_mask(), [True, False])
        env.step(0)
        self.assertEqual((env.completed[0].start, env.completed[0].finish), (3, 8))

    def test_no_future_calendar_or_request_in_observation(self):
        one = OnlinePlacement(self.requests(), 1)
        changed = self.requests()[:1]+[Request(1, 99., (10.,), (0.2,), (True,))]
        two = OnlinePlacement(changed, 1, downtime={0: [(10, 20)]})
        self.assertEqual(one.observe(), two.observe())

    def test_resume_and_nonpreemption(self):
        env = OnlinePlacement(self.requests(), 1, downtime={0: [(2, 8)]})
        env.step(0)
        restored = env.snapshot()
        for current in [env, restored]:
            while not current.done:
                mask = current.action_mask()
                current.step(next(i for i, allowed in enumerate(mask) if allowed))
        self.assertEqual(env.completed, restored.completed)
        self.assertEqual(env.metrics(), restored.metrics())
        self.assertEqual(env.completed[0].finish, 5.)

    def test_invalid_inputs_and_terminal(self):
        with self.assertRaises(ValueError): OnlinePlacement(self.requests()*2, 1)
        env = OnlinePlacement(self.requests()[:1], 1)
        env.step(0)
        self.assertEqual(env.action_mask(), [False, False])
        with self.assertRaises(ValueError): env.step(0)
