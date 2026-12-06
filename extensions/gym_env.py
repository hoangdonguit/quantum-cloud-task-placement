"""Versioned Gym adapter for the independent event environment.

Full queue durations are padded, never silently clipped. This observation remains
an explicitly declared partial observation; no formal Markov sufficiency claim.
Episode bank and node count are fixed for a model. Historical weights incompatible.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from extensions.online import OnlinePlacement, Request
from extensions.event_queue import Task, Completion

VERSION = 'event-placement-v1'


class EventPlacementEnv(gym.Env):
    def __init__(self, bank, nodes, discipline='fifo', downtime=None, beta=1., time_scale=120.):
        super().__init__()
        if not bank:
            raise ValueError('Nonempty episode bank required')
        self.bank = tuple(tuple(episode) for episode in bank)
        self.config = dict(nodes=nodes, discipline=discipline, downtime=downtime or {}, beta=beta, time_scale=time_scale)
        self.capacity = max(len(episode) for episode in bank)
        self.action_space = spaces.Discrete(nodes+1)
        self.observation_space = spaces.Box(0., np.inf, (4+nodes*(7+self.capacity),), np.float32)
        payload = {'version': VERSION, 'config': self.config,
                   'bank': [[asdict(r) for r in episode] for episode in self.bank]}
        self.binding = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        self.sim = None

    def _obs(self):
        if self.sim.done:
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        view = self.sim.observe()
        request = self.sim._requests[self.sim.index]
        values = [np.log1p(view['time']), np.log1p(view['task_age']),
                  self.sim.index/len(self.sim._requests), (len(self.sim._requests)-self.sim.index)/len(self.sim._requests)]
        for node in range(self.config['nodes']):
            queue = view['queued_durations'][node]
            if len(queue) > self.capacity:
                raise RuntimeError('Queue exceeds declared observation capacity')
            values += [float(view['available'][node]), float(request.feasible[node]),
                       np.log1p(view['durations'][node]), view['qualities'][node],
                       np.log1p(view['running_remaining'][node]), len(queue)/self.capacity,
                       float(view['mask'][node])]
            values += [np.log1p(x) for x in queue]+[0.]*(self.capacity-len(queue))
        return np.asarray(values, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        index = int(self.np_random.integers(len(self.bank)))
        self.sim = OnlinePlacement(self.bank[index], **self.config)
        self.episode_index = index
        return self._obs(), {'episode_index': index}

    def action_masks(self):
        return np.asarray(self.sim.action_mask(), dtype=bool)

    def step(self, action):
        _, reward, done = self.sim.step(int(action))
        info = {'metrics': self.sim.metrics()} if done else {}
        return self._obs(), reward, done, False, info

    def save_state(self, path):
        """Atomic JSON state, including episode-selection RNG; not optimizer state."""
        from rebuild.io import atomic_json
        s = self.sim
        state = {'version': VERSION, 'binding': self.binding, 'episode_index': self.episode_index,
                 'rng': self.np_random.bit_generator.state,
                 'now': s.now, 'index': s.index, 'done': s.done, 'earned': s._earned,
                 'queues': [[asdict(task) for task in queue] for queue in s.queues],
                 'running': [asdict(job) if job else None for job in s.running],
                 'completed': [asdict(job) for job in s.completed]}
        atomic_json(Path(path), state)

    def restore_state(self, path):
        state = json.loads(Path(path).read_text())
        if state['version'] != VERSION or state['binding'] != self.binding:
            raise ValueError('Environment version/config/bank mismatch')
        self.episode_index = state['episode_index']
        self.sim = OnlinePlacement(self.bank[self.episode_index], **self.config)
        self.np_random.bit_generator.state = state['rng']
        s = self.sim
        s.now, s.index, s.done, s._earned = state['now'], state['index'], state['done'], state['earned']
        s.queues = [[Task(**task) for task in queue] for queue in state['queues']]
        s.running = [Completion(**job) if job else None for job in state['running']]
        s.completed = [Completion(**job) for job in state['completed']]
        return self._obs()


def synthetic_bank(seed=409, episodes=4, tasks=20, nodes=3):
    """Synthetic engineering fixtures only; not a benchmark replacement."""
    rng = np.random.default_rng(seed)
    bank = []
    for _ in range(episodes):
        arrivals = np.cumsum(rng.exponential(2., tasks))
        episode = []
        for i, arrival in enumerate(arrivals):
            feasible = rng.random(nodes) > .2
            feasible[0] = True
            episode.append(Request(i, float(arrival), tuple(rng.uniform(.5, 8., nodes)),
                                   tuple(rng.uniform(.5, 1., nodes)), tuple(bool(x) for x in feasible)))
        bank.append(episode)
    return bank
