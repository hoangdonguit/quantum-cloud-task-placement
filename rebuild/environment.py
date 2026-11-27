"""Full FIFO residual-state observation v2; historical dynamics are inherited unchanged.
The state exposes current task costs/mask, dispatcher age, remaining horizon and all
outstanding completion residuals. Under fixed profiles and iid task/arrival sampling
these quantities determine the next observable queue and reward distribution.
No future tasks/arrivals are exposed. Float32 is finite precision; noisy estimates
are a separate partially observed variant, not a proven Markov representation.
"""
import copy
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.env import QCloudSim
from src.data import Pool, MODELS


class PlacementSim(QCloudSim):
    def __init__(self, config, split, corpus, confirmation_authorized=False):
        if split == 'confirmation' and not confirmation_authorized:
            raise PermissionError('Confirmation cannot be opened during tuning/training')
        mapped = 'test' if split == 'confirmation' else split
        super().__init__(config, 'train')  # Historical pool is immediately replaced; no historical test access.
        with np.load(Path(corpus) / f'{split}.npz', allow_pickle=False) as archive:
            self.pool = Pool({key: archive[key] for key in archive.files})
        self.split = mapped
        mi = np.array([MODELS.index(node['model']) for node in self.nodes])
        qubits = np.array([node['qubits'] for node in self.nodes])
        p = self.pool
        self.feas = (p.depth[:, mi] >= 0) & (p.width[:, None] <= qubits[None, :])
        self.exec = np.where(self.feas, p.depth[:, mi] / np.array([n['d1cps'] for n in self.nodes])[None, :] * self.shots, np.inf)
        self.logF = np.where(self.feas, sum(p.__dict__[key][:, mi] * np.log1p(-np.array([node[error] for node in self.nodes]))
                            for key, error in [('cx', 'e_2q'), ('g1', 'e_1q'), ('meas', 'e_ro')]), -np.inf)
        self.allowed = np.flatnonzero(self.feas.any(axis=1) & (p.width <= config['max_width']))
        if not len(self.allowed):
            raise ValueError(f'Empty allowed pool for {split}/{config["max_width"]}')
        self.queue_capacity = int(config.get('queue_capacity',600))
        if int(config['n_tasks'])>self.queue_capacity:raise ValueError('Episode exceeds declared queue capacity')
        self.obs_dim = 7 + self.M * (12 + self.queue_capacity)

    def obs(self):
        if self.v is None:
            return np.zeros(self.obs_dim, np.float32)
        v = self.v
        task = [self.i / self.queue_capacity, (self.n-self.i)/self.queue_capacity, self.kappa/max(1,self.max_resched),
                np.log1p(self.cur_arr-self.arrival[self.i]), self.pool.width[v['row']]/127,
                np.log1p(self.pool.orig_depth[v['row']]), self.shots/1024]
        nodes = []
        for j, node in enumerate(self.nodes):
            residuals = [max(0., finish-self.cur_arr) for finish in self.fin[j] if finish > self.cur_arr]
            queue = np.zeros(self.queue_capacity, dtype=np.float64)
            queue[:len(residuals)] = np.log1p(residuals)
            # No clipping of static quantities; explicit feasibility disambiguates exec=0.
            nodes.extend([float(v['feas'][j]), node['qubits']/127, node['d1cps']/100000,
                          node['e_2q'], node['e_1q'], node['e_ro'], node['t2_us']/300,
                          np.log1p(v['wait'][j]), v['qlen'][j]/self.queue_capacity,
                          np.log1p(v['exec'][j]) if v['feas'][j] else 0., v['frel'][j], node['clops']/3000])
            nodes.extend(queue)
        result = np.asarray(task+nodes, dtype=np.float32)
        assert len(result) == self.obs_dim and np.isfinite(result).all()
        return result


DYNAMIC = ['idx', 'arrival', 'n', 'i', 'next_free', 'fin', 'cur_arr', 'kappa', 'n_fail', 'penalty', 'rec']


class PlacementEnv(gym.Env):
    def __init__(self, config, split, corpus, confirmation_authorized=False):
        super().__init__()
        self.sim = PlacementSim(config, split, corpus, confirmation_authorized)
        self.action_space = spaces.Discrete(self.sim.M)
        self.observation_space = spaces.Box(0., np.inf, (self.sim.obs_dim,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        workload_seed = int(self.np_random.integers(0, 2**31-1))
        return self.sim.reset(self.sim.make_workload(workload_seed)), {}

    def step(self, action):
        if self.sim.v is None:
            raise RuntimeError('step after terminal requires reset')
        if not 0 <= int(action) < self.sim.M:
            raise ValueError('Action outside Discrete range')
        observation, reward, terminal, info = self.sim.step(action)
        if terminal:
            info['episode_metrics'] = self.sim.metrics()
        return observation, float(reward), terminal, False, info

    def action_masks(self):
        return self.sim.action_masks()

    def state(self):
        return {'dynamic': {key: copy.deepcopy(getattr(self.sim,key)) for key in DYNAMIC},
                'rng': copy.deepcopy(self.np_random.bit_generator.state)}

    def restore(self, state):
        self.sim.__dict__.update(copy.deepcopy(state['dynamic']))
        self.np_random.bit_generator.state = copy.deepcopy(state['rng'])
        self.sim._prep()
