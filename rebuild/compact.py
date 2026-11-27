"""Experimental compact adapter, isolated from frozen v2 and historical weights.

Retains historical task/node features and adds absolute horizon and dispatcher
age. FIFO internal completion lists are retained in simulator snapshots, but
not expanded into hundreds of network inputs. This is not a proof that the
complete float32 observation is a fully observed MDP.
"""
from collections import deque
import copy

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from algorithms.dqn import DQNAgent, Replay
from rebuild.environment import PlacementEnv, PlacementSim
from rebuild.training import Trainer
from src.env import QCloudSim


class CompactSim(PlacementSim):
    def __init__(self, config, split, corpus, confirmation_authorized=False):
        super().__init__(config, split, corpus, confirmation_authorized)
        self.obs_dim = 5 + 10*self.M + 3

    def obs(self):
        if self.v is None:
            return np.zeros(self.obs_dim, dtype=np.float32)
        historical = QCloudSim.obs(self)
        extra = np.asarray([self.i/self.queue_capacity,
                            (self.n-self.i)/self.queue_capacity,
                            np.log1p(self.cur_arr-self.arrival[self.i])], dtype=np.float32)
        return np.concatenate([historical, extra])


class CompactEnv(PlacementEnv):
    def __init__(self, config, split, corpus, confirmation_authorized=False):
        gym.Env.__init__(self)
        self.sim = CompactSim(config, split, corpus, confirmation_authorized)
        self.action_space = spaces.Discrete(self.sim.M)
        self.observation_space = spaces.Box(0., np.inf, (self.sim.obs_dim,), np.float32)


class CompactTrainer(Trainer):
    """Same update/resume routines as v2, initialized with the compact dimension."""
    def __init__(self, config, algorithm, seed, corpus, identity):
        self.config = copy.deepcopy(config)
        self.algorithm, self.seed, self.identity = algorithm, seed, identity
        self.env = CompactEnv(config['env'], 'train', corpus)
        self.hp = copy.deepcopy(config['algos'][algorithm])
        self.hp.pop('kind')
        self.step = 0
        self.train_scores = deque(maxlen=100)
        self.curve = []
        self.nbuf = deque()
        if algorithm == 'PPO':
            net = self.hp.pop('net_arch')
            self.vec = DummyVecEnv([lambda: self.env])
            self.model = MaskablePPO('MlpPolicy', self.vec, seed=seed, device='cpu', verbose=0,
                                     policy_kwargs={'net_arch': net}, **self.hp)
            self.block = int(self.hp['n_steps'])
        else:
            self.agent = DQNAgent(self.env.sim.obs_dim, self.env.sim.M, self.hp, seed)
            self.replay = Replay(int(self.hp['buffer_size']), self.env.sim.obs_dim, self.env.sim.M)
            self.obs, _ = self.env.reset(seed=seed)
            self.mask = self.env.action_masks()
            self.block = 100
