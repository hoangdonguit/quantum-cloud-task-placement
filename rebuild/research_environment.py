"""Compact research state with shared estimate noise and synthetic drift.

The FIFO/reward dynamics and canonical inputs are inherited unchanged. The
versioned state exposes horizon/dispatcher age without expanding every queued
completion into network inputs. It remains a declared model, not a physical
state-fidelity measurement or a formal finite-precision Markov proof.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from rebuild.variants import VariantEnv, VariantSim
from src.env import QCloudSim, obs_groups


class ResearchSim(VariantSim):
    def __init__(self, config, split, corpus, confirmation_authorized=False):
        super().__init__(config, split, corpus, confirmation_authorized)
        self.obs_dim = 5 + 10*self.M + 3

    def obs(self):
        if self.v is None:
            return np.zeros(self.obs_dim, dtype=np.float32)
        # Keep the historical normalization, refreshing static error indicators
        # after a synthetic drift so that policy observations match current nodes.
        self.static = np.array([[n['qubits']/127., n['clops']/3000.,
                                 min(n['e_2q']/.03, 1.), min(n['e_ro']/.2, 1.),
                                 min(n['t2_us']/300., 1.)] for n in self.nodes])
        true_view = self.v
        self.v = self.view()  # identical estimated exec/quality exposed to heuristics
        try:
            base = QCloudSim.obs(self)
        finally:
            self.v = true_view
        extra = np.array([self.i/self.queue_capacity, (self.n-self.i)/self.queue_capacity,
                          np.log1p(self.cur_arr-self.arrival[self.i])], dtype=np.float32)
        result = np.concatenate([base, extra])
        group = self.cfg.get('feature_ablation')
        if group == 'horizon_age':
            result[-3:] = 0.
        elif group:
            result[obs_groups(self.M)[group]] = 0.
        return result


class ResearchEnv(VariantEnv):
    def __init__(self, config, split, corpus, confirmation_authorized=False):
        gym.Env.__init__(self)
        self.sim = ResearchSim(config, split, corpus, confirmation_authorized)
        self.action_space = spaces.Discrete(self.sim.M)
        self.observation_space = spaces.Box(0., np.inf, (self.sim.obs_dim,), np.float32)
