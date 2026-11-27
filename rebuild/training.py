"""Resumable training at safe optimizer/rollout boundaries, including replay and RNG.
PPO uses fixed scalar learning/clip schedules; a chunk ends after a complete rollout.
Snapshots contain optimizer, environment, training progress and RNG, not weights alone.
"""
from collections import deque
import copy
import gzip
import json
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from algorithms.dqn import DQNAgent, Replay
from rebuild.environment import PlacementEnv
from rebuild.io import atomic_json, sha

torch.set_num_threads(1)
REPLAY_ARRAYS = ['s', 's2', 'm2', 'a', 'r', 'd', 'g']


class Trainer:
    def __init__(self, config, algorithm, seed, corpus, identity):
        self.config = copy.deepcopy(config)
        self.algorithm, self.seed, self.identity = algorithm, seed, identity
        from rebuild.factory import environment
        self.env = environment(config['env'], 'train', corpus)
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

    def predict(self, observation, mask):
        if self.algorithm == 'PPO':
            return int(self.model.predict(observation, action_masks=mask, deterministic=True)[0])
        return self.agent.predict(observation, mask)

    def advance(self, target, stop=lambda: False):
        if self.algorithm == 'PPO':
            if target % self.block:
                raise ValueError('PPO target must end on a complete rollout')
            owner = self

            class Episodes(BaseCallback):
                def _on_step(self):
                    for info in self.locals['infos']:
                        if 'episode_metrics' in info:
                            owner.train_scores.append(float(info['episode_metrics']['score']))
                    return True

            while self.step < target and not stop():
                self.model.learn(total_timesteps=self.block, reset_num_timesteps=False, callback=Episodes())
                self.step = int(self.model.num_timesteps)
            return
        hp = self.hp
        while self.step < target and not stop():
            t = self.step + 1
            epsilon = max(hp['eps_end'], 1-(1-hp['eps_end'])*t/hp['exploration_steps'])
            action = int(self.agent.rng.choice(np.flatnonzero(self.mask))) if self.agent.rng.random() < epsilon else self.predict(self.obs, self.mask)
            obs2, reward, terminal, truncation, info = self.env.step(action)
            end = terminal or truncation
            mask2 = np.ones(self.env.sim.M, bool) if terminal else self.env.action_masks()
            self.nbuf.append((self.obs, action, reward, obs2, mask2, terminal))
            if len(self.nbuf) == int(hp.get('n_step', 1)):
                self.agent._emit(self.nbuf, self.replay, hp['gamma'])
                self.nbuf.popleft()
            if end:
                while self.nbuf:
                    self.agent._emit(self.nbuf, self.replay, hp['gamma'])
                    self.nbuf.popleft()
                self.train_scores.append(float(info['episode_metrics']['score']))
                self.obs, _ = self.env.reset()
                self.mask = self.env.action_masks()
            else:
                self.obs, self.mask = obs2, mask2
            if t >= hp['learning_starts'] and t % hp['train_freq'] == 0 and self.replay.n >= hp['batch_size']:
                self.agent._update(self.replay)
            if t % hp['target_update'] == 0:
                self.agent.tgt.load_state_dict(self.agent.net.state_dict())
            self.step = t

    def snapshot(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        pending = Path(tempfile.mkdtemp(prefix='.pending_', dir=directory))
        state = {'identity': self.identity, 'step': self.step, 'env': self.env.state(),
                 'numpy_global': np.random.get_state(), 'python_rng': random.getstate(),
                 'torch_rng': torch.get_rng_state(), 'train_scores': list(self.train_scores), 'curve': self.curve}
        if self.algorithm == 'PPO':
            self.model.save(pending/'model.zip')
        else:
            self.agent.save(pending/'model.pt')
            state.update({'network': self.agent.net.state_dict(), 'target': self.agent.tgt.state_dict(),
                          'optimizer': self.agent.opt.state_dict(), 'agent_rng': self.agent.rng.bit_generator.state,
                          'replay': {key: getattr(self.replay, key)[:self.replay.n].copy() for key in REPLAY_ARRAYS},
                          'replay_n': self.replay.n, 'replay_p': self.replay.p,
                          'nbuf': list(self.nbuf), 'obs': self.obs, 'mask': self.mask})
        # Lossless compression is important for fixed600-slot sparse queue observations.
        with gzip.open(pending/'state.pt.gz','wb',compresslevel=1) as stream:
            torch.save(state,stream,_use_new_zipfile_serialization=False)
        files = {path.name: sha(path) for path in pending.iterdir()}
        # fsync files before the generation/pointer commit; keep the preceding generation.
        for path in pending.iterdir():
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        generation = directory/f'checkpoint_{self.step:09d}_{os.getpid()}'
        if generation.exists():
            generation = directory/(generation.name+'_'+pending.name.removeprefix('.pending_'))
        os.replace(pending, generation)
        pointer = {'identity': self.identity, 'step': self.step, 'directory': generation.name, 'files': files}
        atomic_json(directory/'LATEST.json', pointer)
        keep = sorted([p for p in directory.glob('checkpoint_*') if p.is_dir()], key=lambda p:p.stat().st_mtime_ns)
        for old in keep[:-2]:
            shutil.rmtree(old)
        return pointer

    def restore(self, directory):
        directory = Path(directory)
        pointer = json.loads((directory/'LATEST.json').read_text())
        if pointer['identity'] != self.identity:
            raise RuntimeError('Code/config/data/version mismatch; use a new run')
        generation = directory/pointer['directory']
        for name, digest in pointer['files'].items():
            if sha(generation/name) != digest:
                raise RuntimeError('Checkpoint generation hash mismatch')
        with gzip.open(generation/'state.pt.gz','rb') as stream:
            state = torch.load(stream, weights_only=False, map_location='cpu')
        assert state['identity'] == self.identity
        self.env.restore(state['env'])
        self.step, self.curve = state['step'], state['curve']
        self.train_scores = deque(state['train_scores'], maxlen=100)
        if self.algorithm == 'PPO':
            self.model = MaskablePPO.load(generation/'model.zip', device='cpu')
            self.model.set_env(self.vec, force_reset=False)
            assert self.model._last_obs is not None
        else:
            self.agent.net.load_state_dict(state['network'])
            self.agent.tgt.load_state_dict(state['target'])
            self.agent.opt.load_state_dict(state['optimizer'])
            self.agent.rng.bit_generator.state = state['agent_rng']
            self.replay.n, self.replay.p = state['replay_n'], state['replay_p']
            for key in REPLAY_ARRAYS:
                getattr(self.replay,key)[:self.replay.n] = state['replay'][key]
            self.nbuf = deque(state['nbuf'])
            self.obs, self.mask = state['obs'], state['mask']
            np.testing.assert_array_equal(self.obs, self.env.sim.obs())
        np.random.set_state(state['numpy_global'])
        random.setstate(state['python_rng'])
        torch.set_rng_state(state['torch_rng'])
        return pointer
