"""Experimental cooperative bid actor-critic, not MAPPO/Rainbow reproduction.

Each node samples a binary offer from a shared local actor. A fixed arbiter
uniformly selects among feasible offers, or among feasible nodes if nobody offers.
All nodes share completion reward and a centralized critic. A centralized-bid
control uses identical joint actions/arbiter with a global actor. A categorical
control selects a node directly. These are small custom A2C-style controls.
"""
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical
from rebuild.io import atomic_json, sha

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ['extensions/event_queue.py', 'extensions/online.py', 'extensions/gym_env.py', 'extensions/cooperative.py']


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outputs))


class CooperativeTrainer:
    def __init__(self, env, mode='local_bids', seed=4100):
        if mode not in ['local_bids', 'global_bids', 'categorical']:
            raise ValueError('Unknown actor mode')
        torch.manual_seed(seed)
        self.env, self.mode = env, mode
        self.nodes = env.config['nodes']
        self.width = 7+env.capacity
        dimension = env.observation_space.shape[0]
        self.actor = mlp(4+self.width if mode == 'local_bids' else dimension,
                         1 if mode == 'local_bids' else self.nodes)
        self.critic = mlp(dimension, 1)
        self.optimizer = torch.optim.Adam(list(self.actor.parameters())+list(self.critic.parameters()), lr=3e-4)
        self.obs, _ = env.reset(seed=seed)
        self.steps = 0
        self.updates = 0
        self.fallbacks = 0
        self.waits = 0

    def local_inputs(self, observation):
        x = torch.as_tensor(observation, dtype=torch.float32)
        return torch.cat([x[:4].expand(self.nodes, 4), x[4:].reshape(self.nodes, self.width)], dim=1)

    def choose(self, observation, mask, deterministic=False):
        x = torch.as_tensor(observation, dtype=torch.float32)
        logits = self.actor(self.local_inputs(observation)).flatten() if self.mode == 'local_bids' else self.actor(x)
        allowed = torch.as_tensor(mask[:self.nodes], dtype=torch.bool)
        zero = logits.sum()*0.
        if not allowed.any():
            return self.nodes, zero, zero, False
        if self.mode == 'categorical':
            distribution = Categorical(logits=logits.masked_fill(~allowed, -torch.inf))
            action = torch.argmax(distribution.logits) if deterministic else distribution.sample()
            return int(action), distribution.log_prob(action), distribution.entropy(), False
        distribution = Bernoulli(logits=logits)
        bids = (logits >= 0).float() if deterministic else distribution.sample()
        offered = allowed & bids.bool()
        fallback = not bool(offered.any())
        candidates = torch.nonzero(allowed if fallback else offered).flatten()
        # Same arbiter for local/global bids; deterministic evaluation uses node-ID tie.
        chosen = candidates[0] if deterministic else candidates[torch.randint(len(candidates), ())]
        return int(chosen), distribution.log_prob(bids)[allowed].sum(), distribution.entropy()[allowed].sum(), fallback

    def advance(self, target):
        if target < self.steps or target % 32:
            raise ValueError('Target must be a nondecreasing multiple of rollout32')
        while self.steps < target:
            values, logprobs, entropies, rewards, terminals = [], [], [], [], []
            for _ in range(min(32, target-self.steps)):
                action, logprob, entropy, fallback = self.choose(self.obs, self.env.action_masks())
                value = self.critic(torch.as_tensor(self.obs)).squeeze()
                next_obs, reward, done, _, _ = self.env.step(action)
                values.append(value);logprobs.append(logprob);entropies.append(entropy)
                rewards.append(reward);terminals.append(done)
                self.fallbacks += fallback
                self.waits += action == self.nodes
                self.steps += 1
                self.obs = self.env.reset()[0] if done else next_obs
            with torch.no_grad():
                tail = self.critic(torch.as_tensor(self.obs)).squeeze()
                returns = []
                for reward, done in zip(reversed(rewards), reversed(terminals)):
                    tail = torch.as_tensor(reward)+(0. if done else tail)  # gamma=1
                    returns.append(tail)
                returns = torch.stack(list(reversed(returns)))
            values = torch.stack(values)
            advantage = returns-values
            loss = -(torch.stack(logprobs)*advantage.detach()).mean()+.5*advantage.square().mean()-.01*torch.stack(entropies).mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(self.actor.parameters())+list(self.critic.parameters()), .5)
            self.optimizer.step()
            self.updates += 1

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        self.env.save_state(directory/'environment.json')
        torch.save({'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(),
                    'optimizer': self.optimizer.state_dict(), 'obs': self.obs,
                    'steps': self.steps, 'updates': self.updates, 'fallbacks': self.fallbacks,
                    'waits': self.waits, 'mode': self.mode, 'torch_rng': torch.get_rng_state(),
                    'numpy_rng': np.random.get_state(), 'python_rng': random.getstate()}, directory/'training.pt')
        atomic_json(directory/'MANIFEST.json', {
            'scope': 'Custom cooperative actor-critic checkpoint, rollout boundary; trusted local files only',
            'sources': {name: sha(ROOT/name) for name in SOURCES},
            'files': {name: sha(directory/name) for name in ['training.pt', 'environment.json']}})

    def restore(self, directory):
        directory = Path(directory)
        record = json.loads((directory/'MANIFEST.json').read_text())
        for name, digest in record['sources'].items():
            if sha(ROOT/name) != digest:raise ValueError(f'Changed source: {name}')
        for name, digest in record['files'].items():
            if sha(directory/name) != digest:raise ValueError(f'Corrupt checkpoint: {name}')
        state = torch.load(directory/'training.pt', map_location='cpu', weights_only=False)
        if state['mode'] != self.mode:raise ValueError('Actor mode changed')
        obs = self.env.restore_state(directory/'environment.json')
        np.testing.assert_array_equal(obs, state['obs'])
        self.actor.load_state_dict(state['actor']);self.critic.load_state_dict(state['critic'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.obs = obs
        for name in ['steps', 'updates', 'fallbacks', 'waits']:setattr(self, name, state[name])
        torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
