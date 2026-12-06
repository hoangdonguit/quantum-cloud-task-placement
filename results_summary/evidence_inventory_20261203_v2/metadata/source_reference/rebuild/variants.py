"""Isolated auxiliary observation variants and synthetic drift, outside main training code.
Each auxiliary protocol must hash this module. No variant is silently enabled for main.
"""
import copy
import hashlib

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from rebuild.environment import PlacementEnv, PlacementSim
from rebuild.training import Trainer


def feature_indices(sim,group):
    indices=[]
    for node in range(sim.M):
        start=7+node*(12+sim.queue_capacity)
        offsets={'node_static':[1,2,3,4,5,6,11], 'estimates':[9,10],
                 'queue':[7,8,*range(12,12+sim.queue_capacity)]}[group]
        indices.extend(start+offset for offset in offsets)
    return np.array(indices,dtype=int)


class VariantSim(PlacementSim):
    def __init__(self,config,split,corpus,confirmation_authorized=False):
        super().__init__(config,split,corpus,confirmation_authorized)
        self.original_nodes=copy.deepcopy(self.nodes)
        self.original_logF=self.logF.copy()
        self.drifted=False

    def reset(self,workload):
        self.nodes=copy.deepcopy(self.original_nodes);self.logF=self.original_logF.copy();self.drifted=False
        return super().reset(workload)

    def _prep(self):
        factor=float(self.cfg.get('quality_drift_factor',1.))
        if factor!=1. and self.i>=self.n//2 and not self.drifted:
            for node in self.nodes:
                for field in ['e_2q','e_1q','e_ro']:node[field]=min(.5,node[field]*factor)
            from src.data import MODELS
            mi=np.array([MODELS.index(node['model']) for node in self.nodes]);p=self.pool
            self.logF=np.where(self.feas,sum(p.__dict__[key][:,mi]*np.log1p(-np.array([node[error] for node in self.nodes]))
                               for key,error in [('cx','e_2q'),('g1','e_1q'),('meas','e_ro')]),-np.inf)
            self.drifted=True
        super()._prep()

    def view(self):
        original=super().view();sigma=float(self.cfg.get('estimate_sigma',0.))
        if original is None or sigma==0.:return original
        # Only current task identity/index/original arrival: same errors for every policy,
        # independent of decisions, queue state and global training RNG. No future access.
        digest=hashlib.sha256(np.array([self.i,self.idx[self.i],self.arrival[self.i]],dtype=np.float64).tobytes()).digest()
        rng=np.random.default_rng(int.from_bytes(digest[:8],'little'));result=dict(original)
        result['exec']=original['exec']*np.exp(sigma*rng.normal(size=self.M)-sigma*sigma/2)
        result['logF']=np.minimum(0.,original['logF']+sigma*rng.normal(size=self.M))
        best=result['logF'][original['feas']].max()
        result['frel']=np.where(original['feas'],np.exp(result['logF']-best),0.)
        result['F']=np.where(original['feas'],np.exp(result['logF']),0.)
        return result

    def obs(self):
        observation=super().obs()
        if self.v is not None and self.cfg.get('estimate_sigma',0.):
            observed=self.view()
            for j in range(self.M):
                start=7+j*(12+self.queue_capacity)
                observation[start+9]=np.log1p(observed['exec'][j]) if observed['feas'][j] else 0.
                observation[start+10]=observed['frel'][j]
        group=self.cfg.get('feature_ablation')
        if group:observation[feature_indices(self,group)]=0.
        return observation


class VariantEnv(PlacementEnv):
    def __init__(self,config,split,corpus,confirmation_authorized=False):
        gym.Env.__init__(self)
        self.sim=VariantSim(config,split,corpus,confirmation_authorized)
        self.action_space=spaces.Discrete(self.sim.M)
        self.observation_space=spaces.Box(0.,np.inf,(self.sim.obs_dim,),np.float32)

    def state(self):
        state=super().state()
        state['variant']={'nodes':copy.deepcopy(self.sim.nodes),'logF':self.sim.logF.copy(),'drifted':self.sim.drifted}
        return state

    def restore(self,state):
        super().restore(state)
        self.sim.__dict__.update(copy.deepcopy(state['variant']))
        self.sim._prep()


class VariantTrainer(Trainer):
    def __init__(self,config,algorithm,seed,corpus,identity):
        super().__init__(config,algorithm,seed,corpus,identity)
        # Replace before any training, without consuming a second model RNG initialization.
        if config['env'].get('observation_version') == 'compact58-v1':
            from rebuild.research_environment import ResearchEnv
            self.env=ResearchEnv(config['env'],'train',corpus)
        else:
            self.env=VariantEnv(config['env'],'train',corpus)
        if algorithm=='PPO':
            self.vec=DummyVecEnv([lambda:self.env]);self.vec.seed(seed)
            self.model.set_env(self.vec,force_reset=True)
        else:
            self.obs,_=self.env.reset(seed=seed);self.mask=self.env.action_masks()
