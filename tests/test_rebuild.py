"""Independent state-alias fixture and bitwise interrupted-training controls for v2."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from rebuild.environment import PlacementEnv
from rebuild.training import Trainer
from src.env import QCloudSim

ROOT = Path(__file__).resolve().parents[1]


class RebuildCorrectness(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        arrays = dict(width=np.array([2, 2]), orig_depth=np.array([2, 3]), algo=np.array(['a','b']),
                      depth=np.array([[2,3,4,5],[3,4,5,6]]), cx=np.ones((2,4),dtype=int),
                      g1=np.ones((2,4),dtype=int), meas=np.full((2,4),2,dtype=int))
        for split in ['train','val','confirmation']:
            np.savez_compressed(self.directory/f'{split}.npz',**arrays)
        self.config=json.loads((ROOT/'configs/official.json').read_text())
        self.config['env'].update(n_tasks=4,node_names=['perth','hanoi'],queue_capacity=16)
        self.config['algos']['PPO'].update(n_steps=16,batch_size=16,n_epochs=1,net_arch=[16])
        for name in ['DQN','DDQN3']:
            self.config['algos'][name].update(buffer_size=128,batch_size=16,learning_starts=16,
                                             train_freq=2,target_update=16,hidden=[16],exploration_steps=64)

    def tearDown(self):
        self.temporary.cleanup()

    def test_queue_completion_alias_is_resolved_without_future_leak(self):
        first=PlacementEnv(self.config['env'],'train',self.directory)
        second=PlacementEnv(self.config['env'],'train',self.directory)
        for env,finishes in [(first,[1.,3.]),(second,[2.,3.])]:
            sim=env.sim
            sim.reset((np.zeros(4,dtype=int),np.array([0.,0.,0.,1.5])))
            sim.i=2;sim.fin[0]=finishes;sim.next_free[0]=3.;sim._prep()
        # Same queue count and end time, different inner finish: historical obs aliases them.
        np.testing.assert_array_equal(QCloudSim.obs(first.sim),QCloudSim.obs(second.sim))
        self.assertFalse(np.array_equal(first.sim.obs(),second.sim.obs()))
        before=first.sim.obs().copy();first.sim.arrival[3]=9999.
        np.testing.assert_array_equal(before,first.sim.obs())
        for env in [first,second]:env.sim.cur_arr=1.5;env.sim._prep()
        self.assertEqual(first.sim.view()['qlen'][0],1.)
        self.assertEqual(second.sim.view()['qlen'][0],2.)

    def test_episode_length_shift_keeps_dimension_and_exposes_absolute_horizon(self):
        first=PlacementEnv(self.config['env'],'train',self.directory)
        config=copy.deepcopy(self.config['env']);config['n_tasks']=8
        second=PlacementEnv(config,'train',self.directory)
        a,_=first.reset(seed=9);b,_=second.reset(seed=9)
        self.assertEqual(a.shape,b.shape)
        self.assertEqual(a[1],4/16)
        self.assertEqual(b[1],8/16)

    def test_confirmation_and_terminal_guards(self):
        with self.assertRaises(PermissionError):PlacementEnv(self.config['env'],'confirmation',self.directory)
        env=PlacementEnv(self.config['env'],'train',self.directory);env.reset(seed=9)
        for _ in range(4):env.step(0)
        with self.assertRaises(RuntimeError):env.step(0)
        with self.assertRaises(ValueError):
            env.reset(seed=9);env.step(-1)

    def test_exact_dqn_and_ddqn_resume(self):
        for algorithm in ['DQN','DDQN3']:
            with self.subTest(algorithm=algorithm):
                trainer=Trainer(self.config,algorithm,8,self.directory,'fixture')
                trainer.advance(32);trainer.snapshot(self.directory/algorithm)
                trainer.advance(64)
                expected=copy.deepcopy(trainer.agent.net.state_dict())
                expected_obs=trainer.obs.copy()
                restored=Trainer(self.config,algorithm,8,self.directory,'fixture')
                restored.restore(self.directory/algorithm);restored.advance(64)
                for key,value in expected.items():self.assertTrue(torch.equal(value,restored.agent.net.state_dict()[key]),key)
                np.testing.assert_array_equal(expected_obs,restored.obs)
                self.assertEqual(trainer.replay.n,restored.replay.n)
                for key in ['s','s2','a','r','d','g','m2']:
                    np.testing.assert_array_equal(getattr(trainer.replay,key)[:trainer.replay.n],getattr(restored.replay,key)[:restored.replay.n])
                wrong=Trainer(self.config,algorithm,8,self.directory,'changed-version')
                with self.assertRaises(RuntimeError):wrong.restore(self.directory/algorithm)

    def test_exact_maskableppo_resume(self):
        trainer=Trainer(self.config,'PPO',8,self.directory,'fixture')
        trainer.advance(32);trainer.snapshot(self.directory/'PPO');trainer.advance(64)
        expected=copy.deepcopy(trainer.model.policy.state_dict())
        restored=Trainer(self.config,'PPO',8,self.directory,'fixture')
        restored.restore(self.directory/'PPO');restored.advance(64)
        for key,value in expected.items():self.assertTrue(torch.equal(value,restored.model.policy.state_dict()[key]),key)
        np.testing.assert_array_equal(trainer.model._last_obs,restored.model._last_obs)


if __name__=='__main__':unittest.main()
