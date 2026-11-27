"""Versioned compact state, shared information and exact resume checks."""
import copy
import argparse
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

import test_rebuild as fixtures
from rebuild.factory import environment, simulator
from rebuild.training import Trainer
from src.env import T_OBS
from scripts.rebuild_recover_artifacts import equal
from rebuild.io import atomic_json, sha


class Research(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.RebuildCorrectness()
        self.fixture.setUp()
        self.config = self.fixture.config
        self.config['env']['observation_version'] = 'compact58-v1'

    def tearDown(self):
        self.fixture.tearDown()

    def test_shared_noisy_estimates_and_feature_scope(self):
        config = dict(self.config['env'], estimate_sigma=.3)
        env = environment(config,'train',self.fixture.directory)
        obs,_ = env.reset(seed=11)
        view = env.sim.view()
        self.assertEqual(len(obs),28)  # two-node fixture; five-node production is58
        for node in range(env.sim.M):
            self.assertAlmostEqual(obs[5+node*10+8],np.log1p(view['exec'][node])/T_OBS,places=6)
            self.assertAlmostEqual(obs[5+node*10+9],view['frel'][node],places=6)
        config['feature_ablation'] = 'horizon_age'
        ablated = simulator(config,'train',self.fixture.directory)
        ablated.reset(ablated.make_workload(9))
        np.testing.assert_array_equal(ablated.obs()[-3:],0.)
        with self.assertRaises(ValueError):
            environment(dict(config,observation_version='unknown'),'train',self.fixture.directory)

    def test_exact_resume_all_three_algorithms(self):
        self.config['env'].update(estimate_sigma=.1,quality_drift_factor=2.)
        for algorithm in ['PPO','DQN','DDQN3']:
            with self.subTest(algorithm=algorithm):
                trainer = Trainer(self.config,algorithm,8,self.fixture.directory,'research-fixture')
                trainer.advance(32)
                trainer.snapshot(self.fixture.directory/algorithm)
                trainer.advance(64)
                expected = copy.deepcopy(trainer.model.policy.state_dict() if algorithm=='PPO' else trainer.agent.net.state_dict())
                restored = Trainer(self.config,algorithm,8,self.fixture.directory,'research-fixture')
                restored.restore(self.fixture.directory/algorithm)
                restored.advance(64)
                actual = restored.model.policy.state_dict() if algorithm=='PPO' else restored.agent.net.state_dict()
                for key,value in expected.items():
                    self.assertTrue(torch.equal(value,actual[key]),(algorithm,key))
                self.assertTrue(equal(trainer.env.state(),restored.env.state()))

    def test_auxiliary_target_boundary_recovers_without_gradient_replay(self):
        from scripts import rebuild_auxiliary as driver
        directory = self.fixture.directory/'job'
        directory.mkdir()
        config = copy.deepcopy(self.config)
        config['train'] = {'timesteps':64,'eval_every':16}
        protocol = {'validation_workloads':[61000,61001]}
        atomic_json(self.fixture.directory/'AUX_PROTOCOL.json',protocol)
        job = {'config':config,'algorithm':'DDQN3','seed':8,'identity':'aux-boundary',
               'aux_protocol_sha256':sha(self.fixture.directory/'AUX_PROTOCOL.json')}
        atomic_json(directory/'JOB.json',job)
        trainer = Trainer(config,'DDQN3',8,self.fixture.directory,job['identity'])
        trainer.advance(64)
        trainer.snapshot(directory/'checkpoints')
        expected = copy.deepcopy(trainer.agent.net.state_dict())
        # Worker expects corpus/ below the base root; reuse the existing fixture bytes.
        import shutil
        corpus = self.fixture.directory/'corpus'
        corpus.mkdir()
        for split in ['train','val','confirmation']:
            shutil.copy2(self.fixture.directory/f'{split}.npz',corpus/f'{split}.npz')
        driver.STOP.clear()
        with patch.object(driver,'verify',return_value=(self.fixture.directory,protocol,self.fixture.directory,{})):
            driver.worker(argparse.Namespace(root=self.fixture.directory,job=directory/'JOB.json'))
        restored = Trainer(config,'DDQN3',8,self.fixture.directory,job['identity'])
        restored.restore(directory/'checkpoints')
        for key,value in expected.items():
            self.assertTrue(torch.equal(value,restored.agent.net.state_dict()[key]))
        self.assertEqual(restored.step,64)
        self.assertEqual(restored.curve[-1]['steps'],64)
        self.assertEqual(json.loads((directory/'STATUS.json').read_text())['status'],'completed')


if __name__=='__main__':
    unittest.main()
