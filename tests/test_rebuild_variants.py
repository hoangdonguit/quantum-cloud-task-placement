"""Auxiliary wrappers: identity control, feature scope, shared estimates and real drift."""
import copy
import unittest
import numpy as np
import torch
import test_rebuild as fixtures
from rebuild.training import Trainer
from rebuild.variants import VariantTrainer,VariantEnv,feature_indices


class Variants(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.RebuildCorrectness();self.fixture.setUp()
        self.config=self.fixture.config;self.directory=self.fixture.directory

    def tearDown(self):self.fixture.tearDown()

    def test_unmodified_variant_matches_main_training(self):
        for algorithm in ['PPO','DQN','DDQN3']:
            with self.subTest(algorithm=algorithm):
                main=Trainer(self.config,algorithm,7,self.directory,'a');main.advance(32)
                expected=copy.deepcopy(main.model.policy.state_dict() if algorithm=='PPO' else main.agent.net.state_dict())
                auxiliary=VariantTrainer(self.config,algorithm,7,self.directory,'b');auxiliary.advance(32)
                actual=auxiliary.model.policy.state_dict() if algorithm=='PPO' else auxiliary.agent.net.state_dict()
                for key,value in expected.items():self.assertTrue(torch.equal(value,actual[key]),key)

    def test_feature_and_noisy_estimates_resume(self):
        config=copy.deepcopy(self.config);config['env']['feature_ablation']='queue';config['env']['estimate_sigma']=.3
        trainer=VariantTrainer(config,'DDQN3',7,self.directory,'variant');trainer.advance(32);trainer.snapshot(self.directory/'variant')
        self.assertTrue((trainer.env.sim.obs()[feature_indices(trainer.env.sim,'queue')]==0).all())
        trainer.advance(64);expected=copy.deepcopy(trainer.agent.net.state_dict())
        resumed=VariantTrainer(config,'DDQN3',7,self.directory,'variant');resumed.restore(self.directory/'variant');resumed.advance(64)
        for key,value in expected.items():self.assertTrue(torch.equal(value,resumed.agent.net.state_dict()[key]),key)
        before=resumed.env.sim.logF.copy();a=resumed.env.sim.view();b=resumed.env.sim.view()
        np.testing.assert_array_equal(a['exec'],b['exec']);np.testing.assert_array_equal(before,resumed.env.sim.logF)

    def test_drift_changes_true_quality_and_reset_restores_snapshot(self):
        config=copy.deepcopy(self.config['env']);config['quality_drift_factor']=2
        env=VariantEnv(config,'train',self.directory);env.reset(seed=2);original=env.sim.logF.copy()
        env.step(0);env.step(0)
        self.assertTrue(env.sim.drifted);self.assertTrue((env.sim.logF<original).all())
        env.reset(seed=2);np.testing.assert_array_equal(env.sim.logF,original)


if __name__=='__main__':unittest.main()
