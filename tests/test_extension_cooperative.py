"""Joint-action masks, local information and exact resume for experimental MARL."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from extensions.gym_env import EventPlacementEnv, synthetic_bank
from extensions.cooperative import CooperativeTrainer


class CooperativeTests(unittest.TestCase):
    def env(self):return EventPlacementEnv(synthetic_bank(), 3, 'sjf')

    def test_local_actor_cannot_see_other_queue(self):
        trainer = CooperativeTrainer(self.env())
        observation = trainer.obs.copy()
        before = trainer.local_inputs(observation)[0].clone()
        observation[4+trainer.width+6] += 100
        torch.testing.assert_close(before, trainer.local_inputs(observation)[0], rtol=0, atol=0)

    def test_masks_and_forced_wait(self):
        for mode in ['local_bids', 'global_bids', 'categorical']:
            trainer = CooperativeTrainer(self.env(), mode)
            for _ in range(20):
                action, logprob, entropy, _ = trainer.choose(trainer.obs, [False, True, False, False])
                self.assertEqual(action, 1)
                self.assertTrue(torch.isfinite(logprob) and torch.isfinite(entropy))
            action, logprob, _, _ = trainer.choose(trainer.obs, [False, False, False, True])
            self.assertEqual(action, 3);self.assertEqual(float(logprob.detach()), 0.)

    def test_exact_training_resume_three_modes(self):
        torch.set_num_threads(1)
        for mode in ['local_bids', 'global_bids', 'categorical']:
            continuous = CooperativeTrainer(self.env(), mode, 70)
            continuous.advance(256)
            split = CooperativeTrainer(self.env(), mode, 70)
            split.advance(128)
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp)/'state'
                split.save(path)
                restored = CooperativeTrainer(self.env(), mode, 999)
                restored.restore(path)
                restored.advance(256)
            for module in ['actor', 'critic']:
                for name, tensor in getattr(continuous, module).state_dict().items():
                    self.assertTrue(torch.equal(tensor, getattr(restored, module).state_dict()[name]), (mode, name))
            a = continuous.optimizer.state_dict()['state']
            b = restored.optimizer.state_dict()['state']
            for key in a:
                for name, value in a[key].items():
                    if isinstance(value, torch.Tensor):self.assertTrue(torch.equal(value, b[key][name]))
                    else:self.assertEqual(value, b[key][name])
            np.testing.assert_array_equal(continuous.obs, restored.obs)
            self.assertEqual((continuous.fallbacks, continuous.waits), (restored.fallbacks, restored.waits))
