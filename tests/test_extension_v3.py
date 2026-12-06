"""Versioned policy sampling and bank parity tests; historical algorithms untouched."""
import unittest
from pathlib import Path
import numpy as np,torch
from extensions.online import Request
from extensions.gym_env import EventPlacementEnv
from extensions.cooperative import CooperativeTrainer
from scripts.extension_v3.events import act
from scripts.extension_v3.common import episodes,read,ROOT
from scripts.extension_v3.control import owned

class CampaignTests(unittest.TestCase):
 def test_stochastic_bid_action_matches_training_sampler(self):
  env=EventPlacementEnv([[Request(0,0.,(1.,2.),(1.,.9),(True,True))]],2)
  for mode in ['local_bids','global_bids','categorical']:
   m=CooperativeTrainer(env,mode,7)
   for seed in range(20):
    torch.manual_seed(seed);a,_,_,fallback=m.choose(m.obs,[True,True,False],deterministic=False)
    torch.manual_seed(seed);b,f=act(m,mode,m.obs,[True,True,False],'bernoulli','uniform')
    self.assertEqual((a,fallback),(b,f))
 def test_masks_wait_and_all_four_modes(self):
  env=EventPlacementEnv([[Request(0,0.,(1.,2.),(1.,.9),(True,True))]],2);m=CooperativeTrainer(env,'local_bids',8)
  for bids in ['bernoulli','threshold']:
   for arbiter in ['uniform','first']:
    for _ in range(20):self.assertEqual(act(m,'local_bids',m.obs,[False,True,False],bids,arbiter)[0],1)
    self.assertEqual(act(m,'local_bids',m.obs,[False,False,True],bids,arbiter),(2,False))
 def test_fallback_uniform_not_first_and_reproducible(self):
  env=EventPlacementEnv([[Request(0,0.,(1.,2.),(1.,.9),(True,True))]],2);m=CooperativeTrainer(env,'local_bids',9)
  with torch.no_grad():
   for p in m.actor.parameters():p.zero_()
   m.actor[-1].bias.fill_(-10)
  self.assertEqual(act(m,'local_bids',m.obs,[True,True,False],'threshold','first'),(0,True))
  actions=[act(m,'local_bids',m.obs,[True,True,False],'threshold','uniform')[0] for _ in range(100)]
  self.assertEqual(set(actions),{0,1})
 def test_ownership_does_not_signal_unrelated_pid(self):
  import os,psutil
  self.assertFalse(owned(Path('/tmp/unrelated-campaign'),{'pid':os.getpid(),'create_time':psutil.Process().create_time()}))
 def test_new_bank_shape_and_episode_quality(self):
  path=ROOT/'results/extensions_20261204_v3/engineering_v2/banks/rate05_tasks600/val.npz';bank=episodes(path,[0]);self.assertEqual(len(bank[0]),600);self.assertTrue(all(len(r.durations)==5 and all(0<=f<=1 for f in r.qualities) for r in bank[0]))
if __name__=='__main__':unittest.main()
