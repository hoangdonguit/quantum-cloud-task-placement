"""Independent arithmetic fixtures, covering gaps rather than repeating existing hand cases.
Reference answers below use explicit input numbers, math.prod and written event times;
no production time_cost, build_nodes, make_workload or metrics is used as an oracle.
"""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from src.env import QCloudSim


def fixture():
    # MODELS positions: ibmq7, ibmq16, ibmq27, ibmq127. Two synthetic nodes.
    pool=SimpleNamespace(
        width=np.array([4,2,2,2]),orig_depth=np.array([5,3,4,1]),
        depth=np.array([[-1,5,5,5],[3,6,6,6],[2,4,4,4],[-1,0,0,0]]),
        cx=np.array([[1,2,2,2],[2,1,1,1],[1,1,1,1],[0,0,0,0]]),
        g1=np.array([[1,1,1,1],[1,2,2,2],[2,1,1,1],[0,0,0,0]]),
        meas=np.array([[4]*4,[2]*4,[2]*4,[0]*4]))
    nodes=[dict(key='small',model='ibmq7',qubits=2,clops=1,d1cps=6,e_2q=.1,e_1q=.02,e_ro=.03,t2_us=10),
           dict(key='large',model='ibmq16',qubits=5,clops=2,d1cps=10,e_2q=.05,e_1q=.01,e_ro=.04,t2_us=20)]
    cfg=dict(shots=4,beta=.7,t_max=3,fail_penalty=1,resched_delay=2,max_resched=1,
             max_width=4,n_tasks=3,arrival_rate=.2,reward_mode='log1p')
    with patch('src.env.get_pool',return_value=pool),patch('src.env.build_nodes',return_value=nodes):
        sim=QCloudSim(cfg,'test')
    return sim


class IndependentReference(unittest.TestCase):
    def test_runtime_feasibility_proxy_and_mask_from_synthetic_inputs(self):
        s=fixture()
        # Width4 exceeds node0 capacity2. Row3 fits width but depth=-1 disallows node0.
        expected=[[False,True],[True,True],[True,True],[False,True]]
        np.testing.assert_array_equal(s.feas,expected)
        np.testing.assert_allclose(s.exec[1],[3*4/6,6*4/10])
        self.assertTrue(math.isinf(s.exec[0,0]));self.assertTrue(math.isinf(s.exec[3,0]))
        self.assertEqual(s.exec[3,1],0.)  # depth0 is distinct from missing depth=-1.
        s.reset((np.array([1]),np.array([0.])))
        products=[math.prod([.9,.9,.98,.97,.97]),math.prod([.95,.99,.99,.96,.96])]
        np.testing.assert_allclose(s.view()['F'],products,rtol=1e-13)
        np.testing.assert_allclose(s.view()['frel'],[x/max(products) for x in products],rtol=1e-13)
        np.testing.assert_array_equal(s.action_masks(),[True,True])
        mask=s.action_masks();mask[:]=False
        np.testing.assert_array_equal(s.action_masks(),[True,True])

    def test_retry_dispatcher_carryover_and_independent_episode_accounting(self):
        s=fixture();s.reset((np.array([0,1,2]),np.array([0.,.5,1.5])))
        np.testing.assert_array_equal(s.action_masks(),[False,True])
        _,retry_reward,done,info=s.step(0)
        self.assertFalse(done);self.assertFalse(info['placed']);self.assertEqual(retry_reward,-1.)
        self.assertEqual(s.cur_arr,2.);self.assertEqual(s.i,0)
        s.step(1)  # Task0: dispatch2, service2..4 on large.
        self.assertEqual(s.cur_arr,2.)  # Task1 arrived0.5, cannot undo dispatcher delay.
        self.assertEqual(s.view()['wait'][1],2.);self.assertEqual(s.view()['qlen'][1],1.)
        s.step(0)  # Task1: dispatch2, service2..4 on small, W=1.5,T=3.5.
        _,_,done,_=s.step(1)  # Task2: dispatch2, service4..5.6, W=2.5,T=4.1.
        self.assertTrue(done)
        expected_T=[4.,3.5,4.1];expected_W=[2.,1.5,2.5];expected_e=[2.,2.,1.6]
        np.testing.assert_allclose(np.asarray(s.rec)[:,:3],np.array([expected_T,expected_W,expected_e]).T)
        np.testing.assert_allclose(s.fin[0],[4.]);np.testing.assert_allclose(s.fin[1],[4.,5.6])
        # Compute F directly from supplied probabilities/counts; no simulator values in reference.
        f00=math.prod([.95]*2+[.99]+[.96]*4) # only large feasible for task0.
        f10=math.prod([.9]*2+[.98]+[.97]*2);f11=math.prod([.95]+[.99]*2+[.96]*2)
        f20=math.prod([.9]+[.98]*2+[.97]*2);f21=math.prod([.95]+[.99]+[.96]*2)
        rel=[1.,f10/max(f10,f11),f21/max(f20,f21)]
        rewards=[f-.7*math.log2(1+t/3) for f,t in zip(rel,expected_T)]
        m=s.metrics();self.assertAlmostEqual(m['score'],(sum(rewards)-1)/3)
        self.assertAlmostEqual(m['mean_T'],sum(expected_T)/3)
        self.assertAlmostEqual(m['mean_wait'],sum(expected_W)/3)
        self.assertAlmostEqual(m['mean_exec'],sum(expected_e)/3)
        self.assertAlmostEqual(m['mean_F'],(f00+f10+f21)/3)
        self.assertAlmostEqual(m['makespan'],5.6);self.assertEqual(m['resched'],1.)
        np.testing.assert_array_equal(s.obs(),np.zeros(s.obs_dim))

if __name__=='__main__':unittest.main()
