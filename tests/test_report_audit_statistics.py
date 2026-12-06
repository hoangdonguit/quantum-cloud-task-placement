import unittest
import numpy as np
from scripts.audit_report_raw_20261202 import contrast, crossed, holm


class AuditStatisticsTests(unittest.TestCase):
    def test_nonzero_constant_is_not_a_valid_zero_pvalue(self):
        x=np.full((10,500),.1)
        result=contrast(x,np.zeros((1,500)),100,8)
        self.assertEqual(result['test_status'],'degenerate_nonzero')
        self.assertTrue(np.isnan(result['p_seed_conditional']))
        self.assertEqual(result['p_for_holm'],1.)

    def test_identical_observations_do_not_prove_equivalence(self):
        result=contrast(np.zeros((10,500)),np.zeros((1,500)),100,8)
        self.assertEqual(result['test_status'],'degenerate_equal')

    def test_weighted_bootstrap_matches_direct_resampling(self):
        x=np.arange(40,dtype=float).reshape(5,8)/40;rng=np.random.default_rng(7);samples=[]
        for start in range(0,100,25):
            rows=rng.integers(5,size=(25,5));cols=rng.integers(8,size=(25,8))
            samples.extend(x[rows[:,:,None],cols[:,None,:]].mean((1,2)))
        np.testing.assert_allclose(crossed(x,100,7),np.quantile(samples,[.025,.975]),atol=1e-14,rtol=0)
        np.testing.assert_allclose(holm([.01,.04,1.]),[.03,.08,1.])
