import unittest
import numpy as np
from scripts.extension_statistics import holm, crossed_ci, contrast


class StatisticsTests(unittest.TestCase):
    def test_holm_hand_calculation_and_input_validation(self):
        np.testing.assert_allclose(holm([.01,.04,.03]), [.03,.06,.06])
        with self.assertRaises(ValueError):holm([float('nan')])

    def test_constant_pair_and_identical_pair(self):
        np.testing.assert_allclose(crossed_ci(np.ones((5,100))*.25), [.25,.25])
        result = contrast(np.ones((5,100)), np.ones((5,100)))
        self.assertEqual(result['delta_score'], 0)
        self.assertEqual(result['p_raw'], 1)

    def test_workloads_are_not_counted_as_training_replicates(self):
        left = np.tile(np.arange(5)[:,None], (1,100))
        result = contrast(left, np.zeros_like(left))
        self.assertEqual(result['n_training_seeds'], 5)
        self.assertAlmostEqual(result['seed_sd_delta'], np.std(np.arange(5),ddof=1))
