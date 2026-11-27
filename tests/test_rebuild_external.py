"""External protocol support rules and final-access guard; no real final calls."""
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import rebuild_external


class External(unittest.TestCase):
    def test_factory_support_rules_are_not_metric_filters(self):
        self.assertFalse(rebuild_external.valid_width('graphstate',2))
        self.assertTrue(rebuild_external.valid_width('graphstate',3))
        self.assertFalse(rebuild_external.valid_width('cdkm_ripple_carry_adder',2))
        self.assertFalse(rebuild_external.valid_width('cdkm_ripple_carry_adder',7))
        self.assertTrue(rebuild_external.valid_width('cdkm_ripple_carry_adder',6))
        self.assertTrue(rebuild_external.valid_width('draper_qft_adder',2))

    def test_primary_lock_required_before_external_policy_call(self):
        with patch.object(rebuild_external,'load_lock',side_effect=RuntimeError('not sealed')):
            with patch.object(rebuild_external,'infer') as inference:
                with self.assertRaisesRegex(RuntimeError,'not sealed'):
                    rebuild_external.confirm(Path('/tmp/fixture-external'),{},Path('/tmp/fixture-primary'),{})
                inference.assert_not_called()


if __name__=='__main__':
    unittest.main()
