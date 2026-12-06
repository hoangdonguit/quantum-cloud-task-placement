"""Final evaluator guard and small baseline-cache fixture, no real test access."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from extensions.online import Request
from scripts import extension_finalize as final
from rebuild.io import atomic_json, sha


class FinalizationTests(unittest.TestCase):
    def test_parent_gate_before_any_confirmation_bank(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(final, 'final_bank', side_effect=AssertionError('test opened')):
                with self.assertRaises(SystemExit):
                    final.evaluate(root, {'smoke': False, 'parent_relative': 'parent'}, {})
            self.assertFalse((root/'evaluation').exists())

    def test_small_evaluation_and_verified_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);parent = root/'parent';parent.mkdir()
            atomic_json(parent/'FINAL_LOCK.json', {'fixture': True})
            protocol = {'smoke': False, 'parent_relative': 'parent', 'evaluation_workloads': [96000],
                        'config': {'node_names': ['A', 'B'], 'beta': 1., 't_max': 120.}}
            atomic_json(root/'PROTOCOL.json', protocol);atomic_json(root/'BANKS.json', {})
            selected = {'selected': {name: {'policy': {'name': 'FastestNode'}} for name in ['fifo','sjf','downtime']}}
            atomic_json(root/'BASELINE_SELECTION.json', selected)
            atomic_json(root/'FINAL_LOCK.json', {'evaluator_sha256': sha(final.__file__),
                'protocol_sha256': sha(root/'PROTOCOL.json'), 'selection_sha256': sha(root/'BASELINE_SELECTION.json'),
                'inputs_sha256': sha(root/'BANKS.json'), 'models': []})
            episode = [Request(0, 0., (1., 2.), (1., .9), (True, True)),
                       Request(1, 1., (2., 1.), (.8, 1.), (True, True))]
            final.STOP = False
            with patch.object(final, 'models', return_value=[]), patch.object(final, 'final_bank', return_value=[episode]) as make:
                with contextlib.redirect_stdout(io.StringIO()):
                    final.evaluate(root, protocol, {})
                    final.evaluate(root, protocol, {})
                self.assertEqual(make.call_count, 1)
            self.assertEqual(len(json.loads((root/'evaluation/COMPLETE.json').read_text())['files']), 16)
            # Cached bytes must not silently pass after corruption.
            path = root/'evaluation/fifo__FastestNode__heuristic.csv'
            path.write_text('corrupted')
            with patch.object(final, 'models', return_value=[]):
                with self.assertRaises(ValueError):final.evaluate(root, protocol, {})
