"""Expanded-runner isolation guards, without starting scientific training."""
import argparse
import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts import extension_expand as expanded


class ExpandedGuards(unittest.TestCase):
    def test_case_paths_do_not_collide(self):
        job={'case':'short','scenario':'fifo','algorithm':'PPO','seed':4300}
        one=expanded.directory(Path('/tmp/fixture'),job)
        two=expanded.directory(Path('/tmp/fixture'),{**job,'case':'long'})
        self.assertNotEqual(one,two)

    def test_final_lock_forbids_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'FINAL_LOCK.json').write_text('{}')
            with patch.object(expanded,'check',return_value=({},[])):
                with self.assertRaisesRegex(ValueError,'finally locked'):
                    expanded.run(argparse.Namespace(root=root,target=None))

    def test_unregistered_worker_job_rejected_before_input_loading(self):
        args=argparse.Namespace(root=Path('/tmp/unused'),job=json.dumps({'case':'unknown'}),target=None)
        with patch.object(expanded,'check',return_value=({},[])),patch.object(expanded.os,'nice'):
            with self.assertRaisesRegex(ValueError,'sealed inventory'):expanded.worker(args)
