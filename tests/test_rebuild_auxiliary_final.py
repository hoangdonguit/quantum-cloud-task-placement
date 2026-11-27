"""Tiny end-to-end lock/inference/statistics fixture, never scientific evidence.

Two seeds/two workloads/four tasks; all declared comparison families are exercised.
Stress labels use one small arrival patch here; actual physics variants have their
own tests. This test does not estimate production OOD runtime or effect sizes.
"""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

import test_rebuild as fixtures
from rebuild import auxiliary_final
from rebuild.final import baseline_lock
from rebuild.io import atomic_json
from rebuild.training import Trainer
from scripts.rebuild_auxiliary import definitions, stress_conditions


class AuxiliaryFinal(unittest.TestCase):
    def test_missing_gate_refuses_final(self):
        with self.assertRaisesRegex(RuntimeError,'Auxiliary selections'):
            baseline_lock(Path('/tmp/nt409_gate_fixture_not_created'),{'required_auxiliary_gate':True},[])
        with self.assertRaisesRegex(RuntimeError,'External MQT'):
            baseline_lock(Path('/tmp/nt409_gate_fixture_not_created'),{'required_external_gate':True},[])

    def test_all_families_lock_infer_and_summarize(self):
        fixture = fixtures.RebuildCorrectness()
        fixture.setUp()
        try:
            base,aux = fixture.directory/'base',fixture.directory/'aux'
            base.mkdir();aux.mkdir()
            # Keep model input corpus in a separate directory from test output.
            import shutil
            shutil.copytree(fixture.directory,base/'corpus',ignore=shutil.ignore_patterns('base','aux'))
            config = copy.deepcopy(fixture.config)
            config['env']['observation_version'] = 'compact58-v1'
            config['train'] = {'timesteps':32,'eval_every':16}
            seeds = [8,9]
            protocol = {'config':config,'main_seeds':seeds,'baseline_grid':{'m':[1.],'lambda':[.5]},
                        'validation_workloads':[61000,61001],'confirmation_workloads':[91000,91001],
                        'execution_fingerprint':'engineering-fixture','families':{},'bootstrap_replicates':64,
                        'required_auxiliary_gate':True}
            atomic_json(base/'PROTOCOL.json',protocol)
            atomic_json(base/'MODEL_SELECTION.json',{'fixture':True})
            def job_file(directory,job):
                directory.mkdir(parents=True)
                job['id'] = str(directory.relative_to(fixture.directory))
                job['identity'] = auxiliary_final.digest(job)
                path = directory/'JOB.json'
                atomic_json(path,job)
                trainer = Trainer(job['config'],job['algorithm'],job['seed'],base/'corpus',job['identity'])
                trainer.advance(32)
                trainer.snapshot(directory/'checkpoints')
                atomic_json(directory/'STATUS.json',{'status':'completed','steps':32,'identity':job['identity']})
                return path,job
            main = []
            for case in ['base','rate_r0.5','tasks_t600']:
                for algorithm in ['PPO','DQN','DDQN3']:
                    for seed in seeds:
                        main.append(job_file(base/'jobs'/case/f'{algorithm}_{seed}',
                                             {'case':case,'algorithm':algorithm,'seed':seed,'config':copy.deepcopy(config)}))
            for variant in definitions():
                for case in variant['cases']:
                    for algorithm in variant['algorithms']:
                        cfg = copy.deepcopy(config)
                        cfg['env'].update(variant['env'])
                        cfg['algos'][algorithm].update(variant['hp'])
                        for seed in seeds:
                            job_file(aux/'jobs'/variant['study']/variant['variant']/case/f'{algorithm}_{seed}',
                                     {'study':variant['study'],'variant':variant['variant'],'case':case,
                                      'algorithm':algorithm,'seed':seed,'config':cfg})
            aux_protocol = {'seeds':seeds,'validation_workloads':protocol['validation_workloads'],
                            'confirmation_workloads':protocol['confirmation_workloads'],
                            'stress_conditions':{name:{'arrival_rate':.4} for name in stress_conditions()},
                            'source_hashes':{}}
            atomic_json(aux/'AUX_PROTOCOL.json',aux_protocol)
            with patch('scripts.rebuild.plan',return_value=main):
                auxiliary_final.lock(aux,aux_protocol,base,protocol)
            baseline_lock(base,protocol,main)
            auxiliary_final.confirm(aux,aux_protocol,base,protocol)
            output = fixture.directory/'tables'
            auxiliary_final.summarize(aux,aux_protocol,base,protocol,output)
            table = pd.read_csv(output/'comparison.csv')
            self.assertEqual(len(table),195)
            self.assertEqual(table.groupby('study').size().to_dict(),
                             {'components':9,'features':36,'gamma':6,'beta':6,
                              'speed_retraining':6,'estimate_noise':6,'stress':126})
            self.assertFalse(table[['delta','ci_lo','ci_hi','p_holm']].isna().any().any())
            from scripts.rebuild_release_check import comparisons
            comparisons(output/'comparison.csv',{'components':9,'features':36,'gamma':6,'beta':6,
                        'speed_retraining':6,'estimate_noise':6,'stress':126})
            # Completed evaluation can resume without duplicating rows.
            auxiliary_final.confirm(aux,aux_protocol,base,protocol)
        finally:
            fixture.tearDown()


if __name__=='__main__':
    unittest.main()
