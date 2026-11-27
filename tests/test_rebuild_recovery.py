"""Fault injection at the checkpoint/artifact boundary, using isolated tiny test models."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch
import test_rebuild as fixtures
from rebuild.io import atomic_json,code_fingerprint,sha

ROOT=Path(__file__).resolve().parents[1]


class Recovery(unittest.TestCase):
    def run_case(self,algorithm,drop_point):
        fixture=fixtures.RebuildCorrectness();fixture.setUp()
        try:
            root=fixture.directory;corpus=root/'corpus';corpus.mkdir()
            for name in ['train','val','confirmation']:(root/f'{name}.npz').replace(corpus/f'{name}.npz')
            atomic_json(corpus/'MANIFEST.json',{'fixture':True,'files':{p.name:sha(p) for p in corpus.glob('*.npz')}})
            fingerprint,source=code_fingerprint();config=fixture.config;config['train'].update(timesteps=64,eval_every=32)
            protocol={'fixture':True,'smoke':True,'version':'recovery-unit-fixture','execution_fingerprint':fingerprint,'source':source,'canonical_input_hashes':{},
                      'corpus_manifest_sha256':sha(corpus/'MANIFEST.json'),'budget_milestones':[64],'validation_workloads':[60000,60001]}
            atomic_json(root/'PROTOCOL.json',protocol);(root/'PROTOCOL.sha256').write_text(sha(root/'PROTOCOL.json')+'\n')
            job={'stage':'pilot','id':algorithm,'algorithm':algorithm,'seed':7,'config':config,'protocol_sha256':sha(root/'PROTOCOL.json')}
            job['identity']=hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()
            path=root/'jobs'/algorithm/'JOB.json';atomic_json(path,job)
            environment={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            worker=[sys.executable,str(ROOT/'scripts/rebuild.py'),'_worker','--root',str(root),'--job',str(path),'--target','64']
            subprocess.run(worker,cwd=ROOT,env=environment,capture_output=True,text=True,check=True)
            directory=path.parent;pointer_path=directory/'checkpoints/LATEST.json';pointer=json.loads(pointer_path.read_text());generation=pointer_path.parent/pointer['directory']
            expected=json.loads((directory/'STATUS.json').read_text())['val_score']
            if drop_point:
                with gzip.open(generation/'state.pt.gz','rb') as stream:state=torch.load(stream,weights_only=False,map_location='cpu')
                state['curve']=[point for point in state['curve'] if point['steps']!=64]
                with gzip.open(generation/'state.pt.gz','wb',compresslevel=1) as stream:torch.save(state,stream,_use_new_zipfile_serialization=False)
                pointer['files']['state.pt.gz']=sha(generation/'state.pt.gz');atomic_json(pointer_path,pointer)
            (directory/'curve.csv').unlink();(directory/'validation/steps_000000064.csv').unlink();(directory/'milestones/64/MANIFEST.json').unlink()
            status=json.loads((directory/'STATUS.json').read_text());status['status']='paused_signal';atomic_json(directory/'STATUS.json',status)
            result=subprocess.run([sys.executable,str(ROOT/'scripts/rebuild_recover_artifacts.py'),'--root',str(root)],cwd=ROOT,env=environment,capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(result.stdout)['jobs_repaired'],1)
            subprocess.run(worker,cwd=ROOT,env=environment,capture_output=True,text=True,check=True)
            actual=json.loads((directory/'STATUS.json').read_text());self.assertEqual(actual['status'],'completed');self.assertLess(abs(actual['val_score']-expected),1e-12)
            self.assertTrue((directory/'milestones/64/MANIFEST.json').exists())
        finally:fixture.tearDown()

    def test_recover_committed_checkpoint_missing_csv(self):self.run_case('PPO',False)
    def test_recover_target_reached_before_validation(self):self.run_case('DDQN3',True)


if __name__=='__main__':unittest.main()
