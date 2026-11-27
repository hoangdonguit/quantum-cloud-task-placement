"""Prepare a NEW study from the tracked design; never starts training.

Generation Python is separate and must provide requirements-corpus.txt plus the
project Qiskit/NumPy versions. Existing locked runs are never overwritten.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rebuild.io import sha
from scripts.rebuild import checked, write_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--external',type=Path,required=True)
    parser.add_argument('--generation-python',required=True)
    parser.add_argument('--spec',type=Path,default=ROOT/'configs/rebuild_mqt_study.json')
    parser.add_argument('--resume-preparation',action='store_true')
    args = parser.parse_args()
    root,external = args.root.resolve(),args.external.resolve()
    if not root.is_relative_to(ROOT) or not external.is_relative_to(ROOT):
        raise ValueError('Use results/... roots inside the project so relative restore links remain valid')
    spec = json.loads(args.spec.read_text())
    if root.exists() and not args.resume_preparation:
        raise RuntimeError('Use a new root; --resume-preparation only resumes matching preparation, not a changed design')
    if not root.exists():
        subprocess.run([sys.executable,str(ROOT/'scripts/rebuild.py'),'prepare','--root',str(root),
                        '--corpus-kind',spec['main_corpus_kind']],check=True,cwd=ROOT)
    checked(root)
    design = copy.deepcopy(spec['external_plan'])
    design['base_protocol_sha256'] = sha(root/'PROTOCOL.json')
    design['generator_helper_sha256'] = sha(ROOT/'scripts/rebuild_mqt_survey.py')
    design['study_spec_sha256'] = sha(args.spec)
    design['preparation_helper_sha256'] = sha(Path(__file__))
    write_once(root/'EXTERNAL_PLAN.json',design)
    (root/'EXTERNAL_PLAN.sha256').write_text(sha(root/'EXTERNAL_PLAN.json')+'\n')
    if not (external/'PROTOCOL.json').exists():
        subprocess.run([args.generation_python,str(ROOT/'scripts/rebuild_external.py'),'prepare',
                        '--base',str(root),'--root',str(external)],check=True,cwd=ROOT)
    else:
        from scripts.rebuild_external import verify
        _,_,parent,_ = verify(external)
        if parent!=root:raise RuntimeError('External bank belongs to another study')
    print('Prepared only. Run main preflight/smoke, then seal the long-run controller; no training started.',flush=True)


if __name__=='__main__':
    main()
