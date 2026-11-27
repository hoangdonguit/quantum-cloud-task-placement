"""Four-worker operational controller; historical full controller preserved. Run long workloads in your own terminal.

No automatic reselection after final locks. CTRL+C/SIGTERM is forwarded to the
current phase; model workers snapshot at safe boundaries. Never SIGKILL them.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rebuild.io import atomic_json, sha
from scripts.rebuild import checked, write_once

STOP = False
CHILD = None


def stopped(signum, frame):
    global STOP
    STOP = True
    if CHILD is not None and CHILD.poll() is None:
        CHILD.send_signal(signal.SIGTERM)


def operation_record(root,aux,external):
    names = ['scripts/rebuild_full.py','scripts/rebuild.py','scripts/rebuild_auxiliary.py',
             'scripts/rebuild_external.py','scripts/rebuild_preflight.py',
             'scripts/rebuild_recover_artifacts.py','scripts/rebuild_release_check.py',
             'scripts/rebuild_learning_curves.py','rebuild/auxiliary_final.py']
    return {'main_protocol':sha(root/'PROTOCOL.json'),'external_protocol':sha(external/'PROTOCOL.json'),
            'aux_root':os.path.relpath(aux,root),'external_root':os.path.relpath(external,root),
            'files':{name:sha(ROOT/name) for name in names}}


def require_completed(directory, expected):
    jobs = sorted(directory.rglob('JOB.json'))
    if len(jobs)!=expected:raise RuntimeError(f'Expected{expected}jobs, found{len(jobs)}: {directory}')
    for path in jobs:
        job = json.loads(path.read_text())
        status = json.loads((path.parent/'STATUS.json').read_text())
        if status['status']!='completed' or status['steps']!=job['config']['train']['timesteps'] or status['identity']!=job['identity']:
            raise RuntimeError(f'Phase paused/incomplete: {path}; rerun this controller to resume')


def main():
    global CHILD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--aux',required=True,type=Path)
    parser.add_argument('--external',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--seal-only',action='store_true')
    args = parser.parse_args()
    root,protocol = checked(args.root)
    aux,external = args.aux.resolve(),args.external.resolve()
    from scripts.rebuild_external import verify
    _,_,parent,_ = verify(external)
    if parent!=root:raise RuntimeError('External corpus belongs to a different primary run')
    if protocol['smoke']:raise RuntimeError('Full controller refuses smoke roots')
    write_once(root/'OPERATIONS_LOCK.json',operation_record(root,aux,external))
    if args.seal_only:
        print('Operations sealed; no training started.',flush=True)
        return
    signal.signal(signal.SIGINT,stopped);signal.signal(signal.SIGTERM,stopped)
    lock=(root/'FULL_PIPELINE.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    environment = {**os.environ,**{name:'1' for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE']}}
    phase = 'preflight'
    def run(name,*arguments):
        global CHILD
        nonlocal phase
        if STOP:raise InterruptedError('Checkpoint-safe stop requested')
        phase = name
        command = [sys.executable,*map(str,arguments)]
        atomic_json(root/'FULL_STATUS.json',{'status':'running','phase':name,'controller_pid':os.getpid(),'command':command})
        print('PHASE',name,flush=True)
        with (root/f'full_{name}.log').open('a') as stream:
            CHILD = subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=environment)
            code = CHILD.wait()
        CHILD = None
        if STOP:raise InterruptedError('Checkpoint-safe stop requested')
        if code:raise RuntimeError(f'{name} exited{code}; see{root}/full_{name}.log')
    try:
        if not (root/'FINAL_LOCK.json').exists():
            run('preflight','scripts/rebuild_preflight.py','--root',root)
            run('recover','scripts/rebuild_recover_artifacts.py','--root',root)
            run('pilot','scripts/rebuild_parallel.py','--root',root,'--stage','pilot','--target',1000000,'--jobs',4)
            require_completed(root/'jobs/pilot',27)
            run('tune','scripts/rebuild_parallel.py','--root',root,'--stage','tune','--target',1000000,'--jobs',4)
            require_completed(root/'jobs/tune',324)
            run('select','scripts/rebuild.py','select','--root',root)
            if not (aux/'AUX_PROTOCOL.json').exists():
                run('aux_plan','scripts/rebuild_auxiliary.py','plan','--base',root,'--root',aux)
            run('main','scripts/rebuild_parallel.py','--root',root,'--stage','main','--target',1000000,'--jobs',4)
            require_completed(root/'jobs/main',630)
            if not (aux/'AUX_LOCK.json').exists():
                run('aux_train','scripts/rebuild_parallel.py','--root',aux,'--stage','aux','--jobs',4)
                require_completed(aux/'jobs',720)
                run('aux_lock','scripts/rebuild_auxiliary.py','lock','--root',aux)
            else:
                run('aux_lock_verify','scripts/rebuild_auxiliary.py','lock','--root',aux)
            run('external_lock','scripts/rebuild_external.py','lock','--root',external)
            run('primary_lock','scripts/rebuild.py','lock','--root',root)
        run('primary_confirm','scripts/rebuild.py','confirm','--root',root)
        run('aux_confirm','scripts/rebuild_auxiliary.py','confirm','--root',aux)
        run('external_confirm','scripts/rebuild_external.py','confirm','--root',external)
        outputs = [('primary_tables','scripts/rebuild.py',root,args.out/'primary'),
                   ('aux_tables','scripts/rebuild_auxiliary.py',aux,args.out/'auxiliary'),
                   ('external_tables','scripts/rebuild_external.py',external,args.out/'external')]
        for name,script,source,destination in outputs:
            if not (destination/'COMPLETE.json').exists():
                run(name,script,'summarize','--root',source,'--out',destination)
        if not (args.out/'curves/COMPLETE.json').exists():
            run('curves','scripts/rebuild_learning_curves.py','--root',root,'--out',args.out/'curves')
        run('results_check','scripts/rebuild_release_check.py','--root',root,'--aux',aux,
            '--external',external,'--out',args.out)
        atomic_json(root/'FULL_STATUS.json',{'status':'completed_results_pending_review','report_updated':False,
                    'scope':'Training/evaluation/tables complete; report, scientific review and delivery remain',
                    'summary_root':str(args.out.resolve())})
        print('Results finished. Scientific checks and report update still required.',flush=True)
    except Exception as error:
        atomic_json(root/'FULL_STATUS.json',{'status':'paused' if STOP else 'failed','phase':phase,'error':repr(error),
                    'resume':'Rerun the same command; do not change frozen source/config/data or fabricate locks.'})
        raise
    finally:
        lock.close()


if __name__=='__main__':
    main()
