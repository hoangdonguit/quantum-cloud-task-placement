"""Four-worker operational scheduler; invokes unchanged historical workers.

No model selection, training dynamics or historical fingerprint is modified.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import psutil
from rebuild.io import atomic_json, sha
from scripts.rebuild import checked, plan, write_once


def run_pool(commands, jobs, stopping):
    """Run bounded child processes; on signal/failure save active workers and stop."""
    pending = iter(commands)
    active = []
    exhausted = False
    failure = None
    environment = {**os.environ, **{key: '1' for key in [
        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
        'NUMEXPR_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE']}}
    try:
        while active or not exhausted:
            while len(active) < jobs and not exhausted and not stopping() and failure is None:
                try:
                    name, command, logfile = next(pending)
                except StopIteration:
                    exhausted = True
                    break
                with logfile.open('a') as stream:
                    child = subprocess.Popen(command, cwd=ROOT, env=environment,
                                             stdout=stream, stderr=subprocess.STDOUT)
                active.append((name, child))
            for name, child in active[:]:
                code = child.poll()
                if code is not None:
                    active.remove((name, child))
                    print(name, 'done' if code == 0 else f'exit {code}', flush=True)
                    if code and not stopping():
                        failure = RuntimeError(f'Worker failed: {name}; inspect worker.log')
            if stopping() or failure:
                break
            time.sleep(.2)
    finally:
        for _, child in active:
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
        for _, child in active:
            child.wait()
    if failure:
        raise failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--stage', choices=['pilot', 'tune', 'main', 'aux'], required=True)
    parser.add_argument('--target', type=int, default=1000000)
    parser.add_argument('--jobs', type=int, choices=[4], default=4)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.stage == 'aux':
        from scripts.rebuild_auxiliary import verify
        root, protocol, base, _ = verify(args.root)
        if (root/'AUX_LOCK.json').exists() or (base/'FINAL_LOCK.json').exists():
            raise RuntimeError('Training already sealed')
        paths = sorted((root/'jobs').rglob('JOB.json'))
        worker = 'scripts/rebuild_auxiliary.py'
    else:
        root, protocol = checked(args.root)
        base = root
        if (root/'FINAL_LOCK.json').exists():
            raise RuntimeError('Training already sealed')
        paths = [] if args.check else [path for path, _ in plan(root, protocol, args.stage)]
        worker = 'scripts/rebuild.py'
    operations = json.loads((base/'OPERATIONS_LOCK.json').read_text())
    for name, digest in operations['files'].items():
        if sha(ROOT/name) != digest:
            raise RuntimeError(f'Frozen source changed: {name}')
    if psutil.virtual_memory().available < 6*1024**3:
        raise RuntimeError('Four workers require at least 6 GiB available RAM')
    if args.check:
        print('Four-worker scheduler preflight passed; no training started.')
        return
    lock = (root/'PIPELINE.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write_once(base/'PARALLEL_OPERATIONS_V1.json', {
        'historical_operations_sha256': sha(base/'OPERATIONS_LOCK.json'),
        'jobs': 4, 'threads_per_worker': 1,
        'files': {name: sha(ROOT/name) for name in
                  ['scripts/rebuild_parallel.py', 'scripts/rebuild_full_parallel.py']},
        'scope': 'Operational scheduling amendment only; original workers/protocol unchanged. Four-worker probe stored separately; no permission for six workers.'})
    atomic_json(root/'PID.json', {'pid': os.getpid(), 'created': psutil.Process().create_time()})
    commands = []
    for path in paths:
        state_path = path.parent/'STATUS.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if state.get('status') == 'completed':
            continue
        command = [sys.executable, str(ROOT/worker), '_worker', '--root', str(root), '--job', str(path)]
        if args.stage != 'aux':
            command += ['--target', str(args.target)]
        commands.append((str(path.relative_to(root)), command, path.parent/'worker.log'))
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    print(f'{args.stage}: {len(commands)} unfinished jobs; four single-thread workers', flush=True)
    run_pool(commands, 4, lambda: stopped)
    if stopped:
        print('Stopped after checkpoint-safe worker exit.', flush=True)


if __name__ == '__main__':
    main()
