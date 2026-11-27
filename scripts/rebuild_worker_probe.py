"""Timed concurrency probe using unchanged, fingerprint-checked training workers.

Run only after the foreground full controller and its children have exited.
Progress is saved into existing jobs; no metrics or protocol are changed.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import psutil
from rebuild.io import atomic_json, sha
from scripts.rebuild import checked


def read_status(directory):
    path = directory / 'STATUS.json'
    return json.loads(path.read_text()) if path.exists() else {}


def temperatures():
    return {name: [entry.current for entry in entries]
            for name, entries in psutil.sensors_temperatures().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--jobs', required=True, type=int, choices=[2, 4, 6])
    parser.add_argument('--seconds', type=int, default=600)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.seconds < 30:
        parser.error('--seconds must be at least 30')
    root, protocol = checked(args.root)
    operations = json.loads((root / 'OPERATIONS_LOCK.json').read_text())
    for name, expected in operations['files'].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f'Frozen operation changed: {name}')
    if (root / 'FINAL_LOCK.json').exists():
        raise RuntimeError('Training is already finally locked')
    available = psutil.virtual_memory().available
    if available < (args.jobs + 2) * 1024**3:
        raise RuntimeError('Reserve 1 GiB per worker plus 2 GiB available RAM')
    if shutil.disk_usage(root).free < 10 * 1024**3:
        raise RuntimeError('Reserve at least 10 GiB disk')
    print('Frozen runtime/operations verified; historical locks unchanged.', flush=True)
    if args.check:
        return
    locks = []
    for name in ['FULL_PIPELINE.lock', 'PIPELINE.lock']:
        handle = (root / name).open('a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise SystemExit('Controller/driver still running: wait for its safe exit first.')
        locks.append(handle)
    # Existing unfinished jobs only: never create candidates or select a model.
    pending = []
    for path in sorted((root / 'jobs/tune').rglob('JOB.json')):
        status = read_status(path.parent)
        if status.get('status') != 'completed':
            if status.get('failures', 0):
                raise RuntimeError(f'Diagnose prior failure before probe: {path}')
            pending.append((path, status))
    # Resume interrupted work first, then fill vacant slots with untouched jobs.
    pending.sort(key=lambda item: -item[1].get('steps', 0))
    selected = pending[:args.jobs]
    if len(selected) != args.jobs:
        raise RuntimeError('Not enough unfinished tuning jobs for requested concurrency')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = root / 'worker_probes' / f'{stamp}_{args.jobs}workers'
    output.mkdir(parents=True, exist_ok=False)
    children = []
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True
        for child in children:
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    record = {'jobs': args.jobs, 'seconds_requested': args.seconds,
              'protocol_sha256': sha(root / 'PROTOCOL.json'),
              'launcher_sha256': sha(Path(__file__)),
              'scope': 'Operational concurrency probe; existing tuning progress retained. Mixed jobs, not a controlled speedup experiment.',
              'before': {str(path.relative_to(root)): status for path, status in selected}}
    atomic_json(output / 'INPUT.json', record)
    environment = {**os.environ, **{key: '1' for key in
        ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
         'NUMEXPR_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE']}}
    start = time.monotonic()
    samples = []
    try:
        for path, status in selected:
            log = (path.parent / 'worker.log').open('a')
            try:
                children.append(subprocess.Popen(
                    [sys.executable, str(ROOT / 'scripts/rebuild.py'), '_worker',
                     '--root', str(root), '--job', str(path), '--target', '1000000'],
                    cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT))
            finally:
                log.close()
        print(f'Probe running: {output}; Ctrl+C once also saves checkpoints.', flush=True)
        while not stop and any(child.poll() is None for child in children):
            samples.append({'elapsed': time.monotonic() - start,
                            'available_ram': psutil.virtual_memory().available,
                            'temperatures': temperatures(),
                            'worker_rss': {str(child.pid): psutil.Process(child.pid).memory_info().rss
                                           for child in children if child.poll() is None}})
            if time.monotonic() - start >= args.seconds:
                break
            time.sleep(2)
    finally:
        request_stop(None, None)
        print('Waiting for checkpoint-safe exit; do not kill -9.', flush=True)
        for child in children:
            child.wait()
        elapsed = time.monotonic() - start
        after = {str(path.relative_to(root)): read_status(path.parent) for path, _ in selected}
        gained = sum(after[name].get('steps', 0) - before.get('steps', 0)
                     for name, before in record['before'].items())
        result = {'elapsed_seconds_including_reload_and_save': elapsed,
                  'steps_gained': gained, 'aggregate_steps_per_second': gained / elapsed,
                  'exit_codes': [child.returncode for child in children],
                  'after': after, 'samples': samples,
                  'status': 'probe_finished_pending_review'}
        atomic_json(output / 'RESULT.json', result)
        print(json.dumps({key: value for key, value in result.items()
                          if key not in ['samples', 'after']}, indent=2), flush=True)
        print(f'Result: {output / "RESULT.json"}', flush=True)
        if any(child.returncode for child in children) or any(
                status.get('status') not in ['paused_signal', 'completed'] for status in after.values()):
            raise RuntimeError('Probe worker failed; inspect RESULT.json and worker.log')


if __name__ == '__main__':
    main()
