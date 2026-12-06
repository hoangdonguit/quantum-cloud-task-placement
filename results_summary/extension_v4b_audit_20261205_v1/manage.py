"""Start/status/safe stop for the separate high-load v4 campaign."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import fcntl
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/extensions_20261205_highload_v4b'

def read(path):
    return json.loads(path.read_text()) if path.exists() else {}

def main():
    import psutil
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['launch','status','stop']);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    record=read(OUT/'RUNNING.json');pid=record.get('pid');live=False
    if pid and psutil.pid_exists(pid):
        try:
            cmd=psutil.Process(pid).cmdline()
            live=any('scripts/extension_v4/highload_500k.py' in a for a in cmd) and 'run' in cmd and str(OUT) in cmd
        except psutil.Error:pass
    if args.command=='status':
        print('Root:',OUT,'\nController:',pid,'live:',live)
        print(json.dumps(read(OUT/'CURRENT.json'),indent=2))
        jobs=list((OUT/'long_training').rglob('STATUS.json'))
        values=[read(p) for p in jobs]
        print('Models with status:',len(values),'/60; models reaching500k:',sum(v.get('steps',0)>=500096 for v in values))
        return
    if args.command=='stop':
        (OUT/'STOP').touch()
        if live:os.kill(pid,signal.SIGTERM)
        print('STOP recorded. Wait until controller/workers finish checkpoint saves before shutdown.')
        return
    if (OUT/'RESULTS_CHECK.json').exists():
        print('Results exist; review before launching again.');return
    with (OUT/'LAUNCH.lock').open('a') as launch_lock:
        fcntl.flock(launch_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if live:raise SystemExit('Controller already running')
        log=(OUT/'controller.log').open('a')
        process=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/extension_v4/highload_500k.py'),'run','--root',str(OUT)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print('Started PID',process.pid,'log:',OUT/'controller.log')

if __name__=='__main__':main()
