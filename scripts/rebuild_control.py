"""Launch/status/stop the rebuild driver without PID-reuse or foreign-process signals."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from rebuild.io import atomic_json


def active(root):
    path=root/'PID.json'
    if not path.exists():return None
    info=json.loads(path.read_text())
    try:
        process=psutil.Process(info['pid'])
        if abs(process.create_time()-info['created'])>1e-3:return None
        command=process.cmdline()
        if not any(Path(argument).name=='rebuild.py' for argument in command):return None
        if '--root' not in command or Path(command[command.index('--root')+1]).resolve()!=root:return None
        if process.status()==psutil.STATUS_ZOMBIE:return None
        return process
    except (psutil.NoSuchProcess,psutil.AccessDenied):return None


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['launch','stop','status']);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--stage',choices=['pilot','tune','main'],default='pilot');parser.add_argument('--target',type=int,default=100000);parser.add_argument('--jobs',type=int,default=2);parser.add_argument('--limit',type=int)
    args=parser.parse_args();root=args.root.resolve();process=active(root)
    if args.action=='status':
        print(json.dumps({'active_driver_pid':process.pid if process else None},indent=2))
        subprocess.run([sys.executable,str(ROOT/'scripts/rebuild.py'),'status','--root',str(root)],check=True);return
    if args.action=='stop':
        if process is None:raise RuntimeError('No verified live driver; no signal sent')
        process.send_signal(signal.SIGTERM);print(f'SIGTERM sent to verified driver {process.pid}; wait for child STATUS paused_signal. No SIGKILL.');return
    if process is not None:raise RuntimeError(f'Driver already active: {process.pid}')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');log=root/f'driver_{args.stage}_{stamp}.log'
    command=[sys.executable,str(ROOT/'scripts/rebuild.py'),'run','--root',str(root),'--stage',args.stage,'--target',str(args.target),'--jobs',str(args.jobs)]
    if args.limit:command+=['--limit',str(args.limit)]
    environment={**os.environ,**{name:'1' for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE']}}
    with log.open('w') as stream:
        child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,env=environment,start_new_session=True)
    time.sleep(1)
    if child.poll() is not None:raise RuntimeError(f'Driver exited early; read {log}')
    record={'pid':child.pid,'created':psutil.Process(child.pid).create_time(),'command':command,'log':str(log),'background':True}
    atomic_json(root/'LAUNCH.json',record);print(json.dumps(record,indent=2))


if __name__=='__main__':main()
