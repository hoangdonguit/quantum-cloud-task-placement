"""Inspect or stop only a PID proven to belong to this campaign instance."""
import argparse,json,os,signal,time
from pathlib import Path
import psutil

def owned(root,record):
 try:
  p=psutil.Process(record['pid']);cmd=p.cmdline()
  return abs(p.create_time()-record['create_time'])<.01 and any(x.endswith('/extension_v3/controller.py') for x in cmd) and str(root.resolve()) in cmd
 except (KeyError,psutil.NoSuchProcess,psutil.AccessDenied):return False

def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['status','stop','launch']);p.add_argument('--root',required=True,type=Path);args=p.parse_args();root=args.root.resolve();record=json.loads((root/'RUNNING.json').read_text()) if (root/'RUNNING.json').exists() else {};live=owned(root,record)
 if args.command=='status':
  print('Campaign:',root);print('Controller:',record.get('pid'),'running' if live else 'not running')
  if (root/'CURRENT.json').exists():
   state=json.loads((root/'CURRENT.json').read_text());print('Phase:',state.get('phase'),'| complete',state.get('completed',0),'/',state.get('total',0),'| active',state.get('active_pids',[]),'| pending',state.get('pending',0));print('Phase status age:',round(time.time()-state.get('updated_unix',time.time())),'s')
  if (root/'START.json').exists():
   start=json.loads((root/'START.json').read_text());print('Elapsed wall:',round((time.time()-start['started_unix'])/3600,2),'h | remaining24h:',round(max(0,start['deadline_unix']-time.time())/3600,2),'h')
  if (root/'RESOURCE_PLAN.json').exists():
   plan=json.loads((root/'RESOURCE_PLAN.json').read_text());selected=next(e for e in plan['estimates'] if e['target_steps']==plan['selected_max_budget']);print('Resource-only projected full elapsed:',round(selected['total_estimate_seconds']/3600,2),'h (probe-based, not guaranteed)');print('Workers:',plan['workers'],'threads:1 | max budget:',plan['selected_max_budget'])
 elif args.command=='stop':
  (root/'STOP').touch()
  if live:os.kill(record['pid'],signal.SIGTERM);print('Safe stop requested. Wait for owned workers to save; no kill-9. Recheck status.')
  else:print('No matching live controller; STOP recorded, no other process signalled.')
 else:
  if live:raise SystemExit('Already running: '+str(record['pid']))
  if (root/'START.json').exists() and time.time()>=json.loads((root/'START.json').read_text())['deadline_unix']:raise SystemExit('Original24h expired. Audit partial results; do not silently reset deadline.')
  import subprocess,sys
  repo=Path(__file__).resolve().parents[2];stream=(root/'campaign.log').open('a');child=subprocess.Popen([sys.executable,str(repo/'scripts/extension_v3/controller.py'),'--root',str(root)],cwd=repo,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);print('Started controller PID',child.pid,'log',root/'campaign.log')
if __name__=='__main__':main()
