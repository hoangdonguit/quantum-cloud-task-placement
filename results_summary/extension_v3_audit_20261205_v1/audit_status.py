"""Display a hash-bound completed audit without changing historical run state."""
import argparse,hashlib,json,sys
from pathlib import Path
import psutil

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def valid(root):
 try:
  pointer=json.loads((root/'AUDIT_POINTER.json').read_text());repo=Path(__file__).resolve().parents[2];audit=repo/pointer['audit_directory'];verified=audit/'independent_checks_verified/VERIFIED.json';check=audit/'recomputed/RESULTS_CHECK.json'
  if sha(verified)!=pointer['verified_sha256'] or sha(check)!=pointer['corrected_check_sha256'] or sha(root/'PROTOCOL.json')!=pointer['campaign_protocol_sha256']:return None
  result=json.loads(verified.read_text());corrected=json.loads(check.read_text());return (audit,result) if result['complete'] and corrected['all_planned_results_complete'] else None
 except (OSError,KeyError,ValueError):return None

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--is-complete',action='store_true');a=p.parse_args();root=a.root.resolve();state=valid(root)
 if a.is_complete:raise SystemExit(0 if state else 1)
 if state is None:raise SystemExit('No valid completed audit binding; use historical status or rerun the read-only auditor.')
 audit,r=state;active=[]
 for process in psutil.process_iter(['cmdline']):
  cmd=process.info['cmdline'] or []
  if str(root) in cmd and any(x.endswith(('/extension_v3/controller.py','/extension_v3/events.py','/extension_v3/aer_panel.py')) for x in cmd):active.append(process.pid)
 print('Campaign:',root);print('Phase: audited_completed | execution and saved-data audit complete');print('Current campaign process PIDs:',active);print('Long training:180/180 trajectories;540/540 milestone checkpoints; selected budget:',r['selected_budget']);print('Expanded evaluation:',r['short_raw_files'],'/172 files | Long evaluation:',r['long_raw_files'],'/258 files');print('Aer:',r['aer_unique_configurations'],'/636 configs | Arbiter:',r['diagnostic_files'],'/240 files');print('Measured campaign elapsed:',round(r['actual_elapsed_seconds_including_safe_stop_resume']/3600,2),'h (finished; not increasing)');print('Original partial_pending was a checker count-variable bug; original record preserved.');print('Results:',audit/'RESULTS_REVIEW.md');print('No further train/evaluation required for planned coverage.')
if __name__=='__main__':main()
