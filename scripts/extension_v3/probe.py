"""Resource-only train/evaluation probes on train/validation, never confirmation."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,time,json,subprocess,concurrent.futures,hashlib,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.extension_v3.common import *
import psutil,pandas as pd

def execute(command,log):
 start=time.perf_counter()
 with log.open('w') as f:p=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
 if p.returncode:raise RuntimeError('Probe failed: '+str(log))
 return time.perf_counter()-start

def main():
 root=Path(sys.argv[1]).resolve();root.mkdir(parents=True,exist_ok=True);backup=ROOT/'backup/extension_v3_20261204';backup.mkdir(exist_ok=True)
 for name in ['extensions/cooperative.py','extensions/online.py','extensions/gym_env.py','extensions/checkpoint.py','scripts/extension_expand.py']:
  dest=backup/name;dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():shutil.copy2(ROOT/name,dest)
  assert sha(ROOT/name)==sha(dest)
 report=ROOT/'docs/current/NT409_Project6_bao_cao_hoan_thien_v2.docx';atomic_json(root/'INITIAL_INVENTORY.json',{'git_status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),'report':str(report.relative_to(ROOT)),'report_sha256':sha(report),'cpu_logical':psutil.cpu_count(),'cpu_physical':psutil.cpu_count(logical=False),'available_ram':psutil.virtual_memory().available,'free_disk':psutil.disk_usage(root).free,'existing_processes':[{'pid':p.pid,'name':p.info['name']} for p in psutil.process_iter(['name']) if p.info['name'] and 'python' in p.info['name']]})
 jobs=[]
 for case in CASES:
  make_bank(root,case,'train',list(range(78000,78128)));make_bank(root,case,'val',list(range(86000,86020)))
  with np.load(root/'banks'/case['name']/'val.npz') as z:np.savez_compressed(root/'banks'/case['name']/'probe_val.npz',**{k:z[k][:3] for k in z.files})
  for cell in CELLS:
   d=root/'probes'/case['name']/cell['scenario']/cell['algorithm'];d.mkdir(parents=True,exist_ok=True);job={'case':case['name'],**cell,'seed':4499};atomic_json(d/'JOB.json',job);jobs.append(d/'JOB.json')
 def train(job):
  elapsed=execute([sys.executable,str(ROOT/'scripts/extension_v3/events.py'),'train','--root',str(root),'--job',str(job),'--target','4096','--probe'],job.parent/'train.log');state=read(job.with_name('STATUS.json'));return {'job':str(job.relative_to(root)),**read(job),'elapsed_process_seconds':elapsed,**state}
 begin=time.perf_counter()
 with concurrent.futures.ThreadPoolExecutor(6) as pool:trained=list(pool.map(train,jobs))
 write_csv(root/'PROBE_TRAIN.csv',pd.DataFrame(trained));atomic_json(root/'PROBE_TRAIN.json',{'elapsed_six_workers':time.perf_counter()-begin,'jobs':len(trained)})
 def evaluate(job):
  spec=read(job);d=job.parent/'evaluation';d.mkdir(exist_ok=True);spec.update(model_directory=str(job.parent),training_bank=str(root/'banks'/spec['case']/'train.npz'),training_scenario=spec['scenario'],bank=f"banks/{spec['case']}/probe_val.npz",repeats=3);atomic_json(d/'JOB.json',spec);elapsed=execute([sys.executable,str(ROOT/'scripts/extension_v3/events.py'),'evaluate','--root',str(root),'--job',str(d/'JOB.json'),'--probe'],d/'run.log');raw=pd.read_csv(d/'raw.csv');return {'case':spec['case'],'algorithm':spec['algorithm'],'scenario':spec['scenario'],'process_seconds':elapsed,'episodes':len(raw),'episode_wall_mean':raw.inference_wall_seconds.mean(),'peak_rss_bytes':read(d/'STATUS.json')['peak_rss_bytes']}
 begin=time.perf_counter()
 with concurrent.futures.ThreadPoolExecutor(6) as pool:evaluated=list(pool.map(evaluate,jobs))
 write_csv(root/'PROBE_EVALUATION.csv',pd.DataFrame(evaluated));atomic_json(root/'PROBE_COMPLETE.json',{'validation_only':True,'training_steps':4096*len(jobs),'evaluation_episodes':9*len(jobs),'evaluation_elapsed_six_workers':time.perf_counter()-begin});print('Event probes passed',flush=True)
if __name__=='__main__':main()
