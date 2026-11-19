"""Checks in a newly installed venv, not a clone/shared site-packages environment.
No training/full evaluation. Two-case demo and one-case CSV aggregation only.
"""
import importlib.util
import json
import site
import subprocess
import sys
from pathlib import Path
from importlib.metadata import version
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.evaluate import load_agent,eval_workloads

def main():
 O=ROOT/'results_summary/release_20261118';raw=ROOT/'results/release_fresh_env_20261118';raw.mkdir(exist_ok=False)
 assert sys.prefix!=sys.base_prefix and not site.ENABLE_USER_SITE
 assert not any('nt409-v2/lib/python3.12/site-packages' in p for p in sys.path)
 packages=['numpy','pandas','scipy','matplotlib','torch','gymnasium','stable_baselines3','sb3_contrib','qiskit','qiskit_aer','qiskit_ibm_runtime','docx','lxml'];origins={p:importlib.util.find_spec(p).origin for p in packages};assert all(str(Path(v)).startswith(sys.prefix+'/') for v in origins.values())
 env={'prefix':sys.prefix,'base_prefix':sys.base_prefix,'interpretation':'new venv, freshly pip-installed distributions, shared existing Python3.12.16 binary/stdlib; not a fresh OS/Python build; not conda clone','include_system_site_packages':False,'user_site_enabled':site.ENABLE_USER_SITE,'package_origins':origins,'versions':{p:version(p) for p in ['numpy','pandas','scipy','torch','gymnasium','stable-baselines3','sb3-contrib','qiskit','qiskit-aer','qiskit-ibm-runtime']}}
 (O/'fresh_environment.json').write_text(json.dumps(env,indent=2));freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,check=True);(O/'fresh_environment_freeze.txt').write_text(freeze.stdout)
 unit=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=ROOT,capture_output=True,text=True);(O/'fresh_tests.txt').write_text(unit.stdout+unit.stderr);assert unit.returncode==0
 rows=[];cp=ROOT/'results/official/ladder/base';cfg=json.loads((cp/'case_config.json').read_text());metrics=['score','mean_T','mean_F','mean_frel']
 for algo in ['PPO','DQN','DDQN3']:
  actor=load_agent(algo,cp/f'{algo}_seed0',cfg);fresh=pd.DataFrame(eval_workloads(cfg['env'],'test',[30000],act_fn=actor));old=pd.read_csv(cp/f'{algo}_seed0/eval_per_workload.csv').iloc[:1];error=float(np.max(np.abs(fresh[metrics].values-old[metrics].values)));assert error<1e-9;rows.append({'algorithm':algo,'seed':0,'workload':30000,'max_metric_error':error})
 demo=subprocess.run([sys.executable,'scripts/demo_saved_models.py','--cases','rate_r0.5','tasks_t600','--out',str(raw/'demo')],cwd=ROOT,capture_output=True,text=True);(O/'fresh_demo.txt').write_text(demo.stdout+demo.stderr);assert demo.returncode==0
 payload=json.loads((raw/'demo/replay.json').read_text());labels={c['name']:{r['policy']:r['label'] for r in c['comparison']} for c in payload['cases']};assert labels['rate_r0.5']['DQN']=='Thắng' and labels['tasks_t600']['DQN']=='Thua'
 # Rebuild one base table from raw CSVs, including all10 training seeds; no new evaluation.
 frames=[pd.read_csv(cp/'heuristics_per_workload.csv')]+[pd.read_csv(cp/f'{al}_seed{s}/eval_per_workload.csv') for al in ['PPO','DQN','DDQN3'] for s in range(10)];table=pd.concat(frames).groupby('policy').score.mean();expected=pd.read_csv(ROOT/'results_summary/finalization_20261118/tables/matrix_21x15.csv').set_index('case').loc['base'];assert len(table)==15
 error=max(abs(table[p]-float(expected[p])) for p in table.index);assert error<1e-12;table.rename('score').to_csv(O/'fresh_base_table.csv',float_format='%.17g')
 result={'new_environment_verified':True,'tests_passed':15,'representative_load_inference':rows,'demo_labels':labels,'table_rebuilt':'base,15policies,10seeds×200workloads per DRL; raw aggregation only','base_table_max_error':float(error),'new_training':False,'new_full_evaluation':False,'environment_proof':'fresh_environment.json; pip install logs; pyvenv.cfg; freeze file','raw_demo':str(raw/'demo')}
 (O/'fresh_validation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False));print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
