"""Accept the completed pilot before tuning; no training or final evaluation.

Checks every validation CSV and checkpoint/milestone hash. Loads each milestone
model and reproduces one validation workload; worker-recorded complete-panel
reload checks are retained as separate evidence. Applies the preregistered budget
rule only after all artifact checks pass.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd

from algorithms.dqn import DQNAgent
from experiments.evaluate import run_episode
from rebuild.factory import simulator
from rebuild.io import atomic_json, sha
from scripts.rebuild import checked, choose_budget, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    root,protocol = checked(args.root)
    if args.out.exists():raise RuntimeError('Use a new audit output directory')
    controller_lock=(root/'FULL_PIPELINE.lock').open('a')
    fcntl.flock(controller_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    phase_lock=(root/'PIPELINE.lock').open('a')
    fcntl.flock(phase_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks = plan(root,protocol,'pilot')
    if len(tasks)!=27:raise RuntimeError('Expected full27-run pilot')
    summaries,milestones,inputs = [],[],{}
    fingerprints = {}
    for path,job in tasks:
        identity = job['identity']
        if hashlib.sha256(json.dumps({k:v for k,v in job.items() if k!='identity'},sort_keys=True).encode()).hexdigest()!=identity:
            raise RuntimeError('JOB identity changed')
        directory=path.parent
        status=json.loads((directory/'STATUS.json').read_text())
        if status['status']!='completed' or status['steps']!=1000000 or status['identity']!=identity:
            raise RuntimeError(f'Incomplete/mismatched run: {job["id"]}')
        if status.get('failures',0) or status['reload_validation_error']>=1e-10:
            raise RuntimeError(f'Unresolved failure/reload: {job["id"]}')
        pointer=json.loads((directory/'checkpoints/LATEST.json').read_text())
        if pointer['identity']!=identity or pointer['step']!=1000000:raise RuntimeError('Latest pointer mismatch')
        for name,digest in pointer['files'].items():
            file=directory/'checkpoints'/pointer['directory']/name
            if sha(file)!=digest:raise RuntimeError(f'Checkpoint hash mismatch: {file}')
            inputs[str(file.relative_to(root))]=digest
        curve=pd.read_csv(directory/'curve.csv',float_precision='round_trip')
        expected=list(range(10000,1000001,10000))
        if curve.steps.tolist()!=expected or not np.isfinite(curve.val_score).all():
            raise RuntimeError('Incomplete/nonfinite/duplicated learning curve')
        raw_by_step={}
        for step in expected:
            file=directory/'validation'/f'steps_{step:09d}.csv'
            raw=pd.read_csv(file,float_precision='round_trip')
            if raw.workload_seed.tolist()!=protocol['validation_workloads'] or not np.isfinite(raw.select_dtypes('number')).all().all():
                raise RuntimeError(f'Invalid validation panel: {file}')
            if abs(raw.score.mean()-curve.loc[curve.steps==step,'val_score'].iloc[0])>1e-12:
                raise RuntimeError(f'Curve/raw mismatch: {file}')
            sequence=tuple(raw.workload_sha256)
            if job['case'] in fingerprints and sequence!=fingerprints[job['case']]:
                raise RuntimeError('Workload fingerprint differs across checkpoints/algorithms/seeds')
            fingerprints[job['case']]=sequence
            inputs[str(file.relative_to(root))]=sha(file)
            if step in protocol['budget_milestones']:raw_by_step[step]=raw
        for step in protocol['budget_milestones']:
            folder=directory/'milestones'/str(step)
            meta=json.loads((folder/'MANIFEST.json').read_text())
            model_file=folder/('model.zip' if job['algorithm']=='PPO' else 'model.pt')
            if meta['identity']!=identity or meta['steps']!=step or sha(model_file)!=meta['model_sha256']:
                raise RuntimeError('Milestone identity/hash mismatch')
            if sha(directory/meta['validation_csv'])!=meta['validation_sha256']:
                raise RuntimeError('Milestone validation hash mismatch')
            if job['algorithm']=='PPO':
                from sb3_contrib import MaskablePPO
                agent=MaskablePPO.load(model_file,device='cpu')
                action=lambda obs,mask,agent=agent:int(agent.predict(obs,action_masks=mask,deterministic=True)[0])
            else:
                action=DQNAgent.load(model_file).predict
            sim=simulator(job['config']['env'],'val',root/'corpus')
            seed=protocol['validation_workloads'][0]
            indices,arrival=sim.make_workload(seed)
            actual=run_episode(sim,(indices,arrival),act_fn=action)
            reference=raw_by_step[step].iloc[0]
            discrepancy=max(abs(float(value)-float(reference[key])) for key,value in actual.items())
            if discrepancy>1e-9:raise RuntimeError(f'Milestone inference differs: {job["id"]}/{step}: {discrepancy}')
            milestones.append({'case':job['case'],'algorithm':job['algorithm'],'seed':job['seed'],
                               'steps':step,'validation_mean':float(raw_by_step[step].score.mean()),
                               'loaded_inference_workloads':1,'max_metric_error':discrepancy})
            inputs[str(model_file.relative_to(root))]=sha(model_file)
        summaries.append({'id':job['id'],'case':job['case'],'algorithm':job['algorithm'],'seed':job['seed'],
                          'steps':status['steps'],'wall_seconds':status['wall_seconds'],
                          'cpu_seconds':status['cpu_seconds'],'peak_rss_bytes':status['peak_rss_bytes'],
                          'attempts':status['attempts'],'worker_full_validation_reload_error':status['reload_validation_error']})
        for file in [path,directory/'STATUS.json',directory/'curve.csv',directory/'checkpoints/LATEST.json']:
            inputs[str(file.relative_to(root))]=sha(file)
        print('PASS',job['id'],flush=True)
    budget=choose_budget(root,protocol)
    args.out.mkdir(parents=True,exist_ok=False)
    rows=pd.DataFrame(milestones)
    rows.to_csv(args.out/'milestone_seed_scores.csv',index=False,lineterminator='\n')
    means=rows.groupby(['case','algorithm','steps']).validation_mean.agg(['mean','std']).reset_index()
    means.to_csv(args.out/'milestone_mean_sd.csv',index=False,lineterminator='\n')
    pd.DataFrame(summaries).to_csv(args.out/'runs.csv',index=False,lineterminator='\n')
    atomic_json(args.out/'ACCEPTANCE.json',{'pilot_runs_passed':27,'total_training_steps':27000000,
                'validation_csvs_checked':2700,'validation_rows_checked':270000,
                'milestone_models_hash_checked_and_loaded':81,'validation_workloads_replayed_per_milestone':1,
                'worker_full_panel_reload_checks':27,'selected_budget':budget,
                'selection_protocol_sha256':sha(root/'PROTOCOL.json'),'budget_selection_sha256':sha(root/'BUDGET_SELECTION.json'),
                'script_sha256':sha(Path(__file__)),'training_rerun_needed':False,'confirmation_evaluated':False,
                'limits':'Pilot is validation model/budget screening, not final efficacy or proof of convergence beyond1M. Validation can be nonmonotonic.'})
    atomic_json(args.out/'INPUT_MANIFEST.json',inputs)
    print('ACCEPTED; selected budget',budget,flush=True)
    print(means.pivot(index=['case','algorithm'],columns='steps',values='mean').to_string())


if __name__=='__main__':
    main()
