"""Targeted replay of width7 PPO on all500 locked workloads, batched inference.

Collect BestFidelity trajectory observations, then check every saved PPO actor on
all states. If all actions match, deterministic feedforward policies induce those
same complete trajectories by induction. This is not replay of other629models.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import collections
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO
from rebuild.factory import simulator
from src.heuristics import BestFidelity
from rebuild.io import atomic_json,sha


def main():
    torch.set_num_threads(1);os.nice(5)
    root=ROOT/'results/rebuild_20261123_mqt_v3';out=ROOT/'results_summary/report_review_20261202';out.mkdir(exist_ok=True)
    protocol=json.loads((root/'PROTOCOL.json').read_text());lock=json.loads((root/'FINAL_LOCK.json').read_text())
    records={}
    for key,item in lock['models'].items():
        if key.startswith('main/width_w07/PPO_'):
            job=json.loads((root/item['job']).read_text());records[job['seed']]=(item,job)
    assert sorted(records)==protocol['main_seeds']
    config=records[2000][1]['config']['env'];assert config['observation_version']=='compact58-v1'
    sim=simulator(config,'confirmation',root/'corpus',True);control=BestFidelity()
    observations=[];masks=[];actions=[];episode_metrics=[]
    for index,seed in enumerate(protocol['confirmation_workloads']):
        obs=sim.reset(sim.make_workload(seed));control.reset(sim,seed);done=False
        while not done:
            chosen=control(sim);observations.append(obs.copy());masks.append(sim.action_masks().copy());actions.append(chosen)
            obs,_,done,_=sim.step(chosen)
        episode_metrics.append(sim.metrics())
        if index%100==99:print('width7 reference workloads',index+1,flush=True)
    x=np.asarray(observations);mask=np.asarray(masks);expected=np.asarray(actions)
    behavior=[];first_weights=None;first_probs=None
    for seed,(record,job) in sorted(records.items()):
        assert sha(root/record['model'])==record['sha256']
        actor=MaskablePPO.load(root/record['model'],device='cpu')
        assert actor.observation_space.shape==(58,)
        weights=np.concatenate([t.detach().cpu().numpy().ravel() for _,t in sorted(actor.policy.state_dict().items())])
        actual=[]
        for start in range(0,len(x),1024):actual.extend(actor.predict(x[start:start+1024],action_masks=mask[start:start+1024],deterministic=True)[0])
        with torch.no_grad():probs=actor.policy.get_distribution(torch.as_tensor(x[:256]),action_masks=mask[:256]).distribution.probs.numpy()
        if first_weights is None:first_weights=weights.copy();first_probs=probs.copy()
        raw_path=root/'confirmation/width_w07'/f'PPO_seed{seed}'/'per_workload.csv';raw=pd.read_csv(raw_path)
        error=max(float(np.max(np.abs(raw[k].to_numpy()-np.array([m[k] for m in episode_metrics])))) for k in ['score','mean_T','mean_wait','mean_exec','mean_F','mean_frel'])
        behavior.append({'seed':seed,'model_sha256':record['sha256'],'policy_tensor_sha256':hashlib.sha256(weights.tobytes()).hexdigest(),
                         'max_parameter_difference_from_seed2000':float(np.max(np.abs(weights-first_weights))),
                         'max_probability_difference_first256states':float(np.max(np.abs(probs-first_probs))),
                         'action_mismatches_to_BestFidelity':int(np.sum(np.array(actual)!=expected)),
                         'max_raw_metric_difference':error,'raw_sha256':sha(raw_path)})
        assert behavior[-1]['action_mismatches_to_BestFidelity']==0 and error<1e-12
        print('width7 seed',seed,'behavior/raw parity verified',flush=True)
    atomic_json(out/'WIDTH7_BEHAVIOR.json',{'scope':'Targeted all10PPO width7 models/all500workloads on30000common BestFidelity states;no replay of other cases',
        'models':behavior,'states':len(x),'workloads':len(episode_metrics),'observation_dim':58,
        'node_action_counts':{sim.nodes[int(k)]['key']:v for k,v in collections.Counter(expected.tolist()).items()},
        'distinct_parameter_hashes':len({b['policy_tensor_sha256'] for b in behavior}),
        'finding':'Different learned parameter tensors, identical deterministic actions and workload metrics on audited panel; zero between-seed score variance is behavioral, not duplicate model bytes.',
        'script_sha256':sha(Path(__file__))})


if __name__=='__main__':main()
