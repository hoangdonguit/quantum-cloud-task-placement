"""Plot all main-case learning curves: mean +/- training-seed SD, validation fixed.

Train values are the worker's recent-episode average, not an unbiased independent
sample of all training episodes. Validation bands are SD, not adjusted CI.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from rebuild.io import atomic_json, sha
from scripts.rebuild import checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    root,protocol = checked(args.root)
    output = args.out
    output.mkdir(parents=True,exist_ok=False)
    frames,inputs = [],{}
    for path in sorted((root/'jobs/main').rglob('JOB.json')):
        job = json.loads(path.read_text())
        curve = path.parent/'curve.csv'
        status = json.loads((path.parent/'STATUS.json').read_text())
        if status['status']!='completed':raise RuntimeError('Learning curves require complete main jobs')
        frame = pd.read_csv(curve)
        if frame.steps.duplicated().any() or frame.steps.iloc[-1]!=job['config']['train']['timesteps']:
            raise RuntimeError('Incomplete or duplicated curve')
        frames.append(frame.assign(case=job['case'],algorithm=job['algorithm'],train_seed=job['seed']))
        inputs[str(curve.relative_to(root))] = sha(curve)
    data = pd.concat(frames,ignore_index=True)
    if data.groupby(['case','algorithm']).train_seed.nunique().ne(10).any() or data.groupby(['case','algorithm','steps']).train_seed.nunique().ne(10).any() or len(inputs)!=630:
        raise RuntimeError('Missing case/algorithm/seeds')
    summary = data.groupby(['case','algorithm','steps']).agg(
        validation_mean=('val_score','mean'),validation_sd_seed=('val_score','std'),
        train_recent_mean=('train_score_recent','mean'),train_recent_sd_seed=('train_score_recent','std')).reset_index()
    summary.to_csv(output/'curve_mean_sd.csv',index=False,lineterminator='\n')
    for metric,label in [('validation','Validation: fixed workload panel'),('train_recent','Train: recent episode means')]:
        figure,axes = plt.subplots(7,3,figsize=(15,24),constrained_layout=True)
        for case,axis in zip(protocol['cases'],axes.flat):
            for algorithm in ['PPO','DQN','DDQN3']:
                rows = summary[(summary.case==case)&(summary.algorithm==algorithm)]
                x = rows.steps.to_numpy()/1000
                mean = rows[f'{metric}_mean'].to_numpy()
                sd = rows[f'{metric}_sd_seed'].to_numpy()
                axis.plot(x,mean,label='MaskablePPO' if algorithm=='PPO' else algorithm)
                axis.fill_between(x,mean-sd,mean+sd,alpha=.15)
            axis.set_title(case);axis.set_xlabel('Environment steps (thousands)');axis.set_ylabel('Episode score')
            axis.grid(alpha=.2)
        axes.flat[0].legend(fontsize=8)
        figure.suptitle(label+'; mean +/- SD over 10 training seeds')
        figure.savefig(output/f'{metric}.png',dpi=160)
        figure.savefig(output/f'{metric}.svg')
        plt.close(figure)
    atomic_json(output/'COMPLETE.json',{'jobs':630,'inputs':inputs,'script_sha256':sha(Path(__file__)),
                'scope':'SD over training-seed curve values, fixed validation workloads; not CI or independent seed×workload observations'})


if __name__=='__main__':
    main()
