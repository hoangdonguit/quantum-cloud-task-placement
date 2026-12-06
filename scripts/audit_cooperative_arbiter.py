"""Post-hoc validation diagnostic, no training or change to primary evaluation.

Keep deterministic offer threshold fixed; vary ONLY tie/fallback arbitration.
This isolates the arbiter part of train-vs-evaluation mismatch, not bid sampling.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,sys,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from extensions.cooperative import CooperativeTrainer
from scripts.extension_study import verify,environment
from rebuild.io import atomic_json,sha


def main():
    torch.set_num_threads(1);os.nice(5)
    root=ROOT/'results/extensions_20261201_reduced_study_v1';out=ROOT/'results_summary/report_review_20261202'
    p,banks=verify(root)
    protocol={'scope':'Post-hoc validation diagnostic;not confirmatory,not model selection','split':'val','workloads':p['validation_workloads'],
              'training_seeds':p['training_seeds'],'modes':['local_bids','global_bids'],'offer_rule':'logit>=0 fixed in BOTH conditions',
              'arbiter_conditions':['first_node_id','uniform_among_same_offers_or_fallback_candidates'],
              'uniform_replicates':3,'random_seed_rule':'sha256(mode/trainseed/workload/repeat/arbiter-v1)first8hex',
              'source_sha256':sha(Path(__file__))}
    atomic_json(out/'ARBITER_DIAGNOSTIC_PROTOCOL.json',protocol)
    rows=[]
    for mode in protocol['modes']:
        for seed in p['training_seeds']:
            trainenv=environment(banks['train'],p,'fifo');trainer=CooperativeTrainer(trainenv,mode,seed)
            directory=root/'jobs/fifo'/mode/f'seed{seed}';pointer=json.loads((directory/'LATEST.json').read_text());trainer.restore(directory/pointer['directory'])
            for condition in protocol['arbiter_conditions']:
                for replicate in range(1 if condition=='first_node_id' else 3):
                    for workload,episode in zip(p['validation_workloads'],banks['val']):
                        rng=np.random.default_rng(int(hashlib.sha256(f'{mode}/{seed}/{workload}/{replicate}/arbiter-v1'.encode()).hexdigest()[:8],16))
                        env=environment([episode],p,'fifo');obs,_=env.reset(seed=0);fallback=0;offers_total=0
                        with torch.no_grad():
                            while not env.sim.done:
                                x=torch.as_tensor(obs,dtype=torch.float32)
                                logits=trainer.actor(trainer.local_inputs(obs)).flatten() if mode=='local_bids' else trainer.actor(x)
                                allowed=env.action_masks()[:trainer.nodes];offered=allowed & (logits.numpy()>=0);offers_total+=int(offered.sum())
                                candidates=np.flatnonzero(offered)
                                if not len(candidates):fallback+=1;candidates=np.flatnonzero(allowed)
                                chosen=int(candidates[0] if condition=='first_node_id' else rng.choice(candidates)) if len(candidates) else trainer.nodes
                                obs,_,_,_,_=env.step(chosen)
                        rows.append({'mode':mode,'training_seed':seed,'workload_seed':workload,'condition':condition,'replicate':replicate,
                                     'fallbacks':fallback,'offers_per_task':offers_total/env.sim.index,**env.sim.metrics()})
            print('arbiter validation',mode,seed,'done',flush=True)
    raw=pd.DataFrame(rows);raw.to_csv(out/'ARBITER_VALIDATION.csv',index=False,lineterminator='\n')
    summary=raw.groupby(['mode','training_seed','condition']).agg(score_mean=('score','mean'),fallbacks_per_episode=('fallbacks','mean'),offers_per_task=('offers_per_task','mean')).reset_index()
    summary.to_csv(out/'ARBITER_SUMMARY.csv',index=False,lineterminator='\n')
    atomic_json(out/'ARBITER_DIAGNOSTIC.json',{'scope':protocol['scope'],'rows':len(raw),'raw_sha256':sha(out/'ARBITER_VALIDATION.csv'),
                'summary_sha256':sha(out/'ARBITER_SUMMARY.csv'),'primary_metrics_unchanged':True,'training_performed':False,
                'limitations':'Does not randomize offers;onlytestsconditionalarbitration. Validationpanel and limited3randomrepeats;no new Holm test.'})


if __name__=='__main__':main()
