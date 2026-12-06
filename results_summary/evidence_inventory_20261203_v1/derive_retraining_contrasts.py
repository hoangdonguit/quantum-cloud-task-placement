"""Post-hoc descriptive contrasts from existing paired raw. No new evaluation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent;ROOT=O.parents[1];A=ROOT/'results/rebuild_20261123_mqt_aux_v3';lock=json.loads((A/'AUX_LOCK.json').read_text());rows=[]
def raw(identity):
 p=A/'confirmation'/identity/'per_workload.csv';return pd.read_csv(p,float_precision='round_trip')
for spec in lock['comparisons']:
 if spec['study'] not in ['estimate_noise','speed_retraining']:continue
 env=lock['evaluations'][spec['treatment'][0]]['env'];same=[s for s in lock['comparisons'] if s['study']=='stress' and s['algorithm']==spec['algorithm'] and s['control']=='retuned' and lock['evaluations'][s['treatment'][0]]['env']==env];assert len(same)==1;frozen=same[0]
 left=[raw(i) for i in spec['treatment']];right=[raw(i) for i in frozen['treatment']];assert len(left)==len(right)==10
 for l,r in zip(left,right):assert l.workload_seed.tolist()==r.workload_seed.tolist() and l.workload_sha256.tolist()==r.workload_sha256.tolist()
 lx=np.stack([x.score.to_numpy() for x in left]);rx=np.stack([x.score.to_numpy() for x in right]);delta=lx-rx;key='/'.join(str(spec[k]) for k in ['study','variant','algorithm']);seed=int(hashlib.sha256(('inventory-descriptive-v1/'+key).encode()).hexdigest()[:8],16);rng=np.random.default_rng(seed);samples=[]
 for start in range(0,5000,25):
  si=rng.integers(10,size=(25,10));wi=rng.integers(500,size=(25,500));sr=np.stack([np.bincount(v,minlength=10) for v in si]);sw=np.stack([np.bincount(v,minlength=500) for v in wi]);samples.extend(((sr@delta)*sw).sum(1)/5000)
 lo,hi=np.quantile(samples,[.025,.975]);seedmatches=[];hpmatches=[]
 for l,r in zip(spec['treatment'],frozen['treatment']):
  lm=lock['evaluations'][l]['model'];rm=lock['evaluations'][r]['model'];seedmatches.append(lm['seed']==rm['seed']);hpmatches.append(lm['config']['algos'][spec['algorithm']]==rm['config']['algos'][spec['algorithm']])
 assert all(seedmatches) and all(hpmatches)
 rows.append({'study':spec['study'],'variant':spec['variant'],'algorithm':spec['algorithm'],'case':'base','retrained_mean':lx.mean(),'frozen_mean_same_condition':rx.mean(),'delta_retrained_minus_frozen':delta.mean(),'sd_paired_seed_means':delta.mean(1).std(ddof=1),'ci95_lo_unadjusted':lo,'ci95_hi_unadjusted':hi,'n_seeds':10,'n_workloads':500,'bootstrap_replicates':5000,'bootstrap_rng_seed':seed,'same_active_hyperparameters':True,'same_model_seed_pairing':True,'abs_delta_ge_005':abs(delta.mean())>=.005,'scope':'New post-hoc descriptive raw contrast; no new evaluation; no p-value/Holm claim; not part of main63 or auxiliary historical test families','treatment_raw_ids':';'.join(spec['treatment']),'reference_raw_ids':';'.join(frozen['treatment'])})
pd.DataFrame(rows).to_csv(O/'retrained_vs_frozen_existing_raw.csv',index=False,float_format='%.17g',lineterminator='\n');print(pd.DataFrame(rows)[['study','variant','algorithm','delta_retrained_minus_frozen','ci95_lo_unadjusted','ci95_hi_unadjusted']].to_string(index=False))
