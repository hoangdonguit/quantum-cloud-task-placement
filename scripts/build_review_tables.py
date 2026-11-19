"""Rebuild review tables from immutable official CSVs. No training or writes to official.
Run: /home/xuandong/miniforge3/envs/nt409-v2/bin/python scripts/build_review_tables.py
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.heuristics import REGISTRY
from src.provenance import run_fingerprint
from src.env import QCloudSim
from experiments.baseline_tuning import holm
ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT/'results_summary/review_20261117');args=ap.parse_args()
OUT=args.out; OUT.mkdir(parents=True,exist_ok=True)
OFF=ROOT/'results/official/ladder'
policies=list(REGISTRY)+['PPO','DQN','DDQN3']
assert len(policies)==15
sources={}; evidence=[]; raw=[]; baselines=[]; seedmeans=[]; allmeta=[]; workload_hashes={}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    sources[str(p.relative_to(ROOT))]=sha(p)
    return pd.read_csv(p)
def verify(d,keys,n):
    assert len(d)==n and not d.duplicated(keys).any(), (keys,n,len(d))
    assert np.isfinite(d.select_dtypes(include='number')).all().all()
    assert set(d.workload_seed)==set(range(30000,30200))
for case in sorted(OFF.iterdir()):
    cp=case/'case_config.json'
    if not cp.exists(): continue
    cfg=json.loads(cp.read_text()); sources[str(cp.relative_to(ROOT))]=sha(cp)
    assert cfg==json.loads((ROOT/'results_summary/cases'/case.name/'case_config.json').read_text())
    fp=run_fingerprint(cfg); assert fp==(case/'fingerprint.txt').read_text()
    h=read(case/'heuristics_per_workload.csv'); verify(h,['policy','workload_seed'],2400)
    assert set(h.policy)==set(REGISTRY)
    frames=[h]
    for algo in ['PPO','DQN','DDQN3']:
        for seed in range(10):
            run=case/f'{algo}_seed{seed}'; d=read(run/'eval_per_workload.csv');verify(d,['workload_seed'],200)
            assert set(d.policy)=={algo} and set(d.train_seed)=={seed}
            meta=json.loads((run/'run_meta.json').read_text()); assert meta['fingerprint']==fp
            model=run/('model.zip' if algo=='PPO' else 'model.pt'); assert model.exists()
            curve=read(run/'train_log.csv'); assert curve.timesteps.iloc[-1]==meta['actual_timesteps']
            evidence.append({'case':case.name,'policy':algo,'seed':seed,'checkpoint':str(model.relative_to(ROOT)),'sha256':sha(model),'fingerprint':fp,'rows':len(d)})
            allmeta.append(meta);frames.append(d)
            seedmeans.append({'case':case.name,'policy':algo,'seed':seed,'score':d.score.mean()})
    d=pd.concat(frames); d['case']=case.name
    for p,g in d.groupby('policy'):
        raw.append({'case':case.name,'policy':p,**{m+'_mean':g[m].mean() for m in ['score','mean_T','mean_wait','mean_exec','mean_F','mean_frel']},'score_seed_sd':g.groupby('train_seed').score.mean().std() if p in ['PPO','DQN','DDQN3'] else np.nan,'score_workload_sd':g.groupby('workload_seed').score.mean().std()})
    b=read(case/'selected_baseline_test.csv'); verify(b,['workload_seed'],200)
    selp=case/'baseline_selection.json';sel=json.loads(selp.read_text());sources[str(selp.relative_to(ROOT))]=sha(selp)
    assert len(sel['validation_scores'])==42 and sel['selected']==max(sel['validation_scores'],key=sel['validation_scores'].get)
    baselines.append({'case':case.name,'baseline':sel['selected'],'baseline_score':b.score.mean()})
    sim=QCloudSim(cfg['env'],'test')
    workload_hashes[case.name]={str(s):hashlib.sha256(x.tobytes()+t.tobytes()).hexdigest() for s in range(30000,30200) for x,t in [sim.make_workload(s)]}
assert len(baselines)==21 and len(evidence)==630
r=pd.DataFrame(raw); assert len(r)==315 and not r.duplicated(['case','policy']).any()
stored=read(ROOT/'results_summary/all_metrics_mean_sd.csv')
j=r.merge(stored,on=['case','policy'],validate='one_to_one',suffixes=('_raw','_stored'))
errors={m:float((j[m+'_raw']-j[m+'_stored']).abs().max()) for m in ['score_mean','mean_T_mean','mean_wait_mean','mean_exec_mean','mean_F_mean','mean_frel_mean']}
assert max(errors.values())<1e-10
matrix=r.pivot(index='case',columns='policy',values='score_mean').reindex(columns=policies)
assert matrix.shape==(21,15) and matrix.notna().all().all()
winner=matrix.apply(lambda row:';'.join(row.index[row==row.max()]),axis=1)
matrix.assign(winner_by_mean=winner).to_csv(OUT/'matrix_21x15.csv',float_format='%.17g')
r.to_csv(OUT/'metrics_from_raw.csv',index=False,float_format='%.17g')
# Descriptive comparisons only: no reuse of p_Holm63.
rows=[]
for case,row in matrix.iterrows():
    cfg=json.loads((OFF/case/'case_config.json').read_text()); mode=cfg['env']['reward_mode']
    for algo in ['PPO','DQN','DDQN3']:
        for h in ['FastestNode','LeastQueue','BestFidelity']:
            delta=row[algo]-row[h]
            rows.append(dict(case=case,objective=mode,policy=algo,heuristic=h,drl_mean=row[algo],heuristic_mean=row[h],delta=delta,label='higher' if delta>0 else 'lower' if delta<0 else 'tie'))
c3=pd.DataFrame(rows);c3.to_csv(OUT/'three_original_by_case.csv',index=False,float_format='%.17g')
c3.groupby(['objective','policy','heuristic','label']).size().unstack('label',fill_value=0).reindex(columns=['higher','lower','tie'],fill_value=0).to_csv(OUT/'three_original_counts.csv')
all3=c3.groupby(['objective','policy','case']).delta.min().reset_index(); all3['above_all_three']=all3.delta>0
all3.to_csv(OUT/'above_all_three.csv',index=False)
comp=read(ROOT/'results_summary/comparison.csv');assert len(comp)==63 and not comp.duplicated(['case','algo']).any()
assert np.allclose(holm(comp.p_seed_conditional),comp.p_holm_seed_conditional,atol=1e-14)
comp=comp.merge(pd.DataFrame(baselines),on=['case','baseline'],validate='many_to_one')
comp=comp.merge(r[['case','policy','score_mean']].rename(columns={'policy':'algo'}),on=['case','algo'],validate='one_to_one')
assert np.allclose(comp.score_mean-comp.baseline_score,comp['diff'],atol=1e-13)
for _,row in comp.iterrows():
    sd=np.array([x['score'] for x in seedmeans if x['case']==row['case'] and x['policy']==row.algo])-row.baseline_score
    assert np.isclose(stats.ttest_1samp(sd,0).pvalue,row.p_seed_conditional,atol=1e-12)
comp['m']=comp.baseline.str.extract(r'_m([\d.]+)_')[0]
comp['lambda']=comp.baseline.str.extract(r'_l([\d.]+)')[0]
comp['label']=np.where(comp.p_holm_seed_conditional<.05,np.where(comp['diff']>0,'Thắng','Thua'),'Chưa bác bỏ H0')
assert comp.label.value_counts().to_dict()=={'Chưa bác bỏ H0':38,'Thua':22,'Thắng':3}
comp.to_csv(OUT/'selected_baseline_63.csv',index=False,float_format='%.17g')
# Markdown tables use six decimals consistently; exact CSV values retained above.
def md(df):
    def fmt(v): return '' if pd.isna(v) else f'{v:.6f}' if isinstance(v,(float,np.floating)) else str(v)
    return '| '+' | '.join(map(str,df.columns))+' |\n|'+'|'.join(['---']*len(df.columns))+'|\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))
for k,ps in enumerate([policies[:8],policies[8:]]):
    m=matrix[ps].copy()
    display=m.map(lambda x:f'{x:.6f}')
    for case in m.index:
        for p in ps:
            if p in winner[case].split(';'):display.loc[case,p]='**'+display.loc[case,p]+'**'
    (OUT/f'matrix_part{k+1}.md').write_text(md(display.reset_index())+'\n\nĐậm: mean cao nhất trên đủ 15 policy, chỉ mô tả; hai phần cùng case. PPO = MaskablePPO. Nguồn: raw official, script build_review_tables.py.\n')
(OUT/'selected_baseline_63.md').write_text(md(comp[['case','algo','baseline','m','lambda','baseline_score','score_mean','diff','p_holm_seed_conditional','label']]))
pd.DataFrame(evidence).to_csv(OUT/'checkpoint_inventory.csv',index=False)
(OUT/'workload_hashes.json').write_text(json.dumps(workload_hashes,indent=2))
(OUT/'input_hashes.json').write_text(json.dumps(sources,indent=2))
summary={'cases':21,'policies':15,'cells':315,'checkpoints':630,'drl_evaluation_rows':126000,'heuristic_rows':50400,'max_metric_errors_vs_curated':errors,'holm63_counts':comp.label.value_counts().to_dict(),'main_steps':sum(m['actual_timesteps'] for m in allmeta),'training_seconds_sum':sum(m['train_seconds'] for m in allmeta),'tuning_steps':108*20000,'log1p_above_all_three':all3[all3.objective=='log1p'].groupby('policy').above_all_three.sum().to_dict()}
(OUT/'verification.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
