"""Small validation-only diagnostic of the inherited speed conversion assumption.
Frozen checkpoint AND frozen validation-selected baseline; no retraining/tuning/test.
Refuses an existing output root; after interruption retain it and use a fresh root.
"""
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.env import QCloudSim
from src.provenance import run_fingerprint
from experiments.evaluate import load_agent,eval_workloads
from experiments.baseline_tuning import GreedyScoreTuned
from src.heuristics import REGISTRY


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);cases=['base','rate_r0.5'];scales=[.8,1.,1.25];seeds=[0,1];workloads=list(range(5000,5005));models={};inputs={};configs={};selections={}
    for case in cases:
        path=ROOT/'results/official/ladder'/case;cfg=json.loads((path/'case_config.json').read_text());fp=run_fingerprint(cfg)
        assert fp==(path/'fingerprint.txt').read_text();configs[case]=cfg
        selection=json.loads((path/'baseline_selection.json').read_text());assert selection['selected']==max(selection['validation_scores'],key=selection['validation_scores'].get);selections[case]=selection['selected']
        for f in ['case_config.json','baseline_selection.json']:inputs[str((path/f).relative_to(ROOT))]=sha(path/f)
        for algo in ['DQN','DDQN3']:
            for seed in seeds:
                run=path/f'{algo}_seed{seed}';assert json.loads((run/'run_meta.json').read_text())['fingerprint']==fp
                models[str((run/'model.pt').relative_to(ROOT))]=sha(run/'model.pt')
    protocol={'purpose':'diagnose runtime-conversion model uncertainty, not confirm DRL superiority','cases':cases,'speed_multipliers':scales,'equivalent_conversion_factors':[19.95*x for x in scales],'rationale':'reciprocal multiplicative bracket0.8 and1.25 gives service-time factors1.25 and0.8; modest model stress, not hardware confidence bounds or tuned levels','algorithms':['DQN','DDQN3'],'training_seeds':seeds,'split':'val','workload_seeds':workloads,'n_tasks':60,'baseline':selections,'baseline_retuned':False,'retraining':False,'test_evaluated':False,'sampling_scope':'descriptive subset of2 existing checkpoints/algorithm and5 reused validation workloads/case; not new independent data or statistical confirmation','primary_metrics':['score','mean_T','mean_wait','mean_exec','mean_F','mean_frel'],'inference_family':'none; no p-values or Holm; diagnostic only','change':'multiply effective D1CPS for every node by scale via node_mods.slow=1/scale; CLOPS static observation, errors,F,width/arrival/tasks held constant; exec/queue observations and actions may change','input_hashes':inputs,'checkpoints':models,'script_sha256':sha(Path(__file__)),'core_fingerprints':{c:run_fingerprint(configs[c]) for c in cases},'resume':False}
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2));rows=[];wh={};start=time.monotonic()
    for case in cases:
        cfg=configs[case];name=selections[case]
        if name.startswith('GreedyScoreTuned_m'):
            m,lam=name.split('_m')[1].split('_l');cls=lambda:GreedyScoreTuned(float(m),float(lam))
        else:cls=REGISTRY[name]
        actors={(algo,s):load_agent(algo,ROOT/'results/official/ladder'/case/f'{algo}_seed{s}',cfg) for algo in ['DQN','DDQN3'] for s in seeds}
        reference=QCloudSim(cfg['env'],'val');wh[case]={}
        for scale in scales:
            env=copy.deepcopy(cfg['env']);env['node_mods']={'slow':{n:1/scale for n in env['node_names']}}
            sim=QCloudSim(env,'val');assert np.array_equal(sim.allowed,reference.allowed);assert np.array_equal(sim.logF,reference.logF)
            finite=np.isfinite(reference.exec);assert np.allclose(sim.exec[finite]*scale,reference.exec[finite])
            for ws in workloads:
                x,t=sim.make_workload(ws);h=hashlib.sha256(x.tobytes()+t.tobytes()).hexdigest()
                if str(ws) in wh[case]:assert wh[case][str(ws)]==h
                wh[case][str(ws)]=h
            for actor,seed,fn in [('SelectedBaseline',-1,None)]+[(al,s,fn) for (al,s),fn in actors.items()]:
                results=eval_workloads(env,'val',workloads,policy_cls=cls) if fn is None else eval_workloads(env,'val',workloads,act_fn=fn)
                rows.extend(dict(case=case,speed_multiplier=scale,policy=actor,train_seed=seed,**r) for r in results)
        print(case,'DONE',flush=True)
    d=pd.DataFrame(rows);assert len(d)==150 and not d.duplicated(['case','speed_multiplier','policy','train_seed','workload_seed']).any()
    d.to_csv(a.out/'per_workload.csv',index=False,float_format='%.17g')
    columns=protocol['primary_metrics'];summary=d.groupby(['case','speed_multiplier','policy'])[columns].mean().reset_index();summary.to_csv(a.out/'summary.csv',index=False,float_format='%.17g')
    ref=summary[summary.speed_multiplier==1].drop(columns='speed_multiplier');delta=summary.merge(ref,on=['case','policy'],suffixes=('','_scale1'),validate='many_to_one')
    for col in columns:delta['delta_'+col]=delta[col]-delta[col+'_scale1']
    delta.to_csv(a.out/'delta_vs_scale1.csv',index=False,float_format='%.17g');(a.out/'workload_hashes.json').write_text(json.dumps(wh,indent=2))
    (a.out/'COMPLETE.json').write_text(json.dumps({'rows':len(d),'episodes':150,'retraining':False,'test_evaluated':False,'seconds':time.monotonic()-start,'protocol_sha256':sha(a.out/'protocol.json')},indent=2));print(summary.to_string(index=False))
if __name__=='__main__':main()
