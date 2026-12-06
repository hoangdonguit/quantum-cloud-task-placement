"""Read saved weights/curves/Aer outcomes only; no forward/backward/rollouts."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R))
from scripts.extension_v3.common import read,sha,digest
from scripts.extension_v3.aer_panel import expanded_rows
O=Path(__file__).resolve().parent

def csv(name,rows):pd.DataFrame(rows).to_csv(O/name,index=False,float_format='%.17g')

def main():
    torch.set_num_threads(1);cp=[];curves=[];sources={}
    for cohort,folder in [('v3','extensions_20261204_v3'),('v4b','extensions_20261205_highload_v4b')]:
        root=R/'results'/folder;p=read(root/'PROTOCOL.json')
        for name,h in read(root/'PROTOCOL_LOCK.json')['sources'].items():assert sha(R/name)==h;sources[name]=h
        for name in read(root/'LONG_JOBS.json'):
            jp=root/name;j=read(jp)
            if j['algorithm'] not in ['categorical','local_bids','global_bids']:continue
            previous=None
            for step in p['milestones']:
                marker=read(jp.parent/f'MILESTONE_{step}.json');g=jp.parent/marker['generation'];manifest=read(g/'MANIFEST.json');assert sha(g/'training.pt')==manifest['files']['training.pt']
                state=torch.load(g/'training.pt',map_location='cpu',weights_only=False)
                actor=torch.cat([v.flatten() for v in state['actor'].values()]);critic=torch.cat([v.flatten() for v in state['critic'].values()]);ids=state['optimizer']['param_groups'][0]['params'];na=len(state['actor']);mom=[];second=[];optsteps=[]
                for index in ids[:na]:
                    v=state['optimizer']['state'][index];mom.append(v['exp_avg'].flatten());second.append(v['exp_avg_sq'].flatten());optsteps.append(float(v['step']))
                assert torch.isfinite(actor).all() and torch.isfinite(critic).all()
                moments=torch.cat(mom);sq=torch.cat(second)
                row={'cohort':cohort,**j,'steps':step,'updates':state['updates'],'actor_parameters':actor.numel(),'critic_parameters':critic.numel(),'actor_norm':float(actor.norm()),'actor_delta_from_previous_milestone':float((actor-previous).norm()) if previous is not None else np.nan,'actor_adam_first_moment_norm':float(moments.norm()),'actor_adam_second_moment_sum':float(sq.sum()),'actor_adam_second_moment_nonzero_fraction':float((sq>0).float().mean()),'actor_optimizer_step_min':min(optsteps),'actor_optimizer_step_max':max(optsteps),'learning_rate':state['optimizer']['param_groups'][0]['lr'],'model_sha256':sha(g/'training.pt'),'fallbacks_training_cumulative':state['fallbacks'],'waits_training_cumulative':state['waits'],'scope':'Saved parameters and Adam moments only; gradients/entropy/loss trajectories not saved; no forward/backward'}
                cp.append(row);previous=actor
                vf=pd.read_csv(jp.parent/f'validation_{step}.csv');assert sha(jp.parent/f'validation_{step}.csv')==marker['validation_sha256'];curves.append({'cohort':cohort,**j,'steps':step,'score':vf.score.mean(),'fallbacks_per_episode':vf.fallbacks.mean(),'waits_per_episode':vf.WAIT.mean()})
    csv('actor_checkpoint_evidence.csv',cp);csv('validation_per_seed.csv',curves)
    cf=pd.DataFrame(curves);summary=cf.groupby(['cohort','case','algorithm','steps']).agg(mean_score=('score','mean'),sd_seed=('score','std'),n_seeds=('seed','size'),mean_fallbacks=('fallbacks_per_episode','mean')).reset_index();summary.to_csv(O/'validation_curves_summary.csv',index=False)
    changes=[]
    for key,g in cf.groupby(['cohort','case','algorithm']):
        pivot=g.pivot(index='seed',columns='steps',values='score');lo,hi=min(pivot.columns),max(pivot.columns);d=pivot[hi]-pivot[lo];changes.append(dict(zip(['cohort','case','algorithm'],key))|{'first_steps':lo,'last_steps':hi,'mean_validation_delta':d.mean(),'sd_seed_delta':d.std(ddof=1),'min_seed_delta':d.min(),'max_seed_delta':d.max(),'seed_count_abs_delta_below_005':int((d.abs()<.005).sum()),'n_seeds':len(d)})
    csv('validation_first_last_changes.csv',changes)
    root=R/'results/extensions_20261204_v3';frame=pd.DataFrame(expanded_rows(root));frame.to_csv(O/'aer_expanded_saved_rows.csv',index=False)
    choices=[];selections=[]
    targets=[('state_pre_readout','state_fidelity_before_readout',['proxy_layout_gate_only','proxy_median_gate_only']),('classical_output','classical_fidelity_output',['proxy_layout_with_readout','proxy_median_with_readout'])]
    for label,target,proxies in targets:
        val=frame[frame.split=='validation'].groupby(['cluster_id','backend'])[target].mean().groupby('backend').mean();fixed=sorted(val.index,key=lambda b:(-val[b],b))[0]
        selections.append({'target':label,'target_field':target,'selected_fixed_backend':fixed,'validation_cluster_weighted_means':json.dumps(val.to_dict(),sort_keys=True),'status':'posthoc target-specific reference; historical selection lock unchanged','validation_clusters':frame[frame.split=='validation'].cluster_id.nunique()})
        for key,g in frame[frame.split=='confirmation'].groupby(['logical_hash','layout_variant']):
            assert len(g)==3 and g.backend.nunique()==3
            score=g.set_index('backend')[target];best=score.max();rules={proxy:sorted(g.backend,key=lambda b:(-g.set_index('backend').loc[b,proxy],b))[0] for proxy in proxies};rules.update({b:b for b in score.index});rules['validation_selected_fixed']=fixed;rules['oracle']=score.idxmax()
            base={'target':label,'logical_hash':key[0],'layout_variant':key[1],'cluster_id':g.cluster_id.iloc[0],'family':g.family.iloc[0],'logical_width':g.logical_qubits.iloc[0]}
            for rule,backend in rules.items():choices.append({**base,'rule':rule,'selected_backend':backend,'accuracy':float(score[backend]>=best-1e-14),'regret':float(best-score[backend])})
            choices.append({**base,'rule':'uniform_random_expected','selected_backend':'expectation','accuracy':float((score>=best-1e-14).mean()),'regret':float(best-score.mean())})
    csv('aer_target_specific_fixed_validation.csv',selections);csv('aer_target_selection_per_pair.csv',choices)
    q=pd.DataFrame(choices);summaries=[];contrasts=[]
    for target,g in q.groupby('target'):
        cluster=g.groupby(['cluster_id','rule'])[['accuracy','regret']].mean();rng=np.random.default_rng(int(digest(['posthoc-target-paired',target])[:8],16));clusters=sorted(g.cluster_id.unique());draw=rng.integers(len(clusters),size=(5000,len(clusters)));reference=cluster.xs('validation_selected_fixed',level='rule').reindex(clusters).to_numpy()
        for rule in sorted(g.rule.unique()):
            values=cluster.xs(rule,level='rule').reindex(clusters).to_numpy();ci=np.quantile(values[draw].mean(1),[.025,.975],axis=0)
            summaries.append({'target':target,'rule':rule,'n_clusters':len(clusters),'n_pairs':g[g.rule==rule].shape[0],'accuracy':values[:,0].mean(),'accuracy_ci_lo':ci[0,0],'accuracy_ci_hi':ci[1,0],'regret':values[:,1].mean(),'regret_ci_lo':ci[0,1],'regret_ci_hi':ci[1,1],'max_pair_regret':g[g.rule==rule].regret.max()})
            if rule.startswith('proxy'):
                d=values-reference;ci=np.quantile(d[draw].mean(1),[.025,.975],axis=0);contrasts.append({'target':target,'rule':rule,'reference':'target_specific_validation_selected_fixed','n_clusters':len(clusters),'n_pairs':146,'delta_accuracy_proxy_minus_fixed':d[:,0].mean(),'accuracy_delta_ci_lo':ci[0,0],'accuracy_delta_ci_hi':ci[1,0],'delta_regret_proxy_minus_fixed':d[:,1].mean(),'regret_delta_ci_lo':ci[0,1],'regret_delta_ci_hi':ci[1,1],'bootstrap_repeats':5000,'bootstrap_seed':int(digest(['posthoc-target-paired',target])[:8],16),'scope':'posthoc paired related-circuit cluster bootstrap;95%CI unadjusted; no confirmatory p/Holm or historical lock change'})
    csv('aer_target_selection_summary.csv',summaries);csv('aer_paired_cluster_contrasts.csv',contrasts)
    # Bind the exact saved sources read by the analysis; no historical file is changed.
    for name in ['PLAN.json','PLAN_LOCK.json','ALIASES.json','BACKEND_SELECTION_LOCK.json']:sources[str((root/'aer'/name).relative_to(R))]=sha(root/'aer'/name)
    (O/'SOURCE_HASHES.json').write_text(json.dumps(sources,indent=2)+'\n')
    print(pd.DataFrame(changes).to_string(index=False));print(pd.DataFrame(selections).to_string(index=False));print(pd.DataFrame(contrasts).to_string(index=False))
if __name__=='__main__':main()
