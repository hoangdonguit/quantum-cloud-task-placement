"""Separate six-hour 500k high-load extension. No historical artifact mutations."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import importlib.util
import signal
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.extension_v3.common import ROOT, CELLS, atomic_json, read, sha, source_files, make_bank, verify
from scripts.extension_v3 import controller as ctl

CASE = {'name': 'long_rate10_tasks600', 'arrival_rate': 1.0, 'n_tasks': 600}

def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'PROTOCOL.json').exists():
        verify(root)
        return
    protocol = {
        'version': 'highload-v4b-20261205', 'long_cases': [CASE], 'cells': CELLS,
        'training_seeds': list(range(5400,5410)), 'workers': 6,
        'maximum_budget': 500096, 'milestones': [49152,250112,500096],
        'train_workloads': list(range(78000,78128)),
        'validation_workloads': list(range(86000,86020)),
        'confirmation_workloads': list(range(98000,98500)),
        'deadline_hours': 6, 'training_cutoff_hours': 4.4,
        'budget_selection': 'Fixed 500096, resource-selected500k; no selection from final results. Milestones are diagnostic. Partial cohort is not a complete study.',
        'scope': 'Post-result exploratory high-load follow-up. Historical circuit groups and paired seeds reused; not blind confirmation, not an independent replication.',
        'primary_inference': {'bids':'bernoulli','arbiter':'uniform','repeats':3},
        'statistics': {'families':{'queue':1,'adaptation':1,'cooperative':2,'baseline':8},'ci':'5000 crossed seed/workload bootstrap, unadjusted','test':'paired 10 training seed means conditional on workloads; Holm separately by new v4 family; degenerate undefined p, Holm slot 1','practical_threshold':0.005},
        'decision': 'Add the previously unmeasured rate1/T600 stress case, all six cells. No architectural/hyperparameter change or search for winning variants.',
    }
    for split in ('train','val'):
        make_bank(root, CASE, split, protocol['train_workloads' if split=='train' else 'validation_workloads'])
    atomic_json(root/'PROTOCOL.json',protocol)
    sources = {str(p.relative_to(ROOT)):sha(p) for p in source_files()+[Path(__file__).resolve()]}
    atomic_json(root/'PROTOCOL_LOCK.json',{'protocol_sha256':sha(root/'PROTOCOL.json'),'sources':sources,'banks':{str(p.relative_to(root)):sha(p) for p in (root/'banks').rglob('*.npz')},'locked_before_scoring':True})
    jobs=[]
    for cell in CELLS:
        for seed in protocol['training_seeds']:
            job={'case':CASE['name'],**cell,'seed':seed}
            item=ctl.task(root,'long_training',f"{CASE['name']}/{cell['scenario']}/{cell['algorithm']}/{seed}",job)
            jobs.append(str(item['job'].relative_to(root)))
    atomic_json(root/'LONG_JOBS.json',jobs)

def train_commands(root,target,probe=False):
    commands=[]
    for name in read(root/'LONG_JOBS.json'):
        jp=root/name
        if probe and read(jp)['seed']!=5400:
            continue
        command=[sys.executable,str(ROOT/'scripts/extension_v3/events.py'),'train','--root',str(root),'--job',str(jp),'--target',str(target)]
        if probe: command.append('--probe')
        commands.append({'directory':jp.parent,'job':jp,'milestone':target,'command':command})
    return commands

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare','probe','run'])
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve();prepare(root)
    if args.command=='prepare':return
    import fcntl
    with (root/'CAMPAIGN.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM,ctl.stop_signal);signal.signal(signal.SIGINT,ctl.stop_signal)
        if (root/'STOP').exists():(root/'STOP').unlink()
        atomic_json(root/'RUNNING.json',{'pid':os.getpid(),'command':sys.argv})
        if args.command=='probe':
            ctl.run_batch(root,'probe',train_commands(root,4096,True),6,time.time()+600)
            return
        if not (root/'START.json').exists():
            atomic_json(root/'START.json',{'started_unix':time.time(),'deadline_unix':time.time()+6*3600})
        started=read(root/'START.json');deadline=started['deadline_unix']
        baseline=ctl.task(root,'baseline_jobs',CASE['name'],{'case':CASE['name']})
        baseline['command']=[sys.executable,str(ROOT/'scripts/extension_v3/events.py'),'baseline','--root',str(root),'--job',str(baseline['job'])]
        if not ctl.run_batch(root,'validation_baselines',[baseline],1,deadline):return
        for milestone in (49152,250112,500096):
            if not ctl.run_batch(root,'long_train_'+str(milestone),train_commands(root,milestone),6,min(deadline-1.6*3600,started['started_unix']+4.4*3600)):return
        # All trajectories reached the fixed budget. Bind exact final checkpoints before scoring.
        # Bind only the final generation; validation scores cannot reselect it.
        models=[]
        for name in read(root/'LONG_JOBS.json'):
            jp=root/name;job=read(jp);marker=read(jp.parent/'MILESTONE_500096.json');g=jp.parent/marker['generation']
            alias=root/'selected_models'/job['case']/job['scenario']/job['algorithm']/str(job['seed']);alias.mkdir(parents=True,exist_ok=True)
            atomic_json(alias/'LATEST.json',{'directory':str(g),'manifest_sha256':sha(g/'MANIFEST.json')})
            models.append({**job,'directory':str(alias),'generation':str(g),'pointer_sha256':sha(alias/'LATEST.json'),'manifest_sha256':sha(g/'MANIFEST.json'),'selected_steps':500096})
        atomic_json(root/'BUDGET_SELECTION.json',{'selected':500096,'selection_split':'fixed_before_training','criterion':'Fixed resource-selected common budget, no checkpoint selection using scores'})
        commands=ctl.prepare_long_eval(root,read(root/'PROTOCOL.json'),models)
        if not ctl.run_batch(root,'long_confirmation',commands,6,deadline-300):return
        source=ROOT/'results_summary/extension_v3_audit_20261205_v1/audit_summary_v2.py'
        spec=importlib.util.spec_from_file_location('v3_audited_summary',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.OUTPUT=root/'analysis';module.OUTPUT.mkdir(exist_ok=True)
        assert module.cohort(root,'long',86)
        module.learning(root)
        atomic_json(root/'RESULTS_CHECK.json',{'complete_files':86,'complete_models':60,'fixed_steps':500096,'status':'completed_results_pending_review','historical_results_unchanged':True})
        atomic_json(root/'CURRENT.json',{'phase':'completed_results_pending_review','completed':86,'total':86})

if __name__=='__main__':main()
