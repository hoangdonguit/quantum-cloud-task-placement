"""Versioned experiment phases. All training/selection uses validation only.
prepare -> smoke/pilot -> tune -> select -> main -> lock -> confirm -> summarize.
No command invokes the historical official pipeline. Use --help for exact modes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import datetime
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
import psutil

from rebuild.io import atomic_json, code_fingerprint, sha
from src.config import build_ladder, deep_update

STOP = threading.Event()
CHILDREN = {}


def stopped(signum, frame):
    STOP.set()
    for process in list(CHILDREN.values()):
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)


def install_signals():
    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)


def write_once(path, data):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise RuntimeError(f'Immutable record changed: {path}')
    else:
        atomic_json(path, data)


def checked(root):
    root = Path(root).resolve()
    protocol = json.loads((root/'PROTOCOL.json').read_text())
    if sha(root/'PROTOCOL.json') != (root/'PROTOCOL.sha256').read_text().strip():
        raise RuntimeError('Protocol changed; start a new version')
    fingerprint, _ = code_fingerprint()
    if fingerprint != protocol['execution_fingerprint']:
        raise RuntimeError('Execution code/runtime changed; do not mix versions')
    corpus = root/'corpus'
    manifest = json.loads((corpus/'MANIFEST.json').read_text())
    if sha(corpus/'MANIFEST.json') != protocol['corpus_manifest_sha256']:
        raise RuntimeError('Corpus manifest changed')
    # Training stages hash confirmation bytes but never load its features or evaluate it.
    for name, expected in manifest['files'].items():
        if sha(corpus/name) != expected:
            raise RuntimeError(f'Corpus hash changed: {name}')
    for name, expected in protocol['canonical_input_hashes'].items():
        if sha(ROOT/name) != expected:
            raise RuntimeError(f'Historical canonical input changed: {name}')
    return root, protocol


def prepare(args):
    from rebuild.benchmark import generate
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT/'configs/official.json').read_text())
    config['env']['queue_capacity']=600
    legacy = getattr(args, 'corpus_kind', 'synthetic') == 'legacy-mqt'
    if legacy:
        config['env']['observation_version'] = 'compact58-v1'
    for name in ['DQN', 'DDQN3']:
        config['algos'][name]['buffer_size'] = 1000 if args.smoke else (50000 if legacy else 10000)
        config['algos'][name]['exploration_steps'] = 400 if args.smoke else 40000
        if args.smoke:
            config['algos'][name].update(learning_starts=100, batch_size=32, hidden=[32, 32])
    if args.smoke:
        config['algos']['PPO'].update(n_steps=100, batch_size=100, n_epochs=2, net_arch=[32,32])
    else:
        # Keep constant scalar PPO schedules for exact rollout-boundary continuation.
        config['algos']['PPO']['gamma'] = .95
        config['algos']['DQN']['gamma'] = .95
        config['algos']['DDQN3']['gamma'] = .95
    if legacy:
        if getattr(args,'corpus_source',None):
            raise ValueError('legacy-mqt exports canonical splits; do not supply --corpus-source')
        from rebuild.legacy_corpus import export
        export(root/'corpus')
    elif getattr(args,'corpus_source',None):
        import shutil
        source=Path(args.corpus_source).resolve()
        origin=json.loads((source.parent/'PROTOCOL.json').read_text())
        if origin['source']['files']['rebuild/benchmark.py']!=sha(ROOT/'rebuild/benchmark.py'):raise RuntimeError('Different corpus generator; do not reuse')
        manifest=json.loads((source/'MANIFEST.json').read_text())
        if origin['smoke']!=args.smoke:raise RuntimeError('Cannot mix smoke/full corpus')
        for name,digest in manifest['files'].items():
            if sha(source/name)!=digest:raise RuntimeError('Corpus source hash differs')
        shutil.copytree(source,root/'corpus')
    else:generate(root/'corpus', small=args.smoke)
    fingerprint, source = code_fingerprint()
    canonical = {str(path.relative_to(ROOT)): sha(path) for path in [*sorted((ROOT/'data').glob('*.csv')), ROOT/'data/calibration.json']}
    protocol = {'version': 'rebuild-full-fifo-v3-fixed600/synthetic-corpus-v1', 'smoke': args.smoke,
                'execution_fingerprint': fingerprint, 'source': source,
                'canonical_input_hashes': canonical, 'corpus_manifest_sha256': sha(root/'corpus/MANIFEST.json'),
                'corpus_reused_from':str(args.corpus_source) if getattr(args,'corpus_source',None) else None,
                'config': config, 'cases': [case['name'] for case in build_ladder(config)],
                'pilot_cases': ['base'] if args.smoke else ['base', 'rate_r0.5', 'tasks_t600'],
                'pilot_seeds': [1000] if args.smoke else [1000,1001,1002],
                'budget_milestones': [2000] if args.smoke else [100000,300000,1000000],
                'tuning_seeds': [1000,1001,1002], 'main_seeds': list(range(2000,2010)),
                'validation_workloads': list(range(60000,60003 if args.smoke else 60100)),
                'confirmation_workloads': list(range(90000,90500)),
                'bootstrap_replicates': 5000,
                'primary_metric': 'episode score; exact historical dynamics/reward, new observation and data',
                'practical_delta': .005,
                'selection': 'Smallest common pilot budget within0.005 of every larger budget mean for each algorithm/anchor; then highest mean validation across3anchors×3seeds; tie canonical candidate order; final checkpoints only',
                'candidate_grids': {
                    'PPO': [dict(gamma=g, learning_rate=lr, ent_coef=e) for g,lr,e in itertools.product([.9,.95,.99],[1e-4,3e-4],[0.,.01])],
                    'DQN': [dict(gamma=g, lr=lr, target_update=t) for g,lr,t in itertools.product([.9,.95,.99],[1e-4,5e-4],[500,2000])],
                    'DDQN3': [dict(gamma=g, lr=lr, target_update=t) for g,lr,t in itertools.product([.9,.95,.99],[1e-4,5e-4],[500,2000])]},
                'baseline_grid': {'m':[.5,1,1.5,2,3,4,6,8], 'lambda':[0,.125,.25,.5,1,2,4]},
                'families': {'main_selected_baseline':'Holm63 over21cases×3DRL; objectives shown separately, not pooled scores',
                             'original_heuristics':'Holm189 over21cases×3DRL×3original heuristics; supplemental to main',
                             'CI':'paired crossed bootstrap over training seed and workload,95%,unadjusted; t-test on seed means conditional on workload list'},
                'confirmation_guard': 'No final access until all required training and validation-only baseline/model selections are locked; no automatic reselection after final',
                'historical_test_status': 'development/retrospective; new generated QASM groups supply confirmation, not merely new workload seeds',
                'checkpoint_retention':'Lossless gzip1 state;2 generations while running/paused; latest full replay/optimizer/RNG generation retained after completed and reload-validated',
                'remaining_before_release': ['backend/layout calibration diagnostics', 'DDQN3 component and3agent feature ablations', 'expanded OOD/noisy estimates/speed', 'multi-family Aer accuracy pilot', 'final statistics/report after completed results'],
                'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    if legacy:
        protocol.update(
            version='rebuild-mqt-retrospective-v3/compact58-v1',
            primary_metric='episode score; unchanged FIFO/runtime/reward, compact58 observation, canonical MQT grouped splits',
            historical_test_status='Previously inspected historical held-out groups; retrospective development evaluation, not untouched confirmation',
            confirmation_guard='Main and auxiliary model/baseline choices must be locked before retrospective test. External official-MQT confirmation requires its own preregistered protocol.',
            required_auxiliary_gate=not args.smoke,
            required_external_gate=not args.smoke,
            state_design='Horizon and dispatcher age explicitly observed; 58 scored lower than55 at matched60k screening. Chosen for declared information scope, not demonstrated efficacy; horizon_age retraining ablation required.',
            budget_axis='Same absolute40k epsilon decay across budgets; steps20k may finish during exploration. Budget comparisons do not silently rescale exploration.',
            remaining_before_release=['external official-MQT protocol and withheld circuit bank', 'auxiliary training/locks/final/statistics', 'main results and report/render/package'])
    atomic_json(root/'PROTOCOL.json', protocol)
    (root/'PROTOCOL.sha256').write_text(sha(root/'PROTOCOL.json')+'\n')
    print(json.dumps({'root':str(root),'protocol_sha256':sha(root/'PROTOCOL.json'),'fingerprint':fingerprint,'smoke':args.smoke},indent=2))


def job_record(root, protocol, stage, case, algorithm, seed, candidate=0, hp=None, budget=None):
    case_cfg = next(item['cfg'] for item in build_ladder(protocol['config']) if item['name'] == case)
    config = copy.deepcopy(case_cfg)
    if protocol['smoke']:
        config['env']['n_tasks'] = 12
    config['train'].update(timesteps=budget or max(protocol['budget_milestones']), eval_every=1000 if protocol['smoke'] else 10000)
    if hp:
        config = deep_update(config, {'algos':{algorithm:hp}})
    identifier = f'{stage}/{case}/{algorithm}_c{candidate}_s{seed}'
    record = {'id':identifier,'stage':stage,'case':case,'algorithm':algorithm,'seed':seed,'candidate':candidate,
              'config':config,'protocol_sha256':sha(root/'PROTOCOL.json'),'corpus_manifest_sha256':protocol['corpus_manifest_sha256']}
    record['identity'] = hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
    path = root/'jobs'/identifier/'JOB.json'
    write_once(path, record)
    return path, record


def choose_budget(root, protocol):
    curves = []
    for case in protocol['pilot_cases']:
        for seed in protocol['pilot_seeds']:
            for algorithm in protocol['config']['algos']:
                path, job = job_record(root,protocol,'pilot',case,algorithm,seed)
                curve_path = path.parent/'curve.csv'
                if not curve_path.exists():
                    raise RuntimeError('Finish all pilot budgets before choosing tuning budget')
                frame = pd.read_csv(curve_path)
                for budget in protocol['budget_milestones']:
                    row = frame[frame.steps==budget]
                    if len(row)!=1:
                        raise RuntimeError('Pilot milestone missing; continue to1M before selecting')
                    curves.append({'algorithm':algorithm,'case':case,'seed':seed,'budget':budget,'score':float(row.iloc[0].val_score)})
    grouped=pd.DataFrame(curves).groupby(['algorithm','case','budget']).score.mean()
    for budget in protocol['budget_milestones']:
        if all(max(grouped.loc[algorithm,case,b] for b in protocol['budget_milestones'] if b>=budget)-grouped.loc[algorithm,case,budget]<=protocol['practical_delta'] for algorithm in protocol['config']['algos'] for case in protocol['pilot_cases']):
            write_once(root/'BUDGET_SELECTION.json',{'steps':budget,'rule':protocol['selection'],'validation_only':True,'pilot_rows':curves,'protocol_sha256':sha(root/'PROTOCOL.json')})
            return budget
    raise AssertionError('No budget')


def plan(root, protocol, stage):
    tasks=[]
    if stage=='pilot':
        for case in protocol['pilot_cases']:
            for seed in protocol['pilot_seeds']:
                for algorithm in protocol['config']['algos']:
                    tasks.append(job_record(root,protocol,stage,case,algorithm,seed))
    elif stage=='tune':
        budget=choose_budget(root,protocol)
        for algorithm,grid in protocol['candidate_grids'].items():
            for candidate,hp in enumerate(grid):
                for case in protocol['pilot_cases']:
                    for seed in protocol['tuning_seeds']:
                        tasks.append(job_record(root,protocol,stage,case,algorithm,seed,candidate,hp,budget))
    elif stage=='main':
        selection=json.loads((root/'MODEL_SELECTION.json').read_text())
        if selection['protocol_sha256']!=sha(root/'PROTOCOL.json'):
            raise RuntimeError('Selection protocol mismatch')
        for case in protocol['cases']:
            case_cfg=next(item['cfg'] for item in build_ladder(protocol['config']) if item['name']==case)
            budget=case_cfg['train']['timesteps'] if case.startswith('steps_') else selection['budget']
            for seed in protocol['main_seeds']:
                for algorithm,hp in selection['selected'].items():
                    tasks.append(job_record(root,protocol,stage,case,algorithm,seed,hp=hp,budget=budget))
    return tasks


def select(root, protocol):
    if protocol['smoke']:
        raise RuntimeError('Smoke outputs can never select the real study')
    budget=choose_budget(root,protocol)
    tasks=plan(root,protocol,'tune');scores={};selected={}
    for path,job in tasks:
        status=json.loads((path.parent/'STATUS.json').read_text())
        if status['status']!='completed':
            raise RuntimeError('All tuning candidates/seeds/anchors required')
        scores.setdefault(job['algorithm'],{}).setdefault(job['candidate'],[]).append(status['val_score'])
    means={}
    for algorithm,grid in protocol['candidate_grids'].items():
        values=[float(np.mean(scores[algorithm][candidate])) for candidate in range(len(grid))]
        assert all(len(scores[algorithm][candidate])==9 for candidate in range(len(grid)))
        candidate=int(np.argmax(values));selected[algorithm]=grid[candidate];means[algorithm]=values
    write_once(root/'MODEL_SELECTION.json',{'selected':selected,'means':means,'budget':budget,'validation_only':True,'protocol_sha256':sha(root/'PROTOCOL.json')})


def evaluate(trainer, protocol, corpus, split='val', authorize=False):
    from rebuild.factory import simulator as PlacementSim
    from experiments.evaluate import run_episode
    sim=PlacementSim(trainer.config['env'],split,corpus,authorize)
    seeds=protocol['validation_workloads'] if split=='val' else protocol['confirmation_workloads']
    rows=[]
    for seed in seeds:
        indices,arrival=sim.make_workload(seed)
        digest=hashlib.sha256(indices.tobytes()+arrival.tobytes()).hexdigest()
        metrics=run_episode(sim,(indices,arrival),act_fn=trainer.predict)
        rows.append({'workload_seed':seed,'workload_sha256':digest,**metrics})
    return rows


def worker(args):
    from rebuild.training import Trainer
    root,protocol=checked(args.root)
    job=json.loads(Path(args.job).read_text());directory=Path(args.job).parent
    if job['protocol_sha256']!=sha(root/'PROTOCOL.json'):
        raise RuntimeError('Job/protocol mismatch')
    lock=(directory/'WORKER.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (directory/'STATUS.json').exists():
        previous=json.loads((directory/'STATUS.json').read_text())
    else:previous={}
    attempt=int(previous.get('attempts',0))+1
    if previous.get('failures',0)>=3:
        raise RuntimeError('Three failed attempts: diagnose rather than retry indefinitely')
    target=min(args.target or job['config']['train']['timesteps'],job['config']['train']['timesteps'])
    meta={'status':'running','pid':os.getpid(),'attempts':attempt,'failures':previous.get('failures',0),'identity':job['identity'],'requested_target':target,'maximum_steps':job['config']['train']['timesteps']}
    atomic_json(directory/'STATUS.json',meta)
    start=time.perf_counter();cpu_start=time.process_time();trainer=None
    try:
        trainer=Trainer(job['config'],job['algorithm'],job['seed'],root/'corpus',job['identity'])
        if (directory/'checkpoints/LATEST.json').exists():trainer.restore(directory/'checkpoints')
        every=job['config']['train']['eval_every']
        while trainer.step<target and not STOP.is_set():
            next_step=min(target,((trainer.step//every)+1)*every)
            trainer.advance(next_step,STOP.is_set)
            if STOP.is_set():
                trainer.snapshot(directory/'checkpoints');break
            rows=evaluate(trainer,protocol,root/'corpus')
            score=float(np.mean([row['score'] for row in rows]));assert np.isfinite(score)
            trainer.curve=[row for row in trainer.curve if row['steps']!=trainer.step]
            trainer.curve.append({'steps':trainer.step,'val_score':score,'train_score_recent':float(np.mean(trainer.train_scores)) if trainer.train_scores else None,
                                  'train_episodes_recent':len(trainer.train_scores),'wall_seconds_this_attempt':time.perf_counter()-start})
            pointer=trainer.snapshot(directory/'checkpoints')
            validation_dir=directory/'validation';validation_dir.mkdir(exist_ok=True)
            validation_file=validation_dir/f'steps_{trainer.step:09d}.csv'
            temporary_validation=validation_file.with_suffix('.csv.tmp')
            pd.DataFrame(rows).to_csv(temporary_validation,index=False,lineterminator='\n');os.replace(temporary_validation,validation_file)
            if job['stage']=='pilot' and trainer.step in protocol['budget_milestones']:
                import shutil
                milestone=directory/'milestones'/str(trainer.step);milestone.mkdir(parents=True,exist_ok=True)
                model_name='model.zip' if job['algorithm']=='PPO' else 'model.pt'
                origin=directory/'checkpoints'/pointer['directory']/model_name
                shutil.copy2(origin,milestone/model_name)
                atomic_json(milestone/'MANIFEST.json',{'steps':trainer.step,'model_sha256':sha(milestone/model_name),'validation_csv':str(validation_file.relative_to(directory)),'validation_sha256':sha(validation_file),'identity':job['identity'],'scope':'inference weights plus raw validation; full resume state remains in latest generations'})
            meta.update(steps=trainer.step,val_score=score,last_checkpoint=pointer,wall_seconds_current_attempt=time.perf_counter()-start)
            atomic_json(directory/'STATUS.json',meta)
            temporary=directory/'curve.csv.tmp';pd.DataFrame(trainer.curve).to_csv(temporary,index=False,lineterminator='\n');os.replace(temporary,directory/'curve.csv')
            print(job['id'],trainer.step,score,flush=True)
        meta.update(steps=trainer.step,wall_seconds=previous.get('wall_seconds',0)+time.perf_counter()-start,
                    cpu_seconds=previous.get('cpu_seconds',0)+time.process_time()-cpu_start,rss_bytes=psutil.Process().memory_info().rss)
        if STOP.is_set():meta['status']='paused_signal'
        else:
            # Actually reload full state and repeat validation; do not equate hash with inference.
            original=float(trainer.curve[-1]['val_score'])
            pointer=trainer.restore(directory/'checkpoints')
            repeated=evaluate(trainer,protocol,root/'corpus')
            discrepancy=abs(float(np.mean([row['score'] for row in repeated]))-original)
            assert discrepancy<1e-10,discrepancy
            meta.update(status='completed' if trainer.step>=meta['maximum_steps'] else 'paused_budget',val_score=original,reload_validation_error=discrepancy,checkpoint=pointer)
        if meta['status']=='completed':
            import shutil
            current=json.loads((directory/'checkpoints/LATEST.json').read_text())['directory']
            for old in (directory/'checkpoints').glob('checkpoint_*'):
                if old.is_dir() and old.name!=current:shutil.rmtree(old)
        import resource
        meta.update(wall_seconds=previous.get('wall_seconds',0)+time.perf_counter()-start, cpu_seconds=previous.get('cpu_seconds',0)+time.process_time()-cpu_start, peak_rss_bytes=max(previous.get('peak_rss_bytes',0),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024), measurement_scope='worker constructor/train/validation/snapshot/reload; queue scheduling and launch excluded')
        atomic_json(directory/'STATUS.json',meta)
    except Exception as error:
        meta.update(status='failed',failures=meta['failures']+1,error=repr(error),traceback=traceback.format_exc(),steps=trainer.step if trainer else 0)
        atomic_json(directory/'STATUS.json',meta)
        raise
    finally:
        lock.close()


def run(args):
    root,protocol=checked(args.root)
    if (root/'FINAL_LOCK.json').exists():raise RuntimeError('Final inputs already locked; training cannot resume/reselect in this version')
    root_lock=(root/'PIPELINE.lock').open('a');fcntl.flock(root_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic_json(root/'PID.json',{'pid':os.getpid(),'created':psutil.Process().create_time(),'command':sys.argv})
    if not 1<=args.jobs<=2:
        raise ValueError('Measured pilot first: at most2 workers,1torch/BLAS thread each')
    tasks=plan(root,protocol,args.stage)
    if args.limit:tasks=tasks[:args.limit]
    target=args.target or max(protocol['budget_milestones'])
    if args.stage=='pilot' and target not in protocol['budget_milestones']:
        raise ValueError('Pilot target must be a preregistered milestone')
    # Conservative2-generation replay bound per active worker, not an all-study disk estimate.
    free=__import__('shutil').disk_usage(root).free
    if free<5*1024**3:
        raise RuntimeError('Need at least5GiB free; stop before producing partial snapshots')
    def one(task):
        path,job=task
        status_path=path.parent/'STATUS.json'
        if status_path.exists():
            status=json.loads(status_path.read_text())
            if status.get('steps',0)>=min(target,job['config']['train']['timesteps']) and status.get('status') in ['completed','paused_budget']:return 'skip'
        if STOP.is_set():return 'pending'
        command=[sys.executable,str(Path(__file__).resolve()),'_worker','--root',str(root),'--job',str(path),'--target',str(target)]
        with (path.parent/'worker.log').open('a') as log:
            process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            CHILDREN[job['id']]=process
            code=process.wait();CHILDREN.pop(job['id'],None)
        if code and not STOP.is_set():raise RuntimeError(f'Worker failed: {job["id"]}; see worker.log')
        return 'paused' if STOP.is_set() else 'done'
    failures=[]
    with ThreadPoolExecutor(args.jobs) as executor:
        futures={executor.submit(one,task):task[1]['id'] for task in tasks}
        for future in as_completed(futures):
            try:print(futures[future],future.result(),flush=True)
            except Exception as error:
                failures.append(str(error));STOP.set()
                stopped(None,None)
    atomic_json(root/f'{args.stage}_INVOCATION.json',{'target':target,'tasks_in_invocation':len(tasks),'failures':failures,'stopped':STOP.is_set(),'pid':os.getpid()})
    if failures:raise RuntimeError(';'.join(failures))


def status(root):
    root=Path(root);rows=[]
    for path in sorted((root/'jobs').rglob('JOB.json')):
        job=json.loads(path.read_text());sp=path.parent/'STATUS.json';record=json.loads(sp.read_text()) if sp.exists() else {'status':'pending','steps':0}
        rows.append({'id':job['id'],'status':record['status'],'steps':record.get('steps',0),'target':job['config']['train']['timesteps']})
    print(json.dumps({'root':str(root),'counts':dict(pd.Series([row['status'] for row in rows],dtype=str).value_counts()),'reached_100k':sum(row['steps']>=100000 for row in rows),'jobs':rows},indent=2,default=int))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    prepare_parser=sub.add_parser('prepare');prepare_parser.add_argument('--root',required=True);prepare_parser.add_argument('--smoke',action='store_true');prepare_parser.add_argument('--corpus-source');prepare_parser.add_argument('--corpus-kind',choices=['synthetic','legacy-mqt'],default='synthetic')
    run_parser=sub.add_parser('run');run_parser.add_argument('--root',required=True);run_parser.add_argument('--stage',choices=['pilot','tune','main'],required=True);run_parser.add_argument('--jobs',type=int,default=2);run_parser.add_argument('--target',type=int);run_parser.add_argument('--limit',type=int)
    for name in ['status','select','lock','confirm','summarize']:
        child=sub.add_parser(name);child.add_argument('--root',required=True)
        if name=='summarize':child.add_argument('--out',required=True)
    internal=sub.add_parser('_worker');internal.add_argument('--root',required=True);internal.add_argument('--job',required=True);internal.add_argument('--target',type=int)
    args=parser.parse_args();install_signals()
    if args.command=='prepare':prepare(args)
    elif args.command=='run':run(args)
    elif args.command=='_worker':worker(args)
    elif args.command=='status':status(args.root)
    elif args.command=='select':
        root,protocol=checked(args.root)
        if (root/'FINAL_LOCK.json').exists():raise RuntimeError('No reselection after final lock')
        select(root,protocol)
    elif args.command in ['lock','confirm','summarize']:
        from rebuild.final import baseline_lock, infer, summarize
        root,protocol=checked(args.root)
        if protocol['smoke']:raise RuntimeError('Smoke cannot open confirmation')
        pipeline_lock=(root/'PIPELINE.lock').open('a');fcntl.flock(pipeline_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command=='lock':baseline_lock(root,protocol,plan(root,protocol,'main'),STOP.is_set)
        elif args.command=='confirm':infer(root,protocol,STOP.is_set)
        else:summarize(root,protocol,args.out)


if __name__=='__main__':main()
