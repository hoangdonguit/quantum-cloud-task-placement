"""Versioned campaign utilities; historical source and results remain read-only."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import hashlib,json,time
import numpy as np
from rebuild.io import atomic_json,sha
PARENT=ROOT/'results/rebuild_20261123_mqt_v3'
EXPANDED=ROOT/'results/extensions_20261202_expanded_v2'
CELLS=[{'algorithm':'PPO','scenario':s} for s in ['fifo','sjf','downtime']]+[{'algorithm':a,'scenario':'fifo'} for a in ['categorical','global_bids','local_bids']]
CASES=[{'name':'rate02_tasks60','arrival_rate':.2,'n_tasks':60},{'name':'rate05_tasks60','arrival_rate':.5,'n_tasks':60},{'name':'rate05_tasks600','arrival_rate':.5,'n_tasks':600}]
MILESTONES=[49152,250112,1000064]

def read(path):return json.loads(Path(path).read_text())
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def source_files():return sorted([p for p in (ROOT/'scripts/extension_v3').glob('*.py')]+[ROOT/n for n in ['extensions/online.py','extensions/event_queue.py','extensions/gym_env.py','extensions/cooperative.py','extensions/checkpoint.py','extensions/heuristics.py']])
def verify(root):
 p=read(root/'PROTOCOL.json');lock=read(root/'PROTOCOL_LOCK.json')
 if sha(root/'PROTOCOL.json')!=lock['protocol_sha256']:raise ValueError('Campaign protocol changed')
 for name,h in lock['sources'].items():
  if sha(ROOT/name)!=h:raise ValueError('Campaign source changed: '+name)
 for name,h in lock.get('banks',{}).items():
  if sha(root/name)!=h:raise ValueError('Sealed training/validation bank changed: '+name)
 return p

def write_csv(path,frame):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp');frame.to_csv(temp,index=False,lineterminator='\n',float_format='%.17g');temp.replace(path)

def caseconfig(case):
 cfg=read(PARENT/'PROTOCOL.json')['config']['env'].copy();cfg.update({k:case[k] for k in ['n_tasks','arrival_rate']});return cfg

def make_bank(root,case,split,seeds):
 """Construct input arrays only, matching historical make_workload (no placement)."""
 folder=root/'banks'/case['name'];folder.mkdir(parents=True,exist_ok=True);path=folder/f'{split}.npz'
 if path.exists():
  m=read(path.with_suffix('.json'))
  if sha(path)!=m['sha256'] or seeds!=m['seeds']:raise ValueError('Bank changed')
  return path
 cfg=caseconfig(case);cal=read(ROOT/'data/calibration.json')['nodes'];nodes=[cal[n] for n in cfg['node_names']];models=['ibmq7','ibmq16','ibmq27','ibmq127'];mi=[models.index(n['model']) for n in nodes];pool=np.load(PARENT/f'corpus/{split}.npz');qubits=np.array([n['qubits'] for n in nodes]);feasible=(pool['depth'][:,mi]>=0)&(pool['width'][:,None]<=qubits);allowed=np.flatnonzero(feasible.any(1)&(pool['width']<=cfg['max_width']));runtime=np.where(feasible,pool['depth'][:,mi]*cfg['shots']/np.array([n['d1cps'] for n in nodes]),1.)
 lf=sum(pool[field][:,mi]*np.log1p(-np.array([n[error] for n in nodes])) for field,error in [('cx','e_2q'),('g1','e_1q'),('meas','e_ro')]);lf=np.where(feasible,lf,-np.inf);frel=np.where(feasible,np.exp(lf-np.max(lf,axis=1,keepdims=True)),0.);F=np.where(feasible,np.exp(lf),0.);ix=[];arr=[];fingerprints=[]
 for seed in seeds:
  rng=np.random.default_rng(np.random.SeedSequence([seed,{'train':0,'val':1,'confirmation':2}[split]]));idx=rng.choice(allowed,cfg['n_tasks'],replace=True);arrival=np.cumsum(rng.exponential(1/cfg['arrival_rate'],cfg['n_tasks']));ix.append(idx);arr.append(arrival);fingerprints.append(hashlib.sha256(idx.tobytes()+arrival.tobytes()).hexdigest())
 ix=np.array(ix);temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,indices=ix,arrival=np.array(arr),duration=runtime[ix],quality=frel[ix],absolute_F=F[ix],feasible=feasible[ix],workload_seed=np.array(seeds));temp.replace(path)
 atomic_json(path.with_suffix('.json'),{'seeds':seeds,'config':cfg,'sha256':sha(path),'fingerprints':fingerprints,'input_only':True});return path

def bank_arrays(path):
 with np.load(path) as archive:return {k:archive[k] for k in archive.files}

def episode_from_arrays(z,k):
 from extensions.online import Request
 return [Request(i,float(z['arrival'][k,i]),tuple(float(v) for v in z['duration'][k,i]),tuple(float(v) for v in z['quality'][k,i]),tuple(bool(v) for v in z['feasible'][k,i])) for i in range(z['arrival'].shape[1])]

def episodes(path,indices=None):
 z=bank_arrays(path);use=range(len(z['arrival'])) if indices is None else indices
 return [episode_from_arrays(z,k) for k in use]

def env(bank,scenario):
 from extensions.gym_env import EventPlacementEnv
 downtime={j:[(0.,10.)] for j in range(5)} if scenario=='downtime' else {}
 if scenario=='downtime':downtime[0].append((100.,130.))
 return EventPlacementEnv(bank,5,'sjf' if scenario=='sjf' else 'fifo',downtime,1.,120.)

def stopped(root):return (root/'STOP').exists()
def record(root,kind,**fields):atomic_json(root/'CURRENT.json',{'phase':kind,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**fields})
