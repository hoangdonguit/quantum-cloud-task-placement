"""Event-study jobs, exact-boundary checkpoints and versioned inference modes."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
import argparse,fcntl,hashlib,json,math,signal,sys,time,random,shutil,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,pandas as pd,torch
from torch.distributions import Bernoulli,Categorical
from sb3_contrib import MaskablePPO
from scripts.extension_v3.common import *
from extensions.cooperative import CooperativeTrainer
from extensions.checkpoint import save_boundary,restore_boundary
from extensions.heuristics import choose,candidates
SIGNAL_STOP=False

def signal_stop(*_):
 global SIGNAL_STOP;SIGNAL_STOP=True

def act(model,algorithm,observation,mask,bids='bernoulli',arbiter='uniform'):
 if algorithm=='heuristic':return choose(model.sim,observation),False
 if algorithm=='PPO':
  a,_=model.predict(observation,action_masks=np.array(mask),deterministic=bids=='threshold');return int(a),False
 with torch.no_grad():
  x=torch.as_tensor(observation,dtype=torch.float32);allowed=torch.as_tensor(mask[:model.nodes],dtype=torch.bool)
  if not allowed.any():return model.nodes,False
  logits=model.actor(model.local_inputs(observation)).flatten() if algorithm=='local_bids' else model.actor(x)
  if algorithm=='categorical':return int(logits.masked_fill(~allowed,-torch.inf).argmax() if bids=='threshold' else Categorical(logits=logits.masked_fill(~allowed,-torch.inf)).sample()),False
  offer=(logits>=0) if bids=='threshold' else Bernoulli(logits=logits).sample().bool();offered=offer&allowed;fallback=not bool(offered.any());available=torch.nonzero(allowed if fallback else offered).flatten();a=available[0] if arbiter=='first' else available[torch.randint(len(available),())];return int(a),fallback

def metrics(e,fallbacks,waits,absolute=None):
 m=e.sim.metrics();completed=e.sim.completed;T=np.array([c.flow for c in completed]);m.update(p95_T=float(np.percentile(T,95)),p99_T=float(np.percentile(T,99)),mean_frel=float(np.mean([c.quality for c in completed])),fallbacks=fallbacks,WAIT=waits)
 m['mean_F']=float(np.mean([absolute[c.identity,c.node] for c in completed])) if absolute is not None else np.nan
 return m

def rollout(model,algorithm,episode,scenario,seed,bids='bernoulli',arbiter='uniform',absolute=None,policy=None):
 e=env([episode],scenario);obs,_=e.reset(seed=0);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);fallbacks=waits=0;begin=time.perf_counter()
 while not e.sim.done:
  if algorithm=='heuristic':action=choose(e.sim,policy);fallback=False
  else:action,fallback=act(model,algorithm,obs,e.action_masks(),bids,arbiter)
  fallbacks+=fallback;waits+=action==5;obs,_,done,_,_=e.step(action)
 result=metrics(e,fallbacks,waits,absolute);result['inference_wall_seconds']=time.perf_counter()-begin;return result

def load_model(directory,algorithm,training_bank,scenario):
 pointer=read(directory/'LATEST.json');generation=directory/pointer['directory']
 if sha(generation/'MANIFEST.json')!=pointer['manifest_sha256']:raise ValueError('Checkpoint manifest mismatch')
 manifest=read(generation/'MANIFEST.json')
 for name,h in manifest['files'].items():
  if sha(generation/name)!=h:raise ValueError('Checkpoint byte mismatch')
 e=env(training_bank,scenario)
 if algorithm=='PPO':model=restore_boundary(e,generation)
 else:model=CooperativeTrainer(e,algorithm,1);model.restore(generation)
 expected=e.observation_space.shape[0]
 if algorithm=='PPO':assert model.observation_space.shape==(expected,) and model.action_space.n==6
 else:assert model.mode==algorithm and model.steps>=0 and model.optimizer.state_dict()['state']
 return model,generation

def checkpoint(model,e,algorithm,directory,root,steps,optimizer_steps):
 generation=directory/f'checkpoint_{steps:09d}_{time.time_ns()}'
 if algorithm=='PPO':save_boundary(model,e,generation)
 else:model.save(generation)
 atomic_json(generation/'CAMPAIGN_STATE.json',{'steps':steps,'optimizer_steps':optimizer_steps,'protocol_sha256':sha(root/'PROTOCOL.json') if (root/'PROTOCOL.json').exists() else 'engineering-probe'})
 pointer={'directory':generation.name,'manifest_sha256':sha(generation/'MANIFEST.json'),'campaign_state_sha256':sha(generation/'CAMPAIGN_STATE.json')};atomic_json(directory/'LATEST.json',pointer);return generation

def validation(root,case,model,algorithm,scenario,seed,step,count=20,repeats=3):
 bank=episodes(root/'banks'/case/'val.npz',range(count));rows=[]
 for i,ep in enumerate(bank):
  for repeat in range(repeats):
   rngseed=int(digest(['validation-v3',seed,i,repeat])[:8],16);rows.append({'workload_index':i,'repeat':repeat,**rollout(model,algorithm,ep,scenario,rngseed)})
 frame=pd.DataFrame(rows);return frame,frame.score.mean()

def train(args):
 torch.set_num_threads(1);job=read(args.job);root=args.root;directory=Path(args.job).parent;directory.mkdir(parents=True,exist_ok=True);case=job['case'];algorithm=job['algorithm'];scenario=job['scenario'];seed=job['seed'];start=time.perf_counter()
 if not args.probe:verify(root)
 lock=(directory/'WORKER.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 bank=episodes(root/'banks'/case/'train.npz');e=env(bank,scenario);previous=read(directory/'STATUS.json') if (directory/'STATUS.json').exists() else {};optcount=[0]
 if (directory/'LATEST.json').exists():
  model,generation=load_model(directory,algorithm,bank,scenario);e=model.env if algorithm!='PPO' else model.get_env().envs[0].env
  state=read(generation/'CAMPAIGN_STATE.json');optcount[0]=state['optimizer_steps']
 else:
  if algorithm=='PPO':model=MaskablePPO('MlpPolicy',e,seed=seed,device='cpu',policy_kwargs={'net_arch':[64,64]},n_steps=128,batch_size=64,n_epochs=4,learning_rate=.0003,gamma=1.,clip_range=.2,ent_coef=.01)
  else:model=CooperativeTrainer(e,algorithm,seed)
 if algorithm=='PPO':
  original=model.policy.optimizer.step
  def counted(*a,**kw):result=original(*a,**kw);optcount[0]+=1;return result
  model.policy.optimizer.step=counted
 steps=lambda:int(model.num_timesteps) if algorithm=='PPO' else int(model.steps)
 parameter_count=sum(p.numel() for p in (model.policy.parameters() if algorithm=='PPO' else list(model.actor.parameters())+list(model.critic.parameters())))
 target=args.target;previous_step=steps();lastsave=steps();stop=lambda:SIGNAL_STOP or stopped(root)
 try:
  while steps()<target and not stop():
   chunk=min(4096,target-steps());
   if algorithm=='PPO':model.learn(chunk,reset_num_timesteps=steps()==0)
   else:model.advance(steps()+chunk);optcount[0]=model.updates
   totalwall=previous.get('worker_wall_seconds',0)+time.perf_counter()-start
   atomic_json(directory/'STATUS.json',{'status':'training','steps':steps(),'target':target,'optimizer_steps':optcount[0],'parameters':parameter_count,'worker_wall_seconds':totalwall,'pid':os.getpid(),'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
   if steps()-lastsave>=16384 or steps()==target or stop():
    generation=checkpoint(model,e,algorithm,directory,root,steps(),optcount[0]);lastsave=steps()
    # Only new v3 intermediates are pruned. All declared milestones remain.
    removable=[p for p in directory.glob('checkpoint_*') if p.is_dir() and p!=generation and int(p.name.split('_')[1]) not in MILESTONES]
    for old in sorted(removable)[:-1]:shutil.rmtree(old)
  if steps()>lastsave:generation=checkpoint(model,e,algorithm,directory,root,steps(),optcount[0])
  elif (directory/'LATEST.json').exists():generation=directory/read(directory/'LATEST.json')['directory']
  if not args.probe and steps()==target:
   # Preserve training RNG across validation so curve sampling does not alter learning.
   tr=torch.get_rng_state();nr=np.random.get_state();rr=random.getstate();frame,score=validation(root,case,model,algorithm,scenario,seed,target);torch.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr)
   write_csv(directory/f'validation_{target}.csv',frame);atomic_json(directory/f'MILESTONE_{target}.json',{'generation':generation.name,'score':float(score),'model_manifest_sha256':sha(generation/'MANIFEST.json'),'validation_sha256':sha(directory/f'validation_{target}.csv'),'optimizer_steps':optcount[0]})
  atomic_json(directory/'STATUS.json',{'status':'completed_target' if steps()==target else 'paused','steps':steps(),'target':target,'optimizer_steps':optcount[0],'parameters':parameter_count,'worker_wall_seconds':previous.get('worker_wall_seconds',0)+time.perf_counter()-start,'training_seconds_this_attempt':time.perf_counter()-start,'steps_gained_this_attempt':steps()-previous_step,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
 except BaseException as error:
  atomic_json(directory/'ERROR.json',{'error':repr(error),'steps':steps()});raise

def evaluate(args):
 torch.set_num_threads(1);root=args.root;job=read(args.job);directory=Path(args.job).parent;output=directory/'raw.csv';start=time.perf_counter()
 if not args.probe:
  p=verify(root);seal=read(root/job['evaluation_lock']);assert sha(root/job['evaluation_protocol'])==seal['evaluation_protocol_sha256'];assert seal['locked_before_scoring']
  if job['cohort'] in ['short','long']:
   inputs=read(root/(job['cohort']+'_INPUTS_LOCK.json'));assert inputs['evaluation_lock_sha256']==sha(root/job['evaluation_lock']);assert sha(root/job['bank'])==inputs['banks'][job['case']]
 bankpath=root/job['bank'];z=bank_arrays(bankpath);saved=pd.read_csv(output).to_dict('records') if output.exists() else [];keys={(int(r['workload_index']),int(r['repeat'])) for r in saved};model=None
 if job['algorithm']!='heuristic':
  if not args.probe:
   locked=read(root/job['evaluation_protocol']);binding=next(m for m in locked['models'] if m['directory']==job['model_directory']);assert sha(Path(job['model_directory'])/'LATEST.json')==binding['pointer_sha256']
  training_bank=episodes(Path(job['training_bank']));model,generation=load_model(Path(job['model_directory']),job['algorithm'],training_bank,job['training_scenario'])
  if job.get('model_generation') and generation.name!=Path(job['model_generation']).name:
   # A selected milestone may differ from latest; selection is frozen explicitly.
   raise ValueError('Selected generation must be supplied via sealed alias directory')
 for k in range(len(z['arrival'])):
  if SIGNAL_STOP or stopped(root):break
  episode=episode_from_arrays(z,k)
  for repeat in range(job['repeats']):
   if (k,repeat) in keys:continue
   rngseed=int(digest(['evaluation-v3',job.get('seed',-1),int(z['workload_seed'][k]),repeat])[:8],16)
   row={'workload_index':k,'workload_seed':int(z['workload_seed'][k]),'repeat':repeat,'training_seed':job.get('seed',-1),'workload_sha256':hashlib.sha256(z['indices'][k].tobytes()+z['arrival'][k].tobytes()).hexdigest(),'inference_seed':rngseed,**rollout(model,job['algorithm'],episode,job['scenario'],rngseed,job.get('bids','bernoulli'),job.get('arbiter','uniform'),z['absolute_F'][k],job.get('policy'))};saved.append(row)
  write_csv(output,pd.DataFrame(saved));atomic_json(directory/'STATUS.json',{'status':'evaluating','rows':len(saved),'workloads':k+1,'expected_workloads':len(z['arrival']),'elapsed_this_attempt':time.perf_counter()-start})
 expected=len(z['arrival'])*job['repeats'];status='completed' if len(saved)==expected else 'paused';atomic_json(directory/'STATUS.json',{'status':status,'rows':len(saved),'expected_rows':expected,'elapsed_this_attempt':time.perf_counter()-start,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
 if status=='completed':atomic_json(directory/'COMPLETE.json',{'rows':len(saved),'raw_sha256':sha(output),'job_sha256':sha(Path(args.job))})

def baseline(args):
 root=args.root;case=read(args.job)['case'];folder=root/'baseline_validation'/case;folder.mkdir(parents=True,exist_ok=True)
 if (folder/'SELECTION.json').exists():
  assert read(folder/'SELECTION.json')['raw_sha256']==sha(folder/'raw.csv');return
 bank=episodes(root/'banks'/case/'val.npz');rows=[];selections={}
 for scenario in ['fifo','sjf','downtime']:
  scores=[]
  for ci,candidate in enumerate(candidates()):
   values=[]
   for i,ep in enumerate(bank):
    r=rollout(None,'heuristic',ep,scenario,0,policy=candidate);rows.append({'scenario':scenario,'candidate':ci,'workload_index':i,**r});values.append(r['score'])
   scores.append(float(np.mean(values)))
  selected=max(range(len(scores)),key=lambda i:(scores[i],-i));selections[scenario]={'policy':candidates()[selected],'index':selected,'validation_score':scores[selected]}
 write_csv(folder/'raw.csv',pd.DataFrame(rows));atomic_json(folder/'SELECTION.json',{'selected':selections,'raw_sha256':sha(folder/'raw.csv'),'split':'validation'})

def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['train','evaluate','baseline']);p.add_argument('--root',type=Path,required=True);p.add_argument('--job',type=Path,required=True);p.add_argument('--target',type=int,default=4096);p.add_argument('--probe',action='store_true');args=p.parse_args();signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGINT,signal_stop);os.nice(5);globals()[args.command](args)
if __name__=='__main__':main()
