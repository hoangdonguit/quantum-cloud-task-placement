"""Three-backend local noisy-circuit panel, <=7 full ISA qubits.

Logical circuit identity is deduplicated before scoring; backend/ISA duplicates
are recorded as aliases. No hardware timing claims, proxy fitting or reward edit.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,hashlib,json,itertools,math,resource,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,pandas as pd
from scripts.extension_v3.common import atomic_json,sha,read,digest,write_csv

def circuit(family,n,level,seed):
 from qiskit import QuantumCircuit,transpile
 from qiskit.circuit.library import StatePreparation
 rng=np.random.default_rng(seed);q=QuantumCircuit(n)
 if family=='ghz_phase':
  q.h(0);q.rz(float(rng.uniform(-np.pi,np.pi)),0)
  for i in range(1,n):q.cx(i-1 if level==0 else 0,i)
 elif family=='qft':
  for i in range(n):
   if rng.integers(2):q.x(i)
  for i in reversed(range(n)):
   q.h(i)
   for j in reversed(range(i)):
    if level==0 or i-j<n-1:q.cp(np.pi/2**(i-j),i,j)
 elif family=='qaoa':
  q.h(range(n));edges=[(i,(i+1)%n) for i in range(n)]
  for layer in range([1,3][level]):
   gamma,beta=rng.uniform(.1,2.,size=2)
   for a,b in edges:q.cx(a,b);q.rz(float(2*gamma),b);q.cx(a,b)
   for i in range(n):q.rx(float(2*beta),i)
 elif family=='graphstate':
  q.h(range(n));edges={(i,i+1) for i in range(n-1)}
  if level:
   edges|={(i,j) for i in range(n) for j in range(i+2,n) if rng.random()<.8}
  for i,j in sorted(edges):q.cz(i,j)
 elif family=='bv':
  q.h(range(n));bits=[int(rng.integers(n))] if level==0 else list(range(n))
  for i in bits:q.z(i)
  q.h(range(n))
 elif family=='wstate_phase':
  amplitudes=np.zeros(2**n,dtype=complex)
  for i,phase in enumerate(rng.uniform(-np.pi,np.pi,size=n)):amplitudes[1<<i]=np.exp(1j*phase)/np.sqrt(n)
  q.append(StatePreparation(amplitudes),range(n))
 else:raise ValueError(family)
 q=transpile(q,basis_gates=['u','cx'],optimization_level=0,seed_transpiler=seed,num_processes=1);q.measure_all();return q

def prepare(root,probe=False):
 from qiskit import qasm2,transpile
 from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
 from importlib.metadata import version
 folder=root/'aer';folder.mkdir(parents=True,exist_ok=True)
 if (folder/'PLAN.json').exists():return read(folder/'PLAN.json')
 provider={b.name:b for b in FakeProviderForBackendV2().backends()};backends={name:provider['fake_'+name] for name in ['perth','lagos','nairobi']};families=['ghz_phase','qft','qaoa','graphstate','bv','wstate_phase'];seeds=[7900,7901,7902,7903];jobs=[];logical_seen={};physical_seen={};aliases=[]
 for name,b in backends.items():
  assert b.num_qubits==7;atomic_json(folder/(name+'_properties.json'),json.loads(json.dumps(b.properties().to_dict(),default=str)))
 specs=[('qaoa',7,1,7900),('wstate_phase',7,0,7900),('ghz_phase',3,0,7900)] if probe else itertools.product(families,[3,5,7],[0,1],seeds)
 for family,n,level,seed in specs:
  if family=='wstate_phase' and level:continue
  logical=circuit(family,n,level,seed);logical_qasm=qasm2.dumps(logical);logical_hash=hashlib.sha256(logical_qasm.encode()).hexdigest()
  if logical_hash in logical_seen:
   aliases.append({'family':family,'width':n,'level':level,'seed':seed,'logical_duplicate_of':logical_seen[logical_hash]});continue
  logical_seen[logical_hash]={'family':family,'width':n,'level':level,'seed':seed};split='validation' if seed==7900 else 'confirmation';(folder/(logical_hash+'.logical.qasm')).write_text(logical_qasm)
  for name,b in backends.items():
   for layout in [0,1]:
    physical=transpile(logical,b,initial_layout=list(range(n)) if layout==0 else list(reversed(range(7)))[:n],optimization_level=2,seed_transpiler=7920+layout,num_processes=1);assert physical.num_qubits==7;physical_qasm=qasm2.dumps(physical);isa_hash=hashlib.sha256(physical_qasm.encode()).hexdigest();key=(name,isa_hash)
    if key in physical_seen:aliases.append({'logical_hash':logical_hash,'backend':name,'layout':layout,'physical_duplicate_of':physical_seen[key]});continue
    cid=digest([logical_hash,name,isa_hash])[:24];physical_seen[key]=cid;filename=cid+'.qasm';(folder/filename).write_text(physical_qasm)
    jobs.append({'id':cid,'family':family,'logical_qubits':n,'complexity':level,'circuit_seed':seed,'logical_hash':logical_hash,'backend':name,'layout_variant':layout,'physical_layout':physical.layout.final_index_layout(filter_ancillas=True),'isa_hash':isa_hash,'qasm':filename,'split':split,'shots':4096,'simulator_seed':int(cid[:8],16)})
 # Cluster related structural variants and shared physical circuits BEFORE scoring.
 parent={h:h for h in logical_seen}
 def find(h):
  while parent[h]!=h:parent[h]=parent[parent[h]];h=parent[h]
  return h
 def union(a,b):parent[find(a)]=find(b)
 by_seed={}
 for h,spec in logical_seen.items():
  key=(spec['family'],spec['width'],spec['seed'])
  if key in by_seed:union(h,by_seed[key])
  else:by_seed[key]=h
 job_lookup={j['id']:j for j in jobs}
 for alias in aliases:
  if 'physical_duplicate_of' in alias:union(alias['logical_hash'],job_lookup[alias['physical_duplicate_of']]['logical_hash'])
 groups={}
 for h in logical_seen:groups.setdefault(find(h),[]).append(h)
 logical_specs={}
 for members in groups.values():
  cluster=digest(sorted(members));split='validation' if any(logical_seen[h]['seed']==7900 for h in members) else 'confirmation'
  for h in members:logical_specs[h]={**logical_seen[h],'cluster_id':cluster,'split':split}
 for job in jobs:
  job['cluster_id']=logical_specs[job['logical_hash']]['cluster_id'];job['split']=logical_specs[job['logical_hash']]['split']
 atomic_json(folder/'ALIASES.json',aliases);plan={'logical_specs':logical_specs,'jobs':jobs,'unique_configs':len(jobs),'unique_logical_circuits':len(logical_seen),'aliases':len(aliases),'versions':{n:version(n) for n in ['qiskit','qiskit-aer','qiskit-ibm-runtime']},'method':'density_matrix, full7 ISA qubits','proxy_target_pairs':{'gate_only':'state fidelity before readout (surrogate prediction, not identical physical probability)','with_readout':'classical squared Bhattacharyya fidelity vs ideal measured distribution; finite shots'},'design':'3backends,6families,3widths,4construction seeds,2layouts; family-specific structural complexity. W-state has phase seeds, no invented depth parameter. Graphstate and BV seed-insensitive duplicates removed before scoring.','history':'Separate from old360/72/36 panels','files':{p.name:sha(p) for p in folder.iterdir() if p.suffix in ['.qasm','.json']}};atomic_json(folder/'PLAN.json',plan);atomic_json(folder/'PLAN_LOCK.json',{'sha256':sha(folder/'PLAN.json'),'locked_before_scoring':True});return plan

def expanded_rows(root,split=None):
 folder=root/'aer';plan=read(folder/'PLAN.json');raw={j['id']:read(folder/'raw'/f"{j['id']}.json") for j in plan['jobs'] if (folder/'raw'/f"{j['id']}.json").exists()};rows=[]
 for row in raw.values():
  if split is None or row['split']==split:rows.append(row)
 for alias in read(folder/'ALIASES.json'):
  if 'physical_duplicate_of' not in alias or alias['physical_duplicate_of'] not in raw:continue
  spec=plan['logical_specs'][alias['logical_hash']];row={**raw[alias['physical_duplicate_of']],**alias,'family':spec['family'],'logical_qubits':spec['width'],'complexity':spec['level'],'circuit_seed':spec['seed'],'split':spec['split'],'cluster_id':spec['cluster_id'],'layout_variant':alias['layout'],'alias_reuses_same_physical_measurement':True}
  if split is None or row['split']==split:rows.append(row)
 return rows

def worker(root,job):
 from qiskit import qasm2
 from qiskit.quantum_info import state_fidelity
 from qiskit_aer import AerSimulator
 from qiskit_aer.noise import NoiseModel
 from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
 folder=root/'aer';output=folder/'raw'/f"{job['id']}.json";output.parent.mkdir(exist_ok=True)
 if output.exists():return
 if sha(folder/'PLAN.json')!=read(folder/'PLAN_LOCK.json')['sha256']:raise ValueError('Aer design changed')
 plan=read(folder/'PLAN.json');assert job in plan['jobs'];name='fake_'+job['backend'];b=next(b for b in FakeProviderForBackendV2().backends() if b.name==name)
 # Properties must match prepared static noise snapshot.
 assert digest(json.loads(json.dumps(b.properties().to_dict(),default=str)))==digest(read(folder/(job['backend']+'_properties.json')))
 isa=qasm2.loads((folder/job['qasm']).read_text(),custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS);assert isa.num_qubits<=7;missing=[];logs={'layout_gate':0.,'median_gate':0.,'layout_readout':0.,'median_readout':0.};gate_counts=dict(isa.count_ops());begin=time.perf_counter()
 for inst in isa.data:
  gate=inst.operation.name
  if gate=='barrier':continue
  physical=tuple(isa.find_bit(q).index for q in inst.qubits)
  if not b.target.instruction_supported(gate,physical):raise ValueError((gate,physical))
  prop=b.target[gate].get(physical);error=None if prop is None else prop.error
  if error is None and gate not in ['rz','delay']:missing.append([gate,physical])
  error=float(error or 0.);errors=[p.error for p in b.target[gate].values() if p is not None and p.error is not None];median=float(np.median(errors)) if errors else 0.
  if gate=='measure':logs['layout_readout']+=np.log1p(-error);logs['median_readout']+=np.log1p(-median)
  else:logs['layout_gate']+=np.log1p(-error);logs['median_gate']+=np.log1p(-median)
 if missing:raise ValueError('Missing target errors: '+str(missing))
 noise=NoiseModel.from_backend(b);assert set(gate_counts)-{'barrier','rz','measure'}<=set(noise.noise_instructions),'Noise coverage missing';assert 'measure' in noise.noise_instructions
 mapping=[(isa.find_bit(item.qubits[0]).index,isa.find_bit(item.clbits[0]).index) for item in isa.data if item.operation.name=='measure'];unmeasured=isa.remove_final_measurements(inplace=False);unmeasured.save_density_matrix();ideal_sim=AerSimulator(method='density_matrix',max_parallel_threads=1);noisy_sim=AerSimulator(method='density_matrix',noise_model=noise,max_parallel_threads=1)
 ideal=ideal_sim.run(unmeasured,shots=1,seed_simulator=job['simulator_seed']).result().data(0)['density_matrix'];rho=noisy_sim.run(unmeasured,shots=1,seed_simulator=job['simulator_seed']).result().data(0)['density_matrix'];counts=noisy_sim.run(isa,shots=job['shots'],seed_simulator=job['simulator_seed']).result().get_counts();p=np.zeros(2**isa.num_clbits);q=np.zeros_like(p)
 for index,prob in enumerate(np.real(np.diag(np.asarray(ideal)))):p[sum(((index>>qubit)&1)<<bit for qubit,bit in mapping)]+=prob
 for bits,count in counts.items():q[int(bits.replace(' ',''),2)]+=count/job['shots']
 row={**job,'isa_qubits':isa.num_qubits,'actually_simulated_qubits':unmeasured.num_qubits,'isa_depth':isa.depth(),'gate_counts':gate_counts,'proxy_layout_gate_only':float(np.exp(logs['layout_gate'])),'proxy_median_gate_only':float(np.exp(logs['median_gate'])),'proxy_layout_with_readout':float(np.exp(logs['layout_gate']+logs['layout_readout'])),'proxy_median_with_readout':float(np.exp(logs['median_gate']+logs['median_readout'])),'state_fidelity_before_readout':float(state_fidelity(ideal,rho)),'classical_fidelity_output':float(np.sqrt(np.maximum(p,0)*q).sum()**2),'TV_output':float(.5*np.abs(p-q).sum()),'wall_seconds':time.perf_counter()-begin,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'missing_error_ops':0,'noise_instructions':list(noise.noise_instructions)};atomic_json(output,row)

def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','worker']);p.add_argument('--root',type=Path,required=True);p.add_argument('--job');p.add_argument('--probe',action='store_true');a=p.parse_args()
 if a.command=='prepare':prepare(a.root,a.probe)
 else:worker(a.root,json.loads(a.job))
if __name__=='__main__':main()
