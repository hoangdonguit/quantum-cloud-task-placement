"""Small resource probe, separate from scheduler: GHZ chain n=2,4,7 on FakePerth.
Run with nt409-v2 Python, --out NEW_ROOT. No wider simulation or scheduler changes.
"""
import argparse,hashlib,json,os,subprocess,sys,time,resource
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--worker',type=int);a=p.parse_args()
if a.worker:
 from qiskit import QuantumCircuit
 from qiskit.transpiler import generate_preset_pass_manager
 from qiskit_aer import AerSimulator
 from qiskit_ibm_runtime.fake_provider import FakePerth
 n=a.worker;b=FakePerth();qc=QuantumCircuit(n,n);qc.h(0)
 for j in range(1,n):qc.cx(j-1,j)
 qc.measure(range(n),range(n));start=time.perf_counter();isa=generate_preset_pass_manager(backend=b,optimization_level=0,seed_transpiler=409).run(qc)
 sim=AerSimulator.from_backend(b,method='density_matrix',max_parallel_threads=1,max_parallel_experiments=1,max_parallel_shots=1)
 result=sim.run(isa,shots=8192,seed_simulator=409).result();counts=result.get_counts();meta=result.results[0].metadata
 row={'logical_n':n,'isa_qubits':isa.num_qubits,'aer_num_qubits':meta.get('num_qubits'),'active_input_qubits':meta.get('active_input_qubits'),'method':meta.get('method'),'noise':'AerSimulator.from_backend(FakePerth), gate/thermal/readout as constructed by installed Aer','shots':8192,'Z_success':(counts.get('0'*n,0)+counts.get('1'*n,0))/8192,'seconds_transpile_and_simulate':time.perf_counter()-start,'peak_process_rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 print(json.dumps(row));sys.exit()
a.out.mkdir(parents=True,exist_ok=False)
rows=[]
for n in [2,4,7]:
 r=subprocess.run([sys.executable,__file__,'--out',str(a.out),'--worker',str(n)],capture_output=True,text=True,check=True,timeout=60)
 (a.out/f'n{n}.log').write_text(r.stderr);rows.append(json.loads(r.stdout))
from importlib.metadata import version
(a.out/'benchmark.json').write_text(json.dumps({'scope':'GHZ chain resource probe only; no state fidelity or scheduler reward validation; no claim about width>7','script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'packages':{k:version(k) for k in ['qiskit','qiskit-aer','qiskit-ibm-runtime']},'rows':rows},indent=2))
(a.out/'COMPLETE.json').write_text(json.dumps({'configs':3,'smoke_only':True,'scheduler_changed':False}))
print(json.dumps(rows,indent=2))
