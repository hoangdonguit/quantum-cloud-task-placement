"""Bounded local diagnostics, separate from training/final selection.
Runs actual pinned QSimPy QNode/SimPy FIFO fixtures; optional <=7-qubit density-matrix
multi-family/backend/layout pilot. Never fits a proxy or changes scheduler reward.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
from rebuild.io import atomic_json, sha


def upstream_compare(source,out):
    import simpy
    manifest=json.loads((source/'MANIFEST.json').read_text())
    assert manifest['commit']=='a1b2b84f1c96ff1289be0ef2067a3779f656ac8f'
    for entry in manifest['files']:assert sha(source/entry['path'])==entry['sha256']
    for entry in manifest['files']:
        path=out/'upstream'/entry['path'];path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/entry['path'],path)
    atomic_json(out/'upstream/MANIFEST.json',manifest)
    sys.path.insert(0,str(out/'upstream'))
    from qsimpy.resources.QNode import QNode
    from qsimpy.tasks.QTask import QTask
    from tests.test_independent_reference import fixture
    records=[]
    for arrivals in [[0.,1.,1.5],[0.,0.,0.],[0.,10.,20.]]:
        simulation=simpy.Environment();nodes=[QNode(simulation,id=10+j,qubit_number=capacity,clops=1) for j,capacity in enumerate([2,5])]
        for node,speed in zip(nodes,[6.,10.]):node.d1cps=speed
        results={};actions=[0,0,1];layers=[3,2,6]
        def submit(index):
            yield simulation.timeout(arrivals[index]);node=nodes[actions[index]]
            task=QTask(id=index+100,arrival_time=arrivals[index],qubit_number=2,circuit_layers=layers[index],shots=4)
            with node.request(task) as request:
                yield request
                yield simulation.process(node.process_task(task))
                results[index]={'start':task.start_running_time,'finish':simulation.now,'wait':task.waiting_time,'exec':task.execution_time}
        for index in range(3):simulation.process(submit(index))
        simulation.run()
        local=fixture();local.reset((np.array([1,2,1]),np.array(arrivals)))
        for action in actions:local.step(action)
        for index,record in results.items():
            T,W,execution=local.rec[index][:3]
            expected={'start':arrivals[index]+W,'finish':arrivals[index]+T,'wait':W,'exec':execution}
            error=max(abs(record[key]-expected[key]) for key in record);assert error<1e-12,error
            records.append({'arrivals':arrivals,'task':index,'upstream':record,'local':expected,'max_error':error})
    atomic_json(out/'qsimpy_comparison.json',{'actually_executed_both':True,'commit':manifest['commit'],'fixtures':3,'tasks':9,'records':records,
                'scope':'QNode.process_task plus SimPy FIFO with identical supplied depth/shots/speed and node assignments; no retry/broker/simulate_task semantics comparison; not whole-system equivalence'})


def aer_pilot(out):
    from qiskit import transpile
    from qiskit.quantum_info import state_fidelity
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
    from rebuild.benchmark import circuit
    provider=FakeProviderForBackendV2();backends={backend.name:backend for backend in provider.backends()}
    calibration=json.loads((ROOT/'data/calibration.json').read_text())['nodes'];rows=[]
    for backend_name,key in [('fake_perth','perth'),('fake_lagos','lagos')]:
        backend=backends[backend_name]
        noise=NoiseModel.from_backend(backend)
        for family in ['rotation_chain','clifford_ring','ising_ladder','fourier_truncated']:
            logical=circuit(family,3,409)
            for optimization in [0,2]:
                begin=time.perf_counter()
                isa=transpile(logical,backend,optimization_level=optimization,seed_transpiler=409,initial_layout=[0,1,2],num_processes=1)
                if isa.num_qubits>7:raise RuntimeError('Density matrix pilot capped at7 actually simulated qubits')
                directory=out/'aer'/f'{backend_name}_{family}_o{optimization}';directory.mkdir(parents=True,exist_ok=True)
                mapping=[(isa.find_bit(item.qubits[0]).index,isa.find_bit(item.clbits[0]).index) for item in isa.data if item.operation.name=='measure']
                base=isa.remove_final_measurements(inplace=False);base.save_density_matrix()
                ideal=AerSimulator(method='density_matrix',max_parallel_threads=1).run(base,shots=1,seed_simulator=409).result().data(0)['density_matrix']
                noisy_sim=AerSimulator(method='density_matrix',noise_model=noise,max_parallel_threads=1)
                density=noisy_sim.run(base,shots=1,seed_simulator=409).result().data(0)['density_matrix']
                fidelity=float(state_fidelity(ideal,density))
                counts=noisy_sim.run(isa,shots=2048,seed_simulator=409).result().get_counts()
                probabilities=np.real(np.diag(np.asarray(ideal)));distribution=np.zeros(2**isa.num_clbits)
                for integer,probability in enumerate(probabilities):distribution[sum(((integer>>q)&1)<<c for q,c in mapping)]+=probability
                measured=np.zeros_like(distribution)
                for bits,count in counts.items():measured[int(bits.replace(' ',''),2)]+=count/2048
                c=isa.count_ops();node=calibration[key]
                logproxy=c.get('cx',0)*np.log1p(-node['e_2q'])+(c.get('sx',0)+c.get('x',0))*np.log1p(-node['e_1q'])+c.get('measure',0)*np.log1p(-node['e_ro'])
                row={'family':family,'backend':backend_name,'optimization':optimization,'logical_qubits':3,'isa_qubits':isa.num_qubits,'simulated_qubits':base.num_qubits,'shots':2048,
                     'proxy_no_error':float(np.exp(logproxy)),'state_fidelity_before_readout':fidelity,'TV_output_including_readout':float(.5*np.abs(distribution-measured).sum()),
                     'wall_seconds':time.perf_counter()-begin,'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'z_success':None}
                atomic_json(directory/'result.json',row);rows.append(row)
                print('AER',family,backend_name,optimization,fidelity,flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/'aer_pilot.csv',index=False,lineterminator='\n')
    ranking=[]
    for family,group in frame.groupby('family'):
        means=group.groupby('backend')[['proxy_no_error','state_fidelity_before_readout']].mean()
        ranking.append({'family':family,'proxy_best':means.proxy_no_error.idxmax(),'fidelity_best':means.state_fidelity_before_readout.idxmax(),'backends':len(means)})
    atomic_json(out/'aer_scope.json',{'rows':len(rows),'rankings':ranking,'noise':'static FakePerth/FakeLagos NoiseModel.from_backend; no actual device execution',
                'method':'density_matrix, <=7 actual qubits; squared Uhlmann fidelity; TV distance of measured outputs; no single correct output/Z-success defined for these arbitrary circuits',
                'resource_scope':'peak RSS of whole diagnostic process, not per-configuration incremental RAM','proxy_fitted':False,'reward_changed':False,
                'limit':'small local2backend/4family/3logical-qubit pilot, no broad validation of hardware or19.95; larger/backend-layout study still required'})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--upstream',type=Path,required=True);parser.add_argument('--aer',action='store_true');args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    upstream_compare(args.upstream,args.out)
    if args.aer:aer_pilot(args.out)
    atomic_json(args.out/'COMPLETE.json',{'qsimpy_executed':True,'aer_pilot_executed':args.aer,'script_sha256':sha(Path(__file__))})


if __name__=='__main__':main()
