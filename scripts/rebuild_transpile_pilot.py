"""Cache representative physical-backend/layout compilation vs synthetic class features.
No simulation/training/test scores; does not change calibration or scheduler reward.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from qiskit import transpile, qasm3
from qiskit.transpiler import CouplingMap
from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
from rebuild.benchmark import circuit
from rebuild.io import atomic_json,sha


def connected_layout(backend,width):
    adjacency={i:set() for i in range(backend.num_qubits)}
    for a,b in backend.coupling_map.get_edges():adjacency[a].add(b);adjacency[b].add(a)
    queue=[backend.num_qubits//2];seen=[]
    while queue and len(seen)<width:
        current=queue.pop(0)
        if current in seen:continue
        seen.append(current);queue.extend(sorted(adjacency[current]-set(seen)))
    if len(seen)<width:raise RuntimeError('Cannot find connected representative layout')
    return seen


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    provider=FakeProviderForBackendV2();backends={b.name:b for b in provider.backends()};cal=json.loads((ROOT/'data/calibration.json').read_text())['nodes'];rows=[];files={}
    for family in ['rotation_chain','clifford_ring','ising_ladder','fourier_truncated']:
        for width in [3,16]:  # Validation widths; deliberately excludes confirmation widths5/27/50.
            qc=circuit(family,width,409)
            for name in ['perth','lagos','hanoi','washington']:
                backend=backends['fake_'+name]
                if width>backend.num_qubits:continue
                standard=transpile(qc,basis_gates=['rz','sx','x','cx'],coupling_map=CouplingMap.from_line(backend.num_qubits),optimization_level=1,initial_layout=list(range(width)),layout_method='trivial',routing_method='basic',seed_transpiler=409,num_processes=1)
                for label,layout in [('trivial',list(range(width))),('connected_middle',connected_layout(backend,width))]:
                    begin=time.perf_counter();isa=transpile(qc,backend,optimization_level=2,initial_layout=layout,seed_transpiler=409,num_processes=1)
                    file=args.out/f'{family}_w{width}_{name}_{label}.qasm';file.write_text(qasm3.dumps(isa));files[file.name]=sha(file)
                    c=isa.count_ops();old=standard.count_ops();twoq=sum(c.get(gate,0) for gate in ['cx','ecr','cz']);old_twoq=old.get('cx',0)
                    e2,e1,ero=[cal[name][key] for key in ['e_2q','e_1q','e_ro']]
                    backend_proxy=float(np.exp(twoq*np.log1p(-e2)+(c.get('sx',0)+c.get('x',0))*np.log1p(-e1)+c.get('measure',0)*np.log1p(-ero)))
                    class_proxy=float(np.exp(old_twoq*np.log1p(-e2)+(old.get('sx',0)+old.get('x',0))*np.log1p(-e1)+old.get('measure',0)*np.log1p(-ero)))
                    rows.append({'family':family,'logical_width':width,'backend':name,'layout':label,'initial_layout':json.dumps(layout),'isa_width':isa.num_qubits,'actually_simulated_qubits':0,
                                 'class_depth':standard.depth(),'backend_depth':isa.depth(),'runtime_depth_ratio':isa.depth()/standard.depth(),'class_2q':old_twoq,'backend_2q':twoq,'class_proxy':class_proxy,'backend_count_median_proxy':backend_proxy,'wall_seconds':time.perf_counter()-begin})
                    print('TRANSPILE',family,width,name,label,flush=True)
    pd.DataFrame(rows).to_csv(args.out/'comparison.csv',index=False,lineterminator='\n');files['comparison.csv']=sha(args.out/'comparison.csv')
    atomic_json(args.out/'COMPLETE.json',{'rows':len(rows),'files':files,'script_sha256':sha(Path(__file__)),'calibration_sha256':sha(ROOT/'data/calibration.json'),
                'scope':'48 cached representative backend/layout compilations; compilation cost only; no quantum simulation, physical measurement, proxy fitting or reward modification',
                'limit':'Synthetic class opt1 vs device opt2 differs in target/connectivity/optimization together; measures total feature discrepancy, not causal attribution to one compiler factor'})


if __name__=='__main__':main()
