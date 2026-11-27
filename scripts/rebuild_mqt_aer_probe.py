"""Bounded local fidelity diagnostic on official MQT families, <=7 actual qubits.

No fitting, scheduler reward update, hardware timing or final policy evaluation.
Run in the isolated MQT generation environment documented in the handoff.
"""
import argparse
import json
from importlib import metadata
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
from qiskit import qasm3, transpile
from qiskit.quantum_info import state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

from rebuild.io import atomic_json, sha
from scripts.rebuild_mqt_survey import make_circuit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    families = ['ghz','qft','qaoa','graphstate','bv','wstate']
    protocol = {'families':families,'logical_widths':[3,5,7], 'backends':['perth','lagos'],
                'seed':7510,'optimization_level':2,'method':'density_matrix',
                'maximum_actually_simulated_qubits':7,'shots_for_output_TV':2048,
                'selection':'fixed family/width/backend panel; no proxy fitting or policy evaluation',
                'versions':{p:metadata.version(p) for p in ['mqt.bench','qiskit','qiskit-aer','qiskit-ibm-runtime']},
                'script_sha256':sha(Path(__file__)),'generator_sha256':sha(ROOT/'scripts/rebuild_mqt_survey.py'),
                'calibration_sha256':sha(ROOT/'data/calibration.json')}
    atomic_json(args.out/'PROTOCOL.json',protocol)
    backends = {backend.name:backend for backend in FakeProviderForBackendV2().backends()}
    calibration = json.loads((ROOT/'data/calibration.json').read_text())['nodes']
    rows = []
    for name in protocol['backends']:
        backend = backends['fake_'+name]
        (args.out/f'{name}_properties.json').write_text(json.dumps(backend.properties().to_dict(),default=str,sort_keys=True))
        noise = NoiseModel.from_backend(backend)
        ideal_sim = AerSimulator(method='density_matrix',max_parallel_threads=1)
        noisy_sim = AerSimulator(method='density_matrix',noise_model=noise,max_parallel_threads=1)
        for family in families:
            for width in protocol['logical_widths']:
                begin = time.monotonic()
                logical,_ = make_circuit(family,width,7510)
                isa = transpile(logical,backend,optimization_level=2,seed_transpiler=7510,
                                initial_layout=list(range(logical.num_qubits)),num_processes=1)
                if isa.num_qubits>7:raise RuntimeError('Refusing density matrix above7 actual qubits')
                (args.out/f'{name}_{family}_{width}.qasm').write_text(qasm3.dumps(isa))
                mapping = [(isa.find_bit(item.qubits[0]).index,isa.find_bit(item.clbits[0]).index)
                           for item in isa.data if item.operation.name=='measure']
                base = isa.remove_final_measurements(inplace=False)
                base.save_density_matrix()
                ideal = ideal_sim.run(base,shots=1,seed_simulator=7510).result().data(0)['density_matrix']
                rho = noisy_sim.run(base,shots=1,seed_simulator=7510).result().data(0)['density_matrix']
                counts = noisy_sim.run(isa,shots=2048,seed_simulator=7510).result().get_counts()
                distribution = np.zeros(2**isa.num_clbits)
                for integer,probability in enumerate(np.real(np.diag(np.asarray(ideal)))):
                    distribution[sum(((integer>>q)&1)<<c for q,c in mapping)] += probability
                measured = np.zeros_like(distribution)
                for bits,count in counts.items():measured[int(bits.replace(' ',''),2)] += count/2048
                ops,node = isa.count_ops(),calibration[name]
                log_gate = ops.get('cx',0)*np.log1p(-node['e_2q']) + (ops.get('sx',0)+ops.get('x',0))*np.log1p(-node['e_1q'])
                rows.append({'family':family,'backend':name,'logical_qubits':logical.num_qubits,
                             'isa_qubits':isa.num_qubits,'actually_simulated_qubits':base.num_qubits,
                             'proxy_gate_only':float(np.exp(log_gate)),
                             'proxy_with_readout':float(np.exp(log_gate+ops.get('measure',0)*np.log1p(-node['e_ro']))),
                             'state_fidelity_before_readout':float(state_fidelity(ideal,rho)),
                             'TV_output_including_readout':float(.5*np.abs(distribution-measured).sum()),
                             'shots':2048,'z_success':None,'wall_seconds':time.monotonic()-begin,
                             'whole_process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
                pd.DataFrame(rows).to_csv(args.out/'results.csv',index=False,lineterminator='\n')
                print('AER',name,family,width,rows[-1]['state_fidelity_before_readout'],flush=True)
    frame = pd.DataFrame(rows)
    ranking = []
    for (family,width),group in frame.groupby(['family','logical_qubits']):
        ranking.append({'family':family,'logical_qubits':int(width),
                        'proxy_best':group.loc[group.proxy_with_readout.idxmax(),'backend'],
                        'fidelity_best':group.loc[group.state_fidelity_before_readout.idxmax(),'backend']})
    atomic_json(args.out/'COMPLETE.json',{'rows':len(frame),'rankings':ranking,
                'scope':'Local fake-backend noise only; fidelity before readout; output TV includes readout and finite-shot sampling',
                'limits':'Median-error analytical proxy and gate-specific fake noise differ. Rank agreement is descriptive, not physical validity. No fitting, reward change or hardware measurement.',
                'files':{p.name:sha(p) for p in args.out.iterdir() if p.is_file()}})


if __name__=='__main__':
    main()
