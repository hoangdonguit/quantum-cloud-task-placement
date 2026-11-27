"""Profile official MQT circuits; development survey, not final confirmation.

Use the separate MQT generation environment. No training, simulator scoring,
hardware execution or calibration modification occurs in this script.
"""
import argparse
import inspect
import json
from importlib import metadata
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit import qasm3, transpile
from qiskit.transpiler import CouplingMap

from rebuild.io import atomic_json, sha

FAMILIES = ['ghz', 'qft', 'qftentangled', 'dj', 'qnn', 'qpeexact',
            'qaoa', 'graphstate', 'bv', 'wstate',
            'cdkm_ripple_carry_adder', 'draper_qft_adder']


def make_circuit(family, size, seed):
    # Pass construction seed only when the actual registered factory supports it.
    # Factory signatures differ across families; use its module, not guessed kwargs.
    import importlib
    module = importlib.import_module('mqt.bench.benchmarks.' + family)
    kwargs = {'seed': seed} if 'seed' in inspect.signature(module.create_circuit).parameters else {}
    qc = get_benchmark(family, level=BenchmarkLevel.ALG, circuit_size=size,
                       random_parameters=False, **kwargs)
    if qc.parameters:
        rng = np.random.default_rng(seed)
        qc.assign_parameters({p: float(rng.uniform(0, 2*np.pi)) for p in sorted(qc.parameters, key=lambda p:p.name)}, inplace=True)
    qc.remove_final_measurements(inplace=True)
    qc.measure_all()
    return qc, kwargs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--widths', nargs='+', type=int, default=[3, 7, 16, 27, 50])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = {'scope': 'development input survey; not policy evaluation or final data',
                'families': FAMILIES, 'requested_sizes': args.widths,
                'seed': 7510, 'parameter_binding': 'explicit local RNG uniform[0,2pi), sorted parameter names',
                'measurement': 'remove final measurements, measure all logical qubits',
                'compilation': 'line topology per class, opt1, trivial layout/basic routing; declared approximation',
                'versions': {p:metadata.version(p) for p in ['mqt.bench','qiskit','numpy','scikit-learn']},
                'script_sha256': sha(Path(__file__))}
    atomic_json(args.out/'PROTOCOL.json', protocol)
    rows, failures = [], []
    for family in FAMILIES:
        for size in args.widths:
            begin = time.perf_counter()
            try:
                qc, kwargs = make_circuit(family, size, protocol['seed'])
                # Some arithmetic benchmarks use ancillas: requested size != logical width.
                logical = qc.num_qubits
                if logical > 127:
                    raise ValueError('Logical width exceeds supported class capacity')
                source = args.out/f'{family}_size{size}.qasm'
                source.write_text(qasm3.dumps(qc))
                row = {'family':family, 'requested_size':size, 'logical_width':logical,
                       'original_depth':qc.depth(), 'identity':sha(source),
                       'construction_options':json.dumps(kwargs), 'parameter_count_after_binding':len(qc.parameters)}
                for capacity in [7,16,27,127]:
                    if logical > capacity:
                        row.update({f'depth_{capacity}':-1, f'cx_{capacity}':0, f'g1_{capacity}':0, f'meas_{capacity}':0})
                        continue
                    isa = transpile(qc, basis_gates=['rz','sx','x','cx'],
                                    coupling_map=CouplingMap.from_line(capacity),
                                    initial_layout=list(range(logical)), layout_method='trivial',
                                    routing_method='basic', optimization_level=1,
                                    seed_transpiler=7510, num_processes=1)
                    counts = isa.count_ops()
                    row.update({f'depth_{capacity}':isa.depth(), f'cx_{capacity}':counts.get('cx',0),
                                f'g1_{capacity}':counts.get('sx',0)+counts.get('x',0),
                                f'meas_{capacity}':counts.get('measure',0)})
                row['wall_seconds'] = time.perf_counter()-begin
                rows.append(row)
                print(family, size, 'logical', logical, 'depth', row.get('depth_127'), flush=True)
            except Exception as error:
                failures.append({'family':family,'requested_size':size,'error':repr(error)})
                print('FAILED', family, size, repr(error), flush=True)
            pd.DataFrame(rows).to_csv(args.out/'profiles.csv',index=False,lineterminator='\n')
    atomic_json(args.out/'FAILURES.json', failures)
    atomic_json(args.out/'COMPLETE.json', {'requested':len(FAMILIES)*len(args.widths),
                'succeeded':len(rows), 'failed':len(failures),
                'files':{p.name:sha(p) for p in args.out.iterdir() if p.is_file()}})


if __name__ == '__main__':
    main()
