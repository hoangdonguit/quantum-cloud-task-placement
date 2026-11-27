"""Regenerate official inputs and compare numeric features and QASM gate bodies.

Qiskit can assign process-global circuit-number aliases to custom gates. The
operational input manifest ALWAYS checks original bytes; alpha-renaming is used
only by this diagnostic and never accepts a changed live corpus/checkpoint.
No policy evaluation occurs, including on confirmation circuits.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from qiskit import qasm3, transpile
from qiskit.transpiler import CouplingMap
from rebuild.io import atomic_json, sha
from scripts.rebuild_external import verify
from scripts.rebuild_mqt_survey import make_circuit


def normalize_aliases(text):
    names = {}
    def replacement(match):
        name = match.group(0)
        if name not in names:names[name] = f'_normalized_gate_{len(names)}'
        return names[name]
    return re.sub(r'\b_circuit_\d+(?:_dg)?\b',replacement,text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    args = parser.parse_args()
    root,protocol,base,_ = verify(args.root)
    design = json.loads((base/'EXTERNAL_PLAN.json').read_text())
    manifest = json.loads((root/'corpus/MANIFEST.json').read_text())
    rows = []
    for split,groups in manifest['groups'].items():
        for family,width in groups:
            qc,_ = make_circuit(family,width,design['generation_seeds']['validation' if split=='val' else 'confirmation'])
            stem = root/'corpus'/f'{split}_{family}_w{width}'
            expected = json.loads(stem.with_suffix('.json').read_text())
            saved = stem.with_suffix('.qasm').read_text()
            regenerated = qasm3.dumps(qc)
            same_body = normalize_aliases(saved)==normalize_aliases(regenerated)
            if not same_body:raise RuntimeError(f'Circuit body changed: {split}/{family}/{width}')
            if qc.num_qubits!=expected['width'] or qc.depth()!=expected['orig_depth']:
                raise RuntimeError('Logical features differ')
            for column,capacity in enumerate([7,16,27,127]):
                if width>capacity:values = [-1,0,0,0]
                else:
                    isa = transpile(qc,basis_gates=['rz','sx','x','cx'],coupling_map=CouplingMap.from_line(capacity),
                                    initial_layout=list(range(width)),layout_method='trivial',routing_method='basic',
                                    optimization_level=1,seed_transpiler=7510,num_processes=1)
                    ops = isa.count_ops()
                    values = [isa.depth(),ops.get('cx',0),ops.get('sx',0)+ops.get('x',0),ops.get('measure',0)]
                if values != [expected[name][column] for name in ['depth','cx','g1','meas']]:
                    raise RuntimeError(f'Compiled features differ: {split}/{family}/{width}/{capacity}')
            rows.append({'split':split,'family':family,'width':width,'QASM_bytes_equal':saved==regenerated,
                         'QASM_body_equal_after_local_gate_aliases':same_body,'all_numeric_features_equal':True})
    atomic_json(root/'REGENERATION_CHECK.json',{'rows':rows,'circuits':len(rows),'script_sha256':sha(Path(__file__)),
                'byte_equal_circuits':sum(row['QASM_bytes_equal'] for row in rows),
                'scope':'All logical/compiled numeric inputs regenerated exactly; only process-local custom gate aliases normalized for QASM comparison. Live manifests still enforce original bytes.',
                'confirmation_policy_calls':0})
    print(json.dumps({'circuits':len(rows),'byte_equal':sum(row['QASM_bytes_equal'] for row in rows),
                      'normalized_body_and_numeric_features_equal':len(rows),'confirmation_policy_calls':0},indent=2))


if __name__=='__main__':
    main()
