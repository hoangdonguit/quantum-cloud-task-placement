"""Auditable synthetic circuits, disjoint family-width groups and exact QASM identities.
No measured hardware data. Class-line transpilation is a declared synthetic approximation.
Confirmation is generated and hashed here, never evaluated by tuning commands.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qasm3, transpile
from qiskit.transpiler import CouplingMap

from rebuild.io import atomic_json, sha

WIDTHS = {'train': [2, 4, 7, 11, 24, 35], 'val': [3, 8, 16], 'confirmation': [5, 27, 50]}
FAMILIES = ['rotation_chain', 'clifford_ring', 'ising_ladder', 'fourier_truncated']
CAPACITIES = [7, 16, 27, 127]


def circuit(family, width, seed):
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(width)
    layers = int(rng.integers(2, 9))
    for layer in range(layers):
        for q in range(width):
            if family == 'clifford_ring':
                getattr(qc, ['h', 's', 'x'][int(rng.integers(3))])(q)
            else:
                qc.ry(float(rng.uniform(-np.pi, np.pi)), q)
                qc.rz(float(rng.uniform(-np.pi, np.pi)), q)
        for q in range(layer % 2, width - 1, 2):
            if family == 'ising_ladder':
                qc.rzz(float(rng.uniform(-1, 1)), q, q+1)
            elif family == 'fourier_truncated':
                qc.cp(float(rng.choice([np.pi/2, np.pi/4, np.pi/8])), q, q+1)
            else:
                qc.cx(q, q+1)
        if family == 'clifford_ring' and width > 2:
            qc.cx(width-1, 0)
    qc.measure_all()
    return qc


def generate(destination, small=False):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    identities = set()
    manifest = {'generator': 'rebuild.benchmark:circuit/v1', 'synthetic': True,
                'compilation': 'Qiskit line coupling per class, rz/sx/x/cx, opt1, trivial layout, basic routing; not per-device calibration',
                'split_groups': WIDTHS, 'files': {}, 'circuits': [],
                'legacy_identity_limit': 'Legacy CSV lacks QASM; exact non-overlap with historical physical circuits cannot be proved. New QASM identities and family-width groups are disjoint within this corpus.'}
    for split_index, (split, widths) in enumerate(WIDTHS.items()):
        repetitions = 1 if small else (32 if split == 'confirmation' else 16)
        arrays = {name: [] for name in ['width', 'orig_depth', 'algo', 'depth', 'cx', 'g1', 'meas']}
        directory = destination / split
        directory.mkdir()
        for family_index, family in enumerate(FAMILIES):
            for width in widths:
                for repetition in range(repetitions):
                    seed = 409000000 + split_index*1000000 + family_index*10000 + width*100 + repetition
                    qc = circuit(family, width, seed)
                    qasm = qasm3.dumps(qc)
                    identity = hashlib.sha256(qasm.encode()).hexdigest()
                    if identity in identities:
                        raise ValueError('Duplicate QASM identity; no silent deduplication')
                    identities.add(identity)
                    file = directory / f'{identity}.qasm'
                    file.write_text(qasm)
                    manifest['circuits'].append({'split': split, 'family': family, 'width': width, 'seed': seed, 'identity': identity, 'qasm': str(file.relative_to(destination))})
                    arrays['width'].append(width)
                    arrays['orig_depth'].append(qc.depth())
                    arrays['algo'].append(family)
                    features = {key: [] for key in ['depth', 'cx', 'g1', 'meas']}
                    for capacity in CAPACITIES:
                        if width > capacity:
                            for key in features:
                                features[key].append(-1 if key == 'depth' else 0)
                            continue
                        compiled = transpile(qc, basis_gates=['rz', 'sx', 'x', 'cx'], coupling_map=CouplingMap.from_line(capacity),
                                             optimization_level=1, initial_layout=list(range(width)), layout_method='trivial', routing_method='basic', seed_transpiler=seed, num_processes=1)
                        counts = compiled.count_ops()
                        for key, value in [('depth', compiled.depth()), ('cx', counts.get('cx', 0)),
                                           ('g1', counts.get('sx', 0)+counts.get('x', 0)), ('meas', counts.get('measure', 0))]:
                            features[key].append(value)
                    for key, value in features.items():
                        arrays[key].append(value)
        path = destination / f'{split}.npz'
        np.savez_compressed(path, **{key: np.asarray(value) for key, value in arrays.items()})
        manifest['files'][path.name] = sha(path)
    for item in manifest['circuits']:
        manifest['files'][item['qasm']] = item['identity']
    manifest['counts'] = {split: sum(item['split'] == split for item in manifest['circuits']) for split in WIDTHS}
    manifest['identity_overlap_within_corpus'] = 0
    manifest['historical_confirmation_claim'] = 'New generated benchmark, not newly measured hardware, and not a relabeling of historical workload seeds.'
    atomic_json(destination / 'MANIFEST.json', manifest)
    return manifest
