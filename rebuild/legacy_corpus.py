"""Export exact historical grouped splits without relabelling them as fresh data."""
from pathlib import Path

import numpy as np

from rebuild.io import atomic_json, sha
from src.data import get_pool

FIELDS = ['width', 'orig_depth', 'algo', 'depth', 'cx', 'g1', 'meas']


def export(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    groups, counts, files = {}, {}, {}
    for split, historical in [('train','train'), ('val','val'), ('confirmation','test')]:
        pool = get_pool(historical, 'circuit')
        path = destination/f'{split}.npz'
        np.savez_compressed(path, **{name:getattr(pool, name) for name in FIELDS})
        with np.load(path, allow_pickle=False) as archive:
            for field in FIELDS:
                np.testing.assert_array_equal(archive[field], getattr(pool, field))
        counts[split] = pool.n
        groups[split] = sorted(set((str(f), int(w)) for f,w in zip(pool.algo,pool.width)))
        files[path.name] = sha(path)
    for first,second in [('train','val'),('train','confirmation'),('val','confirmation')]:
        assert not set(map(tuple,groups[first])) & set(map(tuple,groups[second]))
    record = {'kind':'legacy-mqt-features', 'counts':counts, 'files':files,
              'family_width_groups':groups,
              'scope':'Exact canonical CSV row order and multiplicity, circuit grouped split',
              'confirmation_status':'historical held-out split, previously inspected; retrospective, not untouched confirmation',
              'source':'QSimPy CSV features derived from MQT Bench; original QASM unavailable'}
    atomic_json(destination/'MANIFEST.json', record)
    return record
