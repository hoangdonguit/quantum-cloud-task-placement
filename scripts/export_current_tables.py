"""Export validated corrected NT409 tables to a new directory.

This does not train, evaluate policies, render documents, or recompute inference.
Raw SHA bindings are verified by default before copying audited aggregate tables.
Historical rebuild summarize commands preserve their old statistical convention.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results_summary/report_review_20261202'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_current_tables(source=SOURCE):
    files = sorted((source / 'recomputed').rglob('*.csv'))
    if not files:
        raise FileNotFoundError('Missing corrected tables: ' + str(source / 'recomputed'))
    primary = pd.read_csv(source / 'recomputed/primary/comparison.csv')
    main = primary[primary.family == 'main63']
    labels = ['higher', 'lower', 'not_rejected', 'not_testable']
    expected = {'PPO': [2, 8, 10, 1], 'DQN': [10, 6, 5, 0], 'DDQN3': [10, 6, 5, 0]}
    for algorithm, counts in expected.items():
        actual = [int((main[main.algorithm == algorithm].label == label).sum()) for label in labels]
        if actual != counts:
            raise ValueError(f'Corrected main counts mismatch: {algorithm}: {actual}')
    for path in files:
        if not path.name.startswith('comparison'):
            continue
        frame = pd.read_csv(path)
        if not {'test_status', 'p_for_holm', 'p_seed_conditional'} <= set(frame.columns):
            raise ValueError('Historical/incomplete statistical schema: ' + str(path))
        bad = frame.test_status != 'regular'
        if not (frame.loc[bad, 'label'].eq('not_testable').all()
                and frame.loc[bad, 'p_for_holm'].eq(1).all()
                and frame.loc[bad, 'p_seed_conditional'].isna().all()):
            raise ValueError('Degenerate-test correction missing: ' + str(path))
        family = 'family' if 'family' in frame else 'study'
        for _, group in frame.groupby(family):
            p = group.p_for_holm.to_numpy()
            order = np.argsort(p, kind='stable')
            adjusted = np.empty_like(p)
            adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
            if not np.allclose(adjusted, group.p_holm, atol=1e-13, rtol=1e-12):
                raise ValueError('Holm mismatch: ' + str(path))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New directory; never overwrite historical or edited outputs')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Output already exists: ' + str(args.out))
    files = validate_current_tables()
    audit = json.loads((SOURCE / 'RAW_AUDIT.json').read_text())
    for name, expected in audit['input_hashes'].items():
        path = ROOT / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError('Raw audit binding missing/changed: ' + name)
    args.out.mkdir(parents=True)
    outputs = {}
    for path in files:
        relative = path.relative_to(SOURCE / 'recomputed')
        target = args.out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        outputs[str(relative)] = sha(target)
    record = {'source': str(SOURCE.relative_to(ROOT)), 'raw_audit_sha256': sha(SOURCE / 'RAW_AUDIT.json'),
              'raw_input_hashes_verified': len(audit['input_hashes']), 'main_counts': [22, 20, 20, 1],
              'scope': 'Verified export of corrected raw-audited aggregates, not new model evaluation or new bootstrap',
              'script_sha256': sha(Path(__file__)), 'outputs': outputs}
    (args.out / 'CURRENT_TABLES_MANIFEST.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    print('PASS: corrected tables exported; main 22/20/20/1;', len(outputs), 'CSVs;', len(audit['input_hashes']), 'raw hashes verified')


if __name__ == '__main__':
    main()
