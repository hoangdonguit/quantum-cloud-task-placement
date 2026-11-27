"""Rebuild descriptive screening tables from completed validation artifacts."""
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    first = ROOT/'results/rebuild_design_screen_20261123'
    panel = ROOT/'results/rebuild_design_replay_20261123'
    compact = ROOT/'results/rebuild_design_compact_screen_20261123'
    output = ROOT/'results_summary/rebuild_design_20261123'
    output.mkdir(parents=True, exist_ok=True)
    for directory in [first, compact, *[panel/f'{a}_{s}_{c}' for a in ['DQN', 'DDQN3'] for s in [7100,7101,7102] for c in [10000,50000] if not (a=='DQN' and s in [7100,7101])]]:
        manifest = json.loads((directory/'COMPLETE.json').read_text())
        for name, expected in manifest['files'].items():
            if hashlib.sha256((directory/name).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f'Hash mismatch: {directory/name}')
    raw = pd.read_csv(first/'validation_raw.csv').assign(algorithm='DQN')
    for directory in sorted(panel.iterdir()):
        protocol = json.loads((directory/'PROTOCOL.json').read_text())
        frame = pd.read_csv(directory/'validation_raw.csv').assign(
            algorithm=protocol['algorithm'], train_seed=protocol['seed'], capacity=protocol['capacity'])
        raw = pd.concat([raw, frame], ignore_index=True)
    key = ['algorithm','train_seed','capacity','step','workload_seed']
    if raw.duplicated(key).any() or len(raw) != 2*3*2*6*20:
        raise RuntimeError('Incomplete or duplicated replay panel')
    if raw.groupby(['algorithm','train_seed','capacity','step']).size().ne(20).any():
        raise RuntimeError('Missing workload pairing')
    ten = raw[raw.step==10000].pivot(index=['algorithm','train_seed','workload_seed'], columns='capacity', values='score')
    if not ten[10000].equals(ten[50000]):
        raise RuntimeError('Replay capacities differ before either overwrites; investigate confounding')
    final = raw[raw.step==60000].groupby(['algorithm','train_seed','capacity'], as_index=False).score.mean()
    final.to_csv(output/'replay_seed_means.csv', index=False)
    final.groupby(['algorithm','capacity']).score.agg(['mean','std']).reset_index().to_csv(output/'replay_summary.csv', index=False)
    paired = final.pivot(index=['algorithm','train_seed'], columns='capacity', values='score')
    paired['delta_50k_minus_10k'] = paired[50000]-paired[10000]
    paired.to_csv(output/'replay_paired_deltas.csv')
    state = pd.read_csv(compact/'validation_raw.csv')
    state = state[state.step==60000].groupby('train_seed').score.mean().rename('compact58')
    historical = final[(final.algorithm=='DQN') & (final.capacity==50000)].set_index('train_seed').score.rename('historical55')
    comparison = pd.concat([historical,state], axis=1)
    if comparison.isna().any().any() or len(comparison)!=3:
        raise RuntimeError('Incomplete compact pairing')
    comparison['delta_58_minus_55'] = comparison.compact58-comparison.historical55
    comparison.to_csv(output/'state_seed_means.csv')
    for name in ['corpus_profiles.csv','corpus_heuristics.csv']:
        (output/name).write_bytes((first/name).read_bytes())
    corpus = pd.read_csv(first/'corpus_heuristics.csv')
    corpus.groupby(['source','case','policy'])[['score','mean_T']].mean().to_csv(output/'corpus_heuristic_means.csv')
    files = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
             for base in [first,panel,compact] for path in sorted(base.rglob('*')) if path.is_file()}
    (output/'MANIFEST.json').write_text(json.dumps({
        'scope': 'development screening, 3 training seeds and 20 fixed validation workloads, base case only for DRL',
        'corpus_scope': 'three cases, four untuned diagnostic heuristics, ten validation workloads; not SelectedBaseline selection',
        'seed_unit': 'mean over the same fixed workload panel',
        'inference': 'descriptive, no significance or equivalence claim',
        'inputs': files,
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2))
    print(final.groupby(['algorithm','capacity']).score.agg(['mean','std']).to_string())
    print(comparison.to_string())


if __name__ == '__main__':
    main()
