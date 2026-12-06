"""Rebuild reduced-study tables from locked raw; never select or train models."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy import stats
from rebuild.io import atomic_json, sha


def holm(values):
    p = np.asarray(values, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():raise ValueError('Invalid p-values')
    order = np.argsort(p, kind='stable')
    result = np.empty_like(p)
    result[order] = np.minimum(1., np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return result


def crossed_ci(difference, seed=4909, draws=5000):
    """Paired differences resampled across training seeds and shared workloads."""
    x = np.asarray(difference, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():raise ValueError('Finite seed x workload matrix required')
    rng = np.random.default_rng(seed)
    samples = []
    for offset in range(0, draws, 100):
        count = min(100, draws-offset)
        rows = rng.integers(x.shape[0], size=(count, x.shape[0]))
        columns = rng.integers(x.shape[1], size=(count, x.shape[1]))
        samples.extend(x[rows[:, :, None], columns[:, None, :]].mean(axis=(1, 2)))
    return np.quantile(samples, [.025, .975])


def contrast(left, right):
    diff = np.asarray(left)-np.asarray(right)
    if diff.ndim != 2:raise ValueError('Expected seed x workload contrast')
    means = diff.mean(axis=1)
    delta, sd = float(means.mean()), float(means.std(ddof=1))
    if np.all(means == 0):p = 1.
    elif sd == 0:p = 0.
    else:p = float(stats.ttest_1samp(means, 0.).pvalue)
    lo, hi = crossed_ci(diff)
    return {'delta_score': delta, 'seed_sd_delta': sd, 'ci95_low': lo, 'ci95_high': hi,
            'p_raw': p, 'n_training_seeds': diff.shape[0], 'n_workloads': diff.shape[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    os.nice(10)
    root = args.root.resolve()
    protocol = json.loads((root/'PROTOCOL.json').read_text())
    complete = json.loads((root/'evaluation/COMPLETE.json').read_text())
    if complete['lock_sha256'] != sha(root/'FINAL_LOCK.json'):raise ValueError('Evaluation lock changed')
    lock = json.loads((root/'FINAL_LOCK.json').read_text())
    if lock['protocol_sha256'] != sha(root/'PROTOCOL.json') or lock['selection_sha256'] != sha(root/'BASELINE_SELECTION.json'):raise ValueError('Protocol/selection changed')
    seeds, workloads = protocol['training_seeds'], protocol['evaluation_workloads']
    if protocol['smoke'] or len(seeds) != 5 or len(workloads) != 100:raise ValueError('Not full reduced study')
    cache, hashes = {}, {}
    for name, digest in complete['files'].items():
        path = root/'evaluation'/name
        if sha(path) != digest:raise ValueError(f'Raw checksum changed: {name}')
        frame = pd.read_csv(path)
        if frame.workload_seed.tolist() != workloads or frame.workload_seed.duplicated().any():raise ValueError('Workload pairing changed')
        if not np.isfinite(frame.select_dtypes(include='number').to_numpy()).all():raise ValueError('Nonfinite raw')
        cache[name[:-4]] = frame
        hashes[name] = digest
    if len(cache) != 46:raise ValueError('Expected 46 paired raw files')
    def matrix(scenario, policy, metric='score'):
        if policy in ['PPO','local_bids','global_bids','categorical']:
            return np.stack([cache[f'{scenario}__{policy}__{seed}'][metric].to_numpy() for seed in seeds])
        values = cache[f'{scenario}__{policy}__heuristic'][metric].to_numpy()
        return np.broadcast_to(values, (len(seeds), len(values)))
    metrics = protocol['metrics']
    summary = []
    groups = [('fifo', p) for p in ['PPO','local_bids','global_bids','categorical','FastestNode','LeastQueue','BestFidelity','GreedyFlow','SelectedBaseline']]
    groups += [('sjf', p) for p in ['PPO','FastestNode','LeastQueue','BestFidelity','GreedyFlow','SelectedBaseline']]
    groups += [('downtime', p) for p in ['PPO','FastestNode','LeastQueue','BestFidelity','GreedyFlow','SelectedBaseline','FrozenBaseline']]
    for scenario, policy in groups:
        learned = policy in ['PPO','local_bids','global_bids','categorical']
        row = {'scenario': scenario, 'policy': policy, 'training_seeds': 5 if learned else None, 'workloads': 100}
        for metric in metrics:
            values = matrix(scenario, policy, metric)
            row[metric+'_mean'] = float(values.mean())
            row[metric+'_sd_training_seed_means'] = float(values.mean(axis=1).std(ddof=1)) if learned else None
            row[metric+'_sd_workload_means'] = float(values.mean(axis=0).std(ddof=1))
        if learned:
            row['mean_fallback_fraction_per_task'] = float((matrix(scenario, policy, 'fallbacks')/matrix(scenario, policy, 'completed_tasks')).mean())
        summary.append(row)
    specifications = [('queue', 'PPO_SJF_minus_FIFO', ('sjf','PPO'), ('fifo','PPO')),
        ('marl','local_minus_global_bids',('fifo','local_bids'),('fifo','global_bids')),
        ('marl','local_minus_categorical',('fifo','local_bids'),('fifo','categorical')),
        ('baseline','PPO_FIFO_minus_selected',('fifo','PPO'),('fifo','SelectedBaseline')),
        ('baseline','PPO_SJF_minus_selected',('sjf','PPO'),('sjf','SelectedBaseline')),
        ('baseline','PPO_frozen_downtime_minus_retuned',('downtime','PPO'),('downtime','SelectedBaseline')),
        ('baseline','PPO_frozen_downtime_minus_frozen',('downtime','PPO'),('downtime','FrozenBaseline'))]
    comparisons = []
    for family, name, left, right in specifications:
        comparisons.append({'family': family, 'comparison': name, **contrast(matrix(*left), matrix(*right))})
    for family, expected in [('queue',1),('marl',2),('baseline',4)]:
        subset = [row for row in comparisons if row['family'] == family]
        if len(subset) != expected:raise ValueError('Unexpected comparison family')
        for row, corrected in zip(subset, holm([r['p_raw'] for r in subset])):
            row['p_Holm'] = float(corrected)
            row['decision'] = 'not_rejected' if corrected >= .05 else ('positive' if row['delta_score'] > 0 else 'negative')
    args.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(summary).to_csv(args.out/'policy_metrics.csv', index=False, lineterminator='\n')
    pd.DataFrame(comparisons).to_csv(args.out/'comparisons.csv', index=False, lineterminator='\n')
    notes = '''# Reduced extension results\n\nOne case (rate0.5/tasks60), five training seeds, 100 paired historical workloads. Previously exposed groups: retrospective exploratory evidence, not independent confirmation.\n\nTests use five training-seed mean differences, conditional on the workload panel. Crossed bootstrap resamples seed/workload axes of paired differences, 5000 draws; 95% CIs unadjusted. Holm families are queue1, MARL2, baseline4; not the historical Holm63. Not rejecting H0 is not equivalence. No superiority/general robustness claim from a mean alone.\n\nQueue contrast compares separately trained PPO agents under different disciplines. Downtime is frozen FIFO PPO, with frozen and validation-retuned controls. Retuned controls are not zero-shot. MARL has shared local actors and centralized arbitration/critic; global-bid control shares the arbiter. Categorical differs in action factorization, parameter count and entropy dimension. All policies use deterministic evaluation as locked; bid arbitration was stochastic during training. Interpret fallback fractions explicitly.\n\nSeed SD and SD of workload means are distinct. Heuristic training SD is absent, not zero-filled. These tables do not establish hardware validity or prospective test generalization. No additional training or model selection was performed.\n'''
    (args.out/'README.md').write_text(notes)
    atomic_json(args.out/'COMPLETE.json', {'scope': 'Reduced exploratory statistical summary',
        'protocol_sha256': sha(root/'PROTOCOL.json'), 'lock_sha256': sha(root/'FINAL_LOCK.json'),
        'raw_hashes': hashes, 'script_sha256': sha(Path(__file__)), 'bootstrap_seed': 4909, 'bootstrap_draws': 5000,
        'outputs': {name: sha(args.out/name) for name in ['policy_metrics.csv','comparisons.csv','README.md']}})
    print(pd.DataFrame(comparisons)[['comparison','delta_score','ci95_low','ci95_high','p_Holm','decision']].to_string(index=False))
    print('Summary:', args.out)


if __name__ == '__main__':main()
