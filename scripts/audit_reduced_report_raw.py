"""Independent raw/statistical checks for the reduced extension report tables.

No model evaluation, selection, training or original artifact mutation.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/extensions_20261201_reduced_study_v1'
SUMMARY = ROOT / 'results_summary/extensions_20261201_reduced_study_v1/analysis_v1'
OUT = ROOT / 'results_summary/report_review_20261202/REDUCED_RAW_AUDIT.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crossed_bounds(values):
    rng = np.random.default_rng(4909)
    samples = []
    rows, cols = values.shape
    for _ in range(50):
        row_indices = rng.integers(rows, size=(100, rows))
        col_indices = rng.integers(cols, size=(100, cols))
        for selected_rows, selected_cols in zip(row_indices, col_indices):
            row_weights = np.bincount(selected_rows, minlength=rows)
            col_weights = np.bincount(selected_cols, minlength=cols)
            samples.append(row_weights @ values @ col_weights / (rows * cols))
    return np.quantile(samples, [.025, .975])


def main():
    protocol = json.loads((SOURCE / 'PROTOCOL.json').read_text())
    complete = json.loads((SOURCE / 'evaluation/COMPLETE.json').read_text())
    assert complete['lock_sha256'] == sha(SOURCE / 'FINAL_LOCK.json')
    raw = {}
    for name, expected in complete['files'].items():
        path = SOURCE / 'evaluation' / name
        assert sha(path) == expected
        frame = pd.read_csv(path, float_precision='round_trip')
        assert frame.workload_seed.tolist() == protocol['evaluation_workloads']
        assert not frame.workload_seed.duplicated().any()
        raw[name[:-4]] = frame
    assert len(raw) == 46
    def values(scenario, policy, metric='score'):
        if policy in ['PPO', 'local_bids', 'global_bids', 'categorical']:
            return np.stack([raw[f'{scenario}__{policy}__{seed}'][metric].to_numpy()
                             for seed in protocol['training_seeds']])
        return np.broadcast_to(raw[f'{scenario}__{policy}__heuristic'][metric].to_numpy(), (5,100))
    errors = []
    for row in pd.read_csv(SUMMARY/'policy_metrics.csv').itertuples():
        for metric in protocol['metrics']:
            matrix = values(row.scenario, row.policy, metric)
            errors.extend([abs(matrix.mean()-getattr(row,metric+'_mean')),
                           abs(matrix.mean(axis=0).std(ddof=1)-getattr(row,metric+'_sd_workload_means'))])
            expected = getattr(row, metric+'_sd_training_seed_means')
            if not pd.isna(expected):
                errors.append(abs(matrix.mean(axis=1).std(ddof=1)-expected))
        if row.policy in ['PPO','local_bids','global_bids','categorical']:
            fraction=(values(row.scenario,row.policy,'fallbacks')/values(row.scenario,row.policy,'completed_tasks')).mean()
            errors.append(abs(fraction-row.mean_fallback_fraction_per_task))
    specifications = [(('sjf','PPO'),('fifo','PPO')),
        (('fifo','local_bids'),('fifo','global_bids')),
        (('fifo','local_bids'),('fifo','categorical')),
        (('fifo','PPO'),('fifo','SelectedBaseline')),
        (('sjf','PPO'),('sjf','SelectedBaseline')),
        (('downtime','PPO'),('downtime','SelectedBaseline')),
        (('downtime','PPO'),('downtime','FrozenBaseline'))]
    comparisons = pd.read_csv(SUMMARY/'comparisons.csv')
    probabilities = []
    for row, (left, right) in zip(comparisons.itertuples(), specifications):
        difference = values(*left)-values(*right)
        means = difference.mean(axis=1)
        sd = means.std(ddof=1)
        assert sd > 0
        probability = 2*t.sf(abs(means.mean())/(sd/np.sqrt(5)),df=4)
        bounds = crossed_bounds(difference)
        probabilities.append(probability)
        errors.extend(abs(np.array([means.mean(),sd,*bounds,probability])-
                          [row.delta_score,row.seed_sd_delta,row.ci95_low,row.ci95_high,row.p_raw]))
    for family in comparisons.family.unique():
        indices=np.flatnonzero(comparisons.family.eq(family))
        order=indices[np.argsort(np.array(probabilities)[indices])]
        adjusted=np.minimum(1,np.maximum.accumulate(np.array(probabilities)[order]*np.arange(len(order),0,-1)))
        errors.extend(abs(adjusted-comparisons.iloc[order].p_Holm.to_numpy()))
    assert max(errors)<1e-12
    assert np.array_equal(values('downtime','SelectedBaseline'),values('downtime','FrozenBaseline'))
    selection = json.loads((SOURCE/'BASELINE_SELECTION.json').read_text())
    assert selection['selected']['fifo']['policy']==selection['selected']['downtime']['policy']
    OUT.write_text(json.dumps({'scope':'Independent aggregation and weighted crossed bootstrap, not full replay',
        'raw_files':len(raw),'raw_rows':sum(len(frame) for frame in raw.values()),
        'training_seeds':protocol['training_seeds'],'workloads':len(protocol['evaluation_workloads']),
        'contrasts':7,'max_absolute_statistic_error':float(max(errors)),
        'downtime_frozen_retuned_raw_identical':True,'same_selected_policy':selection['selected']['fifo']['policy'],
        'raw_hashes':complete['files'],'script_sha256':sha(Path(__file__))},ensure_ascii=False,indent=2)+'\n')
    print(OUT, 'PASS',max(errors))


if __name__ == '__main__':
    main()
