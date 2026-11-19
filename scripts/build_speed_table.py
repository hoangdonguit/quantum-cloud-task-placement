"""Aggregate existing validation sensitivity episodes; no inference or DOCX generation.
Input: protocol.json and per_workload.csv in --input. Output: exact mean CSV at --output.
Requires pandas from requirements.txt. Does not train or change source artifacts.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'results_summary/finalization_20261118/speed_sensitivity')
    parser.add_argument('--output', type=Path, default=ROOT / 'results_summary/release_20261118/speed_sensitivity_release.csv')
    args = parser.parse_args()
    protocol = json.loads((args.input / 'protocol.json').read_text())
    assert protocol['split'] == 'val' and not protocol['retraining']
    episodes = pd.read_csv(args.input / 'per_workload.csv')
    summary = episodes.groupby(['case', 'speed_multiplier', 'policy'])[['score', 'mean_T']].mean().reset_index()
    baseline = summary[summary.policy == 'SelectedBaseline'][['case', 'speed_multiplier', 'score']].rename(columns={'score': 'baseline_score'})
    summary = summary.merge(baseline, on=['case', 'speed_multiplier'], validate='many_to_one')
    summary['delta_vs_baseline'] = summary.score - summary.baseline_score
    columns = ['case', 'speed_multiplier', 'policy', 'score', 'delta_vs_baseline', 'mean_T']
    summary = summary[columns].sort_values(['case', 'speed_multiplier', 'policy'])
    assert len(summary) == 18 and not summary.isna().any().any()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False, float_format='%.17g')
    print(args.output)


if __name__ == '__main__':
    main()
