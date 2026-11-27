"""Check generated result tables and their raw provenance, without inference.

This is artifact acceptance, not report/PDF acceptance or proof of physical truth.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd

from experiments.baseline_tuning import holm
from rebuild.final import load_lock
from rebuild.io import atomic_json, sha
from scripts.rebuild import checked


def comparisons(path, expected):
    frame = pd.read_csv(path)
    counts = frame.groupby('family').size().to_dict() if 'family' in frame else frame.groupby('study').size().to_dict()
    if counts!=expected:raise RuntimeError(f'Correction family sizes differ: {path}: {counts}')
    if not np.isfinite(frame[['delta','ci_lo','ci_hi','p_holm']].to_numpy()).all():
        raise RuntimeError(f'Nonfinite comparison: {path}')
    if (frame.ci_lo>frame.ci_hi).any():raise RuntimeError('Reversed CI')
    if not np.allclose(frame.delta,frame.mean_score-frame.baseline_score if 'baseline_score' in frame else frame.mean_score-frame.control_score,atol=1e-12,rtol=0):
        raise RuntimeError('Delta sign/value mismatch')
    group = 'family' if 'family' in frame else 'study'
    for _,indices in frame.groupby(group).groups.items():
        if not np.allclose(frame.loc[indices,'p_holm'],holm(frame.loc[indices,'p_seed_conditional'].to_numpy()),atol=1e-12,rtol=0):
            raise RuntimeError('Holm values differ from raw p-values')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root','aux','external','out']:parser.add_argument('--'+name,required=True,type=Path)
    args = parser.parse_args()
    root,protocol = checked(args.root)
    load_lock(root,protocol)
    from scripts.rebuild_external import verify
    external,external_protocol,_,_ = verify(args.external)
    load_lock(external,external_protocol)
    for label,source,manifest_key in [('primary',root,'raw_files'),('auxiliary',args.aux,'files'),('external',external,'raw_files')]:
        folder = args.out/label
        json.loads((folder/'COMPLETE.json').read_text())
        manifest = json.loads((folder/'INPUT_MANIFEST.json').read_text())
        for name,digest in manifest[manifest_key].items():
            if sha(source/name)!=digest:raise RuntimeError(f'Raw changed: {source/name}')
        if label!='auxiliary':
            matrix = pd.read_csv(folder/'matrix_21x15.csv',index_col=0,float_precision='round_trip')
            numeric = matrix.drop(columns='winner_by_mean')
            if numeric.shape!=(21,15) or numeric.index.duplicated().any() or not np.isfinite(numeric.to_numpy()).all():
                raise RuntimeError('Invalid21x15 matrix')
            for case,row in numeric.iterrows():
                if matrix.loc[case,'winner_by_mean']!=';'.join(row.index[row==row.max()]):
                    raise RuntimeError('Winner-by-mean label mismatch')
    comparisons(args.out/'primary/comparison.csv',{'main63':63,'original189':189})
    comparisons(args.out/'auxiliary/comparison.csv',{'components':9,'features':36,'gamma':6,'beta':6,
                'speed_retraining':6,'estimate_noise':6,'stress':126})
    comparisons(args.out/'external/comparison.csv',{'external_retuned63':63,'external_original189':189})
    frozen = pd.read_csv(args.out/'external/comparison_frozen_external63.csv')
    if len(frozen)!=63 or not np.allclose(frozen.p_holm,holm(frozen.p_seed_conditional.to_numpy()),atol=1e-12,rtol=0):
        raise RuntimeError('External frozen Holm63 mismatch')
    scope = json.loads((args.out/'external/EXTERNAL_SCOPE.json').read_text())
    for case,digest in scope['frozen_raw'].items():
        if sha(external/'confirmation'/case/'FrozenBaseline_seed-1/per_workload.csv')!=digest:
            raise RuntimeError('External frozen raw changed')
    curves = json.loads((args.out/'curves/COMPLETE.json').read_text())
    if curves['jobs']!=630:raise RuntimeError('Learning curve job coverage differs')
    for name,digest in curves['inputs'].items():
        if sha(root/name)!=digest:raise RuntimeError('Learning curve input changed')
    outputs = {str(p.relative_to(args.out)):sha(p) for p in sorted(args.out.rglob('*')) if p.is_file()}
    atomic_json(root/'RESULTS_CHECK.json',{'artifact_checks_passed':True,'outputs':outputs,
                'primary_lock':sha(root/'FINAL_LOCK.json'),'external_lock':sha(external/'FINAL_LOCK.json'),
                'report_review_pending':True,'physical_validity_claimed':False})
    print('Result provenance, matrices, delta signs and separate Holm families passed.',flush=True)


if __name__=='__main__':
    main()
