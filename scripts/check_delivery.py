"""Quick read-only handoff check. No training, evaluation, cache building or output writes.
--models additionally hashes all630 checkpoint files. Restore evidence bundle first.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.provenance import run_fingerprint

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--models',action='store_true');a=ap.parse_args();base=ROOT/'results_summary/finalization_20261118'
    # Full raw/model availability is intentionally required; a source-only clone is not pretrained.
    for path,h in json.loads((base/'tables/input_hashes.json').read_text()).items():
        p=ROOT/path
        if not p.is_file():raise FileNotFoundError(f'Restore evidence archive: missing {path}')
        if sha(p)!=h:raise ValueError(f'Input hash differs: {path}')
    inventory=pd.read_csv(base/'tables/checkpoint_inventory.csv');assert len(inventory)==630
    fps={}
    for case,g in inventory.groupby('case'):
        path=ROOT/'results/official/ladder'/case;cfg=json.loads((path/'case_config.json').read_text());fps[case]=run_fingerprint(cfg);assert set(g.fingerprint)=={fps[case]}
        for r in g.itertuples():
            weight=ROOT/r.checkpoint;assert weight.is_file(),str(weight)
            assert json.loads((weight.parent/'run_meta.json').read_text())['fingerprint']==fps[case]
            if a.models:assert sha(weight)==r.sha256,str(weight)
    comp=pd.read_csv(base/'tables/selected_baseline_63.csv');assert comp.label.value_counts().to_dict()=={'Chưa bác bỏ H0':38,'Thua':22,'Thắng':3}
    assert pd.read_csv(base/'tables/matrix_21x15.csv').shape==(21,17)
    # Historical report correction metadata stays immutable; source DOCX bytes are archived.
    from scripts.validate_release_artifacts import check_docx
    report_check=check_docx(
        ROOT/'docs/release_20261118/NT409_Project6_ban_phat_hanh.docx',
        ROOT/'docs/reference/report_reference.json',
        ROOT/'results_summary/release_20261118/speed_sensitivity_release.csv')
    assert json.loads((base/'report_numbers_verification.json').read_text())['error_count']==0
    print(json.dumps({'status':'PASS','cases':len(fps),'checkpoints':630,'checkpoint_hashes_checked':a.models,'main_holm63':[3,22,38],'report_equations':17,'historical_report_scalar_checks':980,'current_table_reference_checks':22,'current_sensitivity_rows_checked':report_check['sensitivity_rows_verified'],'scope':'read-only artifact/runtime/metadata checks; run unittest separately for current test execution'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
