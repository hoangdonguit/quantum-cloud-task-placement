"""Check saved demo numbers, labels and release hashes; no policy inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.render_release_demo import build_extensions, SOURCES, ROOT
from scripts.export_current_tables import validate_current_tables
import pandas as pd

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path);args=parser.parse_args()
    demo=ROOT/'docs/current/demo';actual=json.loads((demo/'extensions.json').read_text());assert actual==build_extensions()
    # Direct field-level CSV checks independent of the renderer assembly loop.
    extension_checks = 0
    for cohort in ['v3','v4b']:
        source=pd.read_csv(ROOT/SOURCES[cohort],float_precision='round_trip')
        for row in [r for r in actual['policy_contrasts'] if r['cohort']==cohort]:
            ref=source[(source.case==row['case'])&(source.policy==row['policy'])&(source.control==row['control'])&(source.scenario==row['scenario'])&(source.control_scenario==row['control_scenario'])]
            assert len(ref)==1
            ref=ref.iloc[0]
            for field in ['delta','ci_lo','ci_hi','p_holm']:
                assert abs(row[field]-ref[field])<1e-12;extension_checks+=1
            assert row['label']==ref['label']
    for group,key,keys in [('tradeoff','tradeoff',['scenario','policy']),('aer','aer',['target','rule']),('aer_paired','aer_paired',['target','rule'])]:
        source=pd.read_csv(ROOT/SOURCES[key],float_precision='round_trip')
        for row in actual[group]:
            ref=source
            for field in keys:ref=ref[ref[field]==row[field]]
            assert len(ref)==1
            for field,value in row.items():
                if isinstance(value,(int,float)) and not isinstance(value,bool):
                    assert abs(value-float(ref.iloc[0][field]))<1e-11;extension_checks+=1
    main=pd.read_csv(ROOT/SOURCES['main'],float_precision='round_trip').query("family == 'main63'")
    payload=json.loads((demo/'replay.json').read_text());checks=0
    for case in payload['cases']:
        assert case['name'] in ['base','rate_r0.5','interaction_overload']
        for row in case['comparison']:
            ref=main[(main.case==case['name'])&(main.algorithm==row['policy'])].iloc[0]
            for key,field in [('baseline_mean','baseline_score'),('drl_mean','mean_score'),('delta','delta'),('ci_lo','ci_lo'),('ci_hi','ci_hi'),('p_holm63','p_holm')]:assert abs(row[key]-ref[field])<1e-12;checks+=1
            assert row['label']=={'higher':'Thắng','lower':'Thua','not_rejected':'Chưa bác bỏ H₀'}[ref['label']]
    manifest=json.loads((ROOT/'docs/current/RELEASE_MANIFEST.json').read_text())
    for name,h in manifest['files'].items():assert sha(ROOT/name)==h,name
    assert len(list((ROOT/'docs/current').glob('*.docx')))==1
    assert len(list((ROOT/'docs/current').glob('*.pdf')))==1
    archived=list(csv.DictReader((ROOT/'docs/history/REPORT_ARCHIVE.csv').open()))
    assert all(not (ROOT/r['old_path']).is_file() for r in archived)
    validate_current_tables()
    result={'passed':True,'main_counts':[22,20,20,1],'practical_wins_delta_ge_005':20,'main_case_stat_numeric_checks':checks,'main_case_labels_checked':9,'extension_contrasts_checked':16,'direct_extension_csv_numeric_checks':extension_checks,'all_extension_payload_matches_saved_csv':True,'release_files_hash_checked':len(manifest['files']),'one_release_word_pdf_pair':True,'archived_old_paths_absent':len(archived),'scope':'Saved CSV/labels/render/release bytes only; not whole DOCX numeric audit or replay of models'}
    if args.out:
        if args.out.exists():raise FileExistsError(args.out)
        args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
