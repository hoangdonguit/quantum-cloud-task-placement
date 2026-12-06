"""Render the offline NT409 release demo from saved replay and audited CSVs.

No training, policy inference, evaluation or Aer. Replay bytes are never changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TITLE = 'Task Placement Policies: Heuristics versus Deep Reinforcement Learning'
SOURCES = {
    'main': 'results_summary/report_review_20261202/recomputed/primary/comparison.csv',
    'v3': 'results_summary/extension_v3_audit_20261205_v1/recomputed/summary/long/comparisons.csv',
    'v4b': 'results_summary/extension_v4b_audit_20261205_v1/recomputed/summary/long/comparisons.csv',
    'budgets': 'results_summary/final_analysis_check_20261205_v1/cohort_budgets.csv',
    'tradeoff': 'results_summary/extension_v4b_audit_20261205_v1/priority_metrics.csv',
    'aer': 'results_summary/final_analysis_check_20261205_v1/aer_target_selection_summary.csv',
    'aer_paired': 'results_summary/final_analysis_check_20261205_v1/aer_paired_cluster_contrasts.csv',
}
LABELS = {'higher': 'Cao hơn', 'lower': 'Thấp hơn', 'not_rejected': 'Chưa bác bỏ H₀', 'not_testable': 'Không kiểm định được'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def records(frame):
    return json.loads(frame.to_json(orient='records',double_precision=15))

def build_extensions():
    frames = {key: pd.read_csv(ROOT / name, float_precision='round_trip') for key, name in SOURCES.items()}
    main = frames['main'].query("family == 'main63'")
    counts = {k: int(main.label.eq(k).sum()) for k in LABELS}
    assert counts == dict(zip(LABELS, [22,20,20,1]))
    rows=[];baseline=[]
    for cohort in ['v3','v4b']:
        frame=frames[cohort]
        for row in records(frame[~frame.family.eq('long_baseline')]):
            row.update(cohort=cohort,display_label=LABELS[row['label']]);rows.append(row)
        g=frame[frame.family.eq('long_baseline')]
        baseline.append({'cohort':cohort,**{k:int(g.label.eq(k).sum()) for k in LABELS},'comparisons':len(g)})
    a=frames['aer'];a=a[a.rule.isin(['validation_selected_fixed','proxy_layout_gate_only','proxy_layout_with_readout'])]
    return {'title':TITLE,'main_counts':counts,'main_n':len(main),
            'main_by_algorithm':records(main.groupby(['algorithm','label']).size().rename('count').reset_index()),
            'practical_wins':int((main.label.eq('higher') & main.delta.ge(.005)).sum()),
            'not_testable':records(main[main.label.eq('not_testable')][['case','algorithm','label','p_for_holm']]),
            'budgets':records(frames['budgets']), 'policy_contrasts':rows,'baseline_counts':baseline,
            'tradeoff':records(frames['tradeoff'].query("scenario == 'sjf' and policy in ['PPO','SelectedBaseline']")),
            'aer':records(a),'aer_paired':records(frames['aer_paired']),
            'sources':{key:{'path':name,'sha256':sha(ROOT/name)} for key,name in SOURCES.items()}}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'docs/current/demo')
    args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    canonical=ROOT/'docs/current/demo';replay_path=canonical/'replay.json';payload=json.loads(replay_path.read_text())
    ext=build_extensions();template=(canonical/'template.html').read_text()
    main_frame=pd.read_csv(ROOT/SOURCES['main'],float_precision='round_trip').query("family == 'main63'")
    for case in payload['cases']:
        for row in case['comparison']:
            reference=main_frame[(main_frame.case==case['name'])&(main_frame.algorithm==row['policy'])].iloc[0]
            for target,source in [('baseline_mean','baseline_score'),('drl_mean','mean_score'),('delta','delta'),('ci_lo','ci_lo'),('ci_hi','ci_hi'),('p_holm63','p_holm')]:
                assert abs(row[target]-reference[source])<1e-12,(case['name'],target)
            assert row['label']=={'higher':'Thắng','lower':'Thua','not_rejected':'Chưa bác bỏ H₀','not_testable':'Không kiểm định được'}[reference['label']]
    if out.resolve()!=canonical.resolve():
        (out/'replay.json').write_bytes(replay_path.read_bytes());(out/'template.html').write_text(template)
    extra=json.dumps(ext,ensure_ascii=False,allow_nan=False,indent=2)
    (out/'extensions.json').write_text(extra+'\n')
    html=template.replace('/*REPLAY_DATA*/ null',json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)).replace('/*EXTENSIONS_DATA*/ null',extra)
    (out/'index.html').write_text(html)
    provenance=json.loads((canonical/'provenance.json').read_text())
    provenance['release_render']={'script':'scripts/render_release_demo.py','script_sha256':sha(Path(__file__)),
        'replay_sha256':sha(replay_path),'template_sha256':sha(out/'template.html'),'extensions_sha256':sha(out/'extensions.json'),
        'sources':ext['sources'],'scope':'Offline render of saved traces and audited CSV; no new inference or experiment'}
    (out/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    (out/'COMPLETE.json').write_text(json.dumps({'title':TITLE,'html_sha256':sha(out/'index.html'),'replay_sha256':sha(out/'replay.json'),'extensions_sha256':sha(out/'extensions.json'),'scope':'Rendered and numeric-source checked; browser validation recorded separately'},ensure_ascii=False,indent=2)+'\n')
    print('Rendered offline release demo; main22/20/20/1; traces unchanged;16extensioncontrasts.')

if __name__=='__main__':main()
