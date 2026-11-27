"""Compare the edited report's rounded numeric tables against verified CSV artifacts."""
import argparse,json,re
from pathlib import Path
import pandas as pd
from docx import Document
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--report',type=Path,default=ROOT/'docs/release_20261118/NT409_Project6.docx');ap.add_argument('--output',type=Path);a=ap.parse_args();d=Document(a.report);O=ROOT/'results_summary/finalization_20261118';matrix=pd.read_csv(O/'tables/matrix_21x15.csv').set_index('case');r=pd.read_csv(O/'tables/metrics_from_raw.csv').set_index(['case','policy']);c=pd.read_csv(O/'tables/selected_baseline_63.csv').set_index(['case','algo']);errors=[];checks=0
    for cs in matrix.index:
        baseline=pd.read_csv(ROOT/'results/official/ladder'/cs/'selected_baseline_test.csv')
        for metric in ['score','mean_T','mean_wait','mean_exec','mean_F','mean_frel']:
            r.loc[(cs,'SelectedBaseline'),metric+'_mean']=baseline[metric].mean()
    def case(s):return s.replace('int_','interaction_',1) if s.startswith('int_') else s
    def number(display,actual,where):
        nonlocal checks
        checks+=1;s=display.strip().replace('★','').replace('*','').strip().replace('−','-').replace(',','.').replace('×10^','e')
        try:
            if s.startswith('<'):
                assert actual<float(s[1:]);return
            parsed=float(s);mantissa,*exp=re.split('[eE]',s);digits=len(mantissa.split('.')[1]) if '.' in mantissa else 0
            tolerance=.5001*10**((int(exp[0]) if exp else 0)-digits)
            if abs(parsed-float(actual))>tolerance:errors.append(dict(where=where,shown=display,actual=float(actual),tolerance=tolerance))
        except Exception as ex:errors.append(dict(where=where,shown=display,error=str(ex)))
    # Table15 was inserted for speed sensitivity; later historical indices shift by one.
    table_at=lambda index:d.tables[index+1 if index>=15 and len(d.tables)==22 else index]
    headers={'DRLQ_GW':'DRLQ_GreedyWait','Fastest':'FastestNode','BestF':'BestFidelity','GWait':'GreedyWait','LeastQ':'LeastQueue','GFlow':'GreedyFlow','HQSpeed':'HybridQueueSpeed','HFQueue':'HybridFidelityQueue','HERatio':'HybridEfficiencyRatio','GScore':'GreedyScore'};stars=set()
    for ti in [4,5,6,7]:
        table=table_at(ti);names=[headers.get(x.text,x.text) for x in table.rows[0].cells]
        assert len(table.rows)==22
        for row in table.rows[1:]:
            cs=case(row.cells[0].text)
            for cell,p in zip(row.cells[1:],names[1:]):
                number(cell.text,matrix.loc[cs,p],f'matrix/{cs}/{p}')
                if '★' in cell.text or '*' in cell.text:stars.add((cs,p))
    expected={(cs,p) for cs,row in matrix.iterrows() for p in row.winner_by_mean.split(';')};assert stars==expected,(stars^expected)
    metrics=['score_mean','mean_T_mean','mean_wait_mean','mean_exec_mean','mean_F_mean','mean_frel_mean']
    for ti,cs in [(10,'base'),(11,'tasks_t600')]:
        for row in table_at(ti).rows[1:]:
            p=row.cells[0].text
            for cell,m in zip(row.cells[1:],metrics):number(cell.text,r.loc[(cs,p),m],f'{cs}/{p}/{m}')
    for row in table_at(16).rows[1:]:
        cs=case(row.cells[0].text);ref=c.loc[(cs,'DQN')]
        assert row.cells[1].text==('GreedyScoreTuned' if ref.baseline.startswith('GreedyScoreTuned') else ref.baseline)
        number(row.cells[3].text,ref.baseline_score,f'baseline/{cs}')
        if ref.baseline.startswith('GreedyScoreTuned'):
            shown_parameters=re.split(r'[;/]', row.cells[2].text)
            assert len(shown_parameters)==2, (cs, row.cells[2].text)
            for shown,actual in zip(shown_parameters,[ref['m'],ref['lambda']]):number(shown,actual,f'baseline_parameters/{cs}')
    for ti,cs_fixed in [(12,'rate_r0.5'),(17,None)]:
        for row in table_at(ti).rows[1:]:
            cells=[x.text for x in row.cells]
            if cs_fixed:algo=cells[0];ref=c.loc[(cs_fixed,algo)];nums=[(cells[1],ref.baseline_score),(cells[2],ref.score_mean),(cells[3],ref['diff'])];ci=cells[4];pv=cells[5]
            else:
                cs,algo=case(cells[0]),cells[1];ref=c.loc[(cs,algo)];nums=[(cells[2],ref.score_mean),(cells[3],ref['diff'])];ci=cells[4];pv=cells[5];assert cells[6].replace('H₀','H0')==ref.label
            for shown,actual in nums:number(shown,actual,f'comparison/{cs_fixed or cs}/{algo}')
            for shown,actual in zip(ci.strip('[]').split(';'),[ref.ci_lo,ref.ci_hi]):number(shown,actual,f'CI/{cs_fixed or cs}/{algo}')
            number(pv,ref.p_holm_seed_conditional,f'p/{cs_fixed or cs}/{algo}')
    for row in table_at(18).rows[1:]:
        cells=[x.text for x in row.cells];cs,p=case(cells[0]),cells[1]
        for shown,m in zip(cells[2:],['score_mean','score_seed_sd','score_workload_sd']):number(shown,r.loc[(cs,p),m],f'SD/{cs}/{p}/{m}')
    od=pd.read_csv(ROOT/'results_summary/post_submission_full_20261113/ood04_comparison.csv').set_index(['algo','baseline'])
    for row in table_at(13).rows[1:]:
        cells=[x.text for x in row.cells];ref=od.loc[(cells[0],{'F':'FrozenBase','R':'Retuned04'}[cells[1]])]
        number(cells[2],ref['diff'],'OOD_delta')
        for shown,actual in zip(cells[3].strip('[]').split(';'),[ref.ci_lo,ref.ci_hi]):number(shown,actual,'OOD_CI')
        number(cells[4],ref.p_holm6,'OOD_p')
    result={'report':str(a.report.relative_to(ROOT)),'scalar_checks':checks,'matrix_cells':315,'winner_markers_match_all15':True,'error_count':len(errors),'errors':errors,'scope':'numeric matrix,base/tasks diagnostics,selected baseline+parameters,63 deltas/CI/p/labels,DRL SD,OOD6; no claim of visual rendering'}
    if a.output:a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print(json.dumps(result,indent=2,ensure_ascii=False));assert not errors
if __name__=='__main__':main()
