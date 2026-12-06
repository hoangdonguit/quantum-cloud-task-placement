"""Check corrected export guard and legacy-builder refusal; no document creation."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import argparse,importlib.util,json,shutil,subprocess,sys

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();root=args.repo.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    spec=importlib.util.spec_from_file_location('current_table_export',root/'scripts/export_current_tables.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    path=out/'source';shutil.copytree(root/'results_summary/report_review_20261202/recomputed',path/'recomputed');module.validate_current_tables(path)
    comparison=path/'recomputed/primary/comparison.csv';original=comparison.read_bytes();checks={'valid_corrected_tables':True}
    for label,field,value in [('bad_count','label','lower'),('bad_placeholder','p_for_holm',0.)]:
        f=module.pd.read_csv(comparison);mask=(f.case=='width_w07')&(f.algorithm=='PPO')&(f.family=='main63');f.loc[mask,field]=value;f.to_csv(comparison,index=False)
        try:module.validate_current_tables(path)
        except ValueError:checks[label+'_rejected']=True
        else:raise AssertionError(label)
        comparison.write_bytes(original)
    legacy=subprocess.run([sys.executable,str(root/'scripts/build_current_report.py'),'--out',str(out/'must_not_exist.docx')],capture_output=True,text=True,env=os.environ.copy());assert legacy.returncode==2 and 'acknowledge-historical-statistics' in legacy.stderr;assert not (out/'must_not_exist.docx').exists();checks['legacy_default_refused_without_creating_docx']=True
    checks['scope']='CLI/statistical-schema tests only; no model evaluation or DOCX output';(out/'CHECKS.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
