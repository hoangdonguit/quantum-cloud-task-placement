"""Recompute from saved raw, cross-check statistics and package v4b evidence."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,json,importlib.util,shutil,hashlib,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from scripts.extension_v3.common import sha,read,atomic_json
OUT=Path(__file__).resolve().parent;ROOT=REPO/'results/extensions_20261205_highload_v4b'

def table(frame):
    f=frame.copy()
    for col in f.select_dtypes('number'):f[col]=f[col].map(lambda x:f'{x:.6g}')
    return '| '+' | '.join(f.columns)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in f.itertuples(index=False,name=None))+'\n'

def main():
    assert read(OUT/'checks/VERIFIED.json')['complete']
    spec=importlib.util.spec_from_file_location('corrected_summary',REPO/'results_summary/extension_v3_audit_20261205_v1/audit_summary_v2.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.OUTPUT=OUT/'recomputed';module.OUTPUT.mkdir(exist_ok=False)
    assert module.cohort(ROOT,'long',86);module.learning(ROOT)
    base=OUT/'recomputed/summary/long';c=pd.read_csv(base/'comparisons.csv');old=pd.read_csv(ROOT/'analysis/summary/long/comparisons.csv')
    for col in ['delta','seed_sd_delta','ci_lo','ci_hi','p_seed_conditional','p_holm']:
        assert np.allclose(c[col],old[col],atol=1e-13,rtol=1e-10)
    raw=pd.read_csv(base/'per_workload_repeat_means.csv');pvalues=[]
    for _,r in c.iterrows():
        def matrix(s,p):
            return raw[(raw.scenario==s)&(raw.policy==p)].pivot(index='training_seed',columns='workload_seed',values='score').sort_index().sort_index(axis=1).to_numpy()
        d=matrix(r.scenario,r.policy)-matrix(r.control_scenario,r.control)
        v=stats.ttest_1samp(d.mean(axis=1),0).pvalue;assert np.isclose(v,r.p_seed_conditional,rtol=1e-10,atol=1e-30);pvalues.append(v)
    # Independently implement Holm from sorted p values rather than call production helper.
    for family,g in c.groupby('family'):
        order=g.p_for_holm.sort_values(kind='stable');running=0.
        for rank,(index,p) in enumerate(order.items()):
            running=max(running,min(1.,p*(len(order)-rank)));assert np.isclose(running,c.loc[index,'p_holm'],atol=1e-15)
    counts=c.groupby(['family','label']).size().rename('comparisons').reset_index();counts.to_csv(OUT/'family_counts.csv',index=False)
    metrics=pd.read_csv(base/'metrics_mean_sd.csv');wide=metrics.pivot(index=['scenario','policy'],columns='metric',values='mean').reset_index();wide.to_csv(OUT/'metrics_display.csv',index=False,float_format='%.17g')
    chosen=wide[(wide.policy.isin(['PPO','PPO_frozen','local_bids','global_bids','categorical','SelectedBaseline','FrozenBaseline']))].copy()
    chosen=chosen[['scenario','policy','score','mean_T','mean_wait','mean_exec','p95_T','p99_T','mean_F','mean_frel','fallbacks','WAIT']]
    chosen.to_csv(OUT/'priority_metrics.csv',index=False,float_format='%.17g')
    verification=read(OUT/'checks/VERIFIED.json');elapsed=verification['elapsed_seconds']/3600
    selection=read(ROOT/'baseline_validation/long_rate10_tasks600/SELECTION.json')['selected']
    text=f'''# Kết quả tải cao v4b đã kiểm toán

## Phạm vi và mức kiểm chứng

Đủ60model (6nhóm×10seed), cùng500.096bước/model, ba mốc49.152/250.112/500.096trên cùng quỹ đạo. Đã kiểm180checkpoint bằngSHA, đọc tensor, optimizer, số bước và chiều observation3039. Đủ86tệp evaluation,113.000hàng raw:70model-condition×500workload×3repeat và16heuristic-condition×500workload. Không có train/evaluation/Aer/inference mới trong lượt audit. Không coi kiểm tensor/hash là replay inference.

Đã xác minh đúng grid, khóa model, source/protocol/bankhash, rawhash, duplicatekey, seed/repeat và fingerprint ghép cặp. Baseline được tính lại argmax từ validation. Thống kê tính lại từ raw, khớp bảng runner. p-value kiểm chéo bằngscipy.ttest_1samp;Holm kiểm bằng triển khai độc lập. CI tái tạo bằngscript đã kiểm toán từv3, không phải triển khaiCIđộc lập thứ hai.

## Thiết kế

Arrival1task/s,600task/episode,5node giữ profile nhưv3. Mỗi nhóm10seed5400–5409. Workload98000–98499, stochasticpolicy3repeat. Bernoullibids vàuniformarbiter phù hợp train. PPOFIFO còn được đánh giá frozen trongdowntime. BaselineFIFO/downtime làGreedyScoreTuned(m=0,5;lambda=1),baselineSJF làGreedyFlow, đều chọn từvalidation.

Reward/score thuộc môi trườngsự kiện: trung bình chất lượng tương đối trừ phạt thời gianlog,beta1,time_scale120s. Scorekhông bị chặn[0,1], giá trị âm là hợp lệ. F/f_rel làproxy, không phải statefidelity đo bằngAer.

Ngân sách500k được khóa theo tài nguyên trước đánh giá. Đây là nghiên cứu thăm dò sau khi đã xem kết quảv3, dùng lại nhóm mạch/seed. Không gọi là xác nhận mù hoặc suy ra tác động riêng arrival bằng so trực tiếpv3(1M)–v4b(500k).

## Kết quả các phép so

Delta=policy−control. Testtheo10trung bình trainingseed, điều kiện trên500workload. Repeatđược lấy trung bình trước. CI95%crossedbootstrap5000theoseed/workload, chưa hiệu chỉnh. pđãHolm riêng từng họv4b:queue1/adaptation1/cooperative2/baseline8. Prefixlong_*trongCSVchỉ lànhãn lưu, khônggộp với họv3cùng tên. Ngưỡng|delta|≥0,005xét đối xứng. Không bác bỏH0 không chứng minh tương đương.

'''
    text+=table(c[['policy','scenario','control','control_scenario','delta','ci_lo','ci_hi','p_holm','label']])
    text+='''
SJF cao hơnFIFO vềscore,delta+0,794494 vàCI[0,744075;0,850684]. Đây là hai agent được train/evaluate riêng theo discipline, không phải chỉ thay hàng đợi cho cùng checkpoint.

Traintrongdowntime códelta+0,015339 soPPOFIFO frozen nhưngCI[−0,056703;0,084331],p=0,7004:chưa đủ bằng chứng cải thiện. Local−global≈+0,000343 vàlocal−categorical≈−0,002565,đều chưa bác bỏH0vàkhông đạt ngưỡng0,005theopointestimate. Không có bằng chứng localbids tốt hơncontrol.

Tất cả8phép so với baseline đều thấp hơn có ý nghĩa và độ lớn vượt0,005. SJF tốt hơnFIFO không đồng nghĩa đánh bại heuristicSJF đãtinhchỉnh. Giữ các kết quả bất lợi này. Main22/20/20/1 vàv3 không thay đổi.

## Metrics và đánh đổi

Các số là trung bình sau lấy meanrepeat, rồi cân bằngmodelseed/workload. T,wait,exec,p95,p99 cóđơnvịgiây. p95/p99 là trung bình phân vị trong từngepisode, không phải phân vị của mọi task gộp. F/f_rel/score không cóđơnvị. Fallback vàWAIT làsố lượt/episode, không tự gắn nhãn tỷ lệ hoặc p-value. SDseed vàSDworkloadcó trongmetrics_mean_sd.csv;heuristic chỉmộtpolicy cốđịnh nênSDtrainingseed khôngápdụng.

'''+table(chosen)+f'''
## Thời gian và giới hạn

Elapsedđến hết evaluation:{elapsed:.4f}giờ, khoảng3giờ52phút. Đây là walltime với6worker, không phải tổngworkerCPUtime. Chạy đủ30.005.760bước train, không cộng trùngmilestone. Không có failure tronglogphase.

Localbids dùngactorchia sẻtham số,critic toàncụcvàarbiter tập trung, khôngphảiMAPPO. Controlkhác sốtham số/thôngtin/cơchếhànhđộng, nên khôngquy mọi chênhlệchcho riêngđatáctử. Downtimeschedule giữ nhưv3, không chứng minh thíchnghi với mọi lỗi phầncứng. Calibration tĩnh, observation khai báoquan sátmộtphần, khôngxác thực runtime19,95bằngphầncứng.

Không cần train/evaluation lại để đủ thiết kế. Việc tiếp theo:biên tập bảng và giải thích vào báo cáo khi người dùng yêu cầu. DOCX/PDFchưa chỉnh, khôngstage/commit/push.
'''
    (OUT/'RESULTS_REVIEW.md').write_text(text)
    (OUT/'REPORT_INSERTS.md').write_text('# Nội dung đề xuất bổ sung báo cáo\n\n'+text)
    (OUT/'README.md').write_text('''# Bằng chứng v4b hiện hành

Nguồn:results/extensions_20261205_highload_v4b. ĐọcRESULTS_REVIEW.md trước. Phân biệt vớiv3đãkiểm toán riêng, không thay main22/20/20/1.

Tái tạo:chạyverify_saved.py --repo /path/repo --root /path/v4b --out /new/checks. build_review.py ghi thư mụcđầu ra cốđịnh và từchối nếurecomputedđãtồn tại, cầnđổiđích trongbảnsao nếu tái tạo. summary_engine_v3.py lànguồn tínhbảng,được khóaSHAtrongmanifest.

ZIPkhôngchứacheckpointweights,bankNPZhaytoànbộraw. Muốntái tính từrawcầnrepo/môi trườngnt409-v2, v4bartifactgốc và calibration/corpusparent theoPROTOCOL_LOCK. Các nguồn ngoàiZIPcóđườngdẫn/hashtrongmetadata vàchecks/raw_checks.csv. Khôngtuyênbốbackupngoàimáy. KhôngchạyfileRUN_COMMANDSnhưscriptliênhoàn,vìnóchỉlàdanhmụclệnh.
''')
    for name in ['PROTOCOL.json','PROTOCOL_LOCK.json','RESOURCE_PLAN.json','BUDGET_SELECTION.json','long_EVALUATION_PROTOCOL.json','long_EVALUATION_LOCK.json','long_INPUTS_LOCK.json','START.json','PHASE_TIMES.jsonl','CAMPAIGN_PLAN.md','RUN_COMMANDS.sh']:
        d=OUT/'metadata'/name;d.parent.mkdir(exist_ok=True);shutil.copy2(ROOT/name,d)
    shutil.copy2(REPO/'results_summary/extension_v3_audit_20261205_v1/audit_summary_v2.py',OUT/'summary_engine_v3.py')
    for name in ['highload_500k.py','manage.py']:
        shutil.copy2(REPO/'scripts/extension_v4'/name,OUT/name)
    atomic_json(OUT/'FINAL_CHECKS.json',{'verified_saved_artifacts':True,'recomputed_statistics_match_runner':True,'p_and_holm_independent_crosscheck':True,'new_experiments_this_audit':False,'docx_pdf_modified':False,'counts':verification})
    files={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['MANIFEST.json','SHA256SUMS'] and p.suffix not in ['.zip','.pyc'] and '__pycache__' not in str(p)}
    atomic_json(OUT/'MANIFEST.json',{'version':'v4b-audit-v1','sources_root':str(ROOT.relative_to(REPO)),'files':files})
    files['MANIFEST.json']=sha(OUT/'MANIFEST.json')
    (OUT/'SHA256SUMS').write_text(''.join(f'{h}  {p}\n' for p,h in sorted(files.items())))
    archive=OUT/'NT409_highload_v4b_audited_20261205.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in list(files)+['SHA256SUMS']:z.write(OUT/name,name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,h in files.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    print('ZIP',archive,'SHA256',sha(archive),'bytes',archive.stat().st_size)
    print(chosen[['scenario','policy','score','mean_T','mean_frel']].to_string(index=False))

if __name__=='__main__':main()
