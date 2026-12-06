"""Build Vietnamese review and portable evidence from verified saved results."""
from pathlib import Path
import datetime,hashlib,json,shutil,zipfile
from zoneinfo import ZoneInfo
import pandas as pd
R=Path(__file__).resolve().parent;ROOT=R.parents[1];SOURCE=ROOT/'results/extensions_20261204_v3';V=json.loads((R/'independent_checks_verified/VERIFIED.json').read_text());CHECK=json.loads((R/'recomputed/RESULTS_CHECK.json').read_text());assert V['complete'] and CHECK['all_planned_results_complete']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def md(f):
 def fmt(v):return f'{v:.6g}' if isinstance(v,float) else str(v)
 return '| '+' | '.join(f.columns)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v).replace('|','/') for v in row)+' |' for row in f.itertuples(index=False,name=None))+'\n'
ph=pd.read_csv(R/'independent_checks_verified/phase_elapsed.csv');start=json.loads((SOURCE/'START.json').read_text())['started_unix'];tz=ZoneInfo('Asia/Ho_Chi_Minh');local=lambda s:datetime.datetime.fromtimestamp(s,tz).strftime('%d/%m/%Y %H:%M:%S');phase=ph[['phase','elapsed_seconds','completed','planned']].copy();phase['elapsed_minutes']=phase.elapsed_seconds/60;phase=phase.drop(columns='elapsed_seconds');phase.to_csv(R/'phase_times_display.csv',index=False)
summary=[]
for cohort in ['short','long']:
 c=pd.read_csv(R/'recomputed/summary'/cohort/'comparisons.csv')
 for family,f in c.groupby('family'):
  summary.append({'cohort':cohort,'family':family,'comparisons':len(f),**{k:int((f.label==k).sum()) for k in ['higher','lower','not_rejected','not_testable']},'positive_practical_and_significant':int(((f.label=='higher')&(f.delta>=.005)).sum()),'negative_practical_and_significant':int(((f.label=='lower')&(f.delta<=-.005)).sum())})
counts=pd.DataFrame(summary);counts.to_csv(R/'new_family_counts.csv',index=False);long=pd.read_csv(R/'recomputed/summary/long/comparisons.csv');selected=long[long.family!='long_baseline'][['case','scenario','policy','control_scenario','control','delta','ci_lo','ci_hi','p_holm','label']];aer=pd.read_csv(R/'recomputed/summary/aer/selection_summary_cluster_ci.csv');aerconfirm=aer[aer.split=='confirmation'][['rule','n_logical_clusters','n_pairs','accuracy','regret','regret_ci_lo','regret_ci_hi','max_regret']];aerconfirm.to_csv(R/'aer_confirmation_selection_display.csv',index=False)
body=f'''# Kết quả kiểm tra campaign NT409 v3

## Kết luận về việc đã chạy xong hay chưa

**Phần train, evaluation và Aer theo kế hoạch đã hoàn tất thật. Kiểm toán dữ liệu lưu và tổng hợp v2 đã qua. Không cần train hoặc evaluation nối tiếp để đủ coverage đã khai báo.**

Việc không còn worker tự nó không chứng minh hoàn tất. Kết luận ở đây dựa trên đủ grid case/algorithm/seed, checkpoint, số bước thật trong model, optimizer state, hash, raw key/repeat/fingerprint và log từng phase. Không dựa riêng vào COMPLETE. Lượt audit này không chạy lại inference, training hoặc Aer.

| Hạng mục | Bằng chứng đã kiểm |
|---|---|
| Trajectory dài mới |180/180, ba kịch bản × sáu cell × 10 seed |
| Mốc ngân sách |Đủ 180 checkpoint tại mỗi mốc49.152,250.112,1.000.064, tổng540snapshot. Không phải540trainingrun độc lập |
| Ngân sách cuối |Validation chọn1.000.064bước. Tổng tương tác180.011.520bước, không cộng trùng các milestone |
| Expanded ngân sách ngắn |Đủ120checkpoint cũ49.152bước, đủ172tệp evaluation gồm model-condition và heuristic |
| Evaluation dài |258/258tệp,500workload và3repeat cho policy ngẫu nhiên. Tổng339.000hàng raw, chưa tính diagnostic |
| Expanded evaluation |17.200hàng raw,100workload, chế độ deterministic theo protocol riêng |
| Chẩn đoán arbiter |240/240tệp,6.000episode validation, đủ2×2 và grid seed/case |
| Aer mới |636/636cấu hình duy nhất,106mạch nguồn,198validation/438confirmation. Đúng3backend,logical3/5/7,ISA/actual7 |
| Checkpoint kiểm byte |660generation:540mốc mới và120checkpoint Expanded. Đọc tensor/optimizer/steps, không gọi đó là replay inference |

Nguồn: independent_checks_verified/VERIFIED.json và các CSV checkpoint_checks/raw_checks/diagnostic_checks/baseline_validation_checks. Bộ chính lịch sử22/20/20/1 không thay đổi.

## Vì sao xong nhanh hơn ước lượng?

Bắt đầu {local(start)}. Phase cuối kết thúc {local(V['last_phase_finished_unix'])}. Tổng elapsed **{V['actual_elapsed_seconds_including_safe_stop_resume']/3600:.4f}giờ**, khoảng9giờ33phút, có tính lần smoke-stop/resume.

- Tổng elapsed của ba phase train là{ph[ph.phase.str.startswith('long_train')].elapsed_seconds.sum()/3600:.4f}giờ. Đây là thời gian trôi qua khi6worker cùng chạy, không phải tổng worker time.
- Evaluation dài:{ph[ph.phase=='long_confirmation'].elapsed_seconds.iloc[0]/3600:.4f}giờ.
- Dự báo16,47giờ là dự báo tài nguyên có hệ số an toàn1,2cho train và1,5cho evaluation, có thêm dự phòng kiểm toán/đóng gói. Probe ngắn còn gồm khởi tạo/nạp bank/model, chi phí cố định ấy không tăng tuyến tính theo số bước. Do đó dự báo thận trọng cao hơn thực tế là có thể xảy ra.
- 24giờ là trần ngân sách, không phải bắt buộc chạy đủ24giờ. Không có bằng chứng cohort bị cắt xuống49k hoặc250k: đủ540marker và model.num_timesteps/steps xác nhận mốc cuối đã đạt.
- Training là mô phỏng hàng đợi và mạngMLP nhỏ trênCPU. Không phải mô phỏng mạch lượng tử/Aer ở từng bước training.

'''+md(phase)+'''
## Lỗi partial_pending đã được xác định và sửa như thế nào?

Trong source đã khóa scripts/extension_v3/summarize.py, tham số expected ban đầu là số tệp172/258. Bên trong vòng đọc raw, tên expected bị gán lại thành danh sách fingerprint. Cuối hàm, len(paths)==expected luôn sai kiểu, nên short/long bị báo chưa đủ và không đi tới bước thống kê. Đây là lỗi tổng hợp/checker, không thay model, số bước hay score raw.

Giữ nguyên source đã khóa và kết quả tổng hợp sai để truy vết. Bản audit_summary_v2.py đổi tên expected_file_count/expected_fingerprints và chuyển mọi output sang thư mục mới. Công thức thống kê không đổi. Đã có regression test cho chính lỗi shadow biến, trường hợp t-test suy biến và Holm. Không sửa raw, checkpoint, protocol/lock, hoặc chọn lại model/baseline bằng test.

Hai exit−15 trong failure log thuộc smoke-stop ban đầu. Cả hai job đã được chạy nối và có raw hoàn tất đủ100workload. Grid exact-case không thiếu chúng. Failure log được giữ, không xóa để làm đẹp trạng thái.

## Kết quả thực nghiệm mới

Các họ short và long được hiệu chỉnh riêng. Không hòa vào main63 hoặc các họ lịch sử. Delta=policy−control, ghép đúngscenario và training seed. Meanrepeat trước khi tính workload/seed mean. t-test theo10seedmean, điều kiện trên panelworkload. CI95%crossedbootstrap5.000theoseed/workload, chưa hiệu chỉnh. p đãHolm theo họ. Ngưỡng|delta|≥0,005 là quy ước đã khai báo, xét cả hai phía.

'''+md(counts)+'''
### Cohort dài

'''+md(selected)+'''
Diễn giải được phép:

- PPO được train/evaluate vớiSJF đạt score cao hơn PPO được train/evaluate vớiFIFO ở cả ba case sauHolm. Đây là so hệ thống/agent train riêng dưới hai discipline, không phải chỉ thay queue cho một model frozen.
- PPO train trongdowntime chưa cho thấy cải thiện có ý nghĩa so PPOFIFO frozen khi cùng đánh giádowntime ở cả ba case. Chưa bác bỏH0 không chứng minh tương đương hoặc vô ích.
- Local bids thua global bids và categorical ở hai case60task. TạiT600 chưa bác bỏH0 cho hai đối chiếu đó. Không có bằng chứng local multi-agent tốt hơn các control hiện có.
- So heuristic mạnh đã tinh chỉnh đúngscenario:18/24phép so dài thấp hơn,6/24chưa bác bỏ, không có trường hợp cao hơn có ý nghĩa. Giữ toàn bộ kết quả bất lợi này, không tăng train/seed để cố tạo thắng.
- Short: SJF cao hơnFIFO ở2case. Local bids thấp hơn cả2control ở2case. Nhánh thích nghi downtime chưa bác bỏH0;16so strong baseline đều thấp hơn.

Không quy khác biệt short→long riêng cho ngân sách. Short dùng cohort4300–4309 vàthreshold/first-ID, long dùng5400–5409 vàBernoulli/uniform với3repeat. Đườngvalidation cùng trajectory của cohortlong mới là phép xem về tăng ngân sách trong cùng thiết kế.

### Aer confirmation: proxy không vượt fixed backend chọn trên validation

Các giá trị dưới đây cân bằng theo cluster mạch đã khai báo. Có46cluster liên quan và146cặp mạch/layout, mỗi cặp ba backend. Chúng không phải146ứng dụng độc lập. Accuracy của uniform_random_expected là kỳ vọng toán học, không phải train seed. Regret là fidelity tốt nhất của cặp trừ fidelity backend đã chọn.

'''+md(aerconfirm)+'''
Fixed backend chọn trênvalidation làPerth, giữ nguyên trướcconfirmation. Trênconfirmation, accuracy theo cluster khoảng69,02%, regret trung bình0,004373. Proxy layout gate-only khoảng45,65%, regret0,026433; proxy median gate-only khoảng28,80%, regret0,048217. Vì vậy các proxy được thử không vượt đối chứng fixed-Perth theo các số mô tả này. Không tự suy thêm ý nghĩa thống kê cho chênh lệch giữa hai quy tắc nếu chưa có phép kiểm/CI chênh lệch tương ứng.

Đã tách gate-only proxy dự báo scalar state fidelity trước đọc với proxy córeadout dự báo classical output fidelity. Đây là predictor thay thế, không khẳng định các xác suất vật lý đồng nhất. Không gộp MAE khác target. Các CSV có error từng cấu hình, Spearman theo nhóm và trong cùng mạch giữa backend, xử lý ties vàCI theo cluster. Không gọi thời gianAerCPU là thời gianQPU, không xác thực CLOPS/19,95 bằng kết quả này.

## Còn cần làm gì?

Không cần chạy nối campaign hoặc train/evaluation lại để đủ thiết kế. Việc tiếp theo là đọc duyệt bảng/kết luận và biên tập báo cáo/demo dựa trên gói kiểm toán. Nếu phát hiện lỗi cụ thể mới, xác định phần bị ảnh hưởng trước khi rerun.

Giới hạn còn lại:historical circuit groups đã được xem trong phát triển;500workload không phải500mạch mới; actor local/global/categorical khác thông tin/số tham số/cơ chế hành động; repeat sampling hữu hạn còn đóng góp vào biến động giữa seed. Không chứng minh MDP hay độ đúng vật lý của runtime. Short vàlong không là đối chứng ngân sách duy nhất. Không cóQPU/nguồn đo xác nhận19,95. Không chỉnh hoặc xuấtDOCX/PDF, khôngstage/commit/push ở lượt này.

## Nguồn và cách tái tạo audit

- verify_artifacts.py đọc checkpoint tensor/optimizer/steps và raw, không inference. Chạy với --repo /path/repo --root /path/campaign --out /new/audit_output.
- audit_summary_v2.py tính bảng từ raw. Chạy với --root /path/campaign --out /new/summary_output.
- Source khoa học scripts/extension_v3/*.py đã khóa không đổi. Chỉ shellstatus/launch nhận auditpointer mới, có bản sao ởoperations_before và ghiOPERATIONS_CHANGE.json. Không giả vờ oldpartial_pending đã từng làcompleted.
- Gói bằng chứng có bảng tổng hợp, inventory/hash và source kiểm toán. Checkpoint/bank/raw gốc vẫn ởresults/extensions_20261204_v3 và Expandedroot; gói không thay thế toàn bộ artifact để train/replay.
'''
# Narrow prose cleanup, not changes to data/identifiers.
for a,b in {'540snapshot':'540 snapshot','540trainingrun':'540 training run','120checkpoint':'120 checkpoint','172tệp':'172 tệp','258/258tệp':'258/258 tệp','500workload':'500 workload','3repeat':'3 repeat','106mạch':'106 mạch','636/636cấu':'636/636 cấu','46cluster':'46 cluster','146cặp':'146 cặp','9giờ33phút':'9 giờ 33 phút','24giờ':'24 giờ','16,47giờ':'16,47 giờ','1,2cho':'1,2 cho','1,5cho':'1,5 cho','6worker':'6 worker','H0không':'H0 không','thấp hơnFIFO':'thấp hơn FIFO','vớiSJF':'với SJF','vớiFIFO':'với FIFO','trongdowntime':'trong downtime','đánh giádowntime':'đánh giá downtime','H0cho':'H0 cho','60task':'60 task','18/24phép':'18/24 phép','2case':'2 case','16so':'16 so','trướcconfirmation':'trước confirmation','làPerth':'là Perth','cóQPU':'có QPU','xuấtDOCX':'xuất DOCX','khôngstage':'không stage'}.items():body=body.replace(a,b)
(R/'RESULTS_REVIEW.md').write_text(body)
(R/'REPORT_INSERTS.md').write_text('''# Nội dung có thể đưa vào báo cáo sau kiểm toán

Đọc RESULTS_REVIEW.md cùng CSV. Không tự đưa kết luận chưa kiểm định hoặc gộp short/long với main63.

Bộ mở rộng dài đã huấn luyện 180 trajectory, mỗi trajectory đạt1.000.064bước, trên ba kịch bản và10seed mỗi nhóm. SJF-PPO cao hơnFIFO-PPO vềscore ởcảba case. Huấn luyệnPPO trongdowntime chưa tạo cải thiện cóýnghĩa soPPOFIFO frozen. Local bids không cho bằng chứng tốt hơn global hoặc categorical. Đối chứngheuristic mạnh vẫn có kết quả thuận lợi hơn phần lớn policy.

PanelAer gồm636cấu hình duy nhất,106mạch nguồn,3fakebackend và2layout. FixedPerth được chọn trênvalidation có accuracy/regret mô tả tốt hơn các proxy thử trênconfirmation. Đây là kết quả âm cóýnghĩa đối với giới hạnproxy, không phải lýdo tìm thêm panel để ép proxy thắng. Aer giữ riêng khỏi scheduler vàkhông xácthực runtime phầncứng.

Khi biên tập, báo đủ delta/CI/p_Holm và ngưỡng0,005 ởcảhai phía. Giữ meanrepeat trước thốngkêseed, không gọi500workload là500mạch độc lập. Shortdeterministic kháclongstochastic nên không quy cải thiện chỉcho tăngbudget. Không sửa kếtquả main22/20/20/1.
''')
(R/'README.md').write_text('''# Kiểm toán hậu campaign v3 - nguồn hiện hành

- RESULTS_REVIEW.md: kết luận hoàn tất, thời gian thực, kết quả và giới hạn.
- REPORT_INSERTS.md: nội dung gợi ý cho lượt biên tập sau, chưa sửa Word/PDF.
- independent_checks_verified/VERIFIED.json: checker độc lập đọc đủ540snapshot mới +120checkpoint cũ, grid/raw/repeat/fingerprint/validation.
- recomputed/RESULTS_CHECK.json và recomputed/summary/: thống kê đã sửa lỗi checker. Đây là nguồn hiện hành.
- REPAIR_RECORD.json: lỗi shadowbiếnexpected. summarize_original_frozen.py chỉ để tham khảo, KHÔNG chạy. Source khoa học lịch sử giữ nguyên.
- operations_before/: shell trước cập nhật hiển thị. ROOTcampaign/AUDIT_POINTER.json liên kết kết quả này bằngSHA.

Không có train, inference, replay hoặcAer mới trong lượt kiểm toán. Không commit/push, không chỉnh DOCX/PDF. Tệp lỗi ban đầu của công cụ audit cũng được giữ như log kỹ thuật, không là kết quả khoa học.

Để tái tạo, cần repo/raw/checkpoint gốc ngoài gói. DùngPythonnt409-v2, chạy verify_artifacts.py --repo ... --root ... --out /new/checks hoặc audit_summary_v2.py --root ... --out /new/summary. Outputphải là thưmục mới. Bộ lịch sửpartial_pending ởresults được giữ để truy vết; status.sh nhậnpointerv2, không lặp training.
''')
# Immutable source metadata and a report hash observation only.
meta=R/'source_metadata';meta.mkdir(exist_ok=True)
for name in ['PROTOCOL.json','PROTOCOL_LOCK.json','BUDGET_SELECTION.json','RESOURCE_PLAN.json','START.json','EXPANDED_INPUT_LOCK.json','PRELAUNCH_REVISION.json','STOP_RESUME_SMOKE.json','STOP_SMOKE_RECOVERY.json','INPUT_ORIGINS.json','CONFIG_DETAILS.json']:
 if (SOURCE/name).exists():shutil.copy2(SOURCE/name,meta/name)
for name in ['PLAN.json','PLAN_LOCK.json','BACKEND_SELECTION_LOCK.json']:
 shutil.copy2(SOURCE/'aer'/name,meta/('AER_'+name))
report=ROOT/'docs/current/NT409_Project6_bao_cao_hoan_thien_v2.docx';(R/'FINAL_CHECKS.json').write_text(json.dumps({'scientific_completion_verified':True,'all_corrected_summaries_complete':True,'no_new_inference_or_training':True,'report_path':str(report.relative_to(ROOT)),'report_sha256_observed':sha(report),'report_not_written_by_audit':True,'original_protocol_sha256':sha(SOURCE/'PROTOCOL.json'),'original_summarizer_sha256_unchanged':sha(ROOT/'scripts/extension_v3/summarize.py')},indent=2)+'\n')
# Manifest includes the canonical evidence, excludes failed transient logs and duplicate intermediate ZIP.
files=[p for p in R.rglob('*') if p.is_file() and p.suffix not in ['.zip','.pyc'] and 'independent_checks/' not in str(p) and p.name not in ['MANIFEST.json','SHA256SUMS','independent_check.log']]
manifest={'version':'extension_v3_audit_20261205_v1','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_campaign':str(SOURCE.relative_to(ROOT)),'no_model_inference_replay':True,'files_sha256':{str(p.relative_to(R)):sha(p) for p in files}};(R/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');files.append(R/'MANIFEST.json');archive=R/'NT409_extension_v3_audited_20261205.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in files:z.write(p,p.relative_to(R))
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for name,h in manifest['files_sha256'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h
(R/'SHA256SUMS').write_text(sha(archive)+'  '+archive.name+'\n');print('Evidence ZIP',archive,'bytes',archive.stat().st_size,'SHA256',sha(archive))
