"""Compose inventory handoff from read-only collected tables; no experiment calls."""
from pathlib import Path
import json,hashlib,datetime,subprocess
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent;ROOT=O.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(n):return pd.read_csv(O/(n+'.csv'))
def write(n,f):f.to_csv(O/(n+'.csv'),index=False,float_format='%.17g',lineterminator='\n');return f
def fmt(x):
 if isinstance(x,(float,np.floating)):return 'Không có' if pd.isna(x) else f'{x:.6g}'
 return str(x)
def md(f):return '| '+' | '.join(map(str,f.columns))+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x).replace('|','/') for x in row)+' |' for row in f.itertuples(index=False,name=None))+'\n'
counts=load('significance_counts');c=load('comparisons_all');a=load('auxiliary_comparisons');w=load('priority_metrics_wide');ext=load('extension_comparisons_existing');cor=load('workload_circuit_reuse');cost=load('training_cost_by_scope')
# Add Wilson intervals not stored in 72-row CSV, clearly labelled reconstructed.
q60=load('aer60_unique');n=8192;p=q60.noisy_Z_success;z=1.96;den=1+z*z/n;center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
assert np.allclose(p*n,np.round(p*n),atol=1e-9)
q60=q60.assign(shots=n,zsuccess_wilson_lo_recomputed=center-half,zsuccess_wilson_hi_recomputed=center+half,interval_source='Analytical reconstruction from saved k/8192, z=1.96; not a new Aer run')
write('aer60_zsuccess_intervals_recomputed',q60[['backend','n','topology','level','seed','shots','noisy_Z_success','zsuccess_wilson_lo_recomputed','zsuccess_wilson_hi_recomputed','interval_source']])
summary=[]
for name,path,metrics in [('360','results/official/quantum_validation_repaired/quantum_validation.csv',['proxy_layout','proxy_median','noisy_success']),('60_unique','results/post_submission_20261113_054813/quantum/per_circuit.csv',['proxy_layout','proxy_median','noisy_Z_success','state_fidelity']),('36','results/rebuild_mqt_aer_probe_20261123/results.csv',['proxy_gate_only','proxy_with_readout','state_fidelity_before_readout','TV_output_including_readout'])]:
 f=load('aer60_unique') if name=='60_unique' else pd.read_csv(ROOT/path)
 for metric in metrics:
  x=f[metric];summary.append({'panel':name,'metric':metric,'n_config':len(x),'mean':x.mean(),'sd_across_config':x.std(ddof=1),'min':x.min(),'max':x.max()})
qsum=write('aer_global_descriptive',pd.DataFrame(summary))
# Technical-run inventory: names do not determine validity/deletion. No cleaning here.
tech=[]
for p in sorted((ROOT/'results').iterdir()):
 if p.is_dir() and any(k in p.name for k in ['smoke','probe','diagnostic','pilot','rebuild_20261123_v']):tech.append({'path':str(p.relative_to(ROOT)),'role':'engineering/provenance/pilot candidate; not added to published scientific step budget by directory name','measurement':'not enumerated as independent scientific jobs here; never delete on this classification alone'})
write('technical_directories_not_scientific_budget',pd.DataFrame(tech))
# Phase elapsed absent from logs: do not derive elapsed by worker sums or mtime.
oldmain=cost.query("version=='historical' and stage=='main'").iloc[0];newmain=cost.query("version=='rebuild' and stage=='main'").iloc[0]
comparisoncost=write('cost_same_scope',pd.DataFrame([
 {'Phạm vi':'Main','Bộ cũ - số job':630,'Bộ cũ - triệu bước':oldmain.million_steps,'Bộ mới - số job':630,'Bộ mới - triệu bước':newmain.million_steps},
 {'Phạm vi':'Tuning DRL','Bộ cũ - số job':108,'Bộ cũ - triệu bước':2.16,'Bộ mới - số job':324,'Bộ mới - triệu bước':324},
 {'Phạm vi':'Main + tuning','Bộ cũ - số job':738,'Bộ cũ - triệu bước':67.26,'Bộ mới - số job':954,'Bộ mới - triệu bước':875.1},
 {'Phạm vi':'Pilot ngân sách','Bộ cũ - số job':np.nan,'Bộ cũ - triệu bước':np.nan,'Bộ mới - số job':27,'Bộ mới - triệu bước':27},
 {'Phạm vi':'Auxiliary rebuild','Bộ cũ - số job':np.nan,'Bộ cũ - triệu bước':np.nan,'Bộ mới - số job':720,'Bộ mới - triệu bước':720},
 {'Phạm vi':'Main + tuning + pilot + auxiliary đã công bố','Bộ cũ - số job':np.nan,'Bộ cũ - triệu bước':np.nan,'Bộ mới - số job':1701,'Bộ mới - triệu bước':1622.1},
 {'Phạm vi':'Mở rộng rút gọn (tách riêng)','Bộ cũ - số job':np.nan,'Bộ cũ - triệu bước':np.nan,'Bộ mới - số job':25,'Bộ mới - triệu bước':1.2288},
 {'Phạm vi':'Expanded đã train, chưa evaluation (không gộp kết quả)','Bộ cũ - số job':np.nan,'Bộ cũ - triệu bước':np.nan,'Bộ mới - số job':120,'Bộ mới - triệu bước':5.89824}]))
# Main and family summaries.
main=counts[counts.family=='main63'][['algorithm','higher','lower','not_rejected','not_testable','significant_positive_and_delta_ge_005','significant_negative_and_delta_le_minus005']].copy();total=main.drop(columns='algorithm').sum().to_dict();main=pd.concat([main,pd.DataFrame([{'algorithm':'Tổng',**total}])],ignore_index=True)
main.columns=['DRL','Cao hơn','Thấp hơn','Chưa bác bỏ H0','Không kiểm định','Thắng và Δ ≥ 0,005','Thua và Δ ≤ -0,005'];write('main_summary_display',main)
fam=counts.groupby(['panel','family'])[['higher','lower','not_rejected','not_testable','significant_positive_and_delta_ge_005','significant_negative_and_delta_le_minus005']].sum().reset_index();write('family_summary',fam)
# Formatted primary source table subset, means per episode then equal-weight seed/workload mean.
metricdisplay=w[['case','policy','score','mean_T','mean_wait','mean_exec','mean_F','mean_frel']].copy();metricdisplay.columns=['Case','Policy','Score','T (s)','Wait (s)','Exec (s)','F','f_rel'];write('primary_tradeoffs_display',metricdisplay)
tails=w[['case','policy','p95_T','p99_T','resched']].copy();tails.columns=['Case','Policy','TB p95 từng episode (s)','TB p99 từng episode (s)','TB retry/episode'];write('primary_tails_display',tails)
# Audit status narrative.
status='''# Kiểm kê bằng chứng NT409 - chỉ đọc, chưa biên tập báo cáo

Thời điểm: 03/12/2026. Thư mục này là đầu ra mới của lượt kiểm kê. Không sửa báo cáo, code thực nghiệm, dữ liệu gốc, protocol, checkpoint hoặc lock. Không train, không Aer, không benchmark và không evaluation/inference mới. Các phép tính ở đây chỉ đọc lại CSV, metadata và tái dựng chỉ số mạch/thời điểm đến bằng RNG để kiểm fingerprint, không chạy chuyển trạng thái simulator.

Không có AGENTS.md trong repo hoặc chuỗi thư mục cha áp dụng cho repo. Git có nhiều thay đổi tích lũy và untracked, cùng `.vscode/settings.json` của người dùng. Giữ nguyên tất cả. `GIT_STATUS_BEFORE.txt` ghi trạng thái đầu lượt. Không stage/commit/push.

## Tài liệu đúng phiên bản

- Lịch sử: `docs/release_20261118/NT409_Project6.docx`.
- Rebuild trước chỉnh lý: `docs/current/NT409_Project6_bao_cao_20261202.docx`.
- Chỉnh lý hiện hành: `docs/current/NT409_Project6_bao_cao_chinh_ly_20261202.docx` và PDF cùng tên.
- Script tương ứng: `scripts/build_current_report.py` cho bản rebuild trước chỉnh lý, `scripts/build_report_revised_20261202.py` cho bản chỉnh lý. `REPORT_BUILD.json`, `REPORT_CHECK.json`, `RENDER_REVIEW.json` tại `results_summary/report_review_20261202/` ràng buộc nguồn và hash.
- `documents.csv` ghi đường dẫn/hash và được kiểm lại cuối lượt. Không thay byte các tài liệu.

## Quy ước phân loại

1 = đã có, kiểm được từ raw. 2 = đã có nhưng báo cáo thiếu bảng/diễn giải. 3 = có artifact nhưng chứng cứ chỉ tới mức hạn chế ghi rõ. 4 = chưa thực hiện trong phạm vi đang xét. 5 = lỗi hoặc mâu thuẫn cần xử lý. Một hạng mục có thể vừa 1 vừa 2 vì kết quả tồn tại nhưng trình bày chưa đầy đủ.

| Hạng mục | Phân loại | Bằng chứng cụ thể | Kết luận được phép / việc còn lại |
|---|---|---|---|
| 21 × 3 × 10, 500 workload/model | 1 | 630 JOB/model trong `results/rebuild_20261123_mqt_v3/FINAL_LOCK.json`; 903 CSV `confirmation/*/*/per_workload.csv`, khóa case/policy/train_seed/workload_seed, cột workload_sha256 | Đã đọc lại 451.500 hàng bao gồm heuristic, xác minh seed/order, không lặp và fingerprint ghép cặp. Không coi 5.000 ô/model-family là độc lập. |
| Main63 hiện hành | 1 | `comparisons_all.csv`, `significance_counts.csv`, raw tương ứng | 22/20/20/1 được tái tính. Mean, SD và t/p/Holm được tính lại từ raw trong lượt này. CI tái sử dụng kiểm toán trước sau kiểm hash đầu vào. |
| Suy biến PPO W7 | 1, 5 lịch sử đã đính chính | `rebuild/final.py` nhánh seed_sd_delta=0; `RAW_AUDIT.json` corrections; `WIDTH7_BEHAVIOR.json`; code `scripts/audit_width7_behavior.py` | Lỗi p=0 thuộc tổng hợp thống kê lịch sử, không phải chứng cứ model trùng hay training hỏng. Các bảng đính chính dùng p thật thiếu/NaN, p_for_holm=1 chỉ giữ slot bảo thủ, nhãn not_testable. Code tổng hợp lịch sử vẫn giữ nguyên, chạy lại công cụ cũ sẽ tạo quy ước cũ. |
| W7 hành vi | 1 từ bằng chứng inference đã có; không inference mới | 10 model/tensor hash khác nhau và action_mismatches_to_BestFidelity=0; states=30000, workloads=500 | 30.000 trạng thái chung × 10 model = 300.000 cặp model–quyết định. Tương ứng 5.000 model–episode, không phải 30.000 quyết định cộng chung cho cả 10. Các tham số khác nhau nhưng hành vi xác định giống nhau trên panel này. |
| Checkpoint/compact58 | 3 trong lượt này, bằng chứng tensor kiểm trước còn hợp lệ | `CHECKPOINT_TENSOR_DIMENSIONS.csv`: 630 tensor input 38/58/108 theo số node; SHA model trong FINAL_LOCK được kiểm lại | Không dùng checkpoint 55 chiều. Đây là hash/metadata + kết quả đọc tensor trước, không tuyên bố load/inference lại đủ 630. |
| Budget và hyperparameter validation | 1 kế thừa kiểm toán raw còn hợp lệ; 3 về chronology độc lập | RAW_AUDIT selection_checks: 324 tuning CSV, 81 milestone CSV; MODEL_SELECTION/BUDGET_SELECTION và source gates; 3.716 hash đầu vào kiểm lại | Chọn ngân sách chung 1M bằng validation. Các case trục ngân sách vẫn 20k/50k/300k, không phải mọi job main 1M. Không dùng mtime làm chứng nhận không từng xem test. |
| SelectedBaseline validation | 1 | `validation_baseline_rechecked.csv`, 42 panel-case × 68 candidate × 100 workload, validation_raw/SHA trong hai FINAL_LOCK | Đọc lại raw validation và xác nhận đúng argmax đã khóa. Không đổi lựa chọn sau khi xem test. |
| Đính chính tới tài liệu/demo | 1 hiện hành; 5 nguy cơ dùng nhầm bản lịch sử | Main bảng PDF đầu trang 3 và phụ lục A; README/current REVIEW_NOTES/DEMO_GUIDE; `current_demo_statistics_verified.csv` kiểm đủ 9 so sánh | Bản hiện hành và demo thống nhất. DOCX trước chỉnh lý và CSV ban đầu trong `results_summary/rebuild_20261123_mqt_v3/` cố ý giữ lịch sử, còn 22/21/20; phải dẫn rõ bản đính chính. Không nói mọi file lịch sử đã được sửa. |
| Aer 360 | 1, 2 | `results/official/quantum_validation_repaired/quantum_validation.csv`, 360 checkpoint JSON; repair_source/repair_protocol | Đọc 360 raw hàng, đối chiếu JSON sai số tối đa 1,11e-16. Có Z-success/Wilson và proxy, không có state fidelity. Báo cáo hiện hành chỉ tóm tắt định tính, thiếu bảng lượng hóa. |
| Aer bổ sung 72 -> 60 | 1, 2 | `results/post_submission_20261113_054813/quantum/per_circuit.csv`, protocol; `scripts/quantum_state_check.py`; `scripts/analyze_post_submission.py` | 72 khóa cấu hình đủ, không lỗi; bỏ 12 bản n=2 topology star tương đương chain còn 60. Có state fidelity trước đọc, Z-success và layout/median proxy. Báo cáo hiện hành chưa trình bày panel này. |
| Aer mới 36 | 1, 2 | `results/rebuild_mqt_aer_probe_20261123/results.csv`, PROTOCOL, 36 QASM, source script | Sáu family × ba width × hai backend, ISA/thực mô phỏng đều 7. Có gate-only/readout proxy, state fidelity, TV; không có Z-success được định nghĩa. Thiếu bảng định lượng và chỉ rõ cặp BV3 không khớp. |
| Runtime/CLOPS/19,95 | 3; 4 cho xác thực phần cứng | data/calibration.json; QSimPy snapshot IBMQNode.py; docs/MODEL_PROVENANCE.md và Wack được dẫn trong đó | Truy được bảng 10 node/hệ số đến upstream. Chưa có ngày/phép đo/tài liệu đo gốc cho từng tốc độ, chưa xác thực vật lý 19,95. Aer không giải quyết vấn đề này. |
| Metrics ưu tiên Base/R0,5/T600/OL | 1, 2 | `priority_metrics*.csv`, raw mean_F/mean_frel/p95_T/p99_T/resched | F tuyệt đối và tail đã lưu. Có thể đưa vào báo cáo ngay, không cần evaluation lại. Main không có trường fallback riêng; không gọi retry là cooperative fallback. |
| q/queue length | 5 lỗi mô tả | src/env.py `_prep`: len(fin)-bisect_right(fin,cur_arr); src/heuristics.py LeastQueue, HybridQueueSpeed; PDF bảng 5 trang 10 | q gồm mọi task đã gán chưa hoàn thành, kể cả task đang chạy. Câu “số tác vụ chờ” thiếu nghĩa. Chỉ cần sửa diễn giải sau, không cần rerun code. |
| Chi phí | 1 metadata, 2/5 diễn giải | actual_timesteps trong 630 run_meta + 108 validation_meta cũ; steps trong 981 STATUS main/pilot/tune và 720 auxiliary STATUS | 67,26M cũ = main+tuning. So cùng phạm vi mới là 875,10M. Tổng 1.622,10M mới gồm thêm pilot+auxiliary. Không tính tỷ lệ từ hai tổng khác phạm vi. |
| External | 1, 2 | 924 raw CSV/462.000 hàng; 186 corpus file hash; `workload_circuit_reuse.csv`; FINAL_LOCK hai bộ | 630 model frozen SHA khớp main, baseline frozen từ main/retuned external validation. Sau lọc Base dùng 36 mạch, W7 12, W16 20, W50 54. 500 workload là lấy mẫu có hoàn lại, không phải 500 mạch. |
| Auxiliary | 1, 2 | 1.484 CSV/742.000 hàng; AUX_LOCK comparisons/evaluations; `auxiliary_comparisons.csv` | Đọc lại 195 chênh lệch ghép cặp; p/Holm khớp bảng đính chính. estimate_noise và speed_retraining so baseline cùng điều kiện, không trực tiếp đo lợi ích thêm nhiễu/retrain so chính agent sạch/frozen. |
| Queue/downtime/cooperative rút gọn | 1, 2 | 46 evaluation CSV/4.600 hàng; PROTOCOL, BANKS, BASELINE_SELECTION; code extensions | 25 trajectory × 49.152 bước, 5 seed, 100 workload. Có kết quả thăm dò, không MAPPO và không bằng chứng multi-agent thắng. Fallback khoảng 6% chỉ cho bid agents trên FIFO case đã thử. |
| Arbiter | 1, 2 | ARBITER_VALIDATION.csv/800 hàng, protocol/summary; code CooperativeTrainer.choose | 10 model × 20 validation workload × (1 first-ID + 3 uniform repeat) = 800 episode. Giữ logit>=0, chỉ đổi arbiter; chưa kiểm full stochastic bids như train. |
| Expanded 120 | 3 về metadata training, 4 về hiệu quả | 120 STATUS completed_training, 5.898.240 bước; COMPLETE scope Training only; không có evaluation CSV | Không phải chưa train. Chưa có kết quả để kết luận hiệu quả. Không tự đánh giá trong lượt này. |
| MODEL_PROVENANCE hiện hành có câu cũ | 5 diễn giải lịch sử chưa gắn phiên bản đủ rõ | Các đoạn “Nếu sau này chạy đối chiếu” và “Retraining ... chưa chạy” trong docs/MODEL_PROVENANCE.md | Đầu tài liệu đã dẫn QSimPy thực chạy 3 fixture/9 task, và rebuild đã có speed_retraining. Các câu lịch sử cần gắn phạm vi 18/11 hoặc dẫn phiên bản mới, không sửa trong lượt này. |

## Phạm vi kiểm chứng thực tế

- Mới trong lượt này: kiểm lại SHA của 3.716 đầu vào kiểm toán trước; đọc lại raw main 903 file, external 924 file và auxiliary 1.484 file; tính mean, SD seed/workload, t-test có điều kiện theo seed và Holm; đọc 46 CSV mở rộng; dựng bảng Aer từ 360/72/36 hàng. Đã đối chiếu raw Aer360 tới checkpoint JSON, và nguồn code/protocol cho định nghĩa metric.
- Tái dựng đầu vào thuần dữ liệu cho 42 panel confirmation (21 main + 21 external), idx/arrival hash trùng raw. Không gọi simulator, không chọn node, không load model.
- CI 95%: tái sử dụng kết quả crossed bootstrap 5.000 lần của kiểm toán trước, sau xác minh raw hash không đổi. Lượt này không chạy lại toàn bộ bootstrap. Bảng hiện hành ghi rõ nguồn CI. CI chưa hiệu chỉnh, p đã Holm. Không có 5.000 mẫu độc lập cho kiểm định: đơn vị t-test là 10 seed mean.
- Hash/model và báo cáo tensor audit trước được đối chiếu. Không replay thêm inference. Bằng chứng W7 và arbiter là những lần inference đã tồn tại trước lượt này.
- Không phát hiện bằng chứng mới về lỗi training/evaluation làm phải chạy lại bộ chính. Lỗi thống kê suy biến đã xác nhận trước vẫn tồn tại trong công cụ lịch sử, nhưng bản đính chính nhất quán. Các lỗi mới xác nhận ở lượt này chủ yếu là diễn giải q, phạm vi chi phí và thiếu bảng.
- Không chứng minh simulator đúng vật lý. Đối chiếu QSimPy ba fixture/chín task chỉ kiểm phần giao nhau không retry. Cũng không thể chứng minh test chưa từng được xem chỉ từ lock/hash. Historical test đã được xem và vẫn là hạn chế phải giữ.

## Những gì thiếu thật sự

Nguồn đo vật lý từng CLOPS/QV/19,95; thử trên QPU/timing phần cứng; đánh giá Expanded120; chẩn đoán đầy đủ tác động sampling bids khác train/evaluation; CI/fingerprint không thay thế các dữ liệu này. ISA width và actually-simulated width không có cột riêng trong raw360/raw72. Theo code fake backend 7 qubit và full-ISA simulation, thiết lập dự kiến là 7 qubit, nhưng không tuyên bố đã có runtime metadata từng hàng như panel36. Không điền trường thiếu bằng số suy đoán.
'''
(O/'AUDIT_STATUS.md').write_text(status)
# Existing-results editorial material.
text='''# Số liệu hiện có có thể dùng để biên tập báo cáo

Các CSV trong thư mục này giữ độ chính xác số gốc. Bảng Markdown chỉ trình bày gọn. Nguồn gốc và phạm vi kiểm được ghi tại AUDIT_STATUS.md; không có thực nghiệm mới. “Score cao hơn” luôn là theo hàm mục tiêu đã định, không đồng nghĩa mọi metric tốt hơn.

## 1. Kết quả chính và mức độ lớn

Đối chứng là SelectedBaseline được chọn bằng 100 workload validation của từng case từ 68 ứng viên. Delta = score DRL - score đối chứng, dương có lợi cho DRL. Mỗi DRL/case có 10 seed huấn luyện × 500 workload ghép cặp. Mean là trung bình workload trong từng seed rồi trung bình seed. Kiểm định t theo 10 mean chênh lệch seed, điều kiện trên panel workload cố định. CI crossed bootstrap theo cả seed và workload là CI 95% chưa hiệu chỉnh. p_Holm hiệu chỉnh trong main63, không dùng chung original189/external/auxiliary.

'''+md(main)+''' 
20/22 trường hợp thắng có ý nghĩa thống kê cũng đạt Δ ≥ 0,005. Có 13/20 trường hợp thua đạt Δ ≤ -0,005. Bảy trường hợp thua và hai trường hợp thắng có độ lớn tuyệt đối nhỏ hơn 0,005, nên cần phân biệt ý nghĩa thống kê và ngưỡng thực tiễn. Không bác bỏ H0 không chứng minh tương đương.

Các họ độc lập:

'''+md(fam)+'''
`comparisons_all.csv` có đủ mean, baseline_score, delta, CI và p/Holm cho từng case. `matrix_21x15_from_raw.csv` dựng lại đủ 315 ô và winner theo mean; winner mô tả không thay nhãn kiểm định.

### PPO tại W7

`WIDTH7_BEHAVIOR.json` có 10 model và 10 tensor hash khác nhau. Script tạo 500 quỹ đạo BestFidelity, mỗi quỹ đạo 60 tác vụ, tổng 30.000 trạng thái chung. Mỗi trong 10 actor được kiểm trên toàn bộ 30.000 trạng thái, tức 300.000 cặp model–quyết định, tương ứng 5.000 model–episode. Tất cả chọn Hanoi, không có mismatch. Sự bằng nhau của hành vi trên panel kiểm không có nghĩa tensor bị sao chép hoặc model luôn giống nhau ngoài panel.

Mean score PPO W7 là 0,981760; delta với SelectedBaseline là -0,00223723. SD giữa mean seed đúng bằng 0; giá trị cỡ 1,17e-16 là sai số số học. Kiểm định t theo seed không xác định. Để giữ số slot của họ đã định, dùng p_for_holm=1 và nhãn “không kiểm định”, không gọi 1 là p-value hợp lệ. CI vẫn mô tả biến động workload trên các chính sách cố định, có thể không chứa 0 mà không làm t-test theo seed trở nên xác định. Xem `degenerate_tests.csv` cho cả main, original và external.

## 2. Đánh đổi score - thời gian - chất lượng

Đơn vị T/wait/exec là giây mô phỏng. F và f_rel không đơn vị, là proxy chứ không phải state fidelity. Các giá trị sau là mean của metric theo episode. DRL dùng 5.000 ô seed×workload, heuristic dùng 500 episode xác định. Các ô này dùng để tổng hợp mean, không là 5.000 quan sát độc lập cho t-test.

'''+md(metricdisplay)+'''
Nguồn: `results/rebuild_20261123_mqt_v3/confirmation/<case>/<policy>_seed*/per_workload.csv`, hàm `src/env.py:metrics`. `priority_score_dispersion.csv` có SD giữa 10 mean seed và SD giữa 500 mean workload sau lấy trung bình seed; hai SD này đo hai trục khác nhau. Với heuristic không có training seed, SD seed để trống.

Ở T600, DQN đạt score 0,758644 so với baseline 0,730652, nhưng T tăng từ 10,651717 lên 13,294365 s. Wait tăng từ 3,369544 lên 4,519426 s và exec tăng từ 7,282174 lên 8,774939 s. f_rel tăng từ 0,847060 lên 0,891651. Đây là đánh đổi chất lượng–thời gian theo reward, không phải thắng mọi metric.

Ở R0,5, cả ba DRL có score cao hơn baseline và T thấp hơn, nhưng exec cao hơn và f_rel thấp hơn. Phần cải thiện T chủ yếu đến từ giảm wait. Ở OL, DQN có T thấp hơn baseline nhưng score thấp hơn, đi kèm f_rel thấp hơn. Không suy ngược chính xác score từ mean T và mean f_rel vì time penalty là hàm phi tuyến theo từng task.

### Tail và retry đã có, không cần evaluation lại

'''+md(tails)+'''
p95_T/p99_T được `np.percentile` tính trên task trong từng episode, sau đó bảng lấy trung bình các percentile theo workload/seed. Đây KHÔNG phải p95/p99 của tất cả task gộp chung. Raw không lưu mọi T_task, nên không thể khôi phục chính xác phân vị task toàn cục từ các percentile/mean đã tổng hợp. Nếu cần mục tiêu mới đó phải có trace task hoặc evaluation lại, nhưng không cần cho cách báo cáo hiện hành. `resched` là số lần chọn bất khả thi và retry theo episode. Không có cột fallback riêng trong raw bộ chính.

q trong LeastQueue và HybridQueueSpeed là số tác vụ đã gán mà chưa hoàn thành, gồm cả đang chạy. `fin` chứa thời điểm hoàn thành, `len(fin)-bisect_right(fin,cur_arr)` đếm các finish lớn hơn thời điểm điều phối. LeastQueue so từ điển (q, wait, exec); HybridQueueSpeed tối đa D1CPS/(q+1). Đây là điểm cần chỉnh câu trong bảng heuristic, không đổi code.

## 3. Ba panel Aer riêng biệt

| Panel | Thiết kế thực tế | Tham chiếu và metric | Phạm vi width/nguồn |
|---|---|---|---|
| Lịch sử 360 | 3 backend Perth/Lagos/Nairobi × n=2..7 × chain/star × opt0/2 × seed409..413; 8.192 shots, density_matrix | Ideal statevector mạch Bell/GHZ logic dùng xác suất chuỗi 0...0 hoặc 1...1 = 1. Noisy ISA counts cho Z-success, Wilson từng cấu hình. Layout proxy/median proxy đều tính cả measurement. Không state fidelity | Raw có logical n và layout; không ghi ISA/actual-qubit riêng. Fake backend có 7 qubit, source chạy full ISA, không có runtime field như panel36. Không lỗi cấu hình trong bảng hoàn tất; missing_error_ops=0. Lịch sử retry/log lỗi không bị xóa. |
| Bổ sung 72, loại trùng còn 60 | 3 backend × n=2..4 × chain/star × opt0/2 × seed409/410, 8.192 shots | Noisy và ideal density matrix trên cùng ISA bỏ measure: squared Uhlmann fidelity trước đọc. Noisy measured ISA cho Z-success; ideal measured ISA 1.024 shots kiểm Z-success=1. Layout/median proxy có lỗi đọc | 72 khóa tuple khác nhau. 12 hàng n2/star trùng mạch Bell n2/chain và toàn metric, bỏ theo quy tắc source còn 60. Logical n được lưu; full fake-ISA 7 qubit theo code nhưng raw không có trường actual-width. |
| Mới 36 | GHZ/QFT/QAOA/graphstate/BV/W-state × width3/5/7 × Perth/Lagos, seed7510, opt2, 2.048 shots, density_matrix | Ideal/noisy density matrix cùng ISA không measure cho state fidelity; TV so output noisy có readout và shot noise với phân phối lý tưởng từ diagonal và measurement mapping. Proxy gate-only và proxy with-readout dùng median calibration | Logical3/5/7, ISA=7 và actual=7 ở cả 36 hàng. Không có Z-success được định nghĩa, cột trống không phải 0. Không fitting, không thay reward scheduler. |

Nguồn: `scripts/repair_quantum.py`, `scripts/quantum_state_check.py`, `scripts/rebuild_mqt_aer_probe.py` và protocol/CSV tương ứng được chỉ trong AUDIT_STATUS. Không chạy lại Aer. Đối chiếu đủ khóa thiết kế, số hàng, giá trị hữu hạn/giới hạn metric được thực hiện từ bảng lưu. 360 có thêm đối chiếu từng checkpoint JSON. Với 72/36 chưa thể tái chứng minh trạng thái density matrix đã đo nếu chỉ còn metric, nên gọi đây là kiểm dữ liệu lưu + source/protocol, không phải tái mô phỏng.

Các thống kê sau là mô tả trên cấu hình đã chọn, SD qua cấu hình, không phải CI tổng quát theo family hay phần cứng:

'''+md(qsum)+'''
Bảng đủ theo backend/width và family/backend/width: `aer360_summary.csv`, `aer60_summary.csv`, `aer36_summary.csv`. `aer360_zsuccess_intervals.csv` giữ Wilson gốc từng cấu hình. Với panel60, Wilson được tính lại trực tiếp từ k/8.192 ở `aer60_zsuccess_intervals_recomputed.csv`, ghi rõ đây là khoảng tính lại chứ không phải cột raw ban đầu. Không lấy trung bình các cận Wilson làm CI của mean panel.

### Cặp xếp hạng 17/18

'''+md(load('aer36_backend_rank_pairs')[['family','logical_qubits','proxy_best','state_fidelity_best','match']])+'''
Cặp không khớp là BV, 3 qubit. Proxy có lỗi đọc: Perth 0,883863, Lagos 0,549450, nên proxy chọn Perth. State fidelity trước đọc: Perth 0,965670, Lagos 0,968111, nên fidelity chọn Lagos. Proxy gate-only lần lượt 0,965445 và 0,957469; TV đầu ra 0,124023 và 0,626953. Sự khác nhau về observable/noise/readout giải thích vì sao không được coi 17/18 thứ hạng trùng là độ chính xác về giá trị. Không gộp state fidelity trước đọc với proxy có readout thành một MAE/fidelity chung. Không suy xác nhận phần cứng từ 18 cặp mô tả.

### Runtime và hệ số tốc độ

`node_speed_provenance.csv` liệt kê đủ 10 node, qubit, QV, CLOPS, D1CPS. Cả 10 D1CPS = 19,95 × CLOPS. Repo truy được giá trị và hệ số tới QSimPy commit a1b2b84f1c96ff1289be0ef2067a3779f656ac8f, IBMQNode.py. Dạng runtime depth×shots/D1CPS có nguồn DRLQ III-B, công thức (2). CLOPS là throughput benchmark, không phải tần số cổng vật lý. Dữ liệu calibration là static fake-backend snapshot. Chưa có ngày/protocol đo gốc mỗi tốc độ hoặc bằng chứng chính xác 19,95 trên mọi node/mạch. Kiểm đúng scheduler, kiểm proxy với Aer và xác thực runtime phần cứng là ba lớp bằng chứng khác nhau.

## 4. Chi phí cùng phạm vi

'''+md(comparisoncost)+'''
Nguồn raw metadata: bộ cũ `results/official/ladder/*/*/run_meta.json` (630) và `results/official/tuning/*/validation_meta.json` (108). Bộ mới `jobs/**/STATUS.json` đối chiếu JOB.config.train.timesteps. Main mới = 540×1M + 30×20k + 30×50k + 30×300k = 551,10M. Pilot là 27 trajectory tới 1M, không cộng trùng milestone100k/300k/1M. Auxiliary = 90 components + 360 features + 90 gamma + 60 beta + 60 estimate_noise + 60 speed_retraining, mỗi job 1M. Tổng main/pilot/tune/aux=1.701 job, không gồm external frozen evaluation vì không train mới.

Bộ cũ main có tổng train_seconds 14,118528 giờ, chỉ phạm vi các run_meta. Bộ mới main có tổng worker wall 159,049663 giờ, tuning111,334895 giờ, pilot9,125125 giờ. Auxiliary có tổng worker wall250,340343 giờ. Các đồng hồ mới bao gồm constructor/train/validation/snapshot/reload với phạm vi cụ thể trong source, khác train_seconds cũ. Worker time cộng dồn không phải elapsed time vì có nhiều worker chạy đồng thời. Không lấy tổng này chia worker để gọi thời gian thực đã đo. Không tìm được cặp timestamp đầu/cuối đủ tin cậy theo từng phase trong các log đã đọc, nên elapsed để chưa xác định.

`training_job_costs.csv` và `training_cost_by_scope.csv` giữ số đo từng job/nhóm. CPU time tách khỏi wall. Reduced extension STATUS chỉ có wall_seconds_this_attempt, không đủ tổng qua mọi gián đoạn nên không cộng như wall tích lũy. Step là lượt tương tác môi trường, không phải task/shots/optimizer update. DQN update theo learning_starts/train_freq và replay đủ mẫu; PPO update theo rollout/minibatch/epoch và có thể early stop KL. Không có bộ đếm optimizer-update đồng nhất được xuất cho tất cả job, nên không suy số update bằng step. Mỗi cooperative job 49.152 bước / rollout32 = 1.536 optimizer update theo code, không áp công thức này cho PPO.

Các smoke/retry/worker probe/v1/v2 cần tách ngân sách kỹ thuật. `technical_directories_not_scientific_budget.csv` chỉ là danh mục thư mục ứng viên, không kiểm kê đầy đủ tài nguyên mọi lần lỗi và không là căn cứ xóa. Worker probe tiếp tục job đang có thì steps đã nằm trong STATUS trajectory, không cộng lần nữa.

## 5. External và auxiliary

External sinh bằng MQT Bench2.2.1, sáu family gồm bv, graphstate, qaoa, wstate, cdkm_ripple_carry_adder, draper_qft_adder. Quy tắc hỗ trợ width loại graphstate<3 và adder width không hợp lệ trước khi sinh, không lọc theo score. Có 38 mạch validation và 54 confirmation tổng, không giao cặp family-width. Seed sinh mạch validation98100/confirmation98200 khác seed workload validation/confirmation. Biên dịch riêng theo lớp7/16/27/127, coupling line, layout trivial, routing basic, opt1, seed_transpiler7510. Đây không phải backend/layout noise thật.

'''+md(load('external_corpus_by_family'))+'''
Kích thước và tái sử dụng sau lọc:

'''+md(cor.query("panel=='external' and case in ['base','width_w07','width_w16','width_w50']")[[ 'split','case','allowed_circuit_records','n_workloads','total_task_slots','distinct_record_indices_drawn','min_draws_per_used_record','max_draws_per_used_record']])+'''
`workload_circuit_reuse.csv` có đủ 21 case ở cả main/external, cả validation/confirmation. Chỉ tái dựng input idx/arrival, hash confirmation trùng raw. Các số lượt lấy mẫu này tính trên bộ workload chung cho mỗi policy, không nhân 10 model rồi gọi thêm mạch độc lập. Với external Base, 30.000 slot tái dùng đúng 36 mạch, mỗi mạch xuất hiện 763-913 lần. W7 chỉ có 12 mạch. Không gọi 500 workload là 500 mạch độc lập hay chứng minh không trùng vật lý với dữ liệu lịch sử thiếu QASM.

Các so sánh external đầy đủ có trong `external_priority_comparisons.csv` (126 hàng, frozen63 và retuned63), mỗi hàng ghi đối chứng, delta, CI và p_Holm. Retuned chỉ thay heuristic bằng external validation, không train/tune lại agent. Các model SHA trùng main. Kết luận tổng hợp đã có ở bảng họ phía trên. Dữ liệu chọn baseline được tính lại ở `validation_baseline_rechecked.csv`; không dùng max test.

Auxiliary: `auxiliary_comparisons.csv` có đủ195 hàng và raw-ID treatment/reference. Delta luôn treatment - reference. Components dùng biến thể DDQN3 trừ đầy đủ DDQN3, cùng seed. Features dùng quan sát bỏ nhóm feature trừ quan sát đầy đủ, cùng algorithm/seed. Gamma0,95/0,99 ở T600 trừ cùng thuật toán gamma1, không suy gamma tốt toàn bộ case. Beta0,5/2, estimate_noise0,1/0,3 và speed_retraining0,8/1,25 so với SelectedBaseline chọn lại trên validation trong chính điều kiện đó. Stress dùng agent Base frozen so baseline frozen/retuned cùng môi trường dịch chuyển. Không trộn điểm giữa beta khác nhau như cùng objective.

'''+md(load('auxiliary_family_counts'))+'''
Bảng nhiễu ước lượng và train lại theo tốc độ, đầy đủ10 seed ×500 workload cho từng hàng, ngân sách1M/model:

'''+md(load('auxiliary_noise_speed')[['study','variant','algorithm','case','control','delta','ci_lo','ci_hi','p_holm','label']])+'''
estimate_noise nhân ước lượng exec quan sát bằng lognormal mean-one, cộng noise vào logF quan sát rồi chuẩn hóa f_rel; true runtime/reward không đổi. speed_retraining nhân D1CPS, ảnh hưởng exec, wait, action và reward; agent được train lại trong điều kiện đó. Delta dương trong hai bảng chỉ cho biết agent hơn baseline cùng điều kiện. Muốn nói “nhiễu giúp agent” hoặc “retrain tốt hơn frozen” cần đối chiếu chính agent sạch/frozen trên cùng điều kiện, hiện các phép so này không trực tiếp trả lời. Mức ý nghĩa thực tiễn là |delta|≥0,005; không chỉ đọc p. Tất cả195 hàng đã có nên không cần tăng số lượng thí nghiệm để điền báo cáo.

## 6. Queue, downtime và cooperative: đủ cho kết luận thăm dò

Nguồn rút gọn: `results/extensions_20261201_reduced_study_v1/`. Một case rate0,5/T60, 25 trajectory, mỗi49.152 bước,5seed4100-4104,100workload96000-96099 ghép cặp. Ba họ riêng: queue1, marl2, baseline4. CI95% crossed bootstrap chưa hiệu chỉnh, p hiệu chỉnh đúng họ. Đây là dữ liệu hồi cứu. Các mean dưới đây không tạo500mẫu độc lập cho t-test.

'''+md(ext[['family','comparison','delta_score','ci95_low','ci95_high','p_Holm','decision']])+'''
SJF PPO hơn FIFO PPO về score trong case này, nhưng cả PPO SJF vẫn thua SelectedBaseline SJF. Đây là so agent train riêng dưới hai queue discipline, không phải chỉ thay queue sau train cho cùng policy. Environment/nguồn mạch/shots/beta/time_scale/budget và workload bank tương ứng được giữ nhất quán, nhưng SJF làm thay động lực queue và reward thời điểm hoàn tất. Không gọi đó là so chỉ một thành phần mạng.

Downtime chặn start mới. Task đang chạy được hoàn tất, task đang chờ giữ tại node, không migration. WAIT chỉ hợp lệ khi không còn node vừa khả thi vừa up, rồi tiến tới sự kiện tiếp theo. PPO được đánh giá downtime là FIFO PPO frozen. Baseline frozen và retuned trùng raw vì cả FIFO và downtime validation chọn cùng ứng viên9 GreedyScoreTuned m=1, lambda=1; không phải copy nhầm CSV. SJF chọn ứng viên14 m=4, lambda=0,5. Không có model thích nghi downtime được đánh giá trong bộ rút gọn.

Các control cooperative:

'''+md(load('cooperative_control_design')[['mode','actor_input_dim','actor_output_dim','actor_parameters_formula','critic_parameters_formula','total_parameters_formula','information','action']])+'''
Số tham số suy ra từ kiến trúc MLP64×64 trong code, chưa phải lần nạp tensor mới. local dùng shared actor4đặc trưng chung + phần riêng của node, critic tập trung. global dùng full339chiều nhưng cùng cơ chế bids/arbiter. categorical dùng cùng full339 và chọn node trực tiếp. Global/categorical có cùng số tham số theo công thức nhưng khác phân phối và chiều entropy/logprob; local khác thông tin lẫn số tham số. PPO là thuật toán update khác cooperative A2C-style, nên không kết luận do riêng phân tán thông tin hay riêng multi-agent.

Fallback trên bảng test FIFO chỉ là khi mọi bid hợp lệ đều không chào, phải chọn node khả thi thay thế. local=1.784/30.000=0,0594667, global=1.769/30.000=0,0589667, categorical=0 theo cơ chế. Không gọi khoảng6% này là failure rate, retry rate hay xác suất fallback trên mọi môi trường. Số đầy đủ ở `extension_dispersion_fallback.csv`.

Train dùng Bernoulli bids và arbiter chọn ngẫu nhiên đều giữa ứng viên. Evaluation dùng thresholdlogit≥0 và ưu tiên node-ID đầu tiên. Chẩn đoán hiện có giữ threshold ở cả hai nhánh, chỉ đổi arbiter, trên10model(5local+5global)×20workload validation×(1first-ID+3random repeat)=800episode,48.000task. Không dùng để chọn lại checkpoint.

'''+md(load('arbiter_raw_reaggregated'))+'''
Mean validation local tăng0,147237 và global tăng0,157723 khi đổi arbiter. Đây là độ nhạy trong panel chẩn đoán, không là p-value/test mới, không so số này trực tiếp với mean test FIFO khác workload. Các quỹ đạo thay đổi sau action nên không cố định toàn bộ observation/offer sequence về sau. Chưa đo toàn bộ tác động sampling bids như lúc train. Chưa có bằng chứng cooperative tốt hơn categorical hoặc PPO.

Expanded đã có120job train xong,2caseT60/T600×6cell×10seed×49.152bước =5.898.240bước, nhưng chưa có evaluationCSV. Cần phân biệt “có model mới nhưng chưa đo” với “thiếu training”. Không buộc đánh giá toàn bộ để chốt kết luận rút gọn đã công bố.
'''
(O/'EXISTING_RESULTS.md').write_text(text)
proposals='''# Việc có thể làm tiếp - chỉ đề xuất, CHƯA thực hiện

## Kết luận

Không cần chạy lại main, tuning, auxiliary hoặc Aer chỉ để hoàn thiện bản báo cáo hiện hành. Dữ liệu đang có đủ để thêm bảng metrics/tail, panel Aer72/60, các bảng family/backend/width, số liệu xếp hạng17/18, phân rã ngân sách và giải thích control/arbiter. Hai việc evaluation nhỏ bên dưới là tùy chọn để trả lời câu hỏi còn hẹp, không phải điều kiện hợp thức hóa kết quả đã có. Chưa viết/sửa runner thực nghiệm, chưa sửa protocol hoặc mở đánh giá.

## Không cần chạy thực nghiệm

| Ưu tiên | Câu hỏi | Việc nhỏ nhất | Quy mô và thời gian | Phạm vi ảnh hưởng/lợi ích |
|---|---|---|---|---|
| P0 | Kết quả nào có sẵn nhưng chưa trình bày? | Dùng các CSV/đoạn diễn giải EXISTING_RESULTS.md để biên tập sau khi được giao | Không model/seed mới. Thời gian biên tập chưa đo, không ước lượng giả | Thêm panel72/60, F, p95/p99, SD và đánh đổi. Không thay raw/kết luận bằng chọn test |
| P0 | q và bảng chi phí có đúng không? | Sửa câu q gồm running+waiting và thay bảng chi phí cùng phạm vi | Không thực nghiệm. Dữ liệu đã tính xong | Chỉ sửa nội dung báo cáo và docs dẫn nguồn khi bước biên tập được cho phép |
| P0 | Có dùng nhầm thống kê cũ không? | Dẫn recomputed bản đính chính; gắn rõ historical CSV và đoạn MODEL_PROVENANCE lịch sử | Không thực nghiệm | Tránh tái xuất p=0 hoặc diễn giải speed retraining chưa làm trong phạm vi rebuild |

## Có thể tính lại từ log/raw, không evaluation

- CI: đã có kiểm toán crossed bootstrap5000 còn ràng buộc raw hash. Không cần lặp chỉ để tăng số lần chạy. Nếu người biên tập yêu cầu một bảng chênh lệch metric khác score, có thể tính paired mean/SD từ raw đã lưu, nhưng phải ghi đó là phân tích bổ sung; không tái dùng main63 cho hypothesis mới. Số cấu hình mới=0.
- F, meanT/wait/exec, p95/p99 per-episode, retry: đã trích xuất đủ trong thư mục này. Không cần chạy thêm. p95/p99 gộp task toàn cục không khôi phục chính xác từ mean và per-episode percentile; cũng chưa có câu hỏi bắt buộc cần metric mới đó.
- Wilson cho Aer72/60: đã tính lại từ số success k/8192, không Aer mới. Mean/SD/min/max theo cấu hình đã xuất CSV. Không gộp khác observable vào MAE.
- Tính lại tổng resource kỹ thuật toàn bộ retry/smoke/v1/v2: chỉ làm nếu cần hạch toán máy chi tiết, không cần cho so ngân sách khoa học. Phải đọc đủ status/log từng phiên, không suy từ tên/thời gian sửa file. Chưa có elapsed phase/tổng optimizer update được đo đồng nhất; không ước lượng bằng worker time.

## Hai bổ sung nhỏ tối đa, tùy chọn và chưa triển khai

### 1. Tách nốt ảnh hưởng sampling bids khỏi arbiter trên validation

- Câu hỏi: đánh giá deterministic khác train do threshold bids hay do arbiter, và độ lớn mỗi phần?
- Vì sao chưa đủ:800episode hiện có chỉ đổi arbiter trong khi giữ thresholdlogit≥0, chưa thử Bernoulli bids như train. Không cần multi-agent phải thắng mới có giá trị.
- Thiết kế tối thiểu:giữ nguyên10model hiện có(5local+5global),20validationworkload84000-84019. Bổ sung hai nhánh Bernoulli bids × arbiter first-ID/uniform,3repeat cố định cho mỗi model/workload/nhánh. Tận dụng hai nhánh threshold đã lưu cho bảng2×2, không chạy lại nếu input/hash không đổi.
- Quy mô mới:2mode×5model×20workload×2nhánh×3repeat=1.200episode,72.000task,0trainingstep. Không chọn checkpoint/arbiter bằng kết quả và không đưa vào main63. Chỉ báo paired descriptive effect, repeat/seed variability, không gộp1.200episode như mẫu độc lập.
- Ảnh hưởng:kết quả rút gọn đã khóa giữ nguyên; chỉ thêm chẩn đoán validation rõ phạm vi. Nếu cần thay inference chính, đó là protocol phiên bản mới, không tự sửa bảng test cũ.
- Thời gian:tệp ARBITER_DIAGNOSTIC.json/VALIDATION.csv không ghi elapsed runtime, nên **chưa xác định**. Không dùng thời gian training để suy thời gian inference. Tài nguyên dự kiến1workerCPU/1BLASthread, dùng model nhỏ có sẵn; RAM peak cần đo khi smoke ở lượt được phép sau, không khẳng định giới hạn đã benchmark.
- Ưu tiên:P2, hữu ích để giải thích mismatch, không chặn báo cáo.

### 2. Chỉ đánh giá khả năng thích nghi downtime từ checkpoint đã train sẵn

- Câu hỏi: PPO train với downtime có cải thiện so FIFO PPO frozen trong cùng downtime ở caseR0,5/T60 hay không?
- Vì sao chưa đủ:bộ rút gọn chỉ có FIFO PPO frozen. Expanded120 đã có checkpoint train downtime nhưng chưa evaluation.
- Thiết kế tối thiểu:một case rate05_tasks60, seed4300-4304 cố định theo thứ tự, hai nhóm checkpointPPOdowntime và FIFO từ CÙNG expanded child protocol, đánh giá cùng100workload đầu tiên trong panel expanded đã khai báo. So policy sau khi áp dụng cùng downtime. Đối chứng frozen/retuned lấy đúng validation lock điều kiện mới, không lấy baseline/test cũ tùy ý. Cần protocol bổ sung có phiên bản và evaluator/model/baseline lock trước khi scoring, không sửa protocol cũ.
- Quy mô:10model×100workload=1.000episode; nếu cần minh họa hai heuristic controls thì cộng2×100episode tối đa, tổng1.200episode.0trainingstep mới. Chỉ một contrast adaptation chính theo5seed ghép cặp, không gộp Holm63 cũ. Không chọn lại model sau khi xem kết quả.
- Ảnh hưởng:chỉ bổ sung kết luận một case/mức outage và một ngân sách49.152; không thay main/auxiliary hay gọi là robustness rộng. Thiếu quyền mở evaluation mới hiện tại nên CHƯA thực hiện. Runner hiện hành có gate toàn120model; cần kiểm khả năng xuất subset riêng/lock riêng ở lượt triển khai, không bỏ gate âm thầm.
- Thời gian:**chưa xác định**. Raw evaluation rút gọn chỉ có metrics/PROGRESS, không có elapsed chắc chắn. Expanded RESOURCE_PROBE_4096/8192 là training probe, không dùng để ước lượng evaluation. Ưu tiên1worker CPU/1thread hoặc2worker nếu smoke đo được, không cần6worker để đánh đổi khả năng kiểm chứng.
- Ưu tiên:P2, chọn nếu nhóm thật sự cần câu trả lời thích nghi downtime. Không bắt buộc đánh giá đủ120cell để có một kết luận nhỏ.

## Cần training mới/thay đổi lớn - tạm hoãn

- Train lại cooperative để đồng nhất stochastic arbiter ở inference, hoặc đổi action/observation:đòi protocol/tuning/retraining riêng. Không cần để báo cáo kết quả âm hoặc bất định hiện có.
- Tăng seed/ngân sách hoặc train MAPPO chỉ vì multi-agent chưa thắng:không có căn cứ bắt buộc, tạm hoãn.
- Thay proxy/reward, calibration động hoặc đo CLOPS/19,95 vật lý:không được giải quyết chỉ bằng Aer thêm. Cần dữ liệu/phần cứng/protocol đo phù hợp. Chưa có cơ sở thời gian/tài nguyên, không hứa hẹn.
- Aer thêm family/layout/seed:cả ba panel đã đủ cho minh họa giới hạn proxy. Chưa có câu hỏi mới cần một panel thứ tư, nên không đề xuất chạy Aer bổ sung ở giai đoạn này.

Không có hành động nào trong danh sách này đã được triển khai hay khởi chạy ở lượt kiểm kê.
'''
(O/'PROPOSED_RUNS.md').write_text(proposals)
# Snapshot all documents/read inputs hashes unchanged; record no writes outside the new directory via Git diff scope.
(O/'GIT_STATUS_AFTER.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
# Current Git status can differ only by newly created inventory directory.
before=(O/'GIT_STATUS_BEFORE.txt').read_text().splitlines();after=(O/'GIT_STATUS_AFTER.txt').read_text().splitlines();changes=[x for x in after if x not in before];assert all('results_summary/evidence_inventory_20261203_v1/' in x for x in changes),changes
manifest={str(p.relative_to(O)):sha(p) for p in O.rglob('*') if p.is_file() and p.name not in ['INVENTORY_MANIFEST.json']}
(O/'INVENTORY_MANIFEST.json').write_text(json.dumps({'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Read-only evidence inventory. No new model evaluation/training/Aer or report edits. All outputs in this directory.','files_sha256':manifest},ensure_ascii=False,indent=2)+'\n')
print('Wrote AUDIT_STATUS.md, EXISTING_RESULTS.md, PROPOSED_RUNS.md')
