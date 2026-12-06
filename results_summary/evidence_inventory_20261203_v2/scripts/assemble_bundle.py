"""Assemble editorial bundle from saved tables. No report or experiment execution."""
from pathlib import Path
import argparse,datetime,hashlib,json,shutil,subprocess,sys,zipfile
import numpy as np,pandas as pd

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def md(frame):
    def val(x):
        if isinstance(x,(float,np.floating)):return 'Không áp dụng' if pd.isna(x) else f'{x:.6g}'
        return str(x)
    return '| '+' | '.join(map(str,frame.columns))+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(val(x).replace('|','/') for x in row)+' |' for row in frame.itertuples(index=False,name=None))+'\n'
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--generated',type=Path,required=True);args=parser.parse_args();root=args.repo.resolve();out=args.out.resolve();old=root/'results_summary/evidence_inventory_20261203_v1';audit=root/'results_summary/report_review_20261202';generated=args.generated.resolve();table=out/'tables';metadata=out/'metadata';table.mkdir(exist_ok=True);metadata.mkdir(exist_ok=True);sources=[]
    def copy(source,dest,role):
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest);assert sha(source)==sha(dest);sources.append({'bundle_path':str(dest.relative_to(out)),'repo_source':str(source.relative_to(root)),'sha256':sha(source),'role':role})
    for path in generated.joinpath('tables').glob('*.csv'):copy(path,table/path.name,'Table regenerated/copied from v1 + new saved-raw analysis, see SOURCE_INPUTS.json')
    for name in ['SOURCE_INPUTS.json','RETRAINED_FROZEN_PROVENANCE.json']:copy(generated/name,metadata/name,'New analysis provenance; no inference')
    # Preserve v1 manifest unchanged; verify its entire content before reusing.
    v1=json.loads((old/'INVENTORY_MANIFEST.json').read_text())
    for name,h in v1['files_sha256'].items():assert sha(old/name)==h,name
    copy(old/'INVENTORY_MANIFEST.json',metadata/'V1_INVENTORY_MANIFEST.json','Unchanged preceding inventory version')
    for name in ['RAW_AUDIT.json','WIDTH7_BEHAVIOR.json','CHECKPOINT_TENSOR_AUDIT.json','CHECKPOINT_TENSOR_DIMENSIONS.csv','REDUCED_RAW_AUDIT.json','ARBITER_DIAGNOSTIC.json','ARBITER_DIAGNOSTIC_PROTOCOL.json','DEMO_STATISTICS_OVERLAY.json','HOLM_CORRECTION_IMPACT.json','REPORT_CHECK.json','RENDER_REVIEW.json','REPORT_SHA256SUMS']:
        copy(audit/name,metadata/'prior_audit'/name,'Existing audit evidence, not rerun inference/render')
    for name in ['requirements.txt','requirements-report.txt','requirements-rebuild.txt']:
        copy(root/name,metadata/'environment'/name,'Declared dependency versions')
    for key,path in {'PRIMARY_PROTOCOL':'results/rebuild_20261123_mqt_v3/PROTOCOL.json','PRIMARY_FINAL_LOCK':'results/rebuild_20261123_mqt_v3/FINAL_LOCK.json','BUDGET_SELECTION':'results/rebuild_20261123_mqt_v3/BUDGET_SELECTION.json','MODEL_SELECTION':'results/rebuild_20261123_mqt_v3/MODEL_SELECTION.json','AUX_PROTOCOL':'results/rebuild_20261123_mqt_aux_v3/AUX_PROTOCOL.json','AUX_LOCK':'results/rebuild_20261123_mqt_aux_v3/AUX_LOCK.json','EXTERNAL_PROTOCOL':'results/rebuild_20261123_external_mqt_v2/PROTOCOL.json','EXTERNAL_CORPUS_MANIFEST':'results/rebuild_20261123_external_mqt_v2/corpus/MANIFEST.json','AER360_PROTOCOL':'results/official/quantum_validation_repaired/repair_protocol.json','AER72_PROTOCOL':'results/post_submission_20261113_054813/quantum/protocol.json','AER36_PROTOCOL':'results/rebuild_mqt_aer_probe_20261123/PROTOCOL.json','EXTENSION_PROTOCOL':'results/extensions_20261201_reduced_study_v1/PROTOCOL.json','EXTENSION_BASELINE_SELECTION':'results/extensions_20261201_reduced_study_v1/BASELINE_SELECTION.json','CALIBRATION':'data/calibration.json'}.items():
        copy(root/path,metadata/'protocols'/(key+'.json'),'Historical immutable metadata copy; no raw/checkpoints')
    for path in ['rebuild/variants.py','rebuild/research_environment.py','rebuild/factory.py','src/env.py','src/heuristics.py','scripts/audit_report_raw_20261202.py','scripts/audit_width7_behavior.py']:
        copy(root/path,metadata/'source_reference'/path,'Code reference only. Do not execute audits with historical output destinations.')
    for path in sorted((audit/'figures').glob('*.png')):copy(path,out/'figures'/path.name,'Existing grouped validation learning curve, no new plot/evaluation')
    curves=root/'results_summary/rebuild_20261123_mqt_v3/curves/curve_mean_sd.csv'
    copy(curves,table/'learning_curves_validation_mean_sd.csv','Existing aggregate of 630 saved validation curves')
    # Tables verify against previous descriptive analysis, not model reruns.
    now=pd.read_csv(table/'retrained_vs_frozen_existing_raw.csv');previous=pd.read_csv(old/'retrained_vs_frozen_existing_raw.csv');merged=now.merge(previous,on=['study','variant','algorithm'],suffixes=('_new','_old'),validate='one_to_one')
    for name in ['retrained_mean','frozen_mean_same_condition','delta_retrained_minus_frozen','ci95_lo_unadjusted','ci95_hi_unadjusted']:assert np.allclose(merged[name+'_new'],merged[name+'_old'],atol=1e-14,rtol=0)
    status=(old/'AUDIT_STATUS.md').read_text();existing=(old/'EXISTING_RESULTS.md').read_text();proposed=(old/'PROPOSED_RUNS.md').read_text()
    existing=existing.replace('Các họ độc lập:','Các họ kiểm định được hiệu chỉnh riêng theo phạm vi phân tích:')
    oldsentence='Gamma0,95/0,99 ở T600 trừ cùng thuật toán gamma1, không suy gamma tốt toàn bộ case.'
    assert oldsentence in existing
    existing=existing.replace(oldsentence,'Gamma 0,95/0,99 ở T600 trừ cùng thuật toán gamma 0,90, ghép cùng seed. Cả hai nhánh là model auxiliary train riêng; đối chứng không phải main gamma 0,99 và không phải gamma 1. Không suy gamma tốt cho toàn bộ case.')
    existing=existing.replace('Muốn nói “nhiễu giúp agent” hoặc “retrain tốt hơn frozen” cần đối chiếu chính agent sạch/frozen trên cùng điều kiện, hiện các phép so này không trực tiếp trả lời.','Các bảng auxiliary ban đầu này không trực tiếp trả lời “retrain tốt hơn frozen”. Mục 7 bên dưới đã tính đủ 12 đối chiếu train lại–frozen từ các raw khác đang có trong AUX_LOCK. Vẫn không được suy “thêm nhiễu giúp agent khi đánh giá ở môi trường sạch”.')
    existing=existing.replace('Các họ độc lập','Các họ kiểm định được hiệu chỉnh riêng theo phạm vi phân tích')
    existing=existing.replace('''### Cặp xếp hạng 17/18''','''### Cặp xếp hạng 17/18 và đối chứng lựa chọn cố định''')
    # Add new qualified information without pretending the unchanged report contains it.
    selections=pd.read_csv(table/'aer36_selection_summary.csv');tails=pd.read_csv(table/'priority_tails_comparison_long.csv');gamma=pd.read_csv(table/'gamma_contrast_provenance.csv')
    display=selections[['rule','pairs','matches','match_rate','mean_fidelity_loss','max_fidelity_loss']].copy();display.columns=['Quy tắc','Số cặp','Khớp backend tốt nhất','Tỷ lệ khớp','Mất fidelity TB','Mất fidelity lớn nhất']
    extra='''\n## 8. Đính chính và bổ sung phiên bản v2\n\n### 8.1. Đối chứng gamma đúng là 0,90\n\nAUX_LOCK.comparisons ghi control=gamma0.9_same_seed. Đã đọc config và raw-ID cả 60 cặp model-seed (6 phép so × 10 seed): nhánh khảo sát γ=0,95 hoặc0,99, đối chứngγ=0,90, cùng T600, cùng seed2000–2009, cùng500 workload90000–90499, mỗi nhánh1M bước. `gamma_contrast_provenance.csv` lưu raw-ID hai nhánh, JOB/model, gamma và fingerprint. Đây không phải so trực tiếp với checkpoint mainγ=0,99. Số delta/CI/p đã có KHÔNG đổi; chỉ câu diễn giải v1 sai.\n\nKiểm tài liệu hiện hành: DOCX rebuild trước chỉnh lý và DOCX chỉnh lý, nguồn builder và bảng auxiliary đều ghi0,90 đúng. Không phát hiện lỗi “đối chứng gamma1” lan sang các tài liệu đó. Bản v1 và script viết văn bản v1 được giữ nguyên như lịch sử, không đóng gói chúng làm công cụ tái tạo hiện hành.\n\nCác họ kiểm định được hiệu chỉnh riêng theo phạm vi phân tích; không khẳng định độc lập thống kê vì tái sử dụng model và workload.\n\n### 8.2. Aer: proxy không vượt luật cố định Perth trên panel hiện có\n\nFidelity bị mất = max(fidelity_Perth,fidelity_Lagos) - fidelity của backend được quy tắc chọn, theo từng cặp cùng family/width. Giá trị là fidelity tuyệt đối, không phải phần trăm. Mẫu số18 là18 cặp ×2 fake backend, không phải18 backend độc lập. Có thể xem đây là18 bài toán lựa chọn trong panel cố định, không suy sang backend/family khác.\n\n'''+md(display)+'''\nHai proxy đều chọn Perth ở cả18cặp, trùng hoàn toàn quy tắc cố định Perth. Do đó tỷ lệ17/18 không chứng minh proxy vượt đối chứng cố định. Gate-only không làm thay đổi lựa chọn trong panel này. Luật Lagos khớp1/18, mất TB0,0592303 và lớn nhất0,196019. Proxy/Perth mất TB0,000135597 và lớn nhất0,00244074, tại BV3. Sai thứ hạng ở một cặp có thể đi kèm chênh lệch fidelity nhỏ; xếp đúng không đồng nghĩa gần nhau về giá trị.\n\n`aer36_selection_pairs.csv` có fidelity hai backend, chênh lệch có dấu Perth−Lagos, chênh lệch tuyệt đối best−worst, lựa chọn và fidelity loss của cả bốn quy tắc. `aer36_selection_rules_long.csv` có72 hàng (18cặp×4quy tắc). Không gộp72hàng này với panel Aer72 lịch sử, vốn là thí nghiệm khác. Không so proxy có readout như cùng observable với state fidelity trước đọc.\n\nPanel360 vẫn là360 khóa thiết kế, nếu chỉ bỏ30 bản n=2/star tương đương chain thì còn330 nhưng số liệu lịch sử360 giữ nguyên. Panel bổ sung72 loại12 bản n=2/star còn60 và bảng mô tả dùng mẫu số60 khi đã loại trùng. Panel36 có36 cấu hình, hoặc18cặp khi đánh giá chọn backend. Không gộp các mẫu số hay metric khác định nghĩa.\n\n### 8.3. Score tốt hơn có thể đi cùng tail cao hơn\n\nMean p95/p99 episode là: tính percentile trên task của từng episode rồi lấy trung bình theo workload/seed. Không phải percentile của toàn bộ task gộp. Đơn vị giây mô phỏng. Chênh lệch tuyệt đối = DRL−SelectedBaseline; tương đối=(DRL−baseline)/baseline×100 khi baseline dương. Không báo phần trăm cho score tổng hợp có thể âm; F/f_rel có thể tính phần trăm nhưng không gọi là fidelity vật lý. Không có phép kiểm metric-specific cho các tail này nên không gắn nhãn ý nghĩa thống kê.\n\n'''
    dqn=tails[(tails.algorithm=='DQN')&(tails.metric=='p99_T')][['case','drl_mean','baseline_mean','delta_drl_minus_baseline','relative_delta_percent']].copy();dqn.columns=['Case','DQN mean p99(s)','Baseline mean p99(s)','Δ(s)','Δ tương đối(%)'];extra+=md(dqn)+'''\nBase:+21,3103s(+33,04%); R0,5:+30,8245s(+19,50%); T600:+95,0209s(+160,38%). OL ngược lại: DQN mean p99 thấp hơn baseline374,2157s(−20,48%) nhưng score thấp hơn. Những đánh đổi này cần giữ khi trình bày kết quả thuận lợi. Bảng đủ3DRL×4case×6metric=72hàng ở `priority_tails_comparison_long.csv`, có score, meanT, mean p95 episode, mean p99 episode, F, f_rel và delta. Bản wide12hàng dành cho nhập bảng Word. Không suy ngược phân vị toàn cục từ các thống kê đã tổng hợp.\n\n### 8.4. Mức đối chiếu được phép của 12 hàng retrained–frozen\n\nĐã kiểm240raw-ID (12phép so×10seed×2nhánh) theo120cặp model-seed; model frozen có thể tái sử dụng giữa điều kiện, không gọi240ID là240model độc lập. Mỗi cặp dùng cùng môi trường đánh giá, cùng active hyperparameter và cấu hình ngân sách/cadence1M. Hai môi trường train khác ở đúng điều kiện đã thiết kế (estimate_sigma hoặc node_mods.slow). Model frozen được train Base sạch, model train lại được train trong điều kiện thay đổi.\n\nTuy nhiên driver của hai nhánh khác origin: auxiliary VariantTrainer/ResearchEnv so với primary CompactTrainer/CompactEnv. Cùng seed không bảo đảm cùng chuỗi RNG, lịch sử gradient hoặc dữ liệu replay. Vì vậy đây là đối chiếu hậu kiểm hai chế độ huấn luyện có cùng ngân sách/HP cấu hình và cùng điều kiện đánh giá, không phải chứng minh chỉ một phép thay duy nhất gây ra chênh lệch. Không đặt nhãn thắng trong main63/họ cũ. CI95% crossed bootstrap5000, chưa hiệu chỉnh.\n\nRaw auxiliary không có cột environment_version. Không điền nhãn giả: phiên bản observation compact58-v1 được lấy từ lock; reward_mode/beta/t_max/penalty được ghi theo config. Phiên bản môi trường gắn bằng AUX_PROTOCOL hash, canonical evaluated-env hash và hash factory/ResearchSim/variants/src.env trong JSON.\n\nNguồn chi tiết: `metadata/RETRAINED_FROZEN_PROVENANCE.json`(120cặp) chứa cấu hình, reward, HP, điều kiện train, nguồn driver, đường model và model SHA. `retrained_frozen_seed_provenance.csv` chứa từng seed/raw-ID; `retrained_frozen_workload_fingerprints.csv` chứa6.000hàng (12điều kiện×500workload), áp dụng cho cả10seed/hai nhánh sau kiểm equality. `retrained_vs_frozen_existing_raw.csv` có12mean/delta/CI/seedbootstrap. Script `scripts/generate_additional_tables.py` tính lại tất cả từ raw, không inference.\n\n### 8.5. Chi phí cùng phạm vi và giá trị chưa kiểm kê\n\nCũ main+tuning=67,26triệu bước; mới main+tuning=875,10triệu bước. Tổng1.622,10triệu bước mới gồm thêm27Mpilot và720Mauxiliary, không phải cùng phạm vi với67,26M. Ô lịch sử thiếu số không phải0: bảng `cost_same_scope.csv` thêm cột trạng thái “đã kiểm kê”, “chưa kiểm kê đầy đủ cùng phạm vi” hoặc “không áp dụng” cho thiết kế extension mới. Bộ cũ đã có OOD, ablation, gamma bổ sung, speed sensitivity và Aer, nhưng chưa hạch toán đầy đủ cùng phạm vi trong bảng chi phí này. Không nói bộ cũ chưa có nghiên cứu bổ sung.\n\n'''
    existing+='\n'+extra
    status+='''\n## Đính chính v2 và phạm vi đóng gói\n\n- Lỗi được xác nhận trong v1: câu gamma dùng sai đối chứng1 thay vì0,90. Config/lock/raw-ID đã kiểm; số liệu không đổi. Cụm “các họ độc lập” được thay bằng “các họ kiểm định được hiệu chỉnh riêng theo phạm vi phân tích”. Không suy độc lập thống kê.\n- Aer17/18 có đối chứng cố định: proxy-readout, proxy-gate-only và luônPerth có cùng lựa chọn ở18/18cặp. Không có bằng chứng vượt luônPerth. Fidelity loss được bổ sung riêng theo18cặp, không gộp panel360/72/36.\n- Tail: dữ liệu đã có, DQN mean p99 cao hơn baseline ởBase/R0,5/T600 dù score cao hơn. Chưa có kiểm định riêng cho metric này.\n- 12đối chiếu hậu kiểm có provenance theo120cặp seed, workload hash và nguồn driver. Khác origin driver nên không diễn giải thành ablation nhân quả một yếu tố. CI và mean trùngv1; bổ sung metadata, không tạo evaluation mới.\n- Entry point hiện hành mới `scripts/export_current_tables.py` kiểm22/20/20/1, schema suy biến và Holm, kiểm3.716raw SHA rồi xuất bảng sang thư mục mới. Builder báo cáo trước đính chính đòi cờ acknowledge-historical-statistics trước khi có thể tạo DOCX. Những CLI summarize đã khóa fingerprint giữ nguyên để tái lập lịch sử, được đánh dấu không dùng cho bảng hiện hành.\n- Không sửa DOCX/PDF, raw, checkpoint hay lock. Không stage/commit/push. Bộ kiểm kêv1 và manifest của nó được giữ nguyên byte.\n'''
    proposed+='''\n## Chốt đề xuất ở phiên bản v2\n\nKhông cần Aer mới để tính bốn luật chọn backend hoặc fidelity loss. Không cần evaluation mới để báo mean p95/p99 episode hoặc12đối chiếu train lại–frozen. Các bảng đã đủ và script tái tạo nằm trong gói. Không dùng kết quả proxy=luậtPerth để đề xuất thêm backend chỉ nhằm tạo chiến thắng. Hai chẩn đoán nhỏ ở trên vẫn chỉ là tùy chọn, chưa triển khai. Việc ưu tiên hiện tại là biên tập báo cáo theo REPORT_EDITING_BRIEF.md.\n'''
    for name,text in [('AUDIT_STATUS.md',status),('EXISTING_RESULTS.md',existing),('PROPOSED_RUNS.md',proposed)]:
        for path in sorted(table.glob('*.csv'),key=lambda p:-len(p.name)):text=text.replace('`'+path.name+'`','`tables/'+path.name+'`')
        text=text.replace('`derive_retraining_contrasts.py`','`scripts/generate_additional_tables.py`')
        # Copy text is reference material; actual v1 unchanged.
        text=text.replace('Script cùng thư mục','Script trong scripts/')
        (out/name).write_text(text)
    # No new rendering: these are editing instructions only.
    (out/'REPORT_EDITING_BRIEF.md').write_text('''# Đề cương biên tập báo cáo NT409 - chưa áp dụng vào Word

## Mục tiêu và căn cứ

Mục tiêu tham khảo30–40trang kể cả phụ lục, không phải hạn mức bắt buộc. Giữ Times New Roman13, Equation native và giải thích ký hiệu/đơn vị/nguồn. Không giảm font để ép số trang. Báo cáo hiện hành62trang còn nhiều trang bảng ngắn, chuyển section và195phép so chi tiết. Cần tổ chức lại nội dung trước khi chỉnh layout. Lượt bàn giao này KHÔNG sửa DOCX/PDF hay mục lục.

Căn cứ số hiện hành: metadata/prior_audit/RAW_AUDIT.json, tables/main_summary_display.csv và tables/comparisons_all.csv. Đọc AUDIT_STATUS.md trước, rồi EXISTING_RESULTS.md. Không lấy bảng22/21/20 của nguồn lịch sử thay bảng22/20/20/1. Gamma phụ so0,95/0,99 với0,90, không với1 hay main0,99.

## Mục lục gọn và ngân sách trang tham khảo

| Phần | Trang tham khảo | Nội dung phải giữ |
|---|---:|---|
| Bìa, thành viên, giảng viên và mục lục |2| Giữ tên nhóm và Thạc sĩ Phan Trung Phát. TOC tự động, không trang trống |
|1. Câu hỏi và kết quả nổi bật|1| Phạm vi mô phỏng,22/20/20/1,20/22thắng đạt0,005, không bảo đảm DRL thắng mọi case |
|2. Hệ thống, dữ liệu và mô hình|3| Ví dụ hai node, FIFO/retry, dataset/split, compact58, runtime/quality và nguồn |
|3. Thuật toán, công thức và metrics|4–5|12heuristic+tunedbaseline+3DRL; đủ ký hiệu/đơn vị, nguồn công thức, điều chỉnh do nhóm; metrics |
|4. Protocol và thống kê|2–3| Validation→lock→evaluation,10seed×500workload, seed t-test/CI/Holm, test đã xem, W7 suy biến |
|5. Kết quả chính và đánh đổi|4–5| Bảng tổng, Base/R0,5/T600/OL, tail vàF; giữ case bất lợi và chưa xác định |
|6. External và nghiên cứu bổ sung|3| Mạch sau lọc, frozen/retuned, tóm tắt7họaux; ví dụ có lợi/bất lợi, không195hàng |
|7. Queue, downtime, cooperative|2| Đối chứng, semanticsWAIT, fallback, arbiter, kết quả thăm dò và giới hạn |
|8. Aer và giới hạn vật lý|2| Tách3panel, bảng4quy tắc chọnbackend, không hơnluậtPerth,19,95 chưa xác thực |
|9. Giới hạn và kết luận|1| Phạm vi suy luận và đánh đổi, không đồng nhất chưa bác bỏ với tương đương |
|Tài liệu tham khảo|2| Nguồn công thức cụ thể, đủ định danh tài liệu và vị trí, không bỏ để rút trang |
|Phụ lục chọn lọc|6–8| Ma trận, đối chứng theo case, cấu hình, đường học chọn lọc và truy vết ngắn |

Tổng khoảng32–39trang tùy bảng/hình và Word render. Nếu cần thêm trang để bảng đọc được, ưu tiên tính rõ ràng. Không tuyên bố đạt số trang khi chưa dựng và render.

## Bảng và hình: giữ đâu, vì sao

| Nhóm | Phần chính | Phụ lục / gói bằng chứng | Lý do |
|---|---|---|---|
| Ma trận21×15 | Bảng tóm tắt số case/winner mô tả và số kiểm định | Phụ lục chia thành3bảng dọc5policy, lặp21case; CSV đủ trong gói | Đọc theo nhóm, không ép15cột vào A4 |
| Main63 | Tổng theoDRL và4case trọng tâm, delta/CI/p/label cần cho lập luận | Phụ lục tách mỗiDRL21case nếu đủ chỗ; toàn bộCSV trong gói | Giữ đủ kết quả âm/N/A, tránh lặp nhiều bảng thống kê trong thân |
| SelectedBaseline | Giải thích68ứng viên và validationselection, ví dụBase/R0,5 | Phụ lục bảng21case tên,m,lambda,score; raw-ID/hash chỉ ở gói | Không gây hiểu chọn max test hoặc chỉ so3heuristic đơn giản |
| Metrics/đánh đổi | Hai bảng dọc: score/F/f_rel và meanT/p95/p99 cho4case | Bảng đủmean/SD hai trục, raw-ID trongCSV | Đọc được trade-off, không gọi score tốt là mọi metric tốt |
|195auxiliary | Bảng7họ n/đối chứng/chiềudelta/budget; vài trường hợp đại diện có câu hỏi rõ | Toàn bộ195hàng và provenance trong gói, KHÔNG chép toàn bộ vào phụ lục Word | Tránh10trang danh sách khó đọc, vẫn tái lập được |
|12retrained–frozen | Nếu sử dụng, một bảng gọn theoalgorithm×condition và nêu hậu kiểm | CI/seed/fingerprint/config đầy đủ ở gói | Không hòa vào main63, không bỏ caveat khác driver |
|External | Bảng count mạch sau lọc và tổng63frozen/retuned, vài case | Fullcase/CI/p/raw-ID ởCSV |500workload không phải500mạch |
|Queue/downtime/cooperative | Một bảng7contrast và bảngcontrol/arbiter ngắn, gộp trang | Provenance, thông số chi tiết/120job chưaeval ởgói | Trình bày đúng kết quả thăm dò, khôngMAPPO/multi-agent superiority |
|Aer | Bảng tách3panel và4quy tắc chọnbackend trên18cặp | Full36/60/360config và summarytheofamily/backend/width ởCSV |17/18 không hơnalwaysPerth, khácmetric khônggộpMAE |
|21learningcurve | Một hình2×2 choBase/R0,5/T600/OL, chữ đủ đọc | Nhómwidth/node/budget/reward chọn lọc ởphụ lục; đủ7hình/CSV tronggói | Giữvalidation,mean±SD10seed, đơnvịtrục; không thaytestcurve |
|Chi phí | Main+tuning cùngphạmvi67,26M/875,10M, táchpilot/aux/extension | Metadatajob/timeđầy đủ trongCSV | Không so tổngkhácphạmvi hoặc worker time thànhelapsed |
|Nguồn công thức | Tên tài liệu, mục/công thức, định nghĩa đầy đủ ngay phầnphươngpháp | Hash/path/hàmthực thi dài chuyển gói, bảngtrace ngắn ởphụ lục | Rútchi tiếtkỹ thuật nhưng không mất nguồn/ýnghĩa kýhiệu |

## Quy tắc trình bày Word khi biên tập sau

- A4 dọc là mặc định. Tách bảng theo nhóm cột/DRL/case trước khi nghĩ tới trang ngang. Trang ngang chỉ giữ khi bảng thật sự không thể chia mà vẫn hiểu được.
- Xóa page break/section break thừa. Giữ section khi thật sự cần đổi hướng giấy/header. Gộp bảng ngắn và phần giải thích vào cùng trang, không dành một trang cho vài dòng.
- Dùng Heading cho tiêu đề thật. Keep-with-next cho tiêu đề/chú thích, tránh heading riêng ở cuối/trên một trang. Phụ lục bắt đầu ở đầu trang có nội dung, không ngay cuối trang đường học.
- Lặp header bảng khi sang trang. Không cắt hàng giữa trang. Căn số/đơn vị nhất quán, không giảm font để ép bảng. Tên hiển thị ngắn kèm bảng ánh xạ identifier.
- Đường học: chỉvalidation,mean±SDgiữa10seed, khônggọi vùngtôCI. Gộphình theo câu hỏi nhưng giữ trục/chú thích đọcđược, tránh thumbnailquánhỏ.
- Công thức giữ Word Equation. Mỗi ký hiệu/chỉ số/tập chỉ số và đơn vị được định nghĩa sát công thức. Phân biệt kế thừa, thích nghi và tự thiết kế. Không gộp trích dẫn chung cho chi tiết nguồn không hỗ trợ.
- Thống kê: mean winner khác kiểm định; CI chưa hiệu chỉnh, p_Holm hiệu chỉnh riêng phạm vi; không khẳng định các họ độc lập; không bác bỏH0khôngchứngminhtươngđương; W7N/A không phải p=1 hợp lệ.
- Tail: mean p99episode không phải p99global. F/f_rel khác statefidelity vàZ-success. Proxy xếpbackend17/18 không hơnalwaysPerth. 19,95 truy được code không là đo phần cứng.
- Giữ giới hạn test đã xem và mạch tái sử dụng. Không biến family label mới/workload seed mới thành cam kết test hoàn toàn chưa xem.
- Sau khi sửa mới cập nhật TOC/PAGE/cross-reference, render toàn bộ và kiểm từng trang. Không dùng bản PDF62trang hiện tại làm chứng nhận cho bản đã biên tập mới.
''')
    # Reflow our editorial text spacing in a narrowly scoped, path-safe replacement map.
    replacements={'0,95 hoặc0,99':'0,95 hoặc 0,99','đối chứngγ':'đối chứng γ','seed2000':'seed 2000','500 workload90000':'500 workload 90000','nhánh1M':'nhánh 1M','mainγ':'main γ','ghi0,90':'ghi 0,90','18cặp':'18 cặp','cả18':'cả 18','TB0,':'TB 0,','nhất0,':'nhất 0,','khớp1/18':'khớp 1/18','BV3':'BV 3','72hàng':'72 hàng','36cấu hình':'36 cấu hình','30 bản':'30 bản','12phép':'12 phép','10seed':'10 seed','2nhánh':'2 nhánh','120cặp':'120 cặp','240raw':'240 raw','6.000hàng':'6.000 hàng','12điều kiện':'12 điều kiện','500workload':'500 workload','cả10':'cả 10','12mean':'12 mean','5000':'5.000','67,26triệu':'67,26 triệu','875,10triệu':'875,10 triệu','1.622,10triệu':'1.622,10 triệu','Mpilot':'M pilot','Mauxiliary':'M auxiliary','cũ. Ô':'cũ. Ô','bằng0':'bằng 0'}
    for name in ['AUDIT_STATUS.md','EXISTING_RESULTS.md','PROPOSED_RUNS.md','REPORT_EDITING_BRIEF.md']:
        p=out/name;s=p.read_text()
        for left,right in replacements.items():s=s.replace(left,right)
        p.write_text(s)
    # Commands/documentation and sources are packaged separately below by final checker.
    (metadata/'SOURCE_PATHS.json').write_text(json.dumps({'bundle_version':'evidence_inventory_20261203_v2','sources':sources},ensure_ascii=False,indent=2)+'\n')
    print('Assembled editorial files and source metadata',out)
if __name__=='__main__':main()
