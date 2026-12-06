# Kết quả kiểm tra campaign NT409 v3

## Kết luận về việc đã chạy xong hay chưa

**Phần train, evaluation và Aer theo kế hoạch đã hoàn tất thật. Kiểm toán dữ liệu lưu và tổng hợp v2 đã qua. Không cần train hoặc evaluation nối tiếp để đủ coverage đã khai báo.**

Việc không còn worker tự nó không chứng minh hoàn tất. Kết luận ở đây dựa trên đủ grid case/algorithm/seed, checkpoint, số bước thật trong model, optimizer state, hash, raw key/repeat/fingerprint và log từng phase. Không dựa riêng vào COMPLETE. Lượt audit này không chạy lại inference, training hoặc Aer.

| Hạng mục | Bằng chứng đã kiểm |
|---|---|
| Trajectory dài mới |180/180, ba kịch bản × sáu cell × 10 seed |
| Mốc ngân sách |Đủ 180 checkpoint tại mỗi mốc49.152,250.112,1.000.064, tổng540 snapshot. Không phải540 training run độc lập |
| Ngân sách cuối |Validation chọn1.000.064bước. Tổng tương tác180.011.520bước, không cộng trùng các milestone |
| Expanded ngân sách ngắn |Đủ120 checkpoint cũ49.152bước, đủ172 tệp evaluation gồm model-condition và heuristic |
| Evaluation dài |258/258 tệp,500 workload và3 repeat cho policy ngẫu nhiên. Tổng339.000hàng raw, chưa tính diagnostic |
| Expanded evaluation |17.200hàng raw,100workload, chế độ deterministic theo protocol riêng |
| Chẩn đoán arbiter |240/240tệp,6.000episode validation, đủ2×2 và grid seed/case |
| Aer mới |636/636 cấu hình duy nhất,106 mạch nguồn,198validation/438confirmation. Đúng3backend,logical3/5/7,ISA/actual7 |
| Checkpoint kiểm byte |660generation:540mốc mới và120 checkpoint Expanded. Đọc tensor/optimizer/steps, không gọi đó là replay inference |

Nguồn: independent_checks_verified/VERIFIED.json và các CSV checkpoint_checks/raw_checks/diagnostic_checks/baseline_validation_checks. Bộ chính lịch sử22/20/20/1 không thay đổi.

## Vì sao xong nhanh hơn ước lượng?

Bắt đầu 05/12/2026 00:15:48. Phase cuối kết thúc 05/12/2026 09:49:05. Tổng elapsed **9.5547giờ**, khoảng9 giờ 33 phút, có tính lần smoke-stop/resume.

- Tổng elapsed của ba phase train là7.3799giờ. Đây là thời gian trôi qua khi6 worker cùng chạy, không phải tổng worker time.
- Evaluation dài:1.7580giờ.
- Dự báo16,47 giờ là dự báo tài nguyên có hệ số an toàn1,2 cho train và1,5 cho evaluation, có thêm dự phòng kiểm toán/đóng gói. Probe ngắn còn gồm khởi tạo/nạp bank/model, chi phí cố định ấy không tăng tuyến tính theo số bước. Do đó dự báo thận trọng cao hơn thực tế là có thể xảy ra.
- 24 giờ là trần ngân sách, không phải bắt buộc chạy đủ24 giờ. Không có bằng chứng cohort bị cắt xuống49k hoặc250k: đủ540marker và model.num_timesteps/steps xác nhận mốc cuối đã đạt.
- Training là mô phỏng hàng đợi và mạngMLP nhỏ trênCPU. Không phải mô phỏng mạch lượng tử/Aer ở từng bước training.

| phase | completed | planned | elapsed_minutes |
| --- | --- | --- | --- |
| expanded120_evaluation | 58 | 172 | 1.08268 |
| expanded120_evaluation | 172 | 172 | 7.99769 |
| aer_validation | 198 | 198 | 2.52631 |
| aer_confirmation | 438 | 438 | 5.57817 |
| validation_baselines | 3 | 3 | 1.86454 |
| long_train_49152 | 180 | 180 | 26.7272 |
| long_train_250112 | 180 | 180 | 92.0262 |
| long_train_1000064 | 180 | 180 | 324.039 |
| long_confirmation | 258 | 258 | 105.479 |
| arbiter_validation | 240 | 240 | 4.27315 |

## Lỗi partial_pending đã được xác định và sửa như thế nào?

Trong source đã khóa scripts/extension_v3/summarize.py, tham số expected ban đầu là số tệp172/258. Bên trong vòng đọc raw, tên expected bị gán lại thành danh sách fingerprint. Cuối hàm, len(paths)==expected luôn sai kiểu, nên short/long bị báo chưa đủ và không đi tới bước thống kê. Đây là lỗi tổng hợp/checker, không thay model, số bước hay score raw.

Giữ nguyên source đã khóa và kết quả tổng hợp sai để truy vết. Bản audit_summary_v2.py đổi tên expected_file_count/expected_fingerprints và chuyển mọi output sang thư mục mới. Công thức thống kê không đổi. Đã có regression test cho chính lỗi shadow biến, trường hợp t-test suy biến và Holm. Không sửa raw, checkpoint, protocol/lock, hoặc chọn lại model/baseline bằng test.

Hai exit−15 trong failure log thuộc smoke-stop ban đầu. Cả hai job đã được chạy nối và có raw hoàn tất đủ100workload. Grid exact-case không thiếu chúng. Failure log được giữ, không xóa để làm đẹp trạng thái.

## Kết quả thực nghiệm mới

Các họ short và long được hiệu chỉnh riêng. Không hòa vào main63 hoặc các họ lịch sử. Delta=policy−control, ghép đúngscenario và training seed. Meanrepeat trước khi tính workload/seed mean. t-test theo10seedmean, điều kiện trên panelworkload. CI95%crossedbootstrap5.000theoseed/workload, chưa hiệu chỉnh. p đãHolm theo họ. Ngưỡng|delta|≥0,005 là quy ước đã khai báo, xét cả hai phía.

| cohort | family | comparisons | higher | lower | not_rejected | not_testable | positive_practical_and_significant | negative_practical_and_significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short | short_adaptation | 2 | 0 | 0 | 2 | 0 | 0 | 0 |
| short | short_baseline | 16 | 0 | 16 | 0 | 0 | 0 | 16 |
| short | short_cooperative | 4 | 0 | 4 | 0 | 0 | 0 | 4 |
| short | short_queue | 2 | 2 | 0 | 0 | 0 | 2 | 0 |
| long | long_adaptation | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| long | long_baseline | 24 | 0 | 18 | 6 | 0 | 0 | 18 |
| long | long_cooperative | 6 | 0 | 4 | 2 | 0 | 0 | 4 |
| long | long_queue | 3 | 3 | 0 | 0 | 0 | 3 | 0 |

### Cohort dài

| case | scenario | policy | control_scenario | control | delta | ci_lo | ci_hi | p_holm | label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long_rate05_tasks60 | sjf | PPO | fifo | PPO | 0.039103 | 0.0248585 | 0.0528229 | 0.000615031 | higher |
| long_rate05_tasks60 | downtime | PPO | downtime | PPO_frozen | -0.0103846 | -0.0342541 | 0.0128655 | 0.869017 | not_rejected |
| long_rate05_tasks60 | fifo | local_bids | fifo | global_bids | -0.0190896 | -0.0282006 | -0.00985745 | 0.0159959 | lower |
| long_rate05_tasks60 | fifo | local_bids | fifo | categorical | -0.0856865 | -0.100041 | -0.0708363 | 8.51364e-06 | lower |
| long_rate05_tasks600 | sjf | PPO | fifo | PPO | 0.908159 | 0.790046 | 1.04331 | 7.52458e-07 | higher |
| long_rate05_tasks600 | downtime | PPO | downtime | PPO_frozen | -0.01706 | -0.216163 | 0.177351 | 0.875124 | not_rejected |
| long_rate05_tasks600 | fifo | local_bids | fifo | global_bids | -0.010733 | -0.0193838 | -0.00114007 | 0.106832 | not_rejected |
| long_rate05_tasks600 | fifo | local_bids | fifo | categorical | -0.000894999 | -0.0156526 | 0.0147101 | 0.914383 | not_rejected |
| long_rate02_tasks60 | sjf | PPO | fifo | PPO | 0.0314823 | 0.0216023 | 0.0404254 | 0.000302586 | higher |
| long_rate02_tasks60 | downtime | PPO | downtime | PPO_frozen | -0.0133414 | -0.0356802 | 0.0052527 | 0.775188 | not_rejected |
| long_rate02_tasks60 | fifo | local_bids | fifo | global_bids | -0.0210659 | -0.0329541 | -0.00931622 | 0.0283998 | lower |
| long_rate02_tasks60 | fifo | local_bids | fifo | categorical | -0.0834308 | -0.0960452 | -0.0711457 | 3.27879e-06 | lower |

Diễn giải được phép:

- PPO được train/evaluate với SJF đạt score cao hơn PPO được train/evaluate với FIFO ở cả ba case sauHolm. Đây là so hệ thống/agent train riêng dưới hai discipline, không phải chỉ thay queue cho một model frozen.
- PPO train trong downtime chưa cho thấy cải thiện có ý nghĩa so PPOFIFO frozen khi cùng đánh giá downtime ở cả ba case. Chưa bác bỏH0 không chứng minh tương đương hoặc vô ích.
- Local bids thua global bids và categorical ở hai case60 task. TạiT600 chưa bác bỏH0 cho hai đối chiếu đó. Không có bằng chứng local multi-agent tốt hơn các control hiện có.
- So heuristic mạnh đã tinh chỉnh đúngscenario:18/24 phép so dài thấp hơn,6/24chưa bác bỏ, không có trường hợp cao hơn có ý nghĩa. Giữ toàn bộ kết quả bất lợi này, không tăng train/seed để cố tạo thắng.
- Short: SJF cao hơnFIFO ở2 case. Local bids thấp hơn cả2control ở2 case. Nhánh thích nghi downtime chưa bác bỏH0;16 so strong baseline đều thấp hơn.

Không quy khác biệt short→long riêng cho ngân sách. Short dùng cohort4300–4309 vàthreshold/first-ID, long dùng5400–5409 vàBernoulli/uniform với3 repeat. Đườngvalidation cùng trajectory của cohortlong mới là phép xem về tăng ngân sách trong cùng thiết kế.

### Aer confirmation: proxy không vượt fixed backend chọn trên validation

Các giá trị dưới đây cân bằng theo cluster mạch đã khai báo. Có46 cluster liên quan và146 cặp mạch/layout, mỗi cặp ba backend. Chúng không phải146ứng dụng độc lập. Accuracy của uniform_random_expected là kỳ vọng toán học, không phải train seed. Regret là fidelity tốt nhất của cặp trừ fidelity backend đã chọn.

| rule | n_logical_clusters | n_pairs | accuracy | regret | regret_ci_lo | regret_ci_hi | max_regret |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lagos | 46 | 146 | 0.0326087 | 0.0836088 | 0.0651499 | 0.101145 | 0.215652 |
| nairobi | 46 | 146 | 0.277174 | 0.0485473 | 0.0357241 | 0.0613178 | 0.160051 |
| oracle | 46 | 146 | 1 | 0 | 0 | 0 | 0 |
| perth | 46 | 146 | 0.690217 | 0.00437337 | 0.00220203 | 0.00688236 | 0.0760833 |
| proxy_layout_gate_only | 46 | 146 | 0.456522 | 0.0264327 | 0.0189917 | 0.0340274 | 0.160051 |
| proxy_layout_with_readout | 46 | 146 | 0.380435 | 0.0297948 | 0.0216057 | 0.0378776 | 0.160051 |
| proxy_median_gate_only | 46 | 146 | 0.288043 | 0.0482165 | 0.0354842 | 0.0611639 | 0.160051 |
| proxy_median_with_readout | 46 | 146 | 0.277174 | 0.0485473 | 0.0357874 | 0.0622367 | 0.160051 |
| uniform_random_expected | 46 | 146 | 0.333333 | 0.0455098 | 0.0356165 | 0.0556244 | 0.119363 |
| validation_selected_fixed | 46 | 146 | 0.690217 | 0.00437337 | 0.00215779 | 0.00693578 | 0.0760833 |

Fixed backend chọn trênvalidation là Perth, giữ nguyên trước confirmation. Trênconfirmation, accuracy theo cluster khoảng69,02%, regret trung bình0,004373. Proxy layout gate-only khoảng45,65%, regret0,026433; proxy median gate-only khoảng28,80%, regret0,048217. Vì vậy các proxy được thử không vượt đối chứng fixed-Perth theo các số mô tả này. Không tự suy thêm ý nghĩa thống kê cho chênh lệch giữa hai quy tắc nếu chưa có phép kiểm/CI chênh lệch tương ứng.

Đã tách gate-only proxy dự báo scalar state fidelity trước đọc với proxy córeadout dự báo classical output fidelity. Đây là predictor thay thế, không khẳng định các xác suất vật lý đồng nhất. Không gộp MAE khác target. Các CSV có error từng cấu hình, Spearman theo nhóm và trong cùng mạch giữa backend, xử lý ties vàCI theo cluster. Không gọi thời gianAerCPU là thời gianQPU, không xác thực CLOPS/19,95 bằng kết quả này.

## Còn cần làm gì?

Không cần chạy nối campaign hoặc train/evaluation lại để đủ thiết kế. Việc tiếp theo là đọc duyệt bảng/kết luận và biên tập báo cáo/demo dựa trên gói kiểm toán. Nếu phát hiện lỗi cụ thể mới, xác định phần bị ảnh hưởng trước khi rerun.

Giới hạn còn lại:historical circuit groups đã được xem trong phát triển;500 workload không phải500mạch mới; actor local/global/categorical khác thông tin/số tham số/cơ chế hành động; repeat sampling hữu hạn còn đóng góp vào biến động giữa seed. Không chứng minh MDP hay độ đúng vật lý của runtime. Short vàlong không là đối chứng ngân sách duy nhất. Không có QPU/nguồn đo xác nhận19,95. Không chỉnh hoặc xuất DOCX/PDF, không stage/commit/push ở lượt này.

## Nguồn và cách tái tạo audit

- verify_artifacts.py đọc checkpoint tensor/optimizer/steps và raw, không inference. Chạy với --repo /path/repo --root /path/campaign --out /new/audit_output.
- audit_summary_v2.py tính bảng từ raw. Chạy với --root /path/campaign --out /new/summary_output.
- Source khoa học scripts/extension_v3/*.py đã khóa không đổi. Chỉ shellstatus/launch nhận auditpointer mới, có bản sao ởoperations_before và ghiOPERATIONS_CHANGE.json. Không giả vờ oldpartial_pending đã từng làcompleted.
- Gói bằng chứng có bảng tổng hợp, inventory/hash và source kiểm toán. Checkpoint/bank/raw gốc vẫn ởresults/extensions_20261204_v3 và Expandedroot; gói không thay thế toàn bộ artifact để train/replay.
