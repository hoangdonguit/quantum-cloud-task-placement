# Số liệu hiện có có thể dùng để biên tập báo cáo

Các CSV trong thư mục này giữ độ chính xác số gốc. Bảng Markdown chỉ trình bày gọn. Nguồn gốc và phạm vi kiểm được ghi tại AUDIT_STATUS.md; không có thực nghiệm mới. “Score cao hơn” luôn là theo hàm mục tiêu đã định, không đồng nghĩa mọi metric tốt hơn.

## 1. Kết quả chính và mức độ lớn

Đối chứng là SelectedBaseline được chọn bằng 100 workload validation của từng case từ 68 ứng viên. Delta = score DRL - score đối chứng, dương có lợi cho DRL. Mỗi DRL/case có 10 seed huấn luyện × 500 workload ghép cặp. Mean là trung bình workload trong từng seed rồi trung bình seed. Kiểm định t theo 10 mean chênh lệch seed, điều kiện trên panel workload cố định. CI crossed bootstrap theo cả seed và workload là CI 95% chưa hiệu chỉnh. p_Holm hiệu chỉnh trong main63, không dùng chung original189/external/auxiliary.

| DRL | Cao hơn | Thấp hơn | Chưa bác bỏ H0 | Không kiểm định | Thắng và Δ ≥ 0,005 | Thua và Δ ≤ -0,005 |
| --- | --- | --- | --- | --- | --- | --- |
| DDQN3 | 10 | 6 | 5 | 0 | 9 | 4 |
| DQN | 10 | 6 | 5 | 0 | 9 | 4 |
| PPO | 2 | 8 | 10 | 1 | 2 | 5 |
| Tổng | 22 | 20 | 20 | 1 | 20 | 13 |
 
20/22 trường hợp thắng có ý nghĩa thống kê cũng đạt Δ ≥ 0,005. Có 13/20 trường hợp thua đạt Δ ≤ -0,005. Bảy trường hợp thua và hai trường hợp thắng có độ lớn tuyệt đối nhỏ hơn 0,005, nên cần phân biệt ý nghĩa thống kê và ngưỡng thực tiễn. Không bác bỏ H0 không chứng minh tương đương.

Các họ kiểm định được hiệu chỉnh riêng theo phạm vi phân tích:

| panel | family | higher | lower | not_rejected | not_testable | significant_positive_and_delta_ge_005 | significant_negative_and_delta_le_minus005 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| external | external_frozen63 | 32 | 4 | 26 | 1 | 32 | 4 |
| external | external_original189 | 182 | 0 | 4 | 3 | 182 | 0 |
| external | external_retuned63 | 27 | 12 | 23 | 1 | 27 | 12 |
| primary | main63 | 22 | 20 | 20 | 1 | 20 | 13 |
| primary | original189 | 181 | 0 | 5 | 3 | 181 | 0 |

`tables/comparisons_all.csv` có đủ mean, baseline_score, delta, CI và p/Holm cho từng case. `tables/matrix_21x15_from_raw.csv` dựng lại đủ 315 ô và winner theo mean; winner mô tả không thay nhãn kiểm định.

### PPO tại W7

`WIDTH7_BEHAVIOR.json` có 10 model và 10 tensor hash khác nhau. Script tạo 500 quỹ đạo BestFidelity, mỗi quỹ đạo 60 tác vụ, tổng 30.000 trạng thái chung. Mỗi trong 10 actor được kiểm trên toàn bộ 30.000 trạng thái, tức 300.000 cặp model–quyết định, tương ứng 5.000 model–episode. Tất cả chọn Hanoi, không có mismatch. Sự bằng nhau của hành vi trên panel kiểm không có nghĩa tensor bị sao chép hoặc model luôn giống nhau ngoài panel.

Mean score PPO W7 là 0,981760; delta với SelectedBaseline là -0,00223723. SD giữa mean seed đúng bằng 0; giá trị cỡ 1,17e-16 là sai số số học. Kiểm định t theo seed không xác định. Để giữ số slot của họ đã định, dùng p_for_holm=1 và nhãn “không kiểm định”, không gọi 1 là p-value hợp lệ. CI vẫn mô tả biến động workload trên các chính sách cố định, có thể không chứa 0 mà không làm t-test theo seed trở nên xác định. Xem `tables/degenerate_tests.csv` cho cả main, original và external.

## 2. Đánh đổi score - thời gian - chất lượng

Đơn vị T/wait/exec là giây mô phỏng. F và f_rel không đơn vị, là proxy chứ không phải state fidelity. Các giá trị sau là mean của metric theo episode. DRL dùng 5.000 ô seed × workload, heuristic dùng 500 episode xác định. Các ô này dùng để tổng hợp mean, không là 5.000 quan sát độc lập cho t-test.

| Case | Policy | Score | T (s) | Wait (s) | Exec (s) | F | f_rel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | DDQN3 | 0.776675 | 12.4031 | 4.06015 | 8.34292 | 0.37076 | 0.905506 |
| base | DQN | 0.782725 | 12.6172 | 4.35259 | 8.26458 | 0.373171 | 0.914359 |
| base | GreedyFlow | 0.689814 | 9.39831 | 1.98157 | 7.41674 | 0.340383 | 0.793535 |
| base | PPO | 0.759934 | 13.9233 | 6.01167 | 7.91168 | 0.36823 | 0.903354 |
| base | SelectedBaseline | 0.76426 | 13.9095 | 6.90606 | 7.00348 | 0.368736 | 0.911327 |
| interaction_overload | DDQN3 | -0.477644 | 300.708 | 292.603 | 8.10455 | 0.334255 | 0.746175 |
| interaction_overload | DQN | -0.494666 | 306.3 | 298.318 | 7.98207 | 0.328818 | 0.758532 |
| interaction_overload | GreedyFlow | -0.832252 | 363.483 | 354.843 | 8.63994 | 0.31417 | 0.680425 |
| interaction_overload | PPO | -0.873992 | 496.246 | 488.608 | 7.63776 | 0.345242 | 0.752705 |
| interaction_overload | SelectedBaseline | -0.424981 | 333.07 | 325.603 | 7.46699 | 0.33501 | 0.820296 |
| rate_r0.5 | DDQN3 | 0.601714 | 26.7327 | 17.5848 | 9.14787 | 0.352095 | 0.849678 |
| rate_r0.5 | DQN | 0.593127 | 26.3603 | 16.3315 | 10.0288 | 0.35793 | 0.833425 |
| rate_r0.5 | GreedyFlow | 0.460337 | 24.8701 | 16.4999 | 8.37025 | 0.323211 | 0.709085 |
| rate_r0.5 | PPO | 0.590611 | 26.8612 | 17.9202 | 8.94095 | 0.347843 | 0.843047 |
| rate_r0.5 | SelectedBaseline | 0.570176 | 34.3758 | 27.3426 | 7.03319 | 0.356956 | 0.879992 |
| tasks_t600 | DDQN3 | 0.745508 | 13.1347 | 4.21916 | 8.91551 | 0.370789 | 0.876961 |
| tasks_t600 | DQN | 0.758644 | 13.2944 | 4.51943 | 8.77494 | 0.373071 | 0.891651 |
| tasks_t600 | GreedyFlow | 0.680869 | 9.7208 | 2.28849 | 7.4323 | 0.341868 | 0.787858 |
| tasks_t600 | PPO | 0.740259 | 13.2761 | 4.75203 | 8.52405 | 0.362859 | 0.87485 |
| tasks_t600 | SelectedBaseline | 0.730652 | 10.6517 | 3.36954 | 7.28217 | 0.361608 | 0.84706 |

Nguồn: `results/rebuild_20261123_mqt_v3/confirmation/<case>/<policy>_seed*/per_workload.csv`, hàm `src/env.py:metrics`. `tables/priority_score_dispersion.csv` có SD giữa 10 mean seed và SD giữa 500 mean workload sau lấy trung bình seed; hai SD này đo hai trục khác nhau. Với heuristic không có training seed, SD seed để trống.

Ở T600, DQN đạt score 0,758644 so với baseline 0,730652, nhưng T tăng từ 10,651717 lên 13,294365 s. Wait tăng từ 3,369544 lên 4,519426 s và exec tăng từ 7,282174 lên 8,774939 s. f_rel tăng từ 0,847060 lên 0,891651. Đây là đánh đổi chất lượng–thời gian theo reward, không phải thắng mọi metric.

Ở R0,5, cả ba DRL có score cao hơn baseline và T thấp hơn, nhưng exec cao hơn và f_rel thấp hơn. Phần cải thiện T chủ yếu đến từ giảm wait. Ở OL, DQN có T thấp hơn baseline nhưng score thấp hơn, đi kèm f_rel thấp hơn. Không suy ngược chính xác score từ mean T và mean f_rel vì time penalty là hàm phi tuyến theo từng task.

### Tail và retry đã có, không cần evaluation lại

| Case | Policy | TB p95 từng episode (s) | TB p99 từng episode (s) | TB retry/episode |
| --- | --- | --- | --- | --- |
| base | DDQN3 | 37.0144 | 87.155 | 0 |
| base | DQN | 36.4488 | 85.8094 | 0 |
| base | GreedyFlow | 27.3533 | 42.2795 | 0 |
| base | PPO | 45.9313 | 85.6311 | 0 |
| base | SelectedBaseline | 48.1696 | 64.4991 | 0 |
| interaction_overload | DDQN3 | 1206.58 | 1498.38 | 0 |
| interaction_overload | DQN | 1176.33 | 1452.63 | 0 |
| interaction_overload | GreedyFlow | 993.241 | 1056.76 | 0 |
| interaction_overload | PPO | 1731.43 | 1957.64 | 0 |
| interaction_overload | SelectedBaseline | 1537.39 | 1826.84 | 0 |
| rate_r0.5 | DDQN3 | 99.5119 | 155.912 | 0 |
| rate_r0.5 | DQN | 95.4918 | 188.918 | 0 |
| rate_r0.5 | GreedyFlow | 62.7566 | 74.1657 | 0 |
| rate_r0.5 | PPO | 92.5246 | 147.36 | 0 |
| rate_r0.5 | SelectedBaseline | 134.129 | 158.093 | 0 |
| tasks_t600 | DDQN3 | 33.8994 | 156.252 | 0 |
| tasks_t600 | DQN | 32.5096 | 154.266 | 0 |
| tasks_t600 | GreedyFlow | 32.4407 | 54.7207 | 0 |
| tasks_t600 | PPO | 43.9593 | 139.075 | 0 |
| tasks_t600 | SelectedBaseline | 35.5311 | 59.2456 | 0 |

p95_T/p99_T được `np.percentile` tính trên task trong từng episode, sau đó bảng lấy trung bình các percentile theo workload/seed. Đây KHÔNG phải p95/p99 của tất cả task gộp chung. Raw không lưu mọi T_task, nên không thể khôi phục chính xác phân vị task toàn cục từ các percentile/mean đã tổng hợp. Nếu cần mục tiêu mới đó phải có trace task hoặc evaluation lại, nhưng không cần cho cách báo cáo hiện hành. `resched` là số lần chọn bất khả thi và retry theo episode. Không có cột fallback riêng trong raw bộ chính.

q trong LeastQueue và HybridQueueSpeed là số tác vụ đã gán mà chưa hoàn thành, gồm cả đang chạy. `fin` chứa thời điểm hoàn thành, `len(fin)-bisect_right(fin,cur_arr)` đếm các finish lớn hơn thời điểm điều phối. LeastQueue so từ điển (q, wait, exec); HybridQueueSpeed tối đa D1CPS/(q+1). Đây là điểm cần chỉnh câu trong bảng heuristic, không đổi code.

## 3. Ba panel Aer riêng biệt

| Panel | Thiết kế thực tế | Tham chiếu và metric | Phạm vi width/nguồn |
|---|---|---|---|
| Lịch sử 360 | 3 backend Perth/Lagos/Nairobi × n=2..7 × chain/star × opt0/2 × seed409..413; 8.192 shots, density_matrix | Ideal statevector mạch Bell/GHZ logic dùng xác suất chuỗi 0...0 hoặc 1...1 = 1. Noisy ISA counts cho Z-success, Wilson từng cấu hình. Layout proxy/median proxy đều tính cả measurement. Không state fidelity | Raw có logical n và layout; không ghi ISA/actual-qubit riêng. Fake backend có 7 qubit, source chạy full ISA, không có runtime field như panel36. Không lỗi cấu hình trong bảng hoàn tất; missing_error_ops=0. Lịch sử retry/log lỗi không bị xóa. |
| Bổ sung 72, loại trùng còn 60 | 3 backend × n=2..4 × chain/star × opt0/2 × seed409/410, 8.192 shots | Noisy và ideal density matrix trên cùng ISA bỏ measure: squared Uhlmann fidelity trước đọc. Noisy measured ISA cho Z-success; ideal measured ISA 1.024 shots kiểm Z-success=1. Layout/median proxy có lỗi đọc | 72 khóa tuple khác nhau. 12 hàng n = 2 / star trùng mạch Bell n = 2 / chain và toàn metric, bỏ theo quy tắc source còn 60. Logical n được lưu; full fake-ISA 7 qubit theo code nhưng raw không có trường actual-width. |
| Mới 36 | GHZ/QFT/QAOA/graphstate/BV/W-state × width3/5/7 × Perth/Lagos, seed7510, opt2, 2.048 shots, density_matrix | Ideal/noisy density matrix cùng ISA không measure cho state fidelity; TV so output noisy có readout và shot noise với phân phối lý tưởng từ diagonal và measurement mapping. Proxy gate-only và proxy with-readout dùng median calibration | Logical3/5/7, ISA=7 và actual=7 ở cả 36 hàng. Không có Z-success được định nghĩa, cột trống không phải 0. Không fitting, không thay reward scheduler. |

Nguồn: `metadata/source_reference/scripts/repair_quantum.py`, `metadata/source_reference/scripts/quantum_state_check.py`, `metadata/source_reference/scripts/rebuild_mqt_aer_probe.py` và protocol/CSV tương ứng được chỉ trong AUDIT_STATUS. Không chạy lại Aer. Đối chiếu đủ khóa thiết kế, số hàng, giá trị hữu hạn/giới hạn metric được thực hiện từ bảng lưu. 360 có thêm đối chiếu từng checkpoint JSON. Với 72/36 chưa thể tái chứng minh trạng thái density matrix đã đo nếu chỉ còn metric, nên gọi đây là kiểm dữ liệu lưu + source/protocol, không phải tái mô phỏng.

Các thống kê sau là mô tả trên cấu hình đã chọn, SD qua cấu hình, không phải CI tổng quát theo family hay phần cứng:

| panel | metric | n_config | mean | sd_across_config | min | max |
| --- | --- | --- | --- | --- | --- | --- |
| 360 | proxy_layout | 360 | 0.69092 | 0.249386 | 0.126849 | 0.95428 |
| 360 | proxy_median | 360 | 0.706908 | 0.221857 | 0.219223 | 0.948066 |
| 360 | noisy_success | 360 | 0.708736 | 0.248243 | 0.145264 | 0.958008 |
| 60_unique | proxy_layout | 60 | 0.773873 | 0.202263 | 0.355514 | 0.95428 |
| 60_unique | proxy_median | 60 | 0.778911 | 0.178122 | 0.447513 | 0.948066 |
| 60_unique | noisy_Z_success | 60 | 0.783931 | 0.19925 | 0.363647 | 0.957275 |
| 60_unique | state_fidelity | 60 | 0.96778 | 0.0182244 | 0.930478 | 0.993616 |
| 36 | proxy_gate_only | 36 | 0.840004 | 0.150475 | 0.403609 | 0.983156 |
| 36 | proxy_with_readout | 36 | 0.548186 | 0.245557 | 0.110451 | 0.900078 |
| 36 | state_fidelity_before_readout | 36 | 0.813579 | 0.183977 | 0.230378 | 0.979335 |
| 36 | TV_output_including_readout | 36 | 0.292366 | 0.273772 | 0.0317383 | 0.848633 |

Bảng đủ theo backend/width và family/backend/width: `tables/aer360_summary.csv`, `tables/aer60_summary.csv`, `tables/aer36_summary.csv`. `tables/aer360_zsuccess_intervals.csv` giữ Wilson gốc từng cấu hình. Với panel60, Wilson được tính lại trực tiếp từ k/8.192 ở `tables/aer60_zsuccess_intervals_recomputed.csv`, ghi rõ đây là khoảng tính lại chứ không phải cột raw ban đầu. Không lấy trung bình các cận Wilson làm CI của mean panel.

### Cặp xếp hạng 17/18 và đối chứng lựa chọn cố định

| family | logical_qubits | proxy_best | state_fidelity_best | match |
| --- | --- | --- | --- | --- |
| bv | 3 | perth | lagos | False |
| bv | 5 | perth | perth | True |
| bv | 7 | perth | perth | True |
| ghz | 3 | perth | perth | True |
| ghz | 5 | perth | perth | True |
| ghz | 7 | perth | perth | True |
| graphstate | 3 | perth | perth | True |
| graphstate | 5 | perth | perth | True |
| graphstate | 7 | perth | perth | True |
| qaoa | 3 | perth | perth | True |
| qaoa | 5 | perth | perth | True |
| qaoa | 7 | perth | perth | True |
| qft | 3 | perth | perth | True |
| qft | 5 | perth | perth | True |
| qft | 7 | perth | perth | True |
| wstate | 3 | perth | perth | True |
| wstate | 5 | perth | perth | True |
| wstate | 7 | perth | perth | True |

Cặp không khớp là BV, 3 qubit. Proxy có lỗi đọc: Perth 0,883863, Lagos 0,549450, nên proxy chọn Perth. State fidelity trước đọc: Perth 0,965670, Lagos 0,968111, nên fidelity chọn Lagos. Proxy gate-only lần lượt 0,965445 và 0,957469; TV đầu ra 0,124023 và 0,626953. Sự khác nhau về observable/noise/readout giải thích vì sao không được coi 17/18 thứ hạng trùng là độ chính xác về giá trị. Không gộp state fidelity trước đọc với proxy có readout thành một MAE/fidelity chung. Không suy xác nhận phần cứng từ 18 cặp mô tả.

### Runtime và hệ số tốc độ

`tables/node_speed_provenance.csv` liệt kê đủ 10 node, qubit, QV, CLOPS, D1CPS. Cả 10 D1CPS = 19,95 × CLOPS. Repo truy được giá trị và hệ số tới QSimPy commit a1b2b84f1c96ff1289be0ef2067a3779f656ac8f, IBMQNode.py. Dạng runtime depth×shots/D1CPS có nguồn DRLQ III-B, công thức (2). CLOPS là throughput benchmark, không phải tần số cổng vật lý. Dữ liệu calibration là static fake-backend snapshot. Chưa có ngày/protocol đo gốc mỗi tốc độ hoặc bằng chứng chính xác 19,95 trên mọi node/mạch. Kiểm đúng scheduler, kiểm proxy với Aer và xác thực runtime phần cứng là ba lớp bằng chứng khác nhau.

## 4. Chi phí cùng phạm vi

| Phạm vi | Bộ cũ | Bộ mới |
|---|---|---|
| Main | 630 job, 65,10 triệu bước | 630 job, 551,10 triệu bước |
| Tuning DRL | 108 job, 2,16 triệu bước | 324 job, 324 triệu bước |
| Main + tuning | 738 job, 67,26 triệu bước | 954 job, 875,10 triệu bước |
| Pilot ngân sách | Chưa kiểm kê đầy đủ cùng phạm vi; không điền 0 | 27 job, 27 triệu bước |
| Auxiliary | Đã có nghiên cứu bổ sung, chưa hạch toán đầy đủ cùng phạm vi | 720 job, 720 triệu bước |
| Main + tuning + pilot + auxiliary | Chưa kiểm kê đầy đủ cùng phạm vi | 1.701 job, 1.622,10 triệu bước |
| Extension rút gọn mới | Không áp dụng - thiết kế mới của rebuild | 25 job, 1,2288 triệu bước |
| Expanded mới, chưa evaluation | Không áp dụng - thiết kế mới của rebuild | 120 job, 5,89824 triệu bước |

Không có số liệu được xác minh khác với không áp dụng và khác với chưa kiểm kê. Trong các ô bộ cũ chưa kiểm kê, không có bằng chứng cho giá trị 0. Bộ cũ đã có OOD, ablation, gamma bổ sung, speed sensitivity và Aer, giữ riêng các nguồn đó.

Nguồn raw metadata: bộ cũ `results/official/ladder/*/*/run_meta.json` (630) và `results/official/tuning/*/validation_meta.json` (108). Bộ mới `jobs/**/STATUS.json` đối chiếu JOB.config.train.timesteps. Main mới = 540×1M + 30×20k + 30×50k + 30×300k = 551,10M. Pilot là 27 trajectory tới 1M, không cộng trùng milestone100k/300k/1M. Auxiliary = 90 components + 360 features + 90 gamma + 60 beta + 60 estimate_noise + 60 speed_retraining, mỗi job 1M. Tổng main/pilot/tune/aux=1.701 job, không gồm external frozen evaluation vì không train mới.

Bộ cũ main có tổng train_seconds 14,118528 giờ, chỉ phạm vi các run_meta. Bộ mới main có tổng worker wall 159,049663 giờ, tuning111,334895 giờ, pilot9,125125 giờ. Auxiliary có tổng worker wall250,340343 giờ. Các đồng hồ mới bao gồm constructor/train/validation/snapshot/reload với phạm vi cụ thể trong source, khác train_seconds cũ. Worker time cộng dồn không phải elapsed time vì có nhiều worker chạy đồng thời. Không lấy tổng này chia worker để gọi thời gian thực đã đo. Không tìm được cặp timestamp đầu/cuối đủ tin cậy theo từng phase trong các log đã đọc, nên elapsed để chưa xác định.

`tables/training_job_costs.csv` và `tables/training_cost_by_scope.csv` giữ số đo từng job/nhóm. CPU time tách khỏi wall. Reduced extension STATUS chỉ có wall_seconds_this_attempt, không đủ tổng qua mọi gián đoạn nên không cộng như wall tích lũy. Step là lượt tương tác môi trường, không phải task/shots/optimizer update. DQN update theo learning_starts/train_freq và replay đủ mẫu; PPO update theo rollout/minibatch/epoch và có thể early stop KL. Không có bộ đếm optimizer-update đồng nhất được xuất cho tất cả job, nên không suy số update bằng step. Mỗi cooperative job 49.152 bước / rollout32 = 1.536 optimizer update theo code, không áp công thức này cho PPO.

Các smoke/retry/worker probe/v1/v2 cần tách ngân sách kỹ thuật. `tables/technical_directories_not_scientific_budget.csv` chỉ là danh mục thư mục ứng viên, không kiểm kê đầy đủ tài nguyên mọi lần lỗi và không là căn cứ xóa. Worker probe tiếp tục job đang có thì steps đã nằm trong STATUS trajectory, không cộng lần nữa.

## 5. External và auxiliary

External sinh bằng MQT Bench2.2.1, sáu family gồm bv, graphstate, qaoa, wstate, cdkm_ripple_carry_adder, draper_qft_adder. Quy tắc hỗ trợ width loại graphstate<3 và adder width không hợp lệ trước khi sinh, không lọc theo score. Có 38 mạch validation và 54 confirmation tổng, không giao cặp family-width. Seed sinh mạch validation 981001 / confirmation 982001 khác seed workload validation/confirmation. Biên dịch riêng theo lớp7/16/27/127, coupling line, layout trivial, routing basic, opt1, seed_transpiler7510. Đây không phải backend/layout noise thật.

| split | family | n_circuits | logical_widths |
| --- | --- | --- | --- |
| val | bv | 8 | 2,7,12,16,20,27,35,45 |
| val | cdkm_ripple_carry_adder | 3 | 12,16,20 |
| val | draper_qft_adder | 4 | 2,12,16,20 |
| val | graphstate | 7 | 7,12,16,20,27,35,45 |
| val | qaoa | 8 | 2,7,12,16,20,27,35,45 |
| val | wstate | 8 | 2,7,12,16,20,27,35,45 |
| confirmation | bv | 11 | 4,6,9,13,18,23,26,31,37,43,50 |
| confirmation | cdkm_ripple_carry_adder | 5 | 4,6,18,26,50 |
| confirmation | draper_qft_adder | 5 | 4,6,18,26,50 |
| confirmation | graphstate | 11 | 4,6,9,13,18,23,26,31,37,43,50 |
| confirmation | qaoa | 11 | 4,6,9,13,18,23,26,31,37,43,50 |
| confirmation | wstate | 11 | 4,6,9,13,18,23,26,31,37,43,50 |

Kích thước và tái sử dụng sau lọc:

| split | case | allowed_circuit_records | n_workloads | total_task_slots | distinct_record_indices_drawn | min_draws_per_used_record | max_draws_per_used_record |
| --- | --- | --- | --- | --- | --- | --- | --- |
| val | base | 30 | 100 | 6000 | 30 | 171 | 220 |
| val | width_w07 | 8 | 100 | 6000 | 8 | 728 | 771 |
| val | width_w16 | 20 | 100 | 6000 | 20 | 277 | 314 |
| val | width_w50 | 38 | 100 | 6000 | 38 | 132 | 182 |
| confirmation | base | 36 | 500 | 30000 | 36 | 763 | 913 |
| confirmation | width_w07 | 12 | 500 | 30000 | 12 | 2421 | 2611 |
| confirmation | width_w16 | 20 | 500 | 30000 | 20 | 1451 | 1609 |
| confirmation | width_w50 | 54 | 500 | 30000 | 54 | 514 | 615 |

`tables/workload_circuit_reuse.csv` có đủ 21 case ở cả main/external, cả validation/confirmation. Chỉ tái dựng input idx/arrival, hash confirmation trùng raw. Các số lượt lấy mẫu này tính trên bộ workload chung cho mỗi policy, không nhân 10 model rồi gọi thêm mạch độc lập. Với external Base, 30.000 slot tái dùng đúng 36 mạch, mỗi mạch xuất hiện 763-913 lần. W7 chỉ có 12 mạch. Không gọi 500 workload là 500 mạch độc lập hay chứng minh không trùng vật lý với dữ liệu lịch sử thiếu QASM.

Các so sánh external đầy đủ có trong `tables/external_priority_comparisons.csv` (126 hàng, frozen63 và retuned63), mỗi hàng ghi đối chứng, delta, CI và p_Holm. Retuned chỉ thay heuristic bằng external validation, không train/tune lại agent. Các model SHA trùng main. Kết luận tổng hợp đã có ở bảng họ phía trên. Dữ liệu chọn baseline được tính lại ở `tables/validation_baseline_rechecked.csv`; không dùng max test.

Auxiliary: `tables/auxiliary_comparisons.csv` có đủ 195 hàng và raw-ID treatment/reference. Delta luôn treatment - reference. Components dùng biến thể DDQN3 trừ đầy đủ DDQN3, cùng seed. Features dùng quan sát bỏ nhóm feature trừ quan sát đầy đủ, cùng algorithm/seed. Gamma 0,95/0,99 ở T600 trừ cùng thuật toán gamma 0,90, ghép cùng seed. Cả hai nhánh là model auxiliary train riêng; đối chứng không phải main gamma 0,99 và không phải gamma 1. Không suy gamma tốt cho toàn bộ case. Beta 0,5/2, estimate_noise 0,1/0,3 và speed_retraining 0,8/1,25 so với SelectedBaseline chọn lại trên validation trong chính điều kiện đó. Stress dùng agent Base frozen so baseline frozen/retuned cùng môi trường dịch chuyển. Không trộn điểm giữa beta khác nhau như cùng objective.

| study | contrasts | min_delta | max_delta |
| --- | --- | --- | --- |
| beta | 6 | -0.000374824 | 0.0237292 |
| components | 9 | -0.0112806 | 0.0126412 |
| estimate_noise | 6 | 0.0106168 | 0.0389165 |
| features | 36 | -0.196916 | 0.00809923 |
| gamma | 6 | 0.0251668 | 0.0536953 |
| speed_retraining | 6 | -0.00562694 | 0.0423136 |
| stress | 126 | -0.736762 | 0.0678127 |

Bảng nhiễu ước lượng và train lại theo tốc độ, đầy đủ10 seed ×500 workload cho từng hàng, ngân sách1M/model:

| study | variant | algorithm | case | control | delta | ci_lo | ci_hi | p_holm | label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| estimate_noise | 0.1 | DDQN3 | base | validation_retuned_baseline | 0.0154479 | 0.00920262 | 0.0208213 | 0.00106402 | higher |
| estimate_noise | 0.1 | DQN | base | validation_retuned_baseline | 0.0246716 | 0.0213333 | 0.0278851 | 9.41973e-09 | higher |
| estimate_noise | 0.1 | PPO | base | validation_retuned_baseline | 0.0106168 | 0.00399608 | 0.0171126 | 0.0118435 | higher |
| estimate_noise | 0.3 | DDQN3 | base | validation_retuned_baseline | 0.0339279 | 0.0299558 | 0.0375516 | 1.16846e-08 | higher |
| estimate_noise | 0.3 | DQN | base | validation_retuned_baseline | 0.0389165 | 0.0355876 | 0.0422531 | 6.09858e-10 | higher |
| estimate_noise | 0.3 | PPO | base | validation_retuned_baseline | 0.0157641 | 0.0071466 | 0.0239957 | 0.0118435 | higher |
| speed_retraining | uniform_0.8 | DDQN3 | base | validation_retuned_baseline | 0.0403452 | 0.0363618 | 0.0442793 | 2.6723e-10 | higher |
| speed_retraining | uniform_0.8 | DQN | base | validation_retuned_baseline | 0.0423136 | 0.0379416 | 0.0464981 | 1.41671e-09 | higher |
| speed_retraining | uniform_0.8 | PPO | base | validation_retuned_baseline | 0.0248764 | 0.0162742 | 0.0335273 | 0.000835546 | higher |
| speed_retraining | uniform_1.25 | DDQN3 | base | validation_retuned_baseline | 0.00205878 | -0.000229182 | 0.00438181 | 0.0294636 | higher |
| speed_retraining | uniform_1.25 | DQN | base | validation_retuned_baseline | 0.00565739 | 0.00323807 | 0.00797451 | 0.000241716 | higher |
| speed_retraining | uniform_1.25 | PPO | base | validation_retuned_baseline | -0.00562694 | -0.00944651 | -0.00199907 | 0.0294636 | lower |

estimate_noise nhân ước lượng exec quan sát bằng lognormal mean-one, cộng noise vào logF quan sát rồi chuẩn hóa f_rel; true runtime/reward không đổi. speed_retraining nhân D1CPS, ảnh hưởng exec, wait, action và reward; agent được train lại trong điều kiện đó. Delta dương trong hai bảng chỉ cho biết agent hơn baseline cùng điều kiện. Các bảng auxiliary ban đầu này không trực tiếp trả lời “retrain tốt hơn frozen”. Mục 7 bên dưới đã tính đủ 12 đối chiếu train lại–frozen từ các raw khác đang có trong AUX_LOCK. Vẫn không được suy “thêm nhiễu giúp agent khi đánh giá ở môi trường sạch”. Mức ý nghĩa thực tiễn là |delta|≥0,005; không chỉ đọc p. Tất cả195 hàng đã có nên không cần tăng số lượng thí nghiệm để điền báo cáo.

## 6. Queue, downtime và cooperative: đủ cho kết luận thăm dò

Nguồn rút gọn: `results/extensions_20261201_reduced_study_v1/`. Một case rate0,5/T60, 25 trajectory, mỗi49.152 bước,5 seed4100-4104,100 workload96000-96099 ghép cặp. Ba họ riêng: queue1, marl2, baseline4. CI95% crossed bootstrap chưa hiệu chỉnh, p hiệu chỉnh đúng họ. Đây là dữ liệu hồi cứu. Các mean dưới đây không tạo500 mẫu độc lập cho t-test.

| family | comparison | delta_score | ci95_low | ci95_high | p_Holm | decision |
| --- | --- | --- | --- | --- | --- | --- |
| queue | PPO_SJF_minus_FIFO | 0.0887996 | 0.0511147 | 0.141621 | 0.0291285 | positive |
| marl | local_minus_global_bids | -0.0386193 | -0.396998 | 0.424177 | 0.873802 | not_rejected |
| marl | local_minus_categorical | -0.202492 | -0.322563 | -0.0924203 | 0.0697274 | not_rejected |
| baseline | PPO_FIFO_minus_selected | -0.0662222 | -0.128454 | -0.0244284 | 0.29884 | not_rejected |
| baseline | PPO_SJF_minus_selected | -0.0445259 | -0.0595978 | -0.029982 | 0.0214102 | negative |
| baseline | PPO_frozen_downtime_minus_retuned | -0.0565949 | -0.110955 | -0.0188345 | 0.29884 | not_rejected |
| baseline | PPO_frozen_downtime_minus_frozen | -0.0565949 | -0.110955 | -0.0188345 | 0.29884 | not_rejected |

SJF PPO hơn FIFO PPO về score trong case này, nhưng cả PPO SJF vẫn thua SelectedBaseline SJF. Đây là so agent train riêng dưới hai queue discipline, không phải chỉ thay queue sau train cho cùng policy. Environment/nguồn mạch/shots/beta/time_scale/budget và workload bank tương ứng được giữ nhất quán, nhưng SJF làm thay động lực queue và reward thời điểm hoàn tất. Không gọi đó là so chỉ một thành phần mạng.

Downtime chặn start mới. Task đang chạy được hoàn tất, task đang chờ giữ tại node, không migration. WAIT chỉ hợp lệ khi không còn node vừa khả thi vừa up, rồi tiến tới sự kiện tiếp theo. PPO được đánh giá downtime là FIFO PPO frozen. Baseline frozen và retuned trùng raw vì cả FIFO và downtime validation chọn cùng ứng viên9 GreedyScoreTuned m=1, lambda=1; không phải copy nhầm CSV. SJF chọn ứng viên14 m=4, lambda=0,5. Không có model thích nghi downtime được đánh giá trong bộ rút gọn.

Các control cooperative:

| mode | actor_input_dim | actor_output_dim | actor_parameters_formula | critic_parameters_formula | total_parameters_formula | information | action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| local_bids | 71 | 1 | 8833 | 25985 | 34818 | 4 common + own node | 5 shared local Bernoulli bids |
| global_bids | 339 | 5 | 26245 | 25985 | 52230 | full 339 observation | 5 global Bernoulli bids |
| categorical | 339 | 5 | 26245 | 25985 | 52230 | full 339 observation | direct categorical node |

Số tham số suy ra từ kiến trúc MLP64×64 trong code, chưa phải lần nạp tensor mới. local dùng shared actor4 đặc trưng chung + phần riêng của node, critic tập trung. global dùng full 339 chiều nhưng cùng cơ chế bids/arbiter. categorical dùng cùng full339 và chọn node trực tiếp. Global/categorical có cùng số tham số theo công thức nhưng khác phân phối và chiều entropy/logprob; local khác thông tin lẫn số tham số. PPO là thuật toán update khác cooperative A2C-style, nên không kết luận do riêng phân tán thông tin hay riêng multi-agent.

Fallback trên bảng test FIFO chỉ là khi mọi bid hợp lệ đều không chào, phải chọn node khả thi thay thế. local=1.784/30.000=0,0594667, global=1.769/30.000=0,0589667, categorical=0 theo cơ chế. Không gọi khoảng6% này là failure rate, retry rate hay xác suất fallback trên mọi môi trường. Số đầy đủ ở `tables/extension_dispersion_fallback.csv`.

Train dùng Bernoulli bids và arbiter chọn ngẫu nhiên đều giữa ứng viên. Evaluation dùng threshold logit≥0 và ưu tiên node-ID đầu tiên. Chẩn đoán hiện có giữ threshold ở cả hai nhánh, chỉ đổi arbiter, trên10 model(5 local+5 global)×20 workload validation×(1first-ID+3random repeat)=800 episode, 48.000 task. Không dùng để chọn lại checkpoint.

| mode | condition | score_mean | rows |
| --- | --- | --- | --- |
| global_bids | first_node_id | 0.119329 | 100 |
| global_bids | uniform_among_same_offers_or_fallback_candidates | 0.277052 | 300 |
| local_bids | first_node_id | 0.0866419 | 100 |
| local_bids | uniform_among_same_offers_or_fallback_candidates | 0.233879 | 300 |

Mean validation local tăng 0,147237 và global tăng 0,157723 khi đổi arbiter. Đây là độ nhạy trong panel chẩn đoán, không là p-value/test mới, không so số này trực tiếp với mean test FIFO khác workload. Các quỹ đạo thay đổi sau action nên không cố định toàn bộ observation/offer sequence về sau. Chưa đo toàn bộ tác động sampling bids như lúc train. Chưa có bằng chứng cooperative tốt hơn categorical hoặc PPO.

Expanded đã có 120 job train xong, gồm 2 case T60/T600 × 6 cell × 10 seed × 49.152 bước = 5.898.240 bước, nhưng chưa có CSV evaluation. Cần phân biệt “có model mới nhưng chưa đo” với “thiếu training”. Không buộc đánh giá toàn bộ để chốt kết luận rút gọn đã công bố.

## 7. Có thể trả lời thêm bằng raw sẵn có: train lại so với frozen

Đây là phân tích mô tả hậu kiểm mới, KHÔNG phải thực nghiệm hoặc inference mới. AUX_LOCK đã có cả model train lại và model Base frozen cho cùng điều kiện nhiễu/tốc độ. Đã đối chiếu môi trường, hyperparameter đang dùng, seed model và fingerprint workload, rồi ghép 10 seed × 500 workload. Không chọn lại model.

Delta = score train lại - score frozen trong CÙNG điều kiện. CI 95% crossed bootstrap 5.000 lần tính mới từ raw, chưa hiệu chỉnh. Không xuất p-value/Holm vì đây là phép xem hậu kiểm chưa thuộc họ kiểm định đã khóa. Không gắn nhãn thắng có ý nghĩa chỉ từ CI hoặc mean. Cột ngưỡng chỉ xét |mean delta| ≥ 0,005.

| study | variant | algorithm | delta_retrained_minus_frozen | ci95_lo_unadjusted | ci95_hi_unadjusted | abs_delta_ge_005 |
| --- | --- | --- | --- | --- | --- | --- |
| estimate_noise | 0.1 | DDQN3 | -0.00304812 | -0.00868677 | 0.00233991 | False |
| estimate_noise | 0.1 | DQN | 0.000967843 | -0.000402802 | 0.00241509 | False |
| estimate_noise | 0.1 | PPO | 0.00743625 | 0.000328091 | 0.0146704 | True |
| estimate_noise | 0.3 | DDQN3 | 0.00881615 | 0.00359985 | 0.0136053 | True |
| estimate_noise | 0.3 | DQN | 0.0117554 | 0.00864851 | 0.0149807 | True |
| estimate_noise | 0.3 | PPO | 0.000323094 | -0.00944222 | 0.00922692 | False |
| speed_retraining | uniform_0.8 | DDQN3 | 0.000597007 | -0.00174333 | 0.00306915 | False |
| speed_retraining | uniform_0.8 | DQN | -0.00289762 | -0.00614805 | 0.0001118 | False |
| speed_retraining | uniform_0.8 | PPO | 0.00564389 | -0.00427783 | 0.0155828 | True |
| speed_retraining | uniform_1.25 | DDQN3 | 0.00237438 | -0.00133089 | 0.0065785 | False |
| speed_retraining | uniform_1.25 | DQN | -0.000176669 | -0.00213937 | 0.00203914 | False |
| speed_retraining | uniform_1.25 | PPO | 0.0143872 | 0.005645 | 0.0243947 | True |

Vì vậy, không cần evaluation lại để có đối chiếu retraining–frozen ở hai tốc độ và hai mức nhiễu này. Dữ liệu cho thấy lợi ích tùy thuật toán/mức điều kiện, không đồng loạt dương. Ví dụ speed 1,25: PPO Δ=0,014387, DQN Δ=-0,000177, DDQN3 Δ=0,002374. Nhiễu σ=0,3: DQN Δ=0,011755, DDQN3 Δ=0,008816, PPO Δ=0,000323. Đây là thích nghi bằng retraining trong môi trường nhiễu, không phải bằng chứng rằng thêm nhiễu tự nó làm agent tốt hơn khi đánh giá ở môi trường sạch.

Nguồn: `tables/retrained_vs_frozen_existing_raw.csv`, script cùng thư mục `scripts/generate_additional_tables.py`, AUX_LOCK.comparisons và evaluations. Mỗi hàng lưu raw-ID hai nhánh và seed bootstrap để tính lại. Không thay đổi các bảng auxiliary hoặc main trước đây.


## 8. Đính chính và bổ sung phiên bản v2

### 8.1. Đối chứng gamma đúng là 0,90

AUX_LOCK.comparisons ghi control=gamma0.9_same_seed. Đã đọc config và raw-ID cả 60 cặp model-seed (6 phép so × 10 seed): nhánh khảo sát γ=0,95 hoặc 0,99, đối chứng γ=0,90, cùng T600, cùng seed 2000–2009, cùng500 workload 90000–90499, mỗi nhánh 1M bước. `tables/gamma_contrast_provenance.csv` lưu raw-ID hai nhánh, JOB/model, gamma và fingerprint. Đây không phải so trực tiếp với checkpoint main γ=0,99. Số delta/CI/p đã có KHÔNG đổi; chỉ câu diễn giải v1 sai.

Kiểm tài liệu hiện hành: DOCX rebuild trước chỉnh lý và DOCX chỉnh lý, nguồn builder và bảng auxiliary đều ghi 0,90 đúng. Không phát hiện lỗi “đối chứng gamma 1” lan sang các tài liệu đó. Bản v1 và script viết văn bản v1 được giữ nguyên như lịch sử, không đóng gói chúng làm công cụ tái tạo hiện hành.

Các họ kiểm định được hiệu chỉnh riêng theo phạm vi phân tích; không khẳng định độc lập thống kê vì tái sử dụng model và workload.

### 8.2. Aer: proxy không vượt luật cố định Perth trên panel hiện có

Fidelity bị mất = max(fidelity_Perth,fidelity_Lagos) - fidelity của backend được quy tắc chọn, theo từng cặp cùng family/width. Giá trị là fidelity tuyệt đối, không phải phần trăm. Mẫu số18 là18 cặp ×2 fake backend, không phải18 backend độc lập. Có thể xem đây là18 bài toán lựa chọn trong panel cố định, không suy sang backend/family khác.

| Quy tắc | Số cặp | Khớp backend tốt nhất | Tỷ lệ khớp | Mất fidelity TB | Mất fidelity lớn nhất |
| --- | --- | --- | --- | --- | --- |
| always_lagos | 18 | 1 | 0.0555556 | 0.0592303 | 0.196019 |
| always_perth | 18 | 17 | 0.944444 | 0.000135597 | 0.00244074 |
| proxy_gate_only | 18 | 17 | 0.944444 | 0.000135597 | 0.00244074 |
| proxy_with_readout | 18 | 17 | 0.944444 | 0.000135597 | 0.00244074 |

Hai proxy đều chọn Perth ở cả 18 cặp, trùng hoàn toàn quy tắc cố định Perth. Do đó tỷ lệ17/18 không chứng minh proxy vượt đối chứng cố định. Gate-only không làm thay đổi lựa chọn trong panel này. Luật Lagos khớp 1/18, mất TB 0,0592303 và lớn nhất 0,196019. Proxy/Perth mất TB 0,000135597 và lớn nhất 0,00244074, tại BV 3. Sai thứ hạng ở một cặp có thể đi kèm chênh lệch fidelity nhỏ; xếp đúng không đồng nghĩa gần nhau về giá trị.

`tables/aer36_selection_pairs.csv` có fidelity hai backend, chênh lệch có dấu Perth−Lagos, chênh lệch tuyệt đối best−worst, lựa chọn và fidelity loss của cả bốn quy tắc. `tables/aer36_selection_rules_long.csv` có72 hàng (18 cặp×4 quy tắc). Không gộp72 hàng này với panel Aer72 lịch sử, vốn là thí nghiệm khác. Không so proxy có readout như cùng observable với state fidelity trước đọc.

Panel360 vẫn là360 khóa thiết kế, nếu chỉ bỏ30 bản n=2/star tương đương chain thì còn330 nhưng số liệu lịch sử360 giữ nguyên. Panel bổ sung72 loại12 bản n=2/star còn60 và bảng mô tả dùng mẫu số60 khi đã loại trùng. Panel36 có36 cấu hình, hoặc18 cặp khi đánh giá chọn backend. Không gộp các mẫu số hay metric khác định nghĩa.

### 8.3. Score tốt hơn có thể đi cùng tail cao hơn

Mean p95/p99 episode là: tính percentile trên task của từng episode rồi lấy trung bình theo workload/seed. Không phải percentile của toàn bộ task gộp. Đơn vị giây mô phỏng. Chênh lệch tuyệt đối = DRL−SelectedBaseline; tương đối=(DRL−baseline)/baseline×100 khi baseline dương. Không báo phần trăm cho score tổng hợp có thể âm; F/f_rel có thể tính phần trăm nhưng không gọi là fidelity vật lý. Không có phép kiểm metric-specific cho các tail này nên không gắn nhãn ý nghĩa thống kê.

| Case | DQN mean p99(s) | Baseline mean p99(s) | Δ(s) | Δ tương đối(%) |
| --- | --- | --- | --- | --- |
| base | 85.8094 | 64.4991 | 21.3103 | 33.0397 |
| rate_r0.5 | 188.918 | 158.093 | 30.8245 | 19.4977 |
| tasks_t600 | 154.266 | 59.2456 | 95.0209 | 160.385 |
| interaction_overload | 1452.63 | 1826.84 | -374.216 | -20.4843 |

Base:+21,3103s(+33,04%); R0,5:+30,8245s(+19,50%); T600:+95,0209s(+160,38%). OL ngược lại: DQN mean p99 thấp hơn baseline374,2157s(−20,48%) nhưng score thấp hơn. Những đánh đổi này cần giữ khi trình bày kết quả thuận lợi. Bảng đủ3 DRL×4 case×6 metric=72 hàng ở `tables/priority_tails_comparison_long.csv`, có score, meanT, mean p95 episode, mean p99 episode, F, f_rel và delta. Bản wide 12 hàng dành cho nhập bảng Word. Không suy ngược phân vị toàn cục từ các thống kê đã tổng hợp.

### 8.4. Mức đối chiếu được phép của 12 hàng retrained–frozen

Đã kiểm240 raw-ID (12 phép so × 10 seed × 2 nhánh) theo120 cặp model-seed; model frozen có thể tái sử dụng giữa điều kiện, không gọi240ID là240model độc lập. Mỗi cặp dùng cùng môi trường đánh giá, cùng active hyperparameter và cấu hình ngân sách/cadence1M. Hai môi trường train khác ở đúng điều kiện đã thiết kế (estimate_sigma hoặc node_mods.slow). Model frozen được train Base sạch, model train lại được train trong điều kiện thay đổi.

Tuy nhiên driver của hai nhánh khác origin: auxiliary VariantTrainer/ResearchEnv so với primary CompactTrainer/CompactEnv. Cùng seed không bảo đảm cùng chuỗi RNG, lịch sử gradient hoặc dữ liệu replay. Vì vậy đây là đối chiếu hậu kiểm hai chế độ huấn luyện có cùng ngân sách/HP cấu hình và cùng điều kiện đánh giá, không phải chứng minh chỉ một phép thay duy nhất gây ra chênh lệch. Không đặt nhãn thắng trong main63/họ cũ. CI95% crossed bootstrap5.000, chưa hiệu chỉnh.

Raw auxiliary không có cột environment_version. Không điền nhãn giả: phiên bản observation compact58-v1 được lấy từ lock; reward_mode/beta/t_max/penalty được ghi theo config. Phiên bản môi trường gắn bằng AUX_PROTOCOL hash, canonical evaluated-env hash và hash factory/ResearchSim/variants/src.env trong JSON.

Nguồn chi tiết: `metadata/RETRAINED_FROZEN_PROVENANCE.json`(120 cặp) chứa cấu hình, reward, HP, điều kiện train, nguồn driver, đường model và model SHA. `tables/retrained_frozen_seed_provenance.csv` chứa từng seed/raw-ID; `tables/retrained_frozen_workload_fingerprints.csv` chứa6.000 hàng (12 điều kiện×500 workload), áp dụng cho cả 10 seed/hai nhánh sau kiểm equality. `tables/retrained_vs_frozen_existing_raw.csv` có12 mean/delta/CI/seedbootstrap. Script `scripts/generate_additional_tables.py` tính lại tất cả từ raw, không inference.

### 8.5. Chi phí cùng phạm vi và giá trị chưa kiểm kê

Cũ main+tuning=67,26 triệu bước; mới main+tuning=875,10 triệu bước. Tổng 1.622,10 triệu bước mới gồm thêm 27M pilot và 720M auxiliary, không phải cùng phạm vi với 67,26M. Ô lịch sử thiếu số không phải 0: bảng `tables/cost_same_scope.csv` thêm cột trạng thái “đã kiểm kê”, “chưa kiểm kê đầy đủ cùng phạm vi” hoặc “không áp dụng” cho thiết kế extension mới. Bộ cũ đã có OOD, ablation, gamma bổ sung, speed sensitivity và Aer, nhưng chưa hạch toán đầy đủ cùng phạm vi trong bảng chi phí này. Không nói bộ cũ chưa có nghiên cứu bổ sung.

