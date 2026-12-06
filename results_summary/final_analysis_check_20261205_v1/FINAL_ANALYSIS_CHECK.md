# FINAL_ANALYSIS_CHECK - kiểm tra giới hạn trước khi chỉnh DOCX

Ngày kiểm: 05/12/2026. Phạm vi: đọc source, checkpoint/optimizer, validation và kết quả Aer đã lưu. Không chạy training, backward/gradient probe, policy forward/inference, evaluation, benchmark hoặc Aer mới. Không sửa raw, model, protocol/lock hay kết quả lịch sử. Không chỉnh DOCX/PDF. Không stage/commit/push.

## 1. Cơ chế học categorical/global_bids/local_bids

### Kiểm tra source

Nguồn: extensions/cooperative.py:35–38,49–67,69–99,101–109; extensions/online.py:_service/step/action_mask; extensions/gym_env.py:step; scripts/extension_v3/events.py:act/train/validation. Hash của source khớp các khóa v3/v4b; SOURCE_HASHES.json ghi các nguồn đã kiểm.

- Actor và critic là hai mạng riêng. Cả hai nằm trong cùng Adam, learning rate 0,0003. Không có actor.detach() trên đường log_prob. Việc detach advantage trong actor loss là đúng để không truyền actor loss ngược qua critic.
- Categorical dùng Categorical(logits=...), mask logits không khả thi bằng −inf và lấy log_prob của action được sample. Mask loại hành động bất khả thi trước khi lấy mẫu. Action một mình được phép có log_prob=0 và gradient policy bằng 0 là hợp lệ, không phải lỗi.
- Global/local bids dùng Bernoulli độc lập theo nút. Log_prob joint là tổng trên các bid của nút khả thi. Bids của nút bị mask không đóng góp log_prob/entropy. Local actor dùng chung tham số, nhận bốn đặc trưng chung và block của chính nút. Critic nhận toàn bộ observation. Global actor nhận toàn bộ observation và xuất nhiều bid.
- Arbiter chọn đều giữa các nút có bid khả thi, fallback chọn đều giữa các nút khả thi nếu không ai bid. Arbiter không có tham số học. Có thể xem nó là một phần chuyển từ joint bid sang quyết định môi trường. Dùng log_prob của joint bid thay vì log_prob của node sau phân xử không tự nó là lỗi REINFORCE.
- Khi mọi nút bị mask, action WAIT là bắt buộc. Log_prob và entropy bằng 0 nên không có actor signal từ lựa chọn vốn không có tự do, critic vẫn nhận target. Không cho các agent quyền chọn WAIT tùy ý.
- Reward được phát khi task hoàn thành, là thay đổi tổng score tích lũy chia số task/episode. Nó có thể đến muộn và gộp nhiều completion vào một step, nhất là bước cuối drain hết hàng đợi. Đây là semantics đã triển khai, không đồng nhất reward mỗi bước với reward ngay lập tức của task vừa được gán.
- Return duyệt ngược rollout 32, gamma=1. Terminal cắt bootstrap về reward của bước terminal. Reset sau terminal không làm return của episode mới chảy sang episode cũ vì nhánh done chặn tail. Đuôi rollout chưa terminal dùng critic bootstrap trong no_grad. Adapter hiện luôn trả truncated=False, nên không có nhánh truncation đang bị bỏ qua trong cấu hình này.
- Loss gồm policy loss, 0,5×MSE critic và −0,01×entropy. Có zero_grad, backward, clip_grad_norm=0,5 trên cả actor/critic và optimizer.step. Đó là custom A2C-style, không phải MAPPO hay PPO. Categorical cũng là control của trainer tùy biến, không phải MaskablePPO.
- v3_long/v4b train và evaluation đều Bernoulli/uniform cho bids và lấy mẫu categorical. v3_short giữ threshold/first-ID lịch sử, khác cơ chế stochastic lúc train và phải trình bày đúng. Chẩn đoán 2×2 ở validation không được dùng để chọn lại inference bằng confirmation.

### Bằng chứng checkpoint và giới hạn gradient

Đọc 360 checkpoint của 120 quỹ đạo cooperative/control (90 quỹ đạo v3 và 30 v4b). Tất cả có Adam second moment của actor khác 0, learning rate đúng và optimizer counter phù hợp: mốc đầu 1.536 update, cuối v3 31.252, cuối v4b 15.628. Cả 240 cặp milestone liên tiếp đều đổi trọng số actor, L2 thay đổi khoảng 1,1799–4,9344. Đây là bằng chứng actor thực sự đã cập nhật, bác bỏ cách giải thích đơn giản rằng actor chưa từng nhận gradient hoặc bị loại khỏi optimizer.

Checkpoint không lưu .grad, từng reward/return, actor loss, critic loss, entropy, norm gradient trước/sau clip hay xác suất action theo thời gian. Adam moment có thể chịu ảnh hưởng cả policy loss và entropy. Vì vậy chưa thể đo riêng phần gradient từ reward, chứng minh gradient đủ mạnh, hay xác định saturation/credit assignment là nguyên nhân duy nhất. Lượt này không tạo thêm backward hay rollout để suy diễn điều đó.

### Đường validation gần phẳng

Chỉ có ba mốc validation, không phải đường theo từng update hoặc đường chứng minh hội tụ. Bảng sau là delta validation cuối trừ đầu, lấy mean theo seed, không gắn kiểm định mới:

| cohort | case | algorithm | mean_validation_delta | sd_seed_delta | min_seed_delta | max_seed_delta |
| --- | --- | --- | --- | --- | --- | --- |
| v3 | long_rate02_tasks60 | categorical | 0.00978412 | 0.0246553 | -0.0185402 | 0.0536288 |
| v3 | long_rate02_tasks60 | global_bids | 0.0159086 | 0.0181105 | -0.0125394 | 0.0429564 |
| v3 | long_rate02_tasks60 | local_bids | 0.0466136 | 0.0136668 | 0.0294689 | 0.0650052 |
| v3 | long_rate05_tasks60 | categorical | 0.0346383 | 0.0424058 | -0.0227565 | 0.121494 |
| v3 | long_rate05_tasks60 | global_bids | 0.0265383 | 0.0330182 | -0.0232349 | 0.0812116 |
| v3 | long_rate05_tasks60 | local_bids | 0.065386 | 0.0136321 | 0.0438736 | 0.0873889 |
| v3 | long_rate05_tasks600 | categorical | 0.0120338 | 0.0509316 | -0.0770209 | 0.109242 |
| v3 | long_rate05_tasks600 | global_bids | 0.0155252 | 0.0376515 | -0.0652939 | 0.0578959 |
| v3 | long_rate05_tasks600 | local_bids | 0.00290935 | 0.0132422 | -0.0197071 | 0.0156298 |
| v4b | long_rate10_tasks600 | categorical | 0.00166856 | 0.0488086 | -0.0660951 | 0.0825198 |
| v4b | long_rate10_tasks600 | global_bids | 0.00445495 | 0.0260693 | -0.039978 | 0.0413887 |
| v4b | long_rate10_tasks600 | local_bids | 0.00339435 | 0.0197729 | -0.0331569 | 0.0288555 |

Local bids ở hai case 60 task v3 thực tế tăng khoảng 0,0466 và 0,0654, nên không nên gọi mọi đường là phẳng. Ở T600, mean thay đổi nhỏ (v3 local +0,0029; v4b các control khoảng +0,0017 đến +0,0045), nhưng từng seed có tăng và giảm. Trọng số vẫn đổi đáng kể trong khi mean score ổn định. Điều này phù hợp với việc cập nhật chưa chuyển thành cải thiện validation ổn định, không chứng minh model đóng băng.

Các giả thuyết hợp lý nhưng chưa được xác nhận gồm reward trễ, reward chia số task nên signal trên từng step nhỏ, critic bootstrap/credit assignment ở horizon dài, entropy joint bids khác thang categorical và thông tin actor cục bộ. Không có log cần thiết để phân rã chúng. Không tuyên bố hội tụ, saturation hoặc lỗi gradient đã xác định chỉ từ các đường này.

**Kết luận kiểm tra cơ chế:** chưa xác nhận lỗi code training cụ thể làm vô hiệu cohort. Kết quả thấp hơn heuristic vẫn là kết quả hợp lệ trong phạm vi thiết kế. Không đề xuất rerun chỉ vì kết quả âm. Các test resume/mask/sampling đã có là bằng chứng trước đó; không chạy lại chúng trong lượt bị giới hạn này.

## 2. Aer: tách target và fixed backend tương ứng

Nguồn là 636 cấu hình vật lý Aer v3 đã lưu và các alias của PLAN/ALIASES. Hàm expanded_rows chỉ đọc JSON, không chạy simulator. Phân tích dùng 18 cụm validation và 46 cụm confirmation, 146 tổ hợp logical circuit/layout confirmation với ba backend mỗi tổ hợp. Layout, alias và backend cùng cụm không được coi là ứng dụng độc lập. Các panel lịch sử 360 và 72/60 giữ riêng, không nhập vào phép so mới.

Gate-only proxy được đối chiếu state_fidelity_before_readout. Proxy chứa readout được đối chiếu classical_fidelity_output, là bình phương hệ số Bhattacharyya giữa phân phối lý tưởng và phân phối noisy empirical từ shots đã lưu. Đại lượng đầu ra có sai số shots, không phải state fidelity trước đo hoặc xác suất no-error.

Phân tích mới dùng cùng quy tắc chọn fixed backend: lấy mean trong cụm/backend, rồi mean cân bằng các cụm validation, chọn giá trị cao nhất với tie-break tên backend. Chọn riêng theo từng target:

| target | selected_fixed_backend | validation_clusters | validation_cluster_weighted_means |
| --- | --- | --- | --- |
| state_pre_readout | perth | 18 | {"lagos": 0.7289117550152853, "nairobi": 0.7561945633689366, "perth": 0.790974071034087} |
| classical_output | nairobi | 18 | {"lagos": 0.6088114158668656, "nairobi": 0.8719301717302894, "perth": 0.8682408020706539} |

Perth tiếp tục là fixed reference cho state fidelity. Với classical output fidelity, validation chọn Nairobi. Đây là **reference theo target trong phân tích hậu kiểm**, không phải một khóa mới được tạo trước thời điểm chạy confirmation. BACKEND_SELECTION_LOCK.json lịch sử vẫn giữ Perth và không bị thay. Phân tích ban đầu đánh giá quy tắc chọn backend theo state fidelity vẫn giữ nguyên.

Các giá trị dưới đây cân bằng theo cụm confirmation:

| target | rule | n_clusters | n_pairs | accuracy | regret | max_pair_regret |
| --- | --- | --- | --- | --- | --- | --- |
| classical_output | proxy_layout_with_readout | 46 | 146 | 0.532609 | 0.00458947 | 0.0793594 |
| classical_output | proxy_median_with_readout | 46 | 146 | 0.467391 | 0.0075569 | 0.107579 |
| classical_output | validation_selected_fixed | 46 | 146 | 0.467391 | 0.0075569 | 0.107579 |
| state_pre_readout | proxy_layout_gate_only | 46 | 146 | 0.456522 | 0.0264327 | 0.160051 |
| state_pre_readout | proxy_median_gate_only | 46 | 146 | 0.288043 | 0.0482165 | 0.160051 |
| state_pre_readout | validation_selected_fixed | 46 | 146 | 0.690217 | 0.00437337 | 0.0760833 |

Accuracy đếm chọn backend có target cao nhất trong cùng circuit/layout. Tie của target dùng tolerance 1e−14; tie proxy chọn tên backend theo thứ tự. Regret = target tốt nhất − target của backend đã chọn, vì vậy thấp hơn là tốt hơn. Uniform random trong CSV là kỳ vọng giải tích, không phải chạy RNG/model mới.

### Chênh lệch ghép cặp theo cụm

Mỗi cụm lấy mean trên các circuit/layout liên quan. Bootstrap 5.000 lần trên cùng chỉ số cụm cho proxy và fixed, rồi lấy chênh lệch. Delta accuracy dương và delta regret âm có lợi cho proxy. CI95% chưa hiệu chỉnh, không có p-value mới hoặc nhãn thắng từ họ Holm lịch sử.

| target | rule | delta_accuracy_proxy_minus_fixed | accuracy_delta_ci_lo | accuracy_delta_ci_hi | delta_regret_proxy_minus_fixed | regret_delta_ci_lo | regret_delta_ci_hi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| classical_output | proxy_layout_with_readout | 0.0652174 | -0.0217391 | 0.146739 | -0.00296742 | -0.00663681 | -0.000133852 |
| classical_output | proxy_median_with_readout | 0 | 0 | 0 | 0 | 0 | 0 |
| state_pre_readout | proxy_layout_gate_only | -0.233696 | -0.380435 | -0.076087 | 0.0220593 | 0.0131802 | 0.0311431 |
| state_pre_readout | proxy_median_gate_only | -0.402174 | -0.619565 | -0.173913 | 0.0438432 | 0.0295403 | 0.057691 |

- Với state fidelity, proxy layout gate-only thấp hơn fixed Perth khoảng 23,37 điểm phần trăm accuracy và regret cao hơn 0,022059. Hai CI chênh lệch đều bất lợi cho proxy.
- Với classical output fidelity, proxy layout có readout cao hơn fixed Nairobi khoảng 6,52 điểm phần trăm accuracy nhưng CI [−2,17;14,67] điểm phần trăm chứa 0. Delta regret khoảng −0,002967, CI [−0,006637;−0,000134]. CI hậu kiểm chưa hiệu chỉnh này cho thấy regret trung bình thấp hơn trên panel đã lưu, không đủ để tuyên bố ưu thế xác nhận rộng hoặc thay kết luận theo state fidelity.
- Proxy median có readout cho kết quả lựa chọn trùng fixed Nairobi trên panel này: delta accuracy/regret đều 0. Không coi đây là hai bằng chứng độc lập.

Phân tích hậu kiểm được đưa ra sau khi đã xem kết quả, tách khỏi main63, v3/v4b policy families và mọi khóa Aer ban đầu. Không gộp MAE giữa target, không kết luận Aer xác thực runtime/CLOPS/19,95. Không thay reward bằng proxy mới.

## 3. Baseline trùng, số ứng viên, ngân sách và Holm

Bộ mở rộng có **16 ứng viên baseline**: bốn luật FastestNode, LeastQueue, BestFidelity, GreedyFlow và 12 GreedyScoreTuned (m∈{0,5;1;2;4}, lambda∈{0;0,5;1}). Không nhầm với 42 ứng viên của bộ scheduler chính hoặc ma trận 15 policy chính.

Đã kiểm sáu cặp FrozenBaseline/SelectedBaseline downtime của v3_short (hai case), v3_long (ba case) và v4b (một case). FrozenBaseline là luật chọn trên validation FIFO; SelectedBaseline là luật chọn trên validation downtime. Có bốn cặp trùng policy spec và kết quả score/T/quality: v3_short T600, v3_long R0,5/T60 và R0,5/T600, cùng v4b R1/T600. Hai cặp KHÔNG trùng là v3_short R0,5/T60 (lambda downtime=0,5, FIFO=1, cùng m=1) và v3_long R0,2/T60 (lambda downtime=1, FIFO=0, cùng m=2). Max chênh score từng workload tương ứng khoảng 0,019975 và 0,033908. Không khái quát mọi baseline frozen/retuned là trùng nhau. Không nhất thiết raw hash giống nhau do wall time khác nhau. Đây là hai nhãn phân tích cùng đối chứng thực tế, không phải PPO retrained và PPO frozen trùng nhau. CSV downtime_duplicate_controls.csv ghi policy, checksum và độ lệch score cụ thể.

Ở bốn cặp trùng, hai phép so PPO_frozen với SelectedBaseline và FrozenBaseline có cùng effect/p-value nhưng vẫn chiếm hai slot trong họ baseline theo protocol đã khai báo. Giữ nguyên họ và hiệu chỉnh, không bỏ slot sau khi xem dữ liệu để giảm p.

| cohort | cases | models | training_seeds_per_cell | budget_steps_per_model | total_trajectory_steps | workloads | repeats | baseline_candidates | inference | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3_short | 2 | 120 | 10 | 49152 | 5.89824e+06 | 100 | 1 | 16 | threshold/first-ID | Do not count milestones again; v3_short reuses Expanded120 training |
| v3_long | 3 | 180 | 10 | 1.00006e+06 | 1.80012e+08 | 500 | 3 | 16 | Bernoulli/uniform; stochastic categorical/PPO | Do not count milestones again; v3_short reuses Expanded120 training |
| v4b_long | 1 | 60 | 10 | 500096 | 3.00058e+07 | 500 | 3 | 16 | Bernoulli/uniform; stochastic categorical/PPO | Do not count milestones again; v3_short reuses Expanded120 training |

Bộ rút gọn trước Expanded120 có 25 job, năm seed, 49.152 bước/model, tổng 1.228.800 bước theo protocol; không cộng cohort này vào v3_short như thể là cùng cohort. Expanded120 có tổng 5.898.240 bước và được v3_short tái sử dụng. v3_long có 180.011.520 bước, v4b có 30.005.760 bước. Không cộng các mốc checkpoint thêm một lần nữa. Không suy ảnh hưởng riêng budget từ so short/long vì cohort và inference cũng khác; không suy ảnh hưởng riêng tải từ v3/v4b vì budget khác.

| cohort | csv_family_label | comparisons | correction_scope | same_label_across_versions_not_same_family | CI | p |
| --- | --- | --- | --- | --- | --- | --- |
| v3_short | short_queue | 2 | v3_short_queue | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |
| v3_short | short_adaptation | 2 | v3_short_adaptation | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |
| v3_short | short_cooperative | 4 | v3_short_cooperative | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |
| v3_short | short_baseline | 16 | v3_short_baseline | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |
| v3_long | long_queue | 3 | v3_long_queue | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |
| v3_long | long_adaptation | 3 | v3_long_adaptation | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |
| v3_long | long_cooperative | 6 | v3_long_cooperative | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |
| v3_long | long_baseline | 24 | v3_long_baseline | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |
| v4b_long | long_queue | 1 | v4b_long_queue | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |
| v4b_long | long_adaptation | 1 | v4b_long_adaptation | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |
| v4b_long | long_cooperative | 2 | v4b_long_cooperative | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |
| v4b_long | long_baseline | 8 | v4b_long_baseline | True | 95%unadjusted crossed bootstrap | Holm within this cohort and family only |

Các họ kiểm định được hiệu chỉnh riêng theo phạm vi phân tích; không khẳng định chúng độc lập thống kê vì có tái sử dụng model/workload. Tên long_queue/long_baseline giống nhau trong hai CSV không có nghĩa là cùng họ gộp v3+v4b. Phân tích Aer hậu kiểm trên đây không nhập vào các họ đó.

## 4. Quyết định trước khi chỉnh báo cáo

Không xác nhận lỗi training cụ thể buộc phải chạy lại. Những gì chưa đủ bằng chứng là nguyên nhân động học tối ưu hóa chi tiết, khả năng hội tụ và suy rộng ngoài các case/panel. Không cần thực nghiệm mới để mô tả trung thực kết quả đã có.

Cần chỉnh cách diễn giải Aer theo đúng target, bổ sung fixed Nairobi cho target đầu ra với nhãn hậu kiểm, nêu đối chứng downtime trùng và phân biệt ngân sách/họ kiểm định. Bản này là tài liệu phân tích để phục vụ lần chỉnh DOCX sau, chưa thay đổi báo cáo.

## Đầu ra và tái tạo

analyze_saved.py đọc checkpoint/validation/Aer và xuất các CSV. write_final.py tổng hợp đối chứng, ngân sách, họ kiểm định và bản này. Chạy bằng nt409-v2 từ repo. SOURCE_HASHES.json ghi nguồn khoa học; MANIFEST.json ghi SHA256 các đầu ra mới. Hai script chỉ ghi trong thư mục phân tích mới này, không sửa artifact lịch sử.
