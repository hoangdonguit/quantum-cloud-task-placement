# Protocol và bản đồ bằng chứng

Tài liệu này gom protocol còn cần để đọc/kiểm báo cáo. Nhật ký điều phối và checklist cũ đã archive theo CLEANUP_CATALOG.json; các protocol/config/raw đã chạy giữ nguyên, không sửa lịch sử để khớp đường dẫn mới.

## Bộ chính

Entry point lịch sử: experiments/official.py; case runner experiments/run_ladder.py; train algorithms/train.py; load/evaluate experiments/evaluate.py; chọn baseline/thống kê experiments/report.py. Không chạy official chỉ để kiểm repo.

- Cùng QCloudSim, workload/task/arrival/objective và feasibility cho heuristic/DRL; DRLQ_GreedyWait không mask là đối chứng chẩn đoán được ghi riêng.
- 21 case,12 heuristic cố định và MaskablePPO/DQN/DDQN3; DDQN3 là tổ hợp Double/Dueling/3-step, không phải Rainbow đầy đủ.
- Mỗi case/DRL có10 training seed0–9; test200 workload seed30000–30199. Tuning108 run validation-only20kstep; bộ chính630 checkpoint,65,10triệu step. Tổng main+tuning67,26triệu step, không gộp các nghiên cứu sau vào mẫu số này.
- SelectedBaseline là lựa chọn theo case từ12 heuristic+30 GreedyScoreTuned trên validation, không chọn max test. Định nghĩa grid/code: experiments/baseline_tuning.py; bằng chứng `results/official/ladder/<case>/baseline_selection.json` và selected_baseline_test.csv.
- Train/validation/test chia theo nhóm family/width tại src/data.py:get_pool(protocol="circuit"); không phải test gồm họ mạch hoàn toàn mới. `results/official/split_manifest.json` giữ split, không sinh lại bằng phiên bản mới.
- Score episode=(tổng reward placement−penalty retry)/số task. F/f_rel là proxy; khác state fidelity/Z-success của Aer. Runtime và đơn vị xem MODEL_PROVENANCE.md.

Raw/checkpoint/config/meta/curve: results/official/. Ma trận21×15,63so sánh, mean/SD và hash input: results_summary/finalization_20261118/tables/. Source protocol lựa chọn model: results/official/tuning_selection.json và selected_config.json.

## Thống kê và lịch sử test

T-test dùng10 mean chênh lệch theo training seed, có điều kiện trên200 workload cố định. CI crossed bootstrap resample cả seed và workload ghép cặp; CI chưa hiệu chỉnh, p đã Holm đúng họ. MainHolm63=3 thắng/22 thua/38 chưa bác bỏ. Winner theo mean chỉ mô tả; chưa bác bỏ H0 không chứng minh tương đương. Test đã được xem trong phát triển: các kết quả là phân tích hồi cứu, không phải xác nhận mù trên test mới. Không đổi bộ chính sau khi xem test bổ sung.

## OOD, feature và beta

- OOD ban đầu: experiments/ood.py và results/official/ladder/tables/ood*; phân tích bổ sung scripts/supplementary.py, họHolm24 riêng ở results_summary/supplementary/.
- OOD rate0,4: scripts/ood_rate04.py; agent base frozen, training seed0–9; baseline frozen đọc từ base, retuned chọn từ42 ứng viên trên validation5000–5099 ở rate0,4, khóa trước test30000–30199. HọHolm6 riêng. Không gọi model train tại rate0,5 là OOD rate0,4. Raw/protocol/hash/selection: results/post_submission_20261113_054813/ood04/; kết quả: results_summary/post_submission_full_20261113/ood04_comparison.csv.
- Feature: experiments/explain.py và scripts/feature_retraining.py. Retrain full/no_queue/no_estimates,10 seed mỗi biến thể,100kstep, validation20mỗi10k, checkpoint cuối và200 test. Queue=wait/qlen; estimates=exec/frel; task/feasible/mask giữ lại. Bỏ estimates không loại mọi thông tin thời gian/chất lượng.30 run/6000 episode,Holm2 riêng. Không suy nhân quả chỉ từ permutation hoặc một trace. Raw/protocol: results/post_submission_20261113_054813/ablation/; tổng hợp cùng results_summary/post_submission_full_20261113/.
- Beta DQN0,5/2: mỗi mức10 seed,100kstep,200 test; beta1 dùng base. Config/meta/raw cùng results_summary/beta/ dẫn về raw trong results/. So score với baseline đúng beta; không so raw score xuyên mục tiêu. HọHolm2 riêng, không gộp main.

## Gamma tại tasks_t600

Runner scripts/run_gamma_pilot.py dùng algorithms/train.py --validation-only;9 run DQN, gamma0,90/0,95/0,99×seed0/1/2,100kstep, cùng validation5000–5019. Chỉ đổi gamma, giữ env/reward/mask/hyperparameter còn lại. Chọn checkpoint cuối, mean score validation trên3 seed; hòa chọn gamma nhỏ hơn. Root mới, không hỗ trợ resume replay/optimizer/RNG; không ghép run khác protocol. Full đã hoàn tất.

Protocol/curve/selection/COMPLETE: results/gamma_t600_pilot/; đánh giá bổ sung: results/gamma_test_gamma099_vs_090/ và results_summary/gamma_test_20261113_ok/. Gamma0,99 được chọn bằng validation nhưng score test giảm0,01661667556 so0,90 trên3 seed; không đổi gamma0,90 của bộ chính10 seed. CI bổ sung resample workload, điều kiện trên checkpoint; không gộp Holm63. Không mở lại train để tìm kết quả thuận lợi.

## Aer và speed sensitivity

Aer tách khỏi scheduler/reward. Bộ repaired360 cấu hình giữ tại raw results/; state-check nhỏ72 cấu hình,60 sau bỏ Bell chain/star trùng: Bell/GHZ2/3/4,chain/star,opt0/2,seed409/410,3 backend,8192 shots, density_matrix. Cùng ISA/physical register để đối chiếu ideal/noisy fidelity trước readout; Z-success có readout noise, proxy median khác cả hai. Raw/protocol: results/post_submission_20261113_054813/quantum/; scripts/quantum_state_check.py. Không suy QPU thật từ Aer.

Speed: results_summary/finalization_20261118/speed_sensitivity/protocol.json khóa2 case base/rate_r0.5; mỗi case2 DQN+2 DDQN3 checkpoint(seed0/1), tổng8; validation5000–5004; multiplierD1CPS đồng loạt0,8/1/1,25; giữ baseline lịch sử, không retune/retrain/test.150 episode=120 DRL+30 baseline;18 mean rows. Script dựng bảng: scripts/build_speed_table.py. Bảng báo cáo: results_summary/release_20261118/speed_sensitivity_release.csv. Không có p/CI mới; không suy robustness rộng hoặc xác nhận tham số vật lý. Các mức/seed không được chỉnh để tìm thêm chiến thắng.

## Lấy lại hồ sơ đầy đủ

Protocol JSON, config, COMPLETE, workload/checkpoint hashes và raw giữ nguyên trong results/ hoặc results_summary/, có trong evidence/overlay; chúng là nguồn ưu tiên khi kiểm số. Tài liệu lịch sử nguyên văn trong archive docs được kê tại CLEANUP_CATALOG.json. Cách restore và phụ thuộc ngoài gói: HANDOFF.md. Không cần thực hiện các lệnh full lịch sử để đọc hoặc kiểm artifact.
