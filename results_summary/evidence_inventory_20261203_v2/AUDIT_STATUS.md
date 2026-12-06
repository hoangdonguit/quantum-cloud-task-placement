# Kiểm kê bằng chứng NT409 - chỉ đọc, chưa biên tập báo cáo

Thời điểm: 03/12/2026. Đây là phiên bản v2, tiếp nối v1 được giữ nguyên. Không sửa báo cáo, code thực nghiệm, dữ liệu gốc, protocol, checkpoint hoặc lock. Có bổ sung CLI xuất bảng và guard cho builder lịch sử, cùng hướng dẫn README. Không train, không Aer, không benchmark và không evaluation/inference mới. Các phép tính ở đây chỉ đọc lại CSV, metadata và tái dựng chỉ số mạch/thời điểm đến bằng RNG để kiểm fingerprint, không chạy chuyển trạng thái simulator.

Không có AGENTS.md trong repo hoặc chuỗi thư mục cha áp dụng cho repo. Git có nhiều thay đổi tích lũy và untracked, cùng `.vscode/settings.json` của người dùng. Giữ nguyên tất cả. Trạng thái Git của lượt kiểm kê đầu được lưu ngoài gói tại results_summary/evidence_inventory_20261203_v1/GIT_STATUS_BEFORE.txt. Không stage/commit/push.

## Tài liệu đúng phiên bản

- Lịch sử: `docs/release_20261118/NT409_Project6.docx`.
- Rebuild trước chỉnh lý: `docs/current/NT409_Project6_bao_cao_20261202.docx`.
- Chỉnh lý hiện hành: `docs/current/NT409_Project6_bao_cao_chinh_ly_20261202.docx` và PDF cùng tên.
- Script tương ứng: `scripts/build_current_report.py` cho bản rebuild trước chỉnh lý, `metadata/source_reference/scripts/build_report_revised_20261202.py` cho bản chỉnh lý. `REPORT_BUILD.json`, `REPORT_CHECK.json`, `RENDER_REVIEW.json` tại `results_summary/report_review_20261202/` ràng buộc nguồn và hash.
- `tables/documents.csv` ghi đường dẫn/hash và được kiểm lại cuối lượt. Không thay byte các tài liệu.

## Quy ước phân loại

1 = đã có, kiểm được từ raw. 2 = đã có nhưng báo cáo thiếu bảng/diễn giải. 3 = có artifact nhưng chứng cứ chỉ tới mức hạn chế ghi rõ. 4 = chưa thực hiện trong phạm vi đang xét. 5 = lỗi hoặc mâu thuẫn cần xử lý. Một hạng mục có thể vừa 1 vừa 2 vì kết quả tồn tại nhưng trình bày chưa đầy đủ.

| Hạng mục | Phân loại | Bằng chứng cụ thể | Kết luận được phép / việc còn lại |
|---|---|---|---|
| 21 × 3 × 10, 500 workload/model | 1 | 630 JOB/model trong `results/rebuild_20261123_mqt_v3/FINAL_LOCK.json`; 903 CSV `confirmation/*/*/per_workload.csv`, khóa case/policy/train_seed/workload_seed, cột workload_sha256 | Đã đọc lại 451.500 hàng bao gồm heuristic, xác minh seed/order, không lặp và fingerprint ghép cặp. Không coi 5.000 ô/model-family là độc lập. |
| Main63 hiện hành | 1 | `tables/comparisons_all.csv`, `tables/significance_counts.csv`, raw tương ứng | 22/20/20/1 được tái tính. Mean, SD và t/p/Holm được tính lại từ raw trong lượt này. CI tái sử dụng kiểm toán trước sau kiểm hash đầu vào. |
| Suy biến PPO W7 | 1, 5 lịch sử đã đính chính | `rebuild/final.py` nhánh seed_sd_delta=0; `RAW_AUDIT.json` corrections; `WIDTH7_BEHAVIOR.json`; code `metadata/source_reference/scripts/audit_width7_behavior.py` | Lỗi p=0 thuộc tổng hợp thống kê lịch sử, không phải chứng cứ model trùng hay training hỏng. Các bảng đính chính dùng p thật thiếu/NaN, p_for_holm=1 chỉ giữ slot bảo thủ, nhãn not_testable. Code tổng hợp lịch sử vẫn giữ nguyên, chạy lại công cụ cũ sẽ tạo quy ước cũ. |
| W7 hành vi | 1 từ bằng chứng inference đã có; không inference mới | 10 model/tensor hash khác nhau và action_mismatches_to_BestFidelity=0; states=30000, workloads=500 | 30.000 trạng thái chung × 10 model = 300.000 cặp model–quyết định. Tương ứng 5.000 model–episode, không phải 30.000 quyết định cộng chung cho cả 10. Các tham số khác nhau nhưng hành vi xác định giống nhau trên panel này. |
| Checkpoint/compact58 | 3 trong lượt này, bằng chứng tensor kiểm trước còn hợp lệ | `CHECKPOINT_TENSOR_DIMENSIONS.csv`: 630 tensor input 38/58/108 theo số node; SHA model trong FINAL_LOCK được kiểm lại | Không dùng checkpoint 55 chiều. Đây là hash/metadata + kết quả đọc tensor trước, không tuyên bố load/inference lại đủ 630. |
| Budget và hyperparameter validation | 1 kế thừa kiểm toán raw còn hợp lệ; 3 về chronology độc lập | RAW_AUDIT selection_checks: 324 tuning CSV, 81 milestone CSV; MODEL_SELECTION/BUDGET_SELECTION và source gates; 3.716 hash đầu vào kiểm lại | Chọn ngân sách chung 1M bằng validation. Các case trục ngân sách vẫn 20k/50k/300k, không phải mọi job main 1M. Không dùng mtime làm chứng nhận không từng xem test. |
| SelectedBaseline validation | 1 | `tables/validation_baseline_rechecked.csv`, 42 panel-case × 68 candidate × 100 workload, validation_raw/SHA trong hai FINAL_LOCK | Đọc lại raw validation và xác nhận đúng argmax đã khóa. Không đổi lựa chọn sau khi xem test. |
| Đính chính tới tài liệu/demo | 1 hiện hành; 5 nguy cơ dùng nhầm bản lịch sử | Main bảng PDF đầu trang 3 và phụ lục A; README/current REVIEW_NOTES/DEMO_GUIDE; `tables/current_demo_statistics_verified.csv` kiểm đủ 9 so sánh | Bản hiện hành và demo thống nhất. DOCX trước chỉnh lý và CSV ban đầu trong `results_summary/rebuild_20261123_mqt_v3/` cố ý giữ lịch sử, còn 22/21/20; phải dẫn rõ bản đính chính. Không nói mọi file lịch sử đã được sửa. |
| Aer 360 | 1, 2 | `results/official/quantum_validation_repaired/quantum_validation.csv`, 360 checkpoint JSON; repair_source/repair_protocol | Đọc 360 raw hàng, đối chiếu JSON sai số tối đa 1,11e-16. Có Z-success/Wilson và proxy, không có state fidelity. Báo cáo hiện hành chỉ tóm tắt định tính, thiếu bảng lượng hóa. |
| Aer bổ sung 72 -> 60 | 1, 2 | `results/post_submission_20261113_054813/quantum/per_circuit.csv`, protocol; `metadata/source_reference/scripts/quantum_state_check.py`; `metadata/source_reference/scripts/analyze_post_submission.py` | 72 khóa cấu hình đủ, không lỗi; bỏ 12 bản n=2 topology star tương đương chain còn 60. Có state fidelity trước đọc, Z-success và layout/median proxy. Báo cáo hiện hành chưa trình bày panel này. |
| Aer mới 36 | 1, 2 | `results/rebuild_mqt_aer_probe_20261123/results.csv`, PROTOCOL, 36 QASM, source script | Sáu family × ba width × hai backend, ISA/thực mô phỏng đều 7. Có gate-only/readout proxy, state fidelity, TV; không có Z-success được định nghĩa. Thiếu bảng định lượng và chỉ rõ cặp BV 3 không khớp. |
| Runtime/CLOPS/19,95 | 3; 4 cho xác thực phần cứng | data/calibration.json; QSimPy snapshot IBMQNode.py; docs/MODEL_PROVENANCE.md và Wack được dẫn trong đó | Truy được bảng 10 node/hệ số đến upstream. Chưa có ngày/phép đo/tài liệu đo gốc cho từng tốc độ, chưa xác thực vật lý 19,95. Aer không giải quyết vấn đề này. |
| Metrics ưu tiên Base/R0,5/T600/OL | 1, 2 | `priority_metrics*.csv`, raw mean_F/mean_frel/p95_T/p99_T/resched | F tuyệt đối và tail đã lưu. Có thể đưa vào báo cáo ngay, không cần evaluation lại. Main không có trường fallback riêng; không gọi retry là cooperative fallback. |
| q/queue length | 5 lỗi mô tả | src/env.py `_prep`: len(fin)-bisect_right(fin,cur_arr); src/heuristics.py LeastQueue, HybridQueueSpeed; PDF bảng 5 trang 10 | q gồm mọi task đã gán chưa hoàn thành, kể cả task đang chạy. Câu “số tác vụ chờ” thiếu nghĩa. Chỉ cần sửa diễn giải sau, không cần rerun code. |
| Chi phí | 1 metadata, 2/5 diễn giải | actual_timesteps trong 630 run_meta + 108 validation_meta cũ; steps trong 981 STATUS main/pilot/tune và 720 auxiliary STATUS | 67,26M cũ = main+tuning. So cùng phạm vi mới là 875,10M. Tổng 1.622,10M mới gồm thêm pilot+auxiliary. Không tính tỷ lệ từ hai tổng khác phạm vi. |
| External | 1, 2 | 924 raw CSV/462.000 hàng; 186 corpus file hash; `tables/workload_circuit_reuse.csv`; FINAL_LOCK hai bộ | 630 model frozen SHA khớp main, baseline frozen từ main/retuned external validation. Sau lọc Base dùng 36 mạch, W7 12, W16 20, W50 54. 500 workload là lấy mẫu có hoàn lại, không phải 500 mạch. |
| Auxiliary | 1, 2 | 1.484 CSV/742.000 hàng; AUX_LOCK comparisons/evaluations; `tables/auxiliary_comparisons.csv` | Đọc lại 195 chênh lệch ghép cặp; p/Holm khớp bảng đính chính. estimate_noise và speed_retraining so baseline cùng điều kiện, không trực tiếp đo lợi ích thêm nhiễu/retrain so chính agent sạch/frozen. |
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

### Bổ sung sau khi đối chiếu đủ raw auxiliary

Các so sánh estimate_noise/speed_retraining ban đầu chỉ so baseline. Tuy nhiên, stress đã có agent frozen trong cùng điều kiện, nên raw ĐỦ để tính thêm 12 đối chiếu train lại–frozen. Đã làm trong thư mục mới, có CI mô tả hậu kiểm, không thêm p/Holm vào họ cũ. Như vậy đây là thiếu bảng/phân tích, không thiếu evaluation. CI của 12 hàng này được tính mới; CI cho các phép kiểm đã khóa vẫn tái sử dụng kiểm toán trước sau kiểm hash.

Bộ Aer360 có 360 khóa cấu hình hợp lệ. Nếu chỉ loại topology Bell n=2 tương đương, còn330; bảng lịch sử360 vẫn giữ nguyên. Panel72 loại cùng loại trùng đó còn60. Panel36 có đủ36 khóa family/backend/width, không thiếu/lặp. Tất cả metric hiện có nằm trong[0,1], không điền metric trống. Raw72 khớp hash analysis_verified và script khớp protocol. Các file trong COMPLETE panel36 cũng được kiểm hash, ngoài việc đã đọc giá trị và thiết kế.

## Đính chính v2 và phạm vi đóng gói

- Lỗi được xác nhận trong v1: câu gamma dùng sai đối chứng1 thay vì0,90. Config/lock/raw-ID đã kiểm; số liệu không đổi. Cụm “các họ độc lập” được thay bằng “các họ kiểm định được hiệu chỉnh riêng theo phạm vi phân tích”. Không suy độc lập thống kê.
- Aer17/18 có đối chứng cố định: proxy-readout, proxy-gate-only và luôn Perth có cùng lựa chọn ở18/18 cặp. Không có bằng chứng vượt luôn Perth. Fidelity loss được bổ sung riêng theo18 cặp, không gộp panel360/72/36.
- Tail: dữ liệu đã có, DQN mean p99 cao hơn baseline ởBase/R0,5/T600 dù score cao hơn. Chưa có kiểm định riêng cho metric này.
- 12 đối chiếu hậu kiểm có provenance theo120 cặp seed, workload hash và nguồn driver. Khác origin driver nên không diễn giải thành ablation nhân quả một yếu tố. CI và mean trùngv1; bổ sung metadata, không tạo evaluation mới.
- Entry point hiện hành mới `scripts/export_current_tables.py` kiểm22/20/20/1, schema suy biến và Holm, kiểm 3.716raw SHA rồi xuất bảng sang thư mục mới. Builder báo cáo trước đính chính đòi cờ acknowledge-historical-statistics trước khi có thể tạo DOCX. Những CLI summarize đã khóa fingerprint giữ nguyên để tái lập lịch sử, được đánh dấu không dùng cho bảng hiện hành.
- Không sửa DOCX/PDF, raw, checkpoint hay lock. Không stage/commit/push. Bộ kiểm kêv1 và manifest của nó được giữ nguyên byte.

Đã kiểm lại SHA của 150 tệp model khác nhau phục vụ 120 cặp seed trong 12 đối chiếu (120 auxiliary retrained + 30 main frozen được tái sử dụng). Chỉ đọc byte/hash, không load hoặc inference. Xem metadata/PAIR_MODEL_HASH_CHECK.json và tables/model_file_hash_verification.csv.
