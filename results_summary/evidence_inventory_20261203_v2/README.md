# NT409 - gói bằng chứng biên tập, phiên bản v2

Gói này dành cho ChatGPT/nhóm biên tập báo cáo. Không phải gói tái lập toàn bộ training. Không chứa checkpoint, hàng triệu raw row, DOCX hoặc PDF. Không có thực nghiệm/evaluation/inference mới trong lượt đóng gói. Chỉ tính bảng từ raw đã lưu. DOCX/PDF hiện hành giữ nguyên byte.

## Đọc theo thứ tự

1. AUDIT_STATUS.md: phân loại bằng chứng, đính chính gamma, W7, phạm vi kiểm raw/metadata/inference đã có.
2. EXISTING_RESULTS.md: số liệu và các đoạn giải thích dùng khi biên tập, gồm Aer đối chứng cố định và tail latency.
3. REPORT_EDITING_BRIEF.md: đề cương 30–40 trang tham khảo, giữ font13, nguồn công thức và kết quả bất lợi/N/A. Chưa áp dụng vào Word.
4. PROPOSED_RUNS.md: không cần chạy mới để điền các bảng đang có; hai chẩn đoán nhỏ chỉ là tùy chọn.

## Nguồn hiện hành và lịch sử

- Kết quả chính hiện hành: **22 cao hơn / 20 thấp hơn / 20 chưa bác bỏ / 1 không kiểm định**. tables/comparisons_all.csv và metadata/current_tables/ là số đính chính. p_for_holm=1 chỉ là slot bảo thủ cho kiểm định suy biến, không phải p-value hợp lệ. CI chưa hiệu chỉnh, p_Holm hiệu chỉnh riêng theo phạm vi; không nói các họ độc lập thống kê.
- Nguồn repo hiện hành: results_summary/report_review_20261202/recomputed/. Entry point an toàn: scripts/export_current_tables.py, kiểm raw SHA và từ chối count/schema/Holm sai.
- Nguồn lịch sử: results_summary/rebuild_20261123_mqt_v3/ và DOCX trước chỉnh lý giữ số/quy ước cũ. Các summarize CLI lịch sử và pipeline rebuild_full.py vẫn phục vụ tái lập lịch sử. Không dùng chúng để thay bảng hiện hành. build_current_report.py yêu cầu cờ --acknowledge-historical-statistics để tránh dùng nhầm. Không chạy builder trong gói này để biên tập trực tiếp.
- Gamma auxiliary so 0,95/0,99 với 0,90, cả hai nhánh từ auxiliary, không so với main0,99. tables/gamma_contrast_provenance.csv có đủ60 cặp seed/raw-ID. Không thay số delta/CI/p vì lỗi v1 chỉ là diễn giải.
- Aer:360 cấu hình lịch sử;72 cấu hình bổ sung/60 sau loại Bell topology trùng;36 cấu hình MQT/18 cặp chọn backend.72 hàng trong aer36_selection_rules_long là18 cặp×4quy tắc, không phải panel72 lịch sử. Hai proxy và luôn Perth cùng17/18, không chứng minh proxy hơn luật cố định.
- Tail: mean p95/p99 theo từng episode rồi lấy trung bình; không phải quantile toàn bộ task. Không có metric-specific significance test trong bảng tail mới.
- 12 retrained–frozen là hậu kiểm mô tả, không thêm p/Holm/nhãn thắng vào main63 hoặc các họ cũ. Same evaluation env/HP/budget nhưng khác driver origin; xem caveat trong JSON.

## Bố cục và bảng ưu tiên

- tables/: toàn bộ bảng CSV cho báo cáo, không có per-task/per-workload raw hàng triệu dòng. Gồm matrix21×15, main/external/auxiliary, metrics/SD/tails, chi phí, ba panel Aer, gamma-ID và retraining provenance.
- metadata/prior_audit/: RAW_AUDIT.json, WIDTH7_BEHAVIOR.json, kiểm tensor630, reduced raw audit, arbiter và sửa Holm trước đó. Đây là bằng chứng kiểm trước; không nói đã replay630 model trong lượt này.
- metadata/protocols/: bản sao nguyên byte của protocol/lock/selection cần truy nguồn. AUX_LOCK khá dài do lặp cấu hình, không phải dữ liệu raw và nén ZIP tốt.
- metadata/RETRAINED_FROZEN_PROVENANCE.json:120 cặp model-seed, reward/HP/condition/driver/modelSHA. tables/retrained_frozen_workload_fingerprints.csv:12×500 fingerprint chung, áp dụng cho cả10 seed/hai nhánh đã kiểm.
- metadata/SOURCE_INPUTS.json: raw/JOB/source hash đọc bởi script bổ sung. metadata/SOURCE_PATHS.json: nguồn repo và SHA cho file sao chép, hoặc derivation/source_manifest cho bảng sinh mới. MANIFEST.json: SHA của toàn bộ nội dung gói.
- figures/: bảy hình validation learning curve đã có, không mới vẽ. CSV learning_curves_validation_mean_sd đi kèm.
- scripts/: script phân tích dữ liệu đã lưu, guard/export checker. metadata/source_reference/ là bản đọc tham khảo; một số audit lịch sử có output cố định, KHÔNG chạy chúng để tránh ghi vào lịch sử.

Các bảng then chốt: aer36_selection_summary/pairs/rules_long; priority_tails_comparison_long/wide; gamma_contrast_provenance; retrained_vs_frozen_existing_raw; retrained_frozen_seed_provenance; cost_same_scope. Bốn tài liệu Markdown tự đủ để hiểu kết luận, CSV dùng đối chiếu chi tiết.

## Kiểm checksum và tái tạo

Giải nén ZIP vào thư mục mới. Chạy từ gốc thư mục đã giải nén:

```bash
python scripts/verify_package.py .
```

Để tính lại các bảng bổ sung, cần repo NT409 đầy đủ artifact lịch sử ngoài gói và đúng dependency trong metadata/environment/. Thay đường dẫn repo nếu khác:

Chọn Python3.12 có numpy/pandas/scipy theo metadata/ANALYSIS_VERSION.json. Ví dụ trên máy nhóm:

```bash
NT409_REPO=/home/xuandong/3_Quantum/Doan/quantum-cloud-task-placement
NT409_PYTHON=/home/xuandong/miniforge3/envs/nt409-v2/bin/python
"$NT409_PYTHON" scripts/generate_additional_tables.py \
  --repo "$NT409_REPO" --base-tables tables \
  --out /tmp/nt409_evidence_v2_rebuilt
```

Output phải chưa tồn tại. Script chỉ đọc raw/config, không import simulator/agent/Aer. Script sao chép base tables và tính lại gamma/Aer selection/tails/retraining/cost; không tuyên bố tái tính toàn bộ CI lịch sử.12CI hậu kiểm được tính lại bootstrap5.000 cùng seed. Gói này không đủ để tái tính từ raw khi không có repo/artifact: cần results/rebuild_20261123_mqt_v3/, results/rebuild_20261123_mqt_aux_v3/ và các đường nguồn trong SOURCE_INPUTS. Checkpoint không cần để tính bảng từ raw. Muốn lặp riêng bước xác minh byte model, chạy scripts/check_saved_model_hashes.py với --repo, --provenance metadata/RETRAINED_FROZEN_PROVENANCE.json và một --out mới; bước này cần checkpoint ngoài gói nhưng không load/inference. Inference nằm ngoài phạm vi.

Trong repo, xuất bảng thống kê hiện hành sang thư mục mới bằng:

```bash
python scripts/export_current_tables.py --out /tmp/nt409_current_tables_v2
```

Lệnh này kiểm 3.716raw hash và schema/Holm/count rồi xuất bảng đính chính, không chạy bootstrap/inference. Cần raw để kiểm hash; chỉ giải nén ZIP không đồng nghĩa tái lập mô hình.

## Giới hạn

Chưa xác thực phần cứng CLOPS/19,95; không có thêm QPU; Expanded120 chỉ training, chưa evaluation. Bộ lịch sử từng được xem test, workload seed mới không biến thành test mù. Không thể suy p99global từ các per-episode percentile. Không tuyên bố có backup ngoài máy. ZIP là gói bằng chứng để biên tập, không thay việc nhóm đọc duyệt Word và kiểm render sau khi sửa.
