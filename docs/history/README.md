# Task Placement Policies: Heuristics versus Deep Reinforcement Learning - lịch sử nghiên cứu

[Khôi phục báo cáo và builder cũ](ARCHIVE_INDEX.md). [Bản phát hành](../current/README.md).


| Phiên bản | Đường dẫn giữ nguyên | Vai trò |
|---|---|---|
| Tháng 11 | results/official, docs/release_20261118, docs/demo | Kết quả và bản nguồn lịch sử, phục vụ validator và so giao thức |
| Rebuild chính | results/rebuild_20261123_mqt_v3 | Compact58, 21 case, 10 seed, 500 workload |
| Đính chính | results_summary/report_review_20261202/recomputed | Main22/20/20/1, xử lý kiểm định suy biến |
| Evidence v2 | results_summary/evidence_inventory_20261203_v2 | Bảng và brief biên tập từ raw đã kiểm |
| Mở rộng rút gọn | results/extensions_20261201_reduced_study_v1 | 5 seed, 49.152 bước, một case |
| Expanded120 | results/extensions_20261202_expanded_v2 | 120 model ngân sách ngắn, đã evaluation trong v3 |
| V3 dài | results/extensions_20261204_v3 | 180 model đến1M, ba case, Aer636 và diagnostic |
| V4b | results/extensions_20261205_highload_v4b | 60 model500k, tải1task/s và600task |
| Kiểm tra cuối | results_summary/final_analysis_check_20261205_v1 | Phân tích actor/optimizer, Aer hai target và phạm vi thống kê |

Báo cáo PDF hiện hành và luồng demo chính: [current/README.md](../current/README.md). Giữ raw/checkpoint, source snapshot, protocol/lock và log thất bại khi còn có giá trị truy vết. Không suy cải thiện riêng từ một yếu tố khi protocol thay nhiều yếu tố.

Các snapshot trước đây nằm trong backup/ đã chuyển ra recovery ngoài repo sau khi sao lưu và thử restore toàn bộ. Tra đường dẫn cũ/mới tại [bản đồ khôi phục](ARCHIVE_INDEX.md). Manifest lịch sử giữ nguyên đường dẫn gốc, không sửa provenance. [Hướng dẫn khôi phục](../current/HANDOFF.md).
