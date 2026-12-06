# Task Placement Policies: Heuristics versus Deep Reinforcement Learning

Bản phát hành 06/12/2026: [Word](../../docs/current/NT409_Project6_Report_20261206.docx), [PDF](../../docs/current/NT409_Project6_Report_20261206.pdf), [LaTeX](../../docs/latex/README.md), [demo offline](../../docs/current/demo/index.html).

[Manifest phát hành](../../docs/current/RELEASE_MANIFEST.json), [kết quả kiểm cuối](FINAL_CHECKS.json), [số liệu đối chiếu trực tiếp](NUMBERS_DIRECT_CHECK.json), [kiểm Firefox thật](browser_final/BROWSER_CHECK.json), [thử source clone](SOURCE_CLONE_CHECK.json).

Archive ngoài repo: `/home/xuandong/3_Quantum/Doan/quantum-results-backup/release_history_20261206T152239`. incoming/ giữ hai tệp Downloads, history/ giữ 8 báo cáo và các công cụ/manifest đã thay thế, before/ giữ tài liệu và demo trước sửa. Tổng 35 mục đã kiểm SHA trước khi bỏ bản trong repo. Đã thử khôi phục toàn bộ 35 mục bằng runner ở một thư mục tạm. [Chỉ mục nhỏ trong Git](../../docs/history/ARCHIVE_INDEX.md) có thể đọc trên clone không có raw/weights/MOVED_FILES.csv local. Không stage/commit/push.

70 test đạt. CLI xuất 10 CSV và kiểm 3.716 raw hash. Checker dữ liệu đối chiếu 54 số/9 nhãn main và 160 trường số mở rộng. Firefox thật với profile riêng đã thử chuyển 3 case/21 trace, chạy/dừng, nút trước/sau, range input và bảng mở rộng. Đã xem ảnh chụp giao diện, không tuyên bố duyệt mọi trang PDF. Word/PDF giữ đúng byte phát hành, chỉ xác minh bìa và tính toàn vẹn, chưa thực hiện kiểm toán độc lập toàn bộ nội dung báo cáo mới.

Clone test là clone sạch HEAD rồi overlay các file nguồn dự kiến bàn giao vì thay đổi chưa commit. Không stage/commit trong cả hai cây. Dùng môi trường nt409-v2 hiện có, không gọi là cài môi trường mới. Raw/weights không có trong source clone. ZIP evidence riêng vẫn ở results_summary trên máy gốc và backup, không nằm trong Git thông thường.

Ghi chú pipeline: renderer chỉ đọc replay/CSV đã lưu. Các script báo cáo và generator inference cũ được archive, không nằm trong luồng hiện hành. Source khoa học, raw, checkpoint và lock giữ nguyên. Không tự thay model/baseline bằng kết quả test. Bản sao hiện biết vẫn cùng máy, không tuyên bố backup ngoài máy.
