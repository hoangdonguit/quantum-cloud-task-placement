# Bàn giao phát hành - Task Placement Policies: Heuristics versus Deep Reinforcement Learning

## Bản phát hành hiện hành

- [Word](../../docs/current/NT409_Project6_Report_20261206.docx), SHA256 `80648ecf3ddd758d65bcf5bec823975ee490ed6c6bab562c4137fa1517baef68`.
- [PDF](../../docs/current/NT409_Project6_Report_20261206.pdf), SHA256 `a6fb92e8f2b89acaece44be79d94514631c19ef37666648622d9a2eb0506585a`.
- [LaTeX và hình](../../docs/latex/README.md).
- [Demo offline](../../docs/current/demo/index.html).
- [Manifest](../../docs/current/RELEASE_MANIFEST.json).

Hai tệp nguồn đúng tên được nhận từ Downloads. ZIP CRC đạt, bìa Word/PDF đúng tên tiếng Anh. Word/PDF không chỉnh hoặc xuất lại. LaTeX giữ nguyên compilation source và hình từ ZIP. Chỉ README nguồn được chỉnh tên và đường dẫn để repo giữ một PDF phát hành.

## Lịch sử đã chuyển

Đã kiểm bản sao và chuyển 8 báo cáo cùng 27 công cụ/manifest lịch sử, tổng 35 mục. [CSV đầy đủ](../../docs/history/REPORT_ARCHIVE.csv) có đường dẫn cũ, nơi lưu, dung lượng và SHA256. Các DOCX/PDF ngày 02/12, bản hoan_thien_v2, bản nguồn tháng 11 và bản submitted PDF cũ không còn trong cây repo. PDF đề môn học vẫn giữ vì không phải báo cáo bị thay thế.

Archive: `/home/xuandong/3_Quantum/Doan/quantum-results-backup/release_history_20261206T152239`. incoming/ giữ Word và ZIP mới, before/ giữ tài liệu/demo trước sửa, history/ giữ các mục theo đường dẫn gốc. Đã thử runner khôi phục toàn bộ 35 mục trong thư mục tạm, cả từ repo và clone source. Không dùng MOVED_FILES.csv local lớn để tìm báo cáo, chỉ mục nhỏ được đưa vào Git. Source khoa học đã khóa còn tham chiếu báo cáo lịch sử thì giữ nguyên và ánh xạ qua archive, không giả mạo provenance.

## Demo và dữ liệu

Replay Base/R0,5/OL giữ nguyên byte từ bản đã xác minh, seed 2000/workload 90000, không tạo trace mới. Bảng main dùng 10 training seed × 500 workload, tổng 22/20/20/1 và 20/22 thắng đạt delta 0,005. Điểm workload riêng tách khỏi kết quả tổng. Mở rộng có 16 đối chiếu sự kiện, ngân sách từng cohort và ví dụ chất lượng/thời gian R1/T600. OL bộ chính được phân biệt với R1/T600. Aer dùng Perth cho state fidelity, Nairobi cho classical output dưới nhãn hậu kiểm và CI chênh regret theo cụm.

## Kết quả kiểm

- 70 test hiện có đạt, 25,536 giây. Có fixture train ngắn, không chạy cohort khoa học mới.
- 54 giá trị và 9 nhãn main, 160 trường số mở rộng được so trực tiếp với CSV. Dữ liệu nhúng HTML khớp replay và extensions JSON.
- Firefox thật, có cửa sổ, profile riêng: 3 kịch bản/21 trace, chuyển policy, chạy/dừng, trước/sau, range input và bảng mở rộng đạt. Đã xem ảnh chụp giao diện, không tuyên bố duyệt mọi trang PDF.
- CLI xuất 10 CSV và kiểm 3.716 raw hash đạt. Source/protocol v3/v4b và 6 file canonical không đổi.
- Kiểm liên kết hiện hành đạt. Clone HEAD sạch rồi overlay các file dự kiến commit (vì thay đổi chưa commit), không có raw/weights/MOVED_FILES.csv lớn. Link source, demo, renderer offline, số liệu và khôi phục archive từ clone đều đạt bằng môi trường nt409-v2 hiện có. Đây không phải cài môi trường mới.
- git diff --check đạt. Staged patch giữ nguyên, không sửa .vscode, không stage/commit/push.

## Khôi phục và Git

[Hướng dẫn hiện hành](../../docs/current/HANDOFF.md), [chỉ mục archive](../../docs/history/ARCHIVE_INDEX.md), [danh sách file review](../../docs/COMMIT_FILES.txt). Tracked deletion của báo cáo/công cụ cũ được liệt kê. Không dùng git add .

Các bản sao vẫn cùng máy. Raw/weights và ZIP evidence cần chuyển riêng nếu bàn giao sang máy khác. Không tuyên bố source Git tự đủ để train/tái lập mọi kết quả hoặc có backup ngoài máy.
