# Bàn giao - Task Placement Policies: Heuristics versus Deep Reinforcement Learning

Bản phát hành: [Word](NT409_Project6_Report_20261206.docx), [PDF](NT409_Project6_Report_20261206.pdf), [LaTeX và hình](../latex/README.md), [manifest](RELEASE_MANIFEST.json). [Demo](demo/index.html), [hướng dẫn demo](DEMO_GUIDE.md), [nguồn số](../../results_summary/handoff_cleanup_20261205/SOURCE_MAP.md).

## Khôi phục và lịch sử

Báo cáo bị thay thế cùng builder/checker/manifest tương ứng được lưu tại `/home/xuandong/3_Quantum/Doan/quantum-results-backup/release_history_20261206T152239`. Xem [ARCHIVE_INDEX.md](../history/ARCHIVE_INDEX.md) và [REPORT_ARCHIVE.csv](../history/REPORT_ARCHIVE.csv), cả hai nằm trong Git. CSV ghi từng đường dẫn cũ, archive và SHA256. Đây là dữ liệu cùng máy, không phải backup ngoài máy.

Full snapshot trước dọn vẫn giữ tại `/home/xuandong/3_Quantum/Doan/quantum-results-backup/handoff_full_20261205T233641`. Snapshot và post_cleanup_v1 ở đó đại diện trạng thái TRƯỚC phát hành ngày06/12, không dùng checksum của chúng cho bản mới. Snapshot cũ và raw/checkpoint không bị ghi đè.

MOVED_FILES.csv lớn của lượt dọn trước là file local, không nằm trong clone source. Luồng hiện hành không yêu cầu nó để tìm báo cáo cũ. [RESTORE_PATHS.json](../history/RESTORE_PATHS.json) ghi quy tắc prefix cho backup cũ và vị trí full map nếu cần lấy lịch sử. Không dẫn link clone tới CSV local bị thiếu.

Khôi phục một báo cáo hoặc cả bộ lịch sử vào thư mục mới, không overlay repo live:

```bash
python scripts/restore_archived_report.py --list
python scripts/restore_archived_report.py --destination /path/to/new/history_tree
```

Khôi phục bộ lịch sử là bước lấy lại source trước khi chạy builder cũ. Source khoa học v3 đã khóa còn nhắc tên báo cáo tại thời điểm chuẩn bị, được giữ nguyên để không đổi fingerprint. Các đường dẫn đó thuộc quy trình lịch sử và có bản đồ archive, không phải phụ thuộc của demo hoặc checker phát hành hiện hành.

## Kiểm tra bàn giao

```bash
conda activate nt409-v2
node scripts/check_current_demo.cjs
python scripts/check_release_numbers.py
python scripts/check_handoff_paths.py
python scripts/export_current_tables.py --out /path/to/new/tables
```

Clone source không có raw/weights/evidence ZIP ignored. Dùng python scripts/check_handoff_paths.py --source-only để kiểm các liên kết phục vụ source clone. Muốn đối chiếu đầy đủ CSV và hash raw cần artifact ở đường dẫn gốc hoặc khôi phục snapshot. Không coi kiểm hash là replay inference, không coi thử clone là cài mới môi trường.

Cài môi trường theo [README gốc](../../README.md). Danh sách thay đổi tích lũy: [COMMIT_FILES.txt](../COMMIT_FILES.txt). Vùng staged và .vscode của người dùng giữ nguyên. Không stage/commit/push tự động. Chưa chạy thực nghiệm mới hoặc sửa raw/checkpoint/protocol.
