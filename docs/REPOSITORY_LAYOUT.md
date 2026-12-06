# Task Placement Policies: Heuristics versus Deep Reinforcement Learning - cấu trúc repository

Điểm bắt đầu: [README gốc](../README.md). Hướng dẫn vận hành hiện hành: [current/HANDOFF.md](current/HANDOFF.md).

| Thư mục | Vai trò và lý do giữ |
|---|---|
| docs/current | Một cặp Word/PDF phát hành ngày06/12, demo và hướng dẫn. Các bản cũ cùng builder đã archive ngoài repo |
| docs/latex | Nguồn LaTeX và hình, chỉ một PDF phát hành ở docs/current |
| docs/assets | Nguồn DOT và SVG sơ đồ phục vụ README, cập nhật nhãn Aer v3, không ghi đè sơ đồ lịch sử |
| docs/history, docs/release_20261118, docs/demo | Bản đồ archive và demo lịch sử. Báo cáo/công cụ cũ lấy lại theo REPORT_ARCHIVE.csv |
| docs/reference | Reference độc lập của báo cáo lịch sử |
| src, algorithms, experiments | Simulator/DRL/heuristic nền đã tạo kết quả lịch sử |
| rebuild | Môi trường compact58 và pipeline khóa split/model/baseline |
| extensions | Kernel sự kiện, Gym và cooperative learner |
| scripts, configs, tests | CLI, protocol, runner và test. Source nằm trong fingerprint giữ nguyên |
| data | Dữ liệu canonical, calibration và thông tin nguồn. Không xóa/gộp hoặc sinh lại trong lượt dọn |
| results | Raw/checkpoint/protocol/log, không di chuyển để tránh phá nguồn đã khóa |
| results_summary | Bảng và các bản kiểm toán theo phiên bản. Nguồn hiện hành được liệt kê trong SOURCE_MAP |

Backup lồng trước dọn đã chuyển ra recovery ngoài repo. Các đường dẫn backup/ trong manifest lịch sử được ánh xạ bởi MOVED_FILES.csv, không sửa metadata cũ. Python cache có thể tái tạo được đã bỏ khỏi cây. Smoke/pilot, failed log, script một lần và các bảng cũ có vai trò chưa rõ hoặc còn nằm trong source seal được giữ, không xóa theo tên.

[Danh mục dọn thống nhất](../results_summary/cleanup_20261119/CLEANUP_CATALOG.json). [Bản đồ nguồn bàn giao](../results_summary/handoff_cleanup_20261205/SOURCE_MAP.md). [Danh sách commit để nhóm tự review](COMMIT_FILES.txt).
