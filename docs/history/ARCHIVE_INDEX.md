# Lịch sử và khôi phục - Task Placement Policies: Heuristics versus Deep Reinforcement Learning

[REPORT_ARCHIVE.csv](REPORT_ARCHIVE.csv) là bảng nhỏ được đưa vào Git, ghi đường dẫn cũ, nơi lưu và SHA256 của 8 báo cáo bị thay thế cùng các builder/checker/manifest lịch sử. Bản lưu được kiểm hash trước khi bỏ tệp trong repo. Các tệp nguồn khoa học, raw/checkpoint và khóa không chuyển hoặc sửa.

Archive hiện tại: `/home/xuandong/3_Quantum/Doan/quantum-results-backup/release_history_20261206T152239`. incoming/ giữ đúng Word và ZIP Downloads. before/ giữ tài liệu/demo trước sửa. history/ giữ các báo cáo/công cụ theo nguyên đường dẫn tương đối. Không sửa manifest lịch sử để giả vờ nguồn mới đã tạo số liệu cũ.

```bash
python scripts/restore_archived_report.py --list
python scripts/restore_archived_report.py --destination /path/to/new/history_tree
```

CSV và hướng dẫn có trong clone source, nhưng archive thực tế là tài nguyên local cần sao lưu riêng nếu chuyển máy. Runner kiểm từng SHA256 và từ chối ghi đè đích. [RESTORE_PATHS.json](RESTORE_PATHS.json) ghi thêm quy tắc lấy backup trước dọn. MOVED_FILES.csv của lượt dọn trước không bắt buộc có trong clone.

[Bản phát hành hiện hành](../current/README.md). Các panel main/v3/v4b/Aer giữ nguyên phiên bản và họ thống kê. Nghiên cứu âm vẫn giữ. Lịch sử tháng11 trong raw không trở thành đối chứng head-to-head cho rebuild.

Các generator inference và overlay thống kê của demo ngày02/12 cũng đã archive. Luồng hiện hành chỉ dùng render_release_demo.py từ replay/CSV đã lưu. Để tái tạo lịch sử đầy đủ cần source/raw/môi trường tương ứng từ snapshot riêng, không chỉ 35 tệp của chỉ mục này. Demo trước sửa được giữ tại before/docs/current/demo trong archive.
