> Biên bản dọn ngày05/12. Phát hành mới ngày06/12: [Word/PDF và hướng dẫn](../../docs/current/README.md). Các mô tả Word đang chỉnh bên dưới thuộc lịch sử.

# Biên bản sao lưu và dọn bàn giao NT409

## Trạng thái và bản sao

Repo: /home/xuandong/3_Quantum/Doan/quantum-cloud-task-placement. Nhánh main, HEAD 27f5a0477e3ced813841be4f3dc58b265fef1527. Thay đổi tích lũy và vùng staged được giữ nguyên. Không có campaign đang ghi kết quả khi bắt đầu. Không tìm thấy symlink, submodule, LFS pointer tracked hoặc Git alternates. Máy không cài Git LFS, nhưng không phát hiện cấu hình/pointer phụ thuộc nó.

Bản sao riêng tư ngoài repo: `/home/xuandong/3_Quantum/Doan/quantum-results-backup/handoff_full_20261205T233641`. Snapshot chứa mọi tệp, kể cả .git, ignored/untracked, raw, weights và backup cũ. Tổng 265,434 tệp, 25,829,690,069 byte. Đã so toàn bộ SHA256 snapshot, copy restore_test vào chỗ trống và đối chiếu từng tệp, git fsck đạt. Thư mục gốc backup có mode 0700, diff/status không được in nội dung nhạy cảm. Không có backup ngoài máy được xác nhận. [Cách khôi phục](../../docs/current/HANDOFF.md).

## Đã thực hiện

- Chuyển snapshot lồng trong backup/ ra recovery/backup ngoài repo sau khi xác minh bản sao đầy đủ. Mỗi tệp có đường dẫn cũ/mới và SHA256 trong [chỉ mục khôi phục trong Git](../../docs/history/ARCHIVE_INDEX.md).
- Loại Python bytecode cache có thể tái tạo. Không xóa raw, checkpoint, dữ liệu calibration/corpus/split, failed log hoặc protocol/lock.
- Lưu toàn văn hướng dẫn cũ ngoài repo, gộp luồng bàn giao vào docs/current/HANDOFF.md và hướng dẫn sử dụng vào README. Bỏ REVIEW_NOTES.md đã hết vai trò tại docs/current, có bản lưu kiểm hash. Các bản báo cáo vẫn giữ vì builder/manifest sử dụng.
- Chuẩn hóa README tiếng Việt, tên môn/đề tài/giảng viên/thành viên, kết quả và các giới hạn. Đặt sơ đồ phục vụ README tại docs/assets, giữ sơ đồ cũ để truy vết. Nội dung sơ đồ mới sửa nhãn Aer 3 backend, không sửa mô hình để khớp hình cũ.
- Chỉ định Word v2 đang chỉnh là bản hiện hành. Chưa tìm thấy gói LaTeX mới. PDF ngày 02/12 là bản lịch sử, không chứng nhận bản Word đang chỉnh.
- Cập nhật bản đồ nguồn, trạng thái Expanded120, v3/v4b và Aer hai target. Giữ nguồn số main 22/20/20/1, 20/22 phép thắng đạt delta 0,005, 68 ứng viên main và 16 ứng viên mở rộng.

## Dung lượng và mục giữ lại

Tổng byte chuyển khỏi cây hoặc bỏ cache: 3,051,381,613, khoảng 2.842 GiB. Số record: {'archive': 41493, 'remove_cache': 107, 'merge': 4}. Số tệp trước/sau và thống kê riêng docs/data ở [TREE_STATS.json](TREE_STATS.json). Stats after là phép đo tại thời điểm tạo biên bản, trước một số metadata kiểm tra cuối.

Đã rà mọi thư mục gốc results, giữ các mục còn nguồn duy nhất/lock/probe. [RETAINED_RESULTS.csv](RETAINED_RESULTS.csv) ghi lý do. Các ZIP evidence v2/v3/v4b không trùng SHA256, CRC đều đạt. Giữ mọi phiên bản khác phạm vi, không gộp chỉ vì tên giống. Không xóa script nằm trong fingerprint. Các Markdown phân tích theo phiên được giữ vì có nguồn và manifest tự ràng buộc, không viết lại lịch sử.

## Kiểm tra sau dọn

- 70 test hiện có đạt trong 40,397 giây. Đây gồm fixture train ngắn trong test, không phải train/evaluation/Aer khoa học mới. Log: tests.log.
- Checker DOM demo đạt 3 case/21 trace, template/payload khớp. Chưa kiểm hình thức trình duyệt.
- CLI xuất bảng đạt 10 CSV, kiểm 3.716 raw hash, main 22/20/20/1. Không model inference hoặc bootstrap mới.
- Import lxml 6.1.3/python-docx 1.2.0 đạt bằng nt409-v2. Không cài/nâng dependency, không sửa netmiko/rich.
- Hash 17 file dữ liệu/Word/PDF/demo/.vscode giữ nguyên. Xem PRESERVED_INPUTS.json. Vùng staged không đổi.
- Kiểm liên kết và git diff --check được ghi riêng sau khi tạo biên bản. Chỉ kiểm Markdown hiện hành và SOURCE_MAP, không tuyên bố kiểm link trong DOCX hoặc mọi tài liệu lịch sử.

## Việc nhóm còn làm

Biên tập Word thủ công từ các bằng chứng mới, cập nhật trường và tự render/rà PDF khi được yêu cầu. Chưa tìm thấy gói LaTeX mới trong repo. Tạo bản lưu ngoài máy nếu cần bảo vệ trước rủi ro mất máy/ổ đĩa. Clone Git không đủ raw/weights, cần snapshot riêng.

Danh sách file review: [COMMIT_FILES.txt](../../docs/COMMIT_FILES.txt), có mọi thay đổi tích lũy phù hợp Git, gồm tracked deletion nếu có. OUTSIDE_GIT.json giải thích các mục lớn/riêng tư không đưa vào danh sách. Không tự stage/commit/push. Người dùng có thể tự chạy sau khi review:

```bash
git diff --check
git add --pathspec-from-file=docs/COMMIT_FILES.txt
git diff --cached --check
git diff --cached --stat
git commit -m "Finalize NT409 evidence and handoff documentation"
git push origin main
```

Giữ ngoại lệ whitespace theo đúng đường dẫn upstream/log đã khóa trong .gitattributes. Không tắt kiểm toàn repo. Không cần train hoặc evaluation thêm để hoàn thành lượt dọn này.

## Kết quả kiểm cuối

70 test đạt. CLI xuất 10 CSV và kiểm 3.716 raw hash. Demo DOM đạt 3 case/21 trace. Checker liên kết đạt 88 đường dẫn, không có liên kết thiếu trong phạm vi kiểm. Source khoa học và protocol v3/v4b không đổi. git diff --check đạt. Chưa nghiệm thu hình thức trình duyệt hoặc PDF.

## Khôi phục sau dọn

Snapshot cộng overlay version riêng đã được khôi phục vào chỗ trống và kiểm toàn bộ SHA256/path set. Smoke demo, đường dẫn và xuất bảng đều đạt trên bản khôi phục. Xem [POST_CLEAN_RESTORE.json](POST_CLEAN_RESTORE.json) và [lệnh khôi phục](../../docs/current/HANDOFF.md). Không cài mới môi trường, không train hoặc inference mới.
