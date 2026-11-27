# Bàn giao và khôi phục NT409

Báo cáo duy nhất: [NT409_Project6.docx](release_20261118/NT409_Project6.docx).
Bản DOCX đã được nhóm đổi tên và chỉnh sửa sau snapshot bàn giao lịch sử. Checksum của snapshot không đại diện cho file hiện hành; xem `REPORT_MANIFEST.json` cạnh báo cáo.
Cấu trúc hiện kiểm được: 22 bảng và 17 công thức Equation native. Chưa cập nhật mục lục hoặc xuất PDF trong lượt chỉnh văn phong này. PDF vẫn chưa nghiệm thu; nhóm cần cập nhật trường bằng Word và rà bản xuất riêng trước khi nộp.

## Luồng sử dụng

- [Demo](DEMO_GUIDE.md): mở `docs/demo/demo.html`; template/payload cùng thư mục docs. Không cần model hoặc server để xem replay.
- [Protocol và bằng chứng](STUDY_PROTOCOL.md): nguồn dữ liệu, seed, metric và phạm vi các nghiên cứu được báo cáo.
- [Nguồn mô hình](MODEL_PROVENANCE.md): phân biệt nguồn code, giả định nhóm và nguồn đo vật lý chưa xác minh.
- [Bố cục repo](REPOSITORY_LAYOUT.md); [danh sách commit](COMMIT_FILES.txt).

```bash
conda activate nt409-v2
python -m unittest discover -s tests -v
python scripts/check_delivery.py --models
python scripts/validate_release_artifacts.py
python scripts/validate_report_numbers.py
node scripts/check_demo_viewer.cjs
python scripts/build_speed_table.py --output /tmp/nt409_speed_table.csv
```

Python3.12 và dependency trong requirements.txt/requirements-report.txt phải có riêng. Distribution `python-docx` cung cấp import `docx`; không cài package `docx`. Lượt trước đã kiểm import lxml 6.1.3/python-docx 1.2.0 trong nt409-v2. Cảnh báo pip check của netmiko/rich thuộc môi trường dùng chung, không phải dependency khai báo của NT409. Không cần sửa chúng để chạy các kiểm tra trên.

## Snapshot sau dọn

Vị trí trên máy nhóm:
`/home/xuandong/3_Quantum/Doan/quantum-results-backup/release_20261119_docs_data_v1`

Đây là bản lưu cùng máy; chưa có bằng chứng backup ngoài máy. Source/evidence gốc giữ nguyên bytes; overlay tích lũy và tombstone bỏ đường dẫn lịch sử đã archive. `RELEASE_MANIFEST.json` ghi thứ tự/hash ba archive và hash mọi file cuối. Snapshot cũ acceptance/release/cleanup_v1 không bị ghi đè.

```bash
cd /home/xuandong/3_Quantum/Doan/quantum-results-backup/release_20261119_docs_data_v1
sha256sum -c SHA256SUMS
NT409_RESTORE="$HOME/nt409-restored" # chọn đường dẫn mới, chưa tồn tại
python3 restore_release.py "$PWD" "$NT409_RESTORE"
cd "$NT409_RESTORE"
# Tùy chọn cài venv mới; cần Python3.12 + mạng/package index hoặc wheel cache:
NT409_PYTHON=python3.12 NT409_ENV="$NT409_RESTORE/.venv" bash scripts/create_release_env.sh
"$NT409_RESTORE/.venv/bin/python" -m unittest discover -s tests -v
"$NT409_RESTORE/.venv/bin/python" scripts/check_delivery.py --models
"$NT409_RESTORE/.venv/bin/python" scripts/validate_report_numbers.py
"$NT409_RESTORE/.venv/bin/python" scripts/build_speed_table.py --output "$NT409_RESTORE/speed_table.csv"
# Chỉ cần khi muốn tạo inference demo mới; không train:
"$NT409_RESTORE/.venv/bin/python" scripts/demo_saved_models.py --cases rate_r0.5 tasks_t600 --out results/local_demo
```

Runner từ chối thư mục đích không rỗng, chặn traversal/link trong tar và kiểm toàn bộ file cuối. Hash630 checkpoint không có nghĩa đã inference lại630model. Bằng chứng venv mới/inference đại diện lịch sử vẫn ở results_summary/release_20261118; venv tạm lịch sử đã mất, không phải dependency ngoài gói cần tìm lại. Kiểm restore mới ghi riêng tại `RESTORE_VERIFICATION.json` trong snapshot. Gói không chứa Python/conda env/wheelhouse, Word hoặc font có bản quyền.

## Lấy lại tài liệu lịch sử

Danh mục duy nhất: `results_summary/cleanup_20261119/CLEANUP_CATALOG.json`.
Archive docs đầy đủ (kể cả working riêng của nhóm trước dọn):
`/home/xuandong/3_Quantum/Doan/quantum-results-backup/cleanup_20261119/docs_data_history_20261119.tar.gz`.
Từng file đã đối chiếu SHA256 trước khi xóa bản trong repo. Bản DOCX gốc được ghi đúng là nguồn gốc; bản PDF đã nộp là chứng cứ riêng trong `results/finalization_documents_20261118/submitted_report.pdf` và evidence archive. Không suy DOCX gốc chính là toàn bộ nội dung PDF đã nộp.

Ví dụ lấy lại nguồn kiểm chứng vào thư mục mới:

```bash
NT409_HISTORY="$HOME/nt409-history-review"
mkdir -p "$NT409_HISTORY"
tar -xzf /home/xuandong/3_Quantum/Doan/quantum-results-backup/cleanup_20261119/docs_data_history_20261119.tar.gz \
  -C "$NT409_HISTORY" docs/release_20261118/NT409_Project6_phat_hanh_source.docx
```

Reference runtime tối thiểu là `docs/reference/report_reference.json`: hash canonical của17OMML và nội dung22 bảng trích từ **DOCX nguồn lịch sử**, không trích từ bản hiện hành. Source hash và archive được ghi trong reference. Validator đối chiếu với reference này; validator980 số đối chiếu CSV độc lập. Vì vậy việc bỏ DOCX nguồn khỏi repo không biến phép kiểm thành tự so với chính nó.

## Git do nhóm thực hiện

```bash
git status --short
git diff --check
mapfile -t NT409_FILES < docs/COMMIT_FILES.txt
git add -- "${NT409_FILES[@]}"
git diff --cached --stat
git diff --cached --name-only
# Sau khi nhóm duyệt staged:
git commit -m "Finalize NT409 documentation data layout and verified handoff"
git push origin main
```

Danh sách bao gồm thay đổi tích lũy và tracked deletion, loại .vscode, raw/weights/cache/archive. Không chạy helper commit cũ. Chưa có stage/commit/push do agent thực hiện.
