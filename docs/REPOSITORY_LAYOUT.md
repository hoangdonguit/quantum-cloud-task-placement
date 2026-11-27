> Rebuild hiện hành (23/11): MQT/CSV canonical + state compact58 + replay50k; chạy terminal theo [REBUILD_HANDOFF](REBUILD_HANDOFF.md). Primary vẫn hồi cứu; external MQT mới báo riêng. Chưa có kết quả full mới; demo/báo cáo hiện có thuộc bộ lịch sử.

# Bố cục repo

- `src/`, `algorithms/`, `experiments/`, `tools/`, `configs/`: code/config đã tạo kết quả; giữ nguyên fingerprint lịch sử.
- `data/`: hai CSV canonical, calibration snapshot và README nguồn/hash. Cache parser bị bỏ khỏi bàn giao; tự sinh lại từ đúng CSV khi load, không làm thay dữ liệu/split.
- `scripts/`: demo saved model, validator, dựng bảng, checker, package/restore và công cụ nghiên cứu đã chạy. Không chạy launcher train/full để kiểm cây repo.
- `docs/release_20261118/NT409_Project6.docx`: **DOCX duy nhất**, đường dẫn giữ nguyên.
- `docs/DEMO_GUIDE.md`, `docs/demo/`, `docs/demo_viewer.html`: một luồng demo chính, cached payload/HTML và template.
- `docs/HANDOFF.md`, `docs/COMMIT_FILES.txt`: khôi phục/đóng gói/Git do nhóm thực hiện.
- `docs/STUDY_PROTOCOL.md`, `docs/MODEL_PROVENANCE.md`: protocol và nguồn gốc còn cần để kiểm chứng báo cáo.
- `docs/reference/report_reference.json`: reference độc lập trích từ DOCX nguồn lịch sử,17hashOMML/22bảng; không cần giữ DOCX nguồn trong repo.
- `docs/system.dot`, `docs/system.svg`: nguồn chỉnh sửa và sơ đồ tổng quan dùng trong README. BảnPNG xuất dư đã archive.
- `results/`: raw/checkpoint/config/protocol/log, ngoài Git; không dọn theo tên smoke/retry/final.
- `results_summary/`: bảng/hình/manifest và bằng chứng tổng hợp. Hồ sơ lịch sử không được sửa để giả vờ cấu trúc mới đã có lúc chạy.

Danh mục dọn duy nhất: `results_summary/cleanup_20261119/CLEANUP_CATALOG.json`. Hồ sơ docs cũ nằm trong archive ngoài repo đã kiểm hash, cùng vị trí backup của dự án; xem HANDOFF.md. Các đường dẫn cũ trong manifest/provenance lịch sử được tra theo catalog. Mở demo không cần archive; restore/test/validator dùng reference tối thiểu trong repo.

Đợt rebuild: `rebuild/` chứa môi trường/trainer/gates mới, không ghi đè core lịch sử; `backup/<timestamp>/` là snapshot đã kiểm hash và bị Git ignore; `results/rebuild_20261123_v2/` giữ corpus/phase manifest/raw/checkpoint mới. `docs/REBUILD_HANDOFF.md` là entry point chạy terminal. Artifact cũ vẫn là mốc, không dùng model cũ với observation mới.
