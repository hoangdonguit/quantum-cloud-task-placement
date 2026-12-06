# Gói bằng chứng tải cao v4b

Đọc RESULTS_REVIEW.md trước, dùng REPORT_INSERTS.md để biên tập báo cáo. Kết quả v3 và main lịch sử giữ riêng, không trộn họ Holm.

Nguồn gốc: results/extensions_20261205_highload_v4b. Bộ này đủ 60 model, 180 checkpoint tại các mốc và 86 tệp evaluation. checks/VERIFIED.json ghi phạm vi kiểm thực tế. FINAL_CHECKS.json ghi kiểm thống kê.

## Tái tạo

Dùng môi trường nt409-v2 và repo gốc. Chạy verify_saved.py --repo /path/repo --root /path/v4b --out /new/checks. build_review.py dùng đường dẫn output cố định và từ chối nếu recomputed đã tồn tại, nên đổi đích trong bản sao khi tái tạo. Sau build_review.py chạy finalize_package.py để tạo bản diễn giải và ZIP hiện hành. summary_engine_v3.py là bản tham chiếu của engine tính bảng được dùng; không chạy trực tiếp như runner campaign.

highload_500k.py và manage.py là bản sao tham chiếu; để vận hành cần dùng bản tại scripts/extension_v4 trong repo. RUN_COMMANDS.sh là danh mục lệnh, không chạy cả file liên hoàn.

## Phụ thuộc ngoài ZIP

ZIP không chứa checkpoint weights, bank NPZ hoặc toàn bộ raw. Tái tính từ raw cần thư mục campaign gốc, corpus parent, calibration và code được chỉ bởi metadata/PROTOCOL_LOCK.json. checks/raw_checks.csv và checkpoint_checks.csv lưu đường dẫn/hash. Đây là gói hỗ trợ biên tập và truy vết, không phải backup đầy đủ độc lập. Không tuyên bố có backup ngoài máy.

CSV giữ độ chính xác gốc. Bảng Markdown chỉ làm tròn để đọc. Chưa chỉnh DOCX/PDF, không có thực nghiệm mới trong lượt kiểm toán.
