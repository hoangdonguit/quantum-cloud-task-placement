# Kiểm toán hậu campaign v3 - nguồn hiện hành

- RESULTS_REVIEW.md: kết luận hoàn tất, thời gian thực, kết quả và giới hạn.
- REPORT_INSERTS.md: nội dung gợi ý cho lượt biên tập sau, chưa sửa Word/PDF.
- independent_checks_verified/VERIFIED.json: checker độc lập đọc đủ540snapshot mới +120checkpoint cũ, grid/raw/repeat/fingerprint/validation.
- recomputed/RESULTS_CHECK.json và recomputed/summary/: thống kê đã sửa lỗi checker. Đây là nguồn hiện hành.
- REPAIR_RECORD.json: lỗi shadowbiếnexpected. summarize_original_frozen.py chỉ để tham khảo, KHÔNG chạy. Source khoa học lịch sử giữ nguyên.
- operations_before/: shell trước cập nhật hiển thị. ROOTcampaign/AUDIT_POINTER.json liên kết kết quả này bằngSHA.

Không có train, inference, replay hoặcAer mới trong lượt kiểm toán. Không commit/push, không chỉnh DOCX/PDF. Tệp lỗi ban đầu của công cụ audit cũng được giữ như log kỹ thuật, không là kết quả khoa học.

Để tái tạo, cần repo/raw/checkpoint gốc ngoài gói. DùngPythonnt409-v2, chạy verify_artifacts.py --repo ... --root ... --out /new/checks hoặc audit_summary_v2.py --root ... --out /new/summary. Outputphải là thưmục mới. Bộ lịch sửpartial_pending ởresults được giữ để truy vết; status.sh nhậnpointerv2, không lặp training.
