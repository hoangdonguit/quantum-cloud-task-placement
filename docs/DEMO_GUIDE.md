> Rebuild hiện hành (23/11): MQT/CSV canonical + state compact58 + replay50k; chạy terminal theo [REBUILD_HANDOFF](REBUILD_HANDOFF.md). Primary vẫn hồi cứu; external MQT mới báo riêng. Chưa có kết quả full mới; demo/báo cáo hiện có thuộc bộ lịch sử.

> Demo này dùng bộ lịch sử trong results/official/ (55chiều,200workload). Đợt rebuild dùng observation/corpus mới và chưa có final score; không đổi replay hay thay số liệu demo bằng pilot. Theo dõi [REBUILD_HANDOFF.md](REBUILD_HANDOFF.md).

> Luồng hiện hành: mở `docs/demo/demo.html` (self-contained, không cần server). Template là `docs/demo_viewer.html`; payload là `docs/demo/replay.json`. Bảng toàn workload đã tính sẵn, không chạy theo thanh trượt. PPO là MaskablePPO. Các lệnh bên dưới tạo inference mới chỉ khi cần, không bắt buộc để xem demo.

# Demo từ checkpoint đã lưu — bản bàn giao18/11/2026

Hướng dẫn bàn giao: [HANDOFF.md](HANDOFF.md). Không cần train lại hoặc chạy launcher official để demo.

```bash
cd /home/xuandong/3_Quantum/Doan/quantum-cloud-task-placement
conda activate nt409-v2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/demo_saved_models.py
```

Mở file được in sau `OPEN:` bằng trình duyệt. Nếu chỉ cần dự phòng, mở `docs/demo/demo.html`: đây là replay tự chứa dữ liệu, không cần Internet/server/model trong browser. Script Python mới thực hiện inference CPU từ model. Root output mới theo timestamp, từ chối output đã tồn tại. Nếu gián đoạn: giữ thư mục/log để rà, chạy root mới; không có resume.

Preset giữ cố định training seed0/workload30000, base→rate_r0.5→tasks_t600, không lựa seed để ép một chiến thắng. Mọi policy dùng cùng task/arrival nhưng queue riêng; action/metric model được đối chiếu CSV workload chính. Fingerprint run/config và SHA checkpoint/tables được kiểm/lưu.

Demo giải thích cả thắng và thua:

1. **Base:** score DQN và SelectedBaseline gần nhau nhưng T/f_rel khác nhau; minh họa reward đánh đổi, không gọi là tương đương.
2. **rate_r0.5:** bảng đầu trang hiển thị mean10 seed×200 workload và Holm63 từ `comparison.csv`: DQN/DDQN3 thắng SelectedBaseline. Trình bày đây là lợi thế cục bộ; không phải mọi metric đều tốt hơn.
3. **tasks_t600:** bảng đầu trang cho thấy DQN/DDQN3 thua baseline sau Holm63. Phân rã DQN wait12,68s,exec7,03s so baseline3,79s/7,25s để giải thích chậm chủ yếu nằm ở queue. Không khẳng định nhân quả chỉ từ trace.
4. Bảng **“Kết quả của cả workload này”** dưới trace là số của một workload duy nhất, khác bảng mean/Holm63 phía trên. Không thay thế kết luận thống kê bằng một replay thuận lợi.
5. F/f_rel là proxy scheduler; Z-success và state fidelity đo riêng trong Aer. PPO trong bảng là MaskablePPO; DDQN3 không phải đầy đủ Rainbow.

Bản demo18/11 đã chạy model thật và giữ raw ở `results/finalization_demo_20261118/`; bản dự phòng trong docs/demo dùng cùng output. Không có train bổ sung pending. Ghi chú deadline/debug lịch sử chỉ để trong các audit cũ.

## Giới hạn thống kê hiển thị trong demo

T-test dùng 10 trung bình theo training seed, có điều kiện trên 200 workload cố định. CI95% crossed bootstrap lấy lại cả seed và workload, chưa hiệu chỉnh; p đã Holm63. CI loại0 và p_Holm≥0,05 có thể cùng xuất hiện. Test đã được xem trong phát triển; số tổng hợp là hồi cứu, không phải test mù mới. Bảng speed sensitivity không thuộc họ kiểm định này.
