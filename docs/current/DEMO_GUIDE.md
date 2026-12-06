# Demo - Task Placement Policies: Heuristics versus Deep Reinforcement Learning

Mở [demo/index.html](demo/index.html) trực tiếp bằng trình duyệt. Không cần mạng hoặc server. Replay có sẵn, không train hoặc inference trong trình duyệt.

## Luồng trình bày

1. Base: DQN và DDQN3 cao hơn SelectedBaseline theo kiểm định. PPO chưa bác bỏ H₀.
2. R0,5: cả ba DRL cao hơn theo main63. Đây là lợi thế cục bộ.
3. OL: PPO/DQN thấp hơn, DDQN3 chưa bác bỏ H₀. OL là interaction_overload của bộ chính, không phải R1/T600 của v4b.
4. Đổi policy, chạy/dừng hoặc kéo thanh task. Bảng tổng dùng 10 seed × 500 workload. Bảng cuối workload dùng toàn bộ một quỹ đạo cố định, không phải thống kê tích lũy đến thanh trượt.
5. Đọc mục Kết quả mở rộng: ngân sách Expanded120/v3/v4b, đối chiếu SJF/FIFO, downtime và local/global/categorical. Ví dụ R1/T600 cho thấy f_rel cao hơn nhưng thời gian dài hơn và score thấp hơn baseline SJF.
6. Aer tách state fidelity trước đọc với classical fidelity đầu ra. Fixed Perth thuộc target trạng thái. Fixed Nairobi thuộc phân tích hậu kiểm target đầu ra. Chênh regret đi kèm CI theo cụm chưa hiệu chỉnh, không gọi là xác nhận rộng.

Replay giữ training seed 2000 và workload 90000 cố định cho cả ba case. Không chọn lại seed, không tạo trace sự kiện/Aer giả. Các policy có cùng workload nhưng quỹ đạo queue khác nhau. Main tổng 22/20/20/1, 20/22 phép thắng đạt delta 0,005. Test lịch sử đã được xem. Kiểm định theo training seed, CI bootstrap seed/workload chưa hiệu chỉnh và p đã Holm riêng theo họ. Chưa bác bỏ H₀ không chứng minh tương đương.

## Dựng và kiểm từ dữ liệu lưu

```bash
python scripts/render_release_demo.py
node scripts/check_current_demo.cjs
python scripts/check_release_numbers.py
python scripts/check_handoff_paths.py
```

Renderer đọc replay và CSV đã kiểm toán, giữ nguyên byte replay.json và chỉ cập nhật HTML, extensions.json cùng provenance/COMPLETE tương ứng. Checker đối chiếu số và nhãn với main63. Kiểm Firefox thật và ảnh chụp được lưu trong results_summary/release_20261206/browser. Có thể chạy lại bằng python scripts/check_release_browser.py --out /path/to/new/browser_check nếu cần kiểm UI sau khi sửa.

[Word](NT409_Project6_Report_20261206.docx), [PDF](NT409_Project6_Report_20261206.pdf), [LaTeX](../latex/README.md). Demo không thay báo cáo hoặc toàn bộ gói bằng chứng.
