# Task Placement Policies: Heuristics versus Deep Reinforcement Learning

Đồ án Project 6 thuộc môn **NT409 - Tính toán lượng tử và ứng dụng**.

**Giảng viên hướng dẫn: ThS. Phan Trung Phát.**

| Thành viên | MSSV | Tỷ lệ đóng góp |
|:---|:---:|---:|
| Nguyễn Đăng Khoa | 24520820 | 100% |
| Nguyễn Thành Nghĩa | 24521147 | 100% |
| Hoàng Xuân Đồng | 23520297 | 100% |

## Mục tiêu và kiến trúc

Đồ án nghiên cứu cách chọn nút thực thi cho các tác vụ lượng tử đến trực tuyến. Các heuristic và agent dùng cùng workload, điều kiện khả thi và hàm đánh giá trong từng giao thức. Nhóm phân tích sự đánh đổi giữa thời gian hoàn thành và chất lượng ước lượng, không giả định học tăng cường sâu luôn tốt hơn heuristic.

Bộ lập lịch nhận workload, dựng observation và mask, chọn nút rồi cập nhật hàng đợi, thời gian và reward. Bộ `rebuild/` dùng observation compact58. Bộ mở rộng `extensions/` mô hình hóa sự kiện hoàn thành, FIFO/SJF, downtime và hệ phối hợp bids. Các môi trường khác phiên bản không dùng chung checkpoint. Aer kiểm tra proxy chất lượng bằng mô phỏng mạch riêng, không chạy trong từng bước training và không xác thực thời gian QPU.

## Tài liệu và bằng chứng hiện hành

- **[Word phát hành 06/12](docs/current/NT409_Project6_Report_20261206.docx)** và **[PDF phát hành](docs/current/NT409_Project6_Report_20261206.pdf)**.
- [Mã LaTeX và hình](docs/latex/README.md), [chỉ mục và SHA256 phát hành](docs/current/RELEASE_MANIFEST.json).
- [Demo bộ chính](docs/current/demo/index.html), [hướng dẫn demo](docs/current/DEMO_GUIDE.md). Có trường hợp thuận lợi và bất lợi. Demo chỉ phát replay đã lưu.
- [Bàn giao, sao lưu và khôi phục](docs/current/HANDOFF.md).
- [Kết quả chính đính chính và gói biên tập v2](results_summary/evidence_inventory_20261203_v2/README.md).
- [Bộ mở rộng v3 đã kiểm toán](results_summary/extension_v3_audit_20261205_v1/RESULTS_REVIEW.md).
- [Bộ tải cao v4b đã kiểm toán](results_summary/extension_v4b_audit_20261205_v1/RESULTS_REVIEW.md).
- [Kiểm tra cơ chế học và phân tích Aer theo từng target](results_summary/final_analysis_check_20261205_v1/FINAL_ANALYSIS_CHECK.md).

Các báo cáo cũ đã được lưu ngoài repo sau khi kiểm SHA256. Repo chỉ giữ một cặp Word/PDF phát hành. Xem [chỉ mục lịch sử và khôi phục](docs/history/ARCHIVE_INDEX.md) và [cấu trúc repo](docs/REPOSITORY_LAYOUT.md).

## Kết quả và phạm vi diễn giải

Bộ chính có **21 kịch bản × 3 DRL × 10 training seed**, đánh giá trên **500 workload ghép cặp/model**. MaskablePPO có nhãn `PPO` trong artifact. DDQN3 là tổ hợp tùy biến, không phải tái hiện đầy đủ Rainbow. SelectedBaseline được chọn trên validation từ **68 ứng viên**, gồm 12 heuristic cố định và 56 cấu hình tuned.

| 63 phép so chính với SelectedBaseline | Cao hơn | Thấp hơn | Chưa bác bỏ H₀ | Không kiểm định |
|:---|---:|---:|---:|---:|
| MaskablePPO | 2 | 8 | 10 | 1 |
| DQN | 10 | 6 | 5 | 0 |
| DDQN3 | 10 | 6 | 5 | 0 |
| Tổng | **22** | **20** | **20** | **1** |

Có **20 trong 22** phép thắng đạt delta score ≥ 0,005. Phép kiểm PPO tại W7 suy biến do phương sai chênh lệch giữa seed bằng 0 ở độ chính xác số. Không diễn giải p=0 là bằng chứng thắng. Vị trí này dùng `p_for_holm=1` để giữ slot hiệu chỉnh, không coi 1 là p-value kiểm định hợp lệ. Mean và CI không bị thay để khớp kết luận.

Kiểm định dựa trên trung bình chênh lệch của training seed, điều kiện trên panel workload cố định. CI 95% bootstrap theo seed và workload chưa hiệu chỉnh. p-value đã Holm theo từng họ. Chưa bác bỏ H₀ không chứng minh tương đương. Test lịch sử đã được xem trong phát triển. Đổi workload seed hoặc tăng số workload không tạo một tập mạch hoàn toàn mới hay xác nhận mù.

### Mở rộng theo sự kiện

Các cohort dùng **16 ứng viên baseline**, khác bộ chính. Expanded120 đã được evaluation đầy đủ. Mỗi đợt có họ Holm riêng, không gộp theo tên cột giống nhau.

| Cohort | Kịch bản | Model | Bước/model | Workload | Repeat policy ngẫu nhiên |
|:---|---:|---:|---:|---:|---:|
| Expanded120, ngân sách ngắn | 2 | 120 | 49.152 | 100 | 1, inference xác định |
| v3 dài | 3 | 180 | 1.000.064 | 500 | 3 |
| v4b tải 1 task/s, 600 task | 1 | 60 | 500.096 | 500 | 3 |

PPO train/evaluate với SJF có score cao hơn PPO FIFO ở cả bốn kịch bản dài của v3/v4b. Chưa có bằng chứng local bids vượt các control tương ứng. Retraining trong downtime chưa cho thấy lợi thế có ý nghĩa ở các kịch bản đã đo. So với heuristic tinh chỉnh, v3 có 18/24 phép thấp hơn và 6 chưa bác bỏ H₀. v4b có 8/8 phép thấp hơn. Không bỏ kết quả bất lợi.

Local bids dùng actor chia sẻ tham số, critic toàn cục và arbiter tập trung, không gọi là MAPPO. Chỉ 4/6 cặp baseline frozen/retuned của v3_short/v3_long/v4b trùng lựa chọn và outcome. Hai cặp còn lại khác nhau, xem CSV trong bản kiểm tra cuối. v3 và v4b khác ngân sách nên không quy chênh lệch trực tiếp giữa hai bộ riêng cho tải.

### Aer và mô hình vật lý

Panel Aer v3 có 636 cấu hình vật lý duy nhất trên ba fake backend và sáu họ mạch. Giữ riêng các panel lịch sử 360, 72/60 và 36 cấu hình.

Perth là fixed backend chọn trên validation theo state fidelity trước đọc. Gate-only proxy chưa vượt đối chứng này. Trong phân tích hậu kiểm riêng theo classical fidelity đầu ra, validation chọn Nairobi. Proxy theo layout có readout giảm regret trung bình khoảng 0,002967 so với Nairobi, CI ghép cặp theo cụm [−0,006637; −0,000134]. CI này chưa hiệu chỉnh và phân tích được đề xuất sau khi xem kết quả. Chênh lệch accuracy có CI chứa 0, không tuyên bố ưu thế xác nhận rộng.

F/f_rel, state fidelity, classical fidelity và Z-success là các đại lượng khác nhau. CLOPS và hệ số 19,95 thuộc mô hình thời gian mô phỏng. Truy được source không đồng nghĩa xác minh nguồn đo vật lý. Aer trên CPU không xác thực runtime phần cứng hoặc thời gian QPU.

## Môi trường và kiểm tra

Dùng Python 3.12 và các phiên bản đã khóa. Source clone không tự có raw/checkpoint. Khôi phục artifact theo [hướng dẫn bàn giao](docs/current/HANDOFF.md) trước khi chạy checker cần bằng chứng.

```bash
conda create -n nt409-v2 python=3.12 -y
conda activate nt409-v2
python -m pip install -r requirements.txt -r requirements-report.txt -r requirements-rebuild.txt
python -m unittest discover -s tests -v
node scripts/check_current_demo.cjs
```

`python-docx` cung cấp import `docx`, không cài package tên `docx`. VS Code cần chọn đúng **Python: Select Interpreter**. Không commit đường dẫn interpreter của máy. Node.js chỉ cần cho checker HTML. `requirements-corpus.txt` dành riêng cho việc tạo corpus, không cần để xem replay hoặc xuất bảng đã lưu.

Lệnh kiểm toàn bộ test có các fixture train ngắn, không phải chạy lại thực nghiệm chính. Các lệnh sinh corpus, training, evaluation và Aer không thuộc quy trình bàn giao nhanh.

## Demo và dựng lại bảng

Mở `docs/current/demo/index.html` bằng trình duyệt. Chọn Base hoặc R0,5 để xem lợi thế cục bộ, sau đó xem `interaction_overload` để trình bày trường hợp thua. Bảng tổng dùng 10 seed × 500 workload. Replay chỉ là một workload cố định, không đại diện toàn bộ panel.

Xuất bảng đính chính từ artifact đã lưu vào thư mục **chưa tồn tại**:

```bash
python scripts/export_current_tables.py --out results_summary/local_current_tables
```

Lệnh kiểm hash raw và schema thống kê trước khi xuất. Nó không train, inference hoặc tính lại bootstrap. Nguồn chính là `results_summary/report_review_20261202/recomputed/`, không phải bảng lịch sử của runner rebuild.

Dựng lại demo offline từ replay và các CSV đã lưu, không chạy model:

```bash
python scripts/render_release_demo.py
node scripts/check_current_demo.cjs
python scripts/check_release_numbers.py
python scripts/check_handoff_paths.py
```

Builder và checker báo cáo cũ đã archive cùng các đầu vào lịch sử. Không dùng chúng để kiểm hoặc ghi đè bản phát hành mới. [Hướng dẫn khôi phục lịch sử](docs/history/ARCHIVE_INDEX.md).

## Cấu trúc chính

| Thư mục | Vai trò |
|:---|:---|
| `src/`, `algorithms/`, `experiments/` | Simulator và thuật toán của bộ lịch sử |
| `rebuild/` | Môi trường compact58, training và protocol bộ chính mới |
| `extensions/` | Môi trường sự kiện và cooperative learner |
| `scripts/`, `configs/`, `tests/` | Entry point, cấu hình và kiểm chứng |
| `data/` | Dữ liệu canonical và calibration, giữ nguyên byte |
| `results/` | Raw, checkpoint, khóa và log, thường nằm ngoài Git |
| `results_summary/` | Bảng, hình và bằng chứng đính chính theo phiên bản |
| `docs/current/` | Một cặp Word/PDF phát hành, demo và hướng dẫn hiện hành |
| `docs/latex/` | Mã LaTeX và hình, PDF phát hành đặt riêng tại docs/current |
| `docs/assets/` | Sơ đồ phục vụ README, có nguồn chỉnh sửa được |
| `docs/history/` | Bản đồ lịch sử và lý do giữ các đầu vào cũ |

![Sơ đồ hệ thống](docs/assets/system.svg)

Sơ đồ minh họa luồng bộ chính. Bộ sự kiện và Aer là các nhánh mở rộng tách phiên bản. Nguồn chỉnh sửa: [system.dot](docs/assets/system.dot).

Danh mục dọn duy nhất: [CLEANUP_CATALOG.json](results_summary/cleanup_20261119/CLEANUP_CATALOG.json). Danh sách thay đổi tích lũy để nhóm tự review: [COMMIT_FILES.txt](docs/COMMIT_FILES.txt). Không dùng `git add .`. Các bản sao hiện kiểm được vẫn ở cùng máy, chưa có backup ngoài máy.
