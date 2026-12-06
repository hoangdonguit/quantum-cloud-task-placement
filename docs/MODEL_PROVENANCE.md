> Nguồn và giới hạn mô hình dưới đây vẫn áp dụng. Bổ sung bộ mới: đã thực sự chạy đối chiếu QSimPy trên 3 fixture/9 task không retry, theo `results/rebuild_20261123_diagnostics_v1/qsimpy_comparison.json`; không tương đương end-to-end. Báo cáo hiện hành: [current/README.md](current/README.md).

# Nguồn gốc, đơn vị và phạm vi mô hình

Bảng đầy đủ102 dòng: `results_summary/finalization_20261118/model_quantities.csv` (đại lượng → giá trị → đơn vị → nguồn cụ thể → code sử dụng → mức bằng chứng). Kiểm chứng10 node: `results_summary/finalization_20261118/calibration_verification.json`; snapshot upstream và SHA trong `results_summary/finalization_20261118/upstream_manifest.json`.

## Phát hiện mới so với audit17/11

Đã khóa QSimPy tại commit **a1b2b84f1c96ff1289be0ef2067a3779f656ac8f**. [IBMQNode.py dòng40–53](https://github.com/qachub/qsimpy/blob/a1b2b84f1c96ff1289be0ef2067a3779f656ac8f/qsimpy/resources/IBMQNode.py#L40) chứa bảng `ibmq_systems`; toàn bộ10 node sử dụng trong repo khớp cả qubit/QV/CLOPS với bảng này. [Dòng72](https://github.com/qachub/qsimpy/blob/a1b2b84f1c96ff1289be0ef2067a3779f656ac8f/qsimpy/resources/IBMQNode.py#L72) dùng `d1cps = clops * 19.95`. Đây là **nguồn kế thừa trong mã upstream đã xác minh**, thay cho trạng thái cũ “chỉ thấy hằng trong repo”. Chưa có bằng chứng độc lập về ngày/phép đo/nguồn cung cấp từng CLOPS/QV, hoặc phép suy ra chính xác19,95 cho mọi node/circuit. Không gọi hằng này là định luật phổ quát và không đổi calibration chính.

Dạng `e = depth × shots / D1CPS` được xác nhận ở [DRLQ III-B, công thức2](https://arxiv.org/html/2407.02748v1#S3.SS2) và `QNode.py:get_estimated_execution_time/process_task` của snapshot upstream. D1CPS dùng đơn vị lớp độ sâu1 mỗi giây; depth và shots đếm lớp/lượt thực thi nên e có đơn vị giây mô hình.

Theo [Wack et al., III.3 và Phụ lục VI, bảnv2](https://arxiv.org/html/2110.14108v2), CLOPS là thông lượng các lớp QV theo một benchmark bao gồm overhead; nó không đồng nghĩa clock cổng vật lý. Bảng6 cho tỷ lệ depth-1/CLOPS xấp xỉ20 trên ba thiết bị benchmark. Quan sát này cung cấp bối cảnh cho hệ số cỡ20, **không chứng minh chính xác19,95 hoặc tính chuyển giao** sang10 node của repo. QV là chỉ số benchmark không đơn vị, khác số qubit và không dùng trong observation/runtime/reward hiện tại.

## Calibration và fake backend

`tools/make_calibration.py` lấy median lỗi2q từ CX/ECR/CZ theo backend, lỗi1q từ SX, lỗi readout theo qubit; T1/T2 và duration chuyển từ s sangµs/ns. Script audit đọc dữ liệu fake backend đã cài (`qiskit-ibm-runtime0.51.0`) và tính lại median độc lập với hàm `med()` production. Cả10 node khớp JSON, không phải dùng fallback. Manifest ghi class backend và SHA các file snapshot JSON/module. Đây là hồ sơ ngoại tuyến, không có phép chạy/đo QPU mới.

T1 và duration chỉ được lưu; T2 vào observation nhưng không có hạng decoherence trực tiếp trong F. F dùng counts CX, SX+X, measure với lỗi median; f_rel chuẩn hóa theo task và tập node khả thi. Các chi tiết này là thích nghi của nhóm từ ý tưởng tích không lỗi, không phải toàn bộ mô hình QFOR. Reward log1p, t_max120, penalty retry tăng0,1 và luật hybrid/tuned là thiết kế nhóm. Gamma thuộc quá trình học, không chiết khấu score episode test.

## Semantics và mức đối chiếu QSimPy

Đợt truy nguồn lịch sử chỉ **đọc/đối chiếu code**. Đợt diagnostics sau đó đã thực sự chạy hai simulator trên ba fixture/chín task không retry, như artifact được dẫn ở đầu tài liệu. Snapshot gồm IBMQNode, QNode, Broker, QTask và gymenv; không tuyên bố equivalent end-to-end.

| Phạm vi | Phần giao nhau | Khác biệt cần giữ |
|---|---|---|
| Runtime | depth×shots/D1CPS | Repo dùng depth theo lớp từ pool đã lọc; upstream có đường simulate/emulate riêng |
| FIFO | node một server, chờ node rảnh | Repo cập nhật trực tiếp NumPy/fin; upstream dùng SimPy Resource/process |
| Retry | Có xử lý thiếu qubit | Upstream sửa arrival và chèn lại danh sách; repo giữ task, tăng dispatcher clock rồi carry-over sang task sau |
| Arrival | Task có timestamp | Gym upstream dùng uniform theo round; repo exponential/Poisson hoặc bursty |
| Reward/obs | Placement tuần tự | Reward và feature/mask khác; không so raw reward giữa hai hệ thống như cùng mục tiêu |

Nếu sau này chạy đối chiếu, phải chọn input cố định không retry, cùng service time/FIFO trong phần giao nhau; so start/finish/wait từng task với tolerance quy định trước. Thử nghiệm hiện tại chỉ xác minh production với đáp án tổng hợp độc lập, không xác nhận mô hình vật lý.

## Kiểm độ nhạy nhỏ đã khóa và thực hiện

Protocol được ghi trước150 episode, tại `results_summary/finalization_20261118/speed_sensitivity/protocol.json`: hai case base/rate0,5; DQN/DDQN3 checkpoint seed0/1; năm workload **validation**5000–5004; baseline đã chọn lịch sử giữ nguyên; multiplier tốc độ0,8/1/1,25. Hai biên nghịch đảo tạo service-time multiplier1,25/1/0,8, là bracket sai số mô hình vừa phải, không phải CI phần cứng hoặc mức chọn để tối đa thắng DRL. Không tuning, retraining, test hoặc p-value/Holm mới.

Thay conversion factor tương ứng15,96/19,95/24,9375 làm D1CPS thay đổi, runtime mỗi task-node tỷ lệ nghịch; queue và observation exec/wait thay đổi nên model cố định vẫn có thể chọn action khác. CLOPS static feature giữ nguyên vì đang khảo sát hệ số quy đổi; counts/lỗi/F của cùng task-node giữ nguyên, nhưng mean F episode có thể đổi do node được chọn khác. Không được nhân trực tiếp mean T với1/scale vì queue/policy là động.

Ví dụ mô tả ở base, DQN (hai checkpoint×năm workload val) có T33,27/23,49/16,38s và score0,611943/0,708894/0,784641 khi multiplier0,8/1/1,25. Đây là độ nhạy mô hình trên subset đã dùng trong phát triển, **không thay mean test chính, không chứng minh robustness hoặc lợi thế tổng quát**. Bảng đủ18 nhóm nằm trong `results_summary/finalization_20261118/speed_sensitivity/summary.csv`; không bỏ trường hợp bất lợi. Retraining ở từng tốc độ sẽ trả lời câu hỏi thích nghi khác và chưa chạy.
