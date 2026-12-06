# Việc có thể làm tiếp - chỉ đề xuất, CHƯA thực hiện

## Kết luận

Không cần chạy lại main, tuning, auxiliary hoặc Aer chỉ để hoàn thiện bản báo cáo hiện hành. Dữ liệu đang có đủ để thêm bảng metrics/tail, panel Aer72/60, các bảng family/backend/width, số liệu xếp hạng17/18, phân rã ngân sách và giải thích control/arbiter. Hai việc evaluation nhỏ bên dưới là tùy chọn để trả lời câu hỏi còn hẹp, không phải điều kiện hợp thức hóa kết quả đã có. Chưa viết/sửa runner thực nghiệm, chưa sửa protocol hoặc mở đánh giá.

## Không cần chạy thực nghiệm

| Ưu tiên | Câu hỏi | Việc nhỏ nhất | Quy mô và thời gian | Phạm vi ảnh hưởng/lợi ích |
|---|---|---|---|---|
| P0 | Kết quả nào có sẵn nhưng chưa trình bày? | Dùng các CSV/đoạn diễn giải EXISTING_RESULTS.md để biên tập sau khi được giao | Không model/seed mới. Thời gian biên tập chưa đo, không ước lượng giả | Thêm panel72/60, F, p95/p99, SD và đánh đổi. Không thay raw/kết luận bằng chọn test |
| P0 | q và bảng chi phí có đúng không? | Sửa câu q gồm running+waiting và thay bảng chi phí cùng phạm vi | Không thực nghiệm. Dữ liệu đã tính xong | Chỉ sửa nội dung báo cáo và docs dẫn nguồn khi bước biên tập được cho phép |
| P0 | Có dùng nhầm thống kê cũ không? | Dẫn recomputed bản đính chính; gắn rõ historical CSV và đoạn MODEL_PROVENANCE lịch sử | Không thực nghiệm | Tránh tái xuất p=0 hoặc diễn giải speed retraining chưa làm trong phạm vi rebuild |

## Có thể tính lại từ log/raw, không evaluation

- Đối chiếu retraining–frozen ở noise/speed: đã tính thêm 12 hàng từ raw sẵn có và xuất CI mô tả hậu kiểm. Không cần evaluation hoặc train thêm để trả lời câu hỏi thích nghi này. Không đưa vào họ kiểm định cũ.
- CI: đã có kiểm toán crossed bootstrap5.000 còn ràng buộc raw hash. Không cần lặp chỉ để tăng số lần chạy. Nếu người biên tập yêu cầu một bảng chênh lệch metric khác score, có thể tính paired mean/SD từ raw đã lưu, nhưng phải ghi đó là phân tích bổ sung; không tái dùng main63 cho hypothesis mới. Số cấu hình mới=0.
- F, meanT/wait/exec, p95/p99 per-episode, retry: đã trích xuất đủ trong thư mục này. Không cần chạy thêm. p95/p99 gộp task toàn cục không khôi phục chính xác từ mean và per-episode percentile; cũng chưa có câu hỏi bắt buộc cần metric mới đó.
- Wilson cho Aer72/60: đã tính lại từ số success k/8192, không Aer mới. Mean/SD/min/max theo cấu hình đã xuất CSV. Không gộp khác observable vào MAE.
- Tính lại tổng resource kỹ thuật toàn bộ retry/smoke/v1/v2: chỉ làm nếu cần hạch toán máy chi tiết, không cần cho so ngân sách khoa học. Phải đọc đủ status/log từng phiên, không suy từ tên/thời gian sửa file. Chưa có elapsed phase/tổng optimizer update được đo đồng nhất; không ước lượng bằng worker time.

## Hai bổ sung nhỏ tối đa, tùy chọn và chưa triển khai

### 1. Tách nốt ảnh hưởng sampling bids khỏi arbiter trên validation

- Câu hỏi: đánh giá deterministic khác train do threshold bids hay do arbiter, và độ lớn mỗi phần?
- Vì sao chưa đủ:800 episode hiện có chỉ đổi arbiter trong khi giữ threshold logit≥0, chưa thử Bernoulli bids như train. Không cần multi-agent phải thắng mới có giá trị.
- Thiết kế tối thiểu:giữ nguyên10 model hiện có(5 local+5 global),20validationworkload84000-84019. Bổ sung hai nhánh Bernoulli bids × arbiter first-ID/uniform,3 repeat cố định cho mỗi model/workload/nhánh. Tận dụng hai nhánh threshold đã lưu cho bảng2×2, không chạy lại nếu input/hash không đổi.
- Quy mô mới:2mode×5model×20 workload×2 nhánh×3 repeat=1.200 episode,72.000 task,0 training step. Không chọn checkpoint/arbiter bằng kết quả và không đưa vào main63. Chỉ báo paired descriptive effect, repeat/seed variability, không gộp1.200 episode như mẫu độc lập.
- Ảnh hưởng:kết quả rút gọn đã khóa giữ nguyên; chỉ thêm chẩn đoán validation rõ phạm vi. Nếu cần thay inference chính, đó là protocol phiên bản mới, không tự sửa bảng test cũ.
- Thời gian:tệp ARBITER_DIAGNOSTIC.json/VALIDATION.csv không ghi elapsed runtime, nên **chưa xác định**. Không dùng thời gian training để suy thời gian inference. Tài nguyên dự kiến1 workerCPU/1BLASthread, dùng model nhỏ có sẵn; RAM peak cần đo khi smoke ở lượt được phép sau, không khẳng định giới hạn đã benchmark.
- Ưu tiên:P2, hữu ích để giải thích mismatch, không chặn báo cáo.

### 2. Chỉ đánh giá khả năng thích nghi downtime từ checkpoint đã train sẵn

- Câu hỏi: PPO train với downtime có cải thiện so FIFO PPO frozen trong cùng downtime ở caseR0,5/T60 hay không?
- Vì sao chưa đủ:bộ rút gọn chỉ có FIFO PPO frozen. Expanded120 đã có checkpoint train downtime nhưng chưa evaluation.
- Thiết kế tối thiểu:một case rate05_tasks60, seed 4300-4304 cố định theo thứ tự, hai nhóm checkpointPPOdowntime và FIFO từ CÙNG expanded child protocol, đánh giá cùng100 workload đầu tiên trong panel expanded đã khai báo. So policy sau khi áp dụng cùng downtime. Đối chứng frozen/retuned lấy đúng validation lock điều kiện mới, không lấy baseline/test cũ tùy ý. Cần protocol bổ sung có phiên bản và evaluator/model/baseline lock trước khi scoring, không sửa protocol cũ.
- Quy mô:10 model×100 workload=1.000episode; nếu cần minh họa hai heuristic controls thì cộng2×100episode tối đa, tổng1.200 episode.0 training step mới. Chỉ một contrast adaptation chính theo5 seed ghép cặp, không gộp Holm63 cũ. Không chọn lại model sau khi xem kết quả.
- Ảnh hưởng:chỉ bổ sung kết luận một case/mức outage và một ngân sách49.152; không thay main/auxiliary hay gọi là robustness rộng. Thiếu quyền mở evaluation mới hiện tại nên CHƯA thực hiện. Runner hiện hành có gate toàn120model; cần kiểm khả năng xuất subset riêng/lock riêng ở lượt triển khai, không bỏ gate âm thầm.
- Thời gian:**chưa xác định**. Raw evaluation rút gọn chỉ có metrics/PROGRESS, không có elapsed chắc chắn. Expanded RESOURCE_PROBE_4096/8192 là training probe, không dùng để ước lượng evaluation. Ưu tiên1 worker CPU/1 thread hoặc2 worker nếu smoke đo được, không cần6 worker để đánh đổi khả năng kiểm chứng.
- Ưu tiên:P2, chọn nếu nhóm thật sự cần câu trả lời thích nghi downtime. Không bắt buộc đánh giá đủ120cell để có một kết luận nhỏ.

## Cần training mới/thay đổi lớn - tạm hoãn

- Train lại cooperative để đồng nhất stochastic arbiter ở inference, hoặc đổi action/observation:đòi protocol/tuning/retraining riêng. Không cần để báo cáo kết quả âm hoặc bất định hiện có.
- Tăng seed/ngân sách hoặc train MAPPO chỉ vì multi-agent chưa thắng:không có căn cứ bắt buộc, tạm hoãn.
- Thay proxy/reward, calibration động hoặc đo CLOPS/19,95 vật lý:không được giải quyết chỉ bằng Aer thêm. Cần dữ liệu/phần cứng/protocol đo phù hợp. Chưa có cơ sở thời gian/tài nguyên, không hứa hẹn.
- Aer thêm family/layout/seed:cả ba panel đã đủ cho minh họa giới hạn proxy. Chưa có câu hỏi mới cần một panel thứ tư, nên không đề xuất chạy Aer bổ sung ở giai đoạn này.

Không có hành động nào trong danh sách này đã được triển khai hay khởi chạy ở lượt kiểm kê.

## Chốt đề xuất ở phiên bản v2

Không cần Aer mới để tính bốn luật chọn backend hoặc fidelity loss. Không cần evaluation mới để báo mean p95/p99 episode hoặc12 đối chiếu train lại–frozen. Các bảng đã đủ và script tái tạo nằm trong gói. Không dùng kết quả proxy=luậtPerth để đề xuất thêm backend chỉ nhằm tạo chiến thắng. Hai chẩn đoán nhỏ ở trên vẫn chỉ là tùy chọn, chưa triển khai. Việc ưu tiên hiện tại là biên tập báo cáo theo REPORT_EDITING_BRIEF.md.
