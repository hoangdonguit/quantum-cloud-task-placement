# Kết quả tải cao v4b đã kiểm toán

## Phạm vi đã hoàn tất

Bộ bổ sung dùng arrival rate 1 task/s và 600 task/episode. Sáu nhóm gồm PPO FIFO, PPO SJF, PPO huấn luyện trong downtime, categorical, global bids và local bids. Mỗi nhóm có 10 training seed (5400–5409), tổng cộng 60 model.

Mỗi model đạt 500.096 bước. Ba mốc 49.152, 250.112 và 500.096 nằm trên cùng quỹ đạo huấn luyện. Tổng ngân sách là 30.005.760 bước, không cộng trùng các checkpoint. Đã kiểm 180 checkpoint bằng SHA256, đọc tensor, optimizer và số bước thực lưu. Observation có 3.039 chiều, không dùng checkpoint compact58 của bộ chính.

Đủ 86 tệp evaluation với 113.000 hàng raw: 70 tổ hợp model-điều kiện × 500 workload × 3 repeat, cộng 16 tổ hợp heuristic-điều kiện × 500 workload. Bảy nhóm model-điều kiện xuất phát từ sáu nhóm train và PPO FIFO frozen được đánh giá thêm trong downtime.

Đã xác minh grid, source/protocol/bank hash, liên kết model được khóa, raw hash, khóa trùng, seed/repeat và fingerprint ghép cặp. Baseline được kiểm lại từ argmax trên validation. Không phát hiện lỗi đòi hỏi chạy lại. Lượt audit không chạy training, inference, evaluation hoặc Aer mới. Kiểm hash/tensor không phải replay inference.

## Protocol và đối chứng

Ngân sách 500k được chọn theo probe tài nguyên trước khi đánh giá cuối. Phương án 1M trước đó được dừng ở validation và giữ riêng hồ sơ. V4b là cohort mới, không lấy kết quả thuận lợi từ một tập con của phương án đó.

Các policy được đánh giá trên cùng 500 workload (seed 98000–98499). Policy ngẫu nhiên có ba repeat, lấy trung bình repeat trước khi tổng hợp theo workload và training seed. Bids dùng Bernoulli, arbiter chọn đều, phù hợp cơ chế train.

Baseline FIFO và downtime là GreedyScoreTuned với m=0,5, lambda=1. Baseline SJF là GreedyFlow. Chúng được chọn trên validation đúng điều kiện, không chọn từ test. FrozenBaseline và SelectedBaseline trong downtime giống nhau vì lựa chọn validation FIFO/downtime đều là cùng luật và tham số, không phải hai heuristic độc lập.

Score là trung bình chất lượng tương đối trừ phạt thời gian dạng log, beta=1 và time scale=120 giây. Score có thể âm. F và f_rel là proxy chất lượng, không phải state fidelity từ Aer.

## Thống kê và kết quả

Delta = policy − control. Kiểm định theo 10 trung bình training seed, điều kiện trên panel workload cố định. Không coi 10×500 kết quả hoặc ba repeat là các mẫu training độc lập. CI 95% dùng crossed bootstrap 5.000 lần theo seed và workload, chưa hiệu chỉnh. p-value đã Holm riêng theo các họ v4b: queue (1), adaptation (1), cooperative (2), baseline (8). Prefix long_* trong CSV chỉ là tên lưu; không gộp với các họ v3 cùng tên.

Đã tính lại bảng từ raw, khớp kết quả runner. p-value được kiểm chéo bằng scipy.ttest_1samp và Holm bằng một triển khai độc lập. CI được tái tạo bằng script v3 đã kiểm toán, không tuyên bố có triển khai CI độc lập thứ hai. Ngưỡng thực tiễn |delta| ≥ 0,005 được xét ở cả hai phía. Chưa bác bỏ H0 không chứng minh tương đương.

| policy | scenario | control | control_scenario | delta | ci_lo | ci_hi | p_holm | label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPO | sjf | PPO | fifo | 0.794494 | 0.744075 | 0.850684 | 4.78371e-10 | higher |
| PPO | downtime | PPO_frozen | downtime | 0.0153389 | -0.0567028 | 0.0843312 | 0.700392 | not_rejected |
| local_bids | fifo | global_bids | fifo | 0.000343352 | -0.0111426 | 0.0117409 | 1 | not_rejected |
| local_bids | fifo | categorical | fifo | -0.00256461 | -0.0280021 | 0.021514 | 1 | not_rejected |
| PPO | fifo | SelectedBaseline | fifo | -0.39383 | -0.437762 | -0.351823 | 1.48748e-07 | lower |
| PPO | sjf | SelectedBaseline | sjf | -0.0757244 | -0.103329 | -0.0516084 | 0.00045008 | lower |
| PPO | downtime | SelectedBaseline | downtime | -0.371123 | -0.423259 | -0.32466 | 4.2225e-07 | lower |
| PPO_frozen | downtime | SelectedBaseline | downtime | -0.386462 | -0.42831 | -0.346771 | 1.48748e-07 | lower |
| categorical | fifo | SelectedBaseline | fifo | -0.99745 | -1.02045 | -0.972714 | 2.66971e-13 | lower |
| local_bids | fifo | SelectedBaseline | fifo | -1.00001 | -1.00549 | -0.994071 | 1.48857e-19 | lower |
| global_bids | fifo | SelectedBaseline | fifo | -1.00036 | -1.01213 | -0.988891 | 3.25961e-16 | lower |
| PPO_frozen | downtime | FrozenBaseline | downtime | -0.386462 | -0.427206 | -0.346662 | 1.48748e-07 | lower |

SJF cao hơn FIFO về score với delta +0,794494, CI [0,744075; 0,850684], p sau Holm khoảng 4,78×10⁻¹⁰. Đây là so hai agent được train và đánh giá riêng dưới hai discipline, không phải chỉ thay hàng đợi cho cùng checkpoint.

Train trong downtime có delta +0,015339 so với PPO FIFO frozen, nhưng CI [−0,056703; 0,084331] và p=0,7004. Chưa đủ bằng chứng cải thiện.

Local − Global là +0,000343, Local − Categorical là −0,002565. Cả hai chưa bác bỏ H0 và point estimate không đạt ngưỡng 0,005. Không có bằng chứng local bids vượt các control trong điều kiện này.

Tất cả tám phép so với baseline đều thấp hơn có ý nghĩa thống kê và độ lớn vượt 0,005. SJF tốt hơn FIFO không có nghĩa PPO SJF đã vượt heuristic SJF được chọn bằng validation. Giữ toàn bộ kết quả bất lợi này.

## Metrics và đánh đổi

Bảng sau lấy trung bình repeat, rồi cân bằng training seed và workload. T, wait, exec, p95 và p99 có đơn vị giây. p95/p99 là trung bình phân vị trong từng episode, không phải phân vị của tất cả task gộp chung. F, f_rel và score không có đơn vị. Fallback và WAIT là số lượt mỗi episode, không tự gọi là tỷ lệ. Các metric ngoài score ở đây là mô tả, không tự gắn ý nghĩa thống kê.

| scenario | policy | score | mean_T | mean_wait | mean_exec | p95_T | p99_T | mean_F | mean_frel | fallbacks | WAIT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| downtime | FrozenBaseline | -0.484304 | 328.412 | 320.781 | 7.6318 | 1454.04 | 1751.65 | 0.336536 | 0.810594 | 0 | 1 |
| downtime | PPO | -0.855427 | 464.734 | 455.302 | 9.43124 | 1703.05 | 2035.8 | 0.34707 | 0.748839 | 0 | 1 |
| downtime | PPO_frozen | -0.870766 | 472.202 | 462.424 | 9.77868 | 1690.56 | 2076.84 | 0.347201 | 0.743006 | 0 | 1 |
| downtime | SelectedBaseline | -0.484304 | 328.412 | 320.781 | 7.6318 | 1454.04 | 1751.65 | 0.336536 | 0.810594 | 0 | 1 |
| fifo | PPO | -0.861019 | 469.584 | 459.773 | 9.81055 | 1698.86 | 2086.55 | 0.347164 | 0.742213 | 0 | 0 |
| fifo | SelectedBaseline | -0.467188 | 323.674 | 316.028 | 7.64595 | 1444.01 | 1741.27 | 0.336365 | 0.809943 | 0 | 0 |
| fifo | categorical | -1.46464 | 695.623 | 684.652 | 10.971 | 2580.02 | 3005.38 | 0.332059 | 0.665043 | 0 | 0 |
| fifo | global_bids | -1.46755 | 693.869 | 682.912 | 10.9574 | 2568.82 | 2992.87 | 0.333975 | 0.668532 | 56.4083 | 0 |
| fifo | local_bids | -1.4672 | 691.564 | 680.622 | 10.9424 | 2561.44 | 2985.12 | 0.333745 | 0.670776 | 56.1267 | 0 |
| sjf | PPO | -0.0665252 | 218.725 | 209.837 | 8.888 | 1155.75 | 1608.71 | 0.351235 | 0.770256 | 0 | 0 |
| sjf | SelectedBaseline | 0.00919926 | 174.133 | 165.546 | 8.58696 | 967.29 | 1259.67 | 0.332712 | 0.726771 | 0 | 0 |

PPO SJF có f_rel trung bình khoảng 0,7703, cao hơn baseline SJF khoảng 0,7268. Tuy nhiên T trung bình của PPO khoảng 218,73 giây, cao hơn baseline khoảng 174,13 giây, và score thấp hơn. Đây là một đánh đổi chất lượng/thời gian, không thể kết luận chỉ từ một metric.

Trong FIFO, local/global/categorical có T trung bình khoảng 692–696 giây, trong khi baseline khoảng 323,67 giây. Chênh lệch score lớn đi cùng các khác biệt thời gian và chất lượng. Không suy ngược chính xác score từ mean T và mean f_rel.

SD giữa seed và SD workload của trung bình qua seed được lưu riêng trong metrics_mean_sd.csv. Với heuristic cố định, SD training seed không áp dụng; không thay giá trị thiếu bằng 0.

## Thời gian, giới hạn và việc tiếp theo

Wall time từ bắt đầu đến hết evaluation khoảng 3,869 giờ, tức 3 giờ 52 phút. Training qua ba phase mất khoảng 2,23 giờ; evaluation khoảng 1,60 giờ. Đây là elapsed với sáu worker, không phải tổng worker time hay CPU time. Các phase không ghi nhận failure.

V4b là nghiên cứu thăm dò sau khi đã xem kết quả v3, tái sử dụng nhóm mạch và seed. Không gọi đây là xác nhận mù mới. V3 dùng 1M bước, v4b dùng 500k nên không quy chênh lệch trực tiếp giữa hai bộ riêng cho arrival rate. Các đối chiếu trong v4b vẫn ghép cặp và cùng ngân sách.

Local bids dùng actor chia sẻ tham số, critic toàn cục và arbiter tập trung; không gọi là MAPPO. Các control khác thông tin, số tham số và cơ chế hành động nên không quy mọi khác biệt cho riêng đa tác tử. Observation vẫn được khai báo quan sát một phần. Downtime schedule cố định, calibration tĩnh và chưa xác thực runtime/CLOPS/19,95 bằng phần cứng.

Bộ chính 22/20/20/1 và kết quả v3 không thay đổi. Không cần chạy lại để đủ thiết kế v4b. Bước tiếp theo là biên tập nội dung và demo dựa trên các bộ bằng chứng tách biệt. Chưa chỉnh DOCX/PDF, chưa stage, commit hoặc push.
