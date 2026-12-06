# Biên bản rà soát và chỉnh lý báo cáo NT409

Phạm vi: đọc đề Project 6, hai DOCX đầu vào, mã simulator/heuristic/DRL, protocol, selection lock, checkpoint, dữ liệu đánh giá và công cụ thống kê. Không huấn luyện lại, không sửa raw, trọng số hoặc provenance lịch sử. Không stage/commit/push.

## Tài liệu và phiên bản

- Bản lịch sử: `docs/release_20261118/NT409_Project6.docx`.
- Bản kết quả đầu vào: `docs/current/NT409_Project6_bao_cao_20261202.docx`.
- Bản đọc hiện hành: `docs/current/NT409_Project6_bao_cao_chinh_ly_20261202.docx` và PDF cùng tên.
- `REPORT_BUILD.json` ghi hash hai đầu vào và nguồn từng bảng. Hai đầu vào giữ nguyên byte.
- Các bản thảo do lượt chỉnh lý này tạo được lưu trong `backup/report_review_20261202_*`. Đây là bản sao local, không phải backup ngoài máy.

## Phát hiện đã xác nhận và cách xử lý

| Phát hiện | Bằng chứng và nguyên nhân | Xử lý / phạm vi ảnh hưởng |
|---|---|---|
| PPO W7 có SD seed gần 0 và p = 0 | `rebuild/final.py:229` gán p = 0 khi SD = 0 và delta khác 0. `WIDTH7_BEHAVIOR.json` chứng minh 10 file/tensor khác nhau nhưng cùng hành vi xác định. | Tính lại bằng công cụ độc lập, đánh dấu t-test không xác định. Không đổi score, checkpoint hoặc raw. |
| Không được diễn giải kiểm định suy biến là thắng/thua có ý nghĩa | Có 4 hàng primary, 4 external và 1 external-frozen suy biến. Một hàng bằng nhau cũng không phải chứng minh tương đương. | `recomputed/` chứa nhãn `not_testable`. Dùng `p_for_holm = 1` chỉ để giữ chỗ bảo thủ trong họ đã định, không coi đó là p hợp lệ. |
| p Holm của các hàng thông thường có thể thay đổi | Đưa một p suy biến từ 0 về vị trí giữ chỗ 1 làm đổi thứ tự và hệ số Holm. | Tính lại toàn bộ từng họ, không chỉ sửa một ô. `HOLM_CORRECTION_IMPACT.json` ghi mức ảnh hưởng. Không đổi kết luận hàng thông thường. |
| Diễn giải Aer mới nhầm logical width với qubit thực mô phỏng | 36 hàng có logical width 3/5/7 nhưng `isa_qubits` và `actually_simulated_qubits` đều 7. | Sửa bảng và đoạn Aer. Không thay số đo. Không gọi panel này là chạy density matrix 3-7 qubit. |
| Không thể gộp các panel Aer thành một đại lượng fidelity | Panel cũ 360 cấu hình đo Z-success. Panel mới 36 cấu hình có state fidelity trước readout và TV đầu ra gồm readout/lấy mẫu. | Giữ hai panel riêng. Không gộp MAE hoặc tuyên bố noisy/noiseless cho scheduler. |
| Baseline downtime frozen/retuned cho cùng raw | Cả FIFO và downtime chọn candidate 9, GreedyScoreTuned m = 1, lambda = 1, dù validation mean khác. | Giải thích đây là cùng policy trong cùng môi trường, không phải sao chép nhầm hay hai bằng chứng thích nghi độc lập. |
| Chênh lệch train/evaluation của arbiter | Train lấy mẫu đều giữa offer khả thi, evaluation chọn node-ID nhỏ nhất. Các control local/global/categorical khác thông tin và dạng action. | Giải thích giới hạn công bằng. Chẩn đoán hậu nghiệm validation 800 episode cho thấy arbiter có ảnh hưởng, không dùng chọn lại model hoặc test mới. |
| Tên “Dương/Âm” thiếu đối chứng và chiều delta | 195 phép so auxiliary có nhiều reference và chế độ frozen/retrain khác nhau. | Phụ lục ghi biến thể, reference, case/DRL, mode/budget, delta, p Holm và độ lớn so với 0,005. `AUXILIARY_CONTRAST_MAP.json` ghi đủ seed, workload, cấu hình và model. |
| Score cao hơn không có nghĩa thời gian thấp hơn | T600 DQN có score khoảng 0,75864 so 0,73065, nhưng T khoảng 13,29437 s so 10,65172 s. | Thêm bảng score/T/wait/exec/f_rel và phân tích đánh đổi. |
| Nguồn của 19,95 không chứng minh tính đúng vật lý | Có mã QSimPy được khóa commit và đối chiếu CLOPS/QV, nhưng không có phép đo phần cứng độc lập cho workload này. | Phân biệt nguồn code, giả định mô hình và nguồn đo. Sensitivity tổng hợp không được diễn giải là xác nhận phần cứng. |
| Thống kê cần tách hai trục lấy mẫu | 10 mean theo seed dùng cho t-test có điều kiện trên panel 500 workload. Bootstrap lấy mẫu trên cả seed/workload. | Định nghĩa SD seed, SD workload, CI chưa hiệu chỉnh và p Holm riêng từng họ. Không dùng 5.000 ô như mẫu độc lập. |
| Test lịch sử đã được xem | Protocol và tài liệu cũ ghi exposure. Nguồn CSV không có QASM để chứng minh hoàn toàn identity độc lập. | Giữ giới hạn trong báo cáo, README và hướng dẫn demo. Tăng seed/workload không tạo test mù mới. |
| Bản cũ/mới thay đổi nhiều yếu tố | Observation 55/58 chiều, gamma, tuning, budget và workload panel cùng thay đổi. | Bảng thay đổi giao thức. Không quy cải thiện cho một yếu tố riêng. Không dùng model 55 chiều cho compact58. |
| Đối chiếu QSimPy có phạm vi hẹp | `qsimpy_comparison.json`: đã thực sự chạy 3 fixture/9 task không retry, sai số 0 trong phần giao nhau. | Sửa nguồn [12], phân biệt thực thi nhỏ với đọc code và với tương đương toàn hệ thống. |
| Bố cục và Equation có lỗi khi chuyển đổi | Thiếu OpenSymbol làm sai ký hiệu. Dấu sao ASCII trong superscript bị parser coi là toán tử khi render. Ghi DOCX qua LO cũng chuẩn hóa một số cây toán. | Thử riêng 4 cách biểu diễn. Dùng literal math run cho dấu sao, giữ 17 cây OMML trước render khi nhận trường mục lục. Có kiểm tra XML và PDF. |

## Coverage từ raw

- Primary: đủ 21 case × 3 DRL × 10 seed, mỗi model 500 workload. Toàn bộ 903 CSV đánh giá có 451.500 hàng, bao gồm heuristic và SelectedBaseline.
- External: cùng 630 model frozen, 924 CSV/462.000 hàng khi tính cả FrozenBaseline. Validation có 38 mạch, confirmation có 54 mạch được tái sử dụng. Không diễn giải 500 workload thành 500 mạch độc lập.
- Auxiliary: 1.484 CSV/742.000 hàng, 195 phép so trên 36 cấu hình môi trường phân biệt. Mỗi phép so được kiểm ma trận ghép cặp 10 × 500.
- Reduced extension: 46 CSV/4.600 hàng, 7 phép so. Tính lại độc lập mean, SD, CI chéo và p Holm. Sai số tối đa so bảng cũ khoảng 5,7 × 10^-14.
- Kiểm SHA/COMPLETE, khóa case/policy/seed/workload, khóa trùng/thiếu, số hữu hạn và fingerprint. Workload fingerprints được sinh lại bằng generator đã khóa, không chỉ tin chuỗi hash trong CSV.
- Tính lại bảng 21 × 15, mean và SD theo hai trục. Mean/delta/CI của primary/external/auxiliary khớp bảng ban đầu trong sai số số thực. p thô của hàng không suy biến khớp khoảng 10^-15. Các họ Holm được tính lại riêng.
- So lại 324 CSV validation cuối của tuning và 81 CSV milestone pilot. Quy tắc validation chọn 1M và hyperparameter đã ghi được tái lập. Đối chứng được tái tính từ 68 ứng viên × 100 workload validation/case.

### Kết quả đính chính

| Họ | Cao hơn | Thấp hơn | Chưa bác bỏ H0 | Không kiểm định |
|---|---:|---:|---:|---:|
| main63 | 22 | 20 | 20 | 1 |
| original189 | 181 | 0 | 5 | 3 |
| external_original189 | 182 | 0 | 4 | 3 |
| external_retuned63 | 27 | 12 | 23 | 1 |
| external_frozen63 | 32 | 4 | 26 | 1 |

Main: PPO 2/8/10/1, DQN 10/6/5/0, DDQN3 10/6/5/0. Tổng 22/20/20/1. Bảng ban đầu 22/21/20 vẫn tái lập được theo quy ước cũ. Trong 22 thắng có ý nghĩa, 20 có delta ít nhất 0,005. Độ lớn thực tiễn và ý nghĩa thống kê không được đồng nhất.

## Đã replay và chưa replay

**Đã thực hiện inference có mục tiêu:** 10 PPO W7 trên toàn bộ 30.000 trạng thái của 500 workload. Tất cả chọn Hanoi giống BestFidelity. Tensor/model hashes khác nhau, phân phối action không hoàn toàn giống nhau nhưng argmax giống nhau. Kiểm lại score/T/wait/exec/F/f_rel với raw. Cơ chế policy feedforward cùng action trên toàn quỹ đạo cho phép đối chiếu bằng quy nạp trên trajectory, không cần gọi đó là 10 quỹ đạo độc lập về hành vi.

**Đã chạy chẩn đoán mới, không train:** local/global bids, 5 model/mode, 20 workload validation. Giữ bid xác định và chỉ đổi bộ phân xử giữa cùng tập ứng viên. Một lượt xác định và ba lượt ngẫu nhiên tạo 800 episode. Không lấy mẫu lại bid Bernoulli, không điều chỉnh model, không gộp họ kiểm định xác nhận. Sau khi hành động khác nhau, hai quỹ đạo có thể có trạng thái và tập offer khác nhau. Điều được giữ cố định là luật phát bid có điều kiện theo trạng thái, không phải ép toàn bộ quỹ đạo có cùng offer.

**Chỉ kiểm trọng số/metadata cho coverage đầy đủ:** 630 checkpoint đủ định danh, bước train, config và observation. `CHECKPOINT_TENSOR_AUDIT.json` bổ sung kiểm trực tiếp tensor lớp đầu cho cả 630 model, ngoài trường `obs_dim` đã đọc ở DQN/DDQN3 trong audit raw ban đầu. Các model external khớp file primary. Không tuyên bố đã load/inference lại toàn bộ 630 model trong lượt này.

**Tái sử dụng bằng chứng còn hợp lệ:** checker bộ lớn, test simulator/training và các phép đo Aer/QSimPy đã lưu. Không chạy lại Aer hoặc training vì không đổi runtime. Việc kiểm/hash/raw aggregation không chứng minh tính đúng vật lý của simulator.

## Nguồn công thức và mô hình

Công thức được giải thích tại chỗ trong báo cáo: FIFO/carry-over, runtime DRLQ III-B (1)-(2), proxy liên quan QFOR 3.3.1, f_rel/log1p/reward/penalty và hybrid/tuned do nhóm thích nghi hoặc thiết kế. CLOPS dựa trên benchmark của Wack III.3/VI, còn hệ số 19,95 truy đến code QSimPy. Không gán số hiệu công thức của paper cho công thức nhóm tự thiết kế. Mục tiêu DQN/Double/Dueling/PPO có nguồn riêng và các ký hiệu được định nghĩa.

## Tài liệu và hình thức

- TNR 13 cho nội dung, tiêu đề, bảng, chú thích và hyperlink. Font toán riêng. Khổ A4, lề 20/20/22/20 mm, nội dung căn đều, thụt đầu dòng 6 mm, giãn dòng 1,15. Ô bảng/tiêu đề/công thức không thụt đầu dòng.
- Giữ 17 Word Equation chỉnh sửa được. Bản cuối nhận lại cây OMML trước render, có `NATIVE_MERGE.json`.
- Có 26 bảng khoa học, thêm bảng thành viên ở bìa. Kiểm từng ô với build manifest, tổng 3.508 ô. Ma trận có 315 ô số.
- Learning curves validation chia 7 nhóm cho đủ 21 case. Vùng tô là SD giữa 10 seed, không phải CI hoặc test curve. Tính lại từ 630 curve.csv.
- Mục lục có số trang thực. `RENDER_REVIEW.json` ghi đối chiếu đủ 29 đề mục và mức duyệt ảnh toàn bộ trang.
- Không đổi hai DOCX đầu vào. Không đưa debug tiến trình vào nội dung chính.

## Tái lập và kiểm tra ngắn

```bash
python -m unittest discover -s tests -p test_report_audit_statistics.py -v
python scripts/audit_report_raw_20261202.py
python scripts/audit_reduced_report_raw.py
python scripts/check_report_revised_20261202.py
```

Builder `scripts/build_report_revised_20261202.py` từ chối ghi đè. Dùng `--out /tmp/NT409_Project6_review.docx` để dựng bản riêng. Manifest cạnh output không ghi đè manifest hiện hành. Giữ bản đã duyệt. Sau dựng, cập nhật mục lục bằng `scripts/render_report_review_uno.py` trong Python hệ thống có UNO. `scripts/merge_report_native_equations.py` nhận bản trước render và bản cập nhật trường, xuất một file riêng giữ OMML. Xuất PDF từ bản ghép mà không serialize DOCX lần nữa. Môi trường render cần LibreOffice Writer/Math, Python UNO, OpenSymbol, font toán và Times New Roman. `RENDER_ENVIRONMENT.json` ghi bản portable đã sử dụng. Không ép UNO vào môi trường train.

## Điểm chưa đủ chứng cứ và phần nhóm duyệt

- Không chứng minh timestamp chọn cấu hình độc lập chỉ bằng mtime. Khóa hash và code gates nhất quán, nhưng historical test vẫn đã xem.
- Chưa có xác thực vật lý của CLOPS/19,95, QPU thật hoặc equivalence toàn bộ QSimPy. Đây là giới hạn phạm vi, không phải lỗi được “sửa” bằng lời giải thích.
- Agent cooperative chỉ study rút gọn một case/5 seed, arbitration tập trung và khác cơ chế train/eval. Không gọi MAPPO hoặc kết luận multi-agent tốt hơn.
- Expanded120 mới có training, chưa có evaluation, không đưa vào kết luận.
- PDF đã duyệt ở renderer được ghi. Nhóm cần đọc duyệt học thuật cuối. Nếu chỉnh bằng Word/OnlyOffice hoặc đổi font, phải cập nhật trường và kiểm PDF xuất lại vì phân trang có thể đổi.
- Chưa tạo và thử restore gói source/evidence mới cho toàn bộ rebuild trong lượt này. Raw/weights vẫn ở local ngoài Git, không tuyên bố đã có backup ngoài máy.
- Không có bằng chứng cần train lại toàn bộ. Lỗi xác nhận là thống kê/tài liệu, đã có bảng phiên bản sửa. Chạy lại training không khắc phục nhánh p = 0.

## Đồng bộ demo sau đính chính Holm

Đã cập nhật chín phép so của ba case demo từ bảng main63 đính chính. Kết luận giữ nguyên, một số p Holm thay đổi vì thứ tự hiệu chỉnh của cả họ thay đổi. `DEMO_STATISTICS_OVERLAY.json` ghi giá trị trước/sau, nguồn CSV và hash trace không đổi. Không chạy lại inference. DOM smoke kiểm đủ ba case/21 trace và các nút điều khiển, không phải kiểm hình thức trình duyệt. Bản demo trước lớp cập nhật được lưu và kiểm hash trong backup local.

## Đối chiếu cấu hình tuần tự hóa và nhãn kế thừa

`CHECKPOINT_TENSOR_AUDIT.json` kiểm đủ 630 mô hình: siêu tham số thực lưu khớp cấu hình của đúng thuật toán đang chạy và lựa chọn từ validation. Với PPO, kiểm thêm 210 bộ đếm bước được lưu. Với DQN/DDQN3, số bước vẫn dựa trên STATUS và quy trình hoàn tất, không suy từ riêng file trọng số. Giá trị clip_range của PPO được lưu thành FloatSchedule, đã kiểm nội dung lịch hằng thay vì so object với số.

Các mục cấu hình của thuật toán không được chạy trong một job vẫn có thể chứa giá trị mặc định khác. Các trường kế thừa `config.eval.n_workloads = 200`, `seed_start = 30000` hoặc `train.n_val = 20` cũng không quyết định panel của runner rebuild. `scripts/rebuild.py:evaluate` chọn danh sách từ PROTOCOL: 100 workload validation và 500 confirmation. Đã đối chiếu số hàng và fingerprint thực tế. Không sửa những metadata lịch sử này để làm chúng giống mô tả báo cáo.

Về diễn đạt, 68 đoạn phương pháp/phân tích đã được viết lại thủ công bằng tiếng Việt, sau đó chuẩn hóa nhãn bảng và đọc lại bản render. Các thuật ngữ chỉ giữ tiếng Anh khi là tên thuật toán, biến hoặc identifier cần đối chiếu. Phụ lục định nghĩa rõ `quality_static` nhân lỗi, không nhân F, và `speed_uniform` nhân D1CPS, không nhân runtime.

### Chốt render và cấu trúc Equation

Bản cuối gồm 62 trang. Đã rà ảnh tổng quan đủ 62 trang và đối chiếu tự động 29 mục lục với trang thực tế. Checker kiểm 3.508 ô, 315 giá trị ma trận và 17 Equation. Hai tài liệu đầu vào giữ nguyên SHA256. Rà ảnh tổng quan không thay thế phê duyệt nội dung của nhóm.

Đã sửa thứ tự thuộc tính trong run OMML: m:rPr đứng trước w:rPr. Với normal-text math, loại thuộc tính sty/scr xung đột và thuộc tính font/size trùng. Nội dung 17 công thức không đổi. Quy tắc thứ tự được đối chiếu [Microsoft MS-OE376](https://learn.microsoft.com/en-us/openspecs/office_standards/ms-oe376/cbcf27ac-dc6f-4715-aa40-c0215a19d0ae). Đây là kiểm cấu trúc có mục tiêu, không phải xác thực toàn bộ XSD.

Lệnh dựng --out mới đã chạy thành công. Toàn bộ ô bảng và chuỗi ký hiệu Equation trùng bản nguồn. XML toàn tài liệu khác do bản nguồn đã qua cập nhật field/định dạng bởi renderer. Không tuyên bố XML toàn bộ giống byte sau render. Chi tiết ở REPORT_REBUILD_SMOKE.json.
