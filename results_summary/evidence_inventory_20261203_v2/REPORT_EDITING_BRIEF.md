# Đề cương biên tập báo cáo NT409

Đây là hướng dẫn cho lượt biên tập sau. Chưa áp dụng thay đổi vào DOCX/PDF. Mục tiêu tham khảo là **30-40 trang kể cả phụ lục**, không phải hạn mức phải đạt bằng mọi giá.

Giữ Times New Roman cỡ 13, Word Equation chỉnh sửa được, nguồn công thức và giải thích ký hiệu. Không giảm font hoặc bỏ nội dung cần để hiểu kết luận nhằm ép số trang. Báo cáo hiện hành có 62 trang. Phần có thể rút gọn chủ yếu là bảng chi tiết dài, trang bảng ngắn và các ngắt section chưa hợp lý.

## Căn cứ biên tập

Đọc lần lượt AUDIT_STATUS.md và EXISTING_RESULTS.md. Số liệu chính hiện hành là **22 cao hơn / 20 thấp hơn / 20 chưa bác bỏ / 1 không kiểm định**. Bảng lịch sử 22/21/20 được giữ để truy vết, không thay số hiện hành.

Gamma bổ sung so 0,95 và 0,99 với **0,90**, không phải với 1 hoặc checkpoint main 0,99. Các họ kiểm định được hiệu chỉnh riêng theo phạm vi phân tích, không khẳng định chúng độc lập thống kê.

Giữ tên thành viên và giảng viên hướng dẫn **Thạc sĩ Phan Trung Phát**. Không tự thêm phân công hoặc đánh giá mức đóng góp khi chưa có thông tin của nhóm.

## Mục lục và ngân sách trang tham khảo

| Phần | Số trang tham khảo | Nội dung cần giữ |
|---|---:|---|
| Bìa và mục lục | 2 | Thông tin nhóm, giảng viên, mục lục tự động |
| 1. Câu hỏi nghiên cứu và kết quả nổi bật | 1 | Phạm vi mô phỏng, tổng kết kiểm định và ngưỡng thực tiễn |
| 2. Hệ thống, dữ liệu và mô hình | 3 | Ví dụ hai node, FIFO/retry, split, compact58, runtime và proxy |
| 3. Thuật toán, công thức và metrics | 4-5 | 12 heuristic, đối chứng tinh chỉnh, ba DRL, ký hiệu, đơn vị và nguồn |
| 4. Protocol và thống kê | 2-3 | Validation, khóa lựa chọn, 10 seed × 500 workload, CI/Holm và W7 |
| 5. Kết quả chính và đánh đổi | 4-5 | Bảng tổng, Base/R0,5/T600/OL, chất lượng, thời gian và tail |
| 6. External và nghiên cứu bổ sung | 3 | Tái sử dụng mạch, frozen/retuned, tóm tắt các họ auxiliary |
| 7. Queue, downtime và cooperative | 2 | Đối chứng, WAIT, fallback, arbiter và giới hạn của kết quả thăm dò |
| 8. Aer và giới hạn vật lý | 2 | Ba panel riêng, bốn luật chọn backend, giới hạn của 17/18 và 19,95 |
| 9. Giới hạn và kết luận | 1 | Kết luận đúng phạm vi, giữ kết quả bất lợi và chưa xác định |
| Tài liệu tham khảo | 2 | Nguồn sơ cấp, định danh tài liệu và vị trí công thức |
| Phụ lục chọn lọc | 6-8 | Ma trận, đối chứng theo case, thông số và hình đường học cần thiết |

Tổng dự kiến khoảng 32-39 trang, còn tùy bảng/hình và kết quả render. Nếu bảng cần thêm trang để đọc được, ưu tiên tính rõ ràng. Không khẳng định đã đạt mục tiêu trước khi dựng và kiểm PDF.

## Nội dung nên giữ ở đâu

| Nhóm | Phần chính | Phụ lục hoặc gói bằng chứng | Lý do |
|---|---|---|---|
| Ma trận 21 × 15 | Bảng tổng kiểm định và giải thích winner theo mean | Phụ lục chia ba bảng dọc, mỗi bảng năm policy, giữ đủ 21 case. CSV đầy đủ trong gói | Tránh ép 15 cột vào A4 |
| Main63 | Tổng theo DRL và bốn case trọng tâm, có delta/CI/p/nhãn cần cho lập luận | Có thể tách ba bảng 21 case theo DRL trong phụ lục. Toàn bộ 63 hàng ở CSV | Giữ kết quả âm/N/A nhưng tránh lặp bảng trong thân |
| SelectedBaseline | Giải thích 68 ứng viên và cách chọn validation; ví dụ minh họa | Bảng 21 case ghi tên, m, lambda và score. Raw-ID/hash ở gói | Tránh hiểu nhầm chọn max test hoặc chỉ so ba heuristic đơn giản |
| Metrics và tail | Hai bảng dọc: score/F/f_rel và mean T/mean p95/mean p99 ở bốn case | Mean/SD hai trục và số liệu đầy đủ ở CSV | Người đọc thấy đánh đổi, không cần mở CSV để hiểu kết luận |
| 195 phép so auxiliary | Bảng bảy họ, đối chứng, chiều delta, cỡ mẫu và ngân sách. Chọn ví dụ có câu hỏi rõ, giữ cả dấu có lợi và bất lợi | Toàn bộ 195 hàng và provenance ở gói. Không chép cả danh sách vào phụ lục Word | Giảm phần liệt kê nhưng vẫn kiểm chứng được |
| 12 đối chiếu retrained–frozen | Nếu dùng, trình bày một bảng gọn theo thuật toán/điều kiện và nhấn mạnh hậu kiểm | CI, seed, fingerprint, config và raw-ID đầy đủ ở gói | Không hòa vào main63, không bỏ caveat khác nguồn driver |
| External | Số mạch sau lọc và tổng kết frozen/retuned, kèm vài case tiêu biểu | Full case/CI/p/raw-ID ở CSV | 500 workload không phải 500 mạch độc lập |
| Queue/downtime/cooperative | Bảng bảy contrast cùng một bảng ngắn về control/arbiter | Provenance và thông số chi tiết ở gói. Expanded120 chưa evaluation không đưa kết luận | Đúng phạm vi thăm dò, không gọi là MAPPO hoặc chứng minh multi-agent tốt hơn |
| Aer | Bảng phân biệt ba panel và bảng bốn luật chọn backend trên 18 cặp | Đủ 36/60/360 cấu hình và summary theo family/backend/width ở CSV | 17/18 không vượt luật cố định Perth. Không gộp metric khác định nghĩa |
| Learning curves | Một hình 2 × 2 cho Base/R0,5/T600/OL nếu nhãn còn đọc được | Một số nhóm width/node/budget/reward trong phụ lục. Bảy hình đã có và CSV đầy đủ trong gói | Giữ panel validation, mean ± SD của 10 seed, không thay bằng test curve |
| Chi phí | So main+tuning cùng phạm vi: 67,26M với 875,10M. Tách pilot/auxiliary/extension | Metadata từng job và thời gian ở CSV | Không so tổng khác phạm vi hoặc gọi worker time là elapsed |
| Nguồn công thức | Tên tài liệu, mục/công thức, giải thích ký hiệu và đơn vị trong phần phương pháp | Hash, đường dẫn dài và hàm thực thi ở gói. Bảng truy vết ngắn trong phụ lục nếu cần | Rút chi tiết kỹ thuật nhưng không mất ý nghĩa hoặc nguồn |

## Những câu cần thể hiện rõ

- W7: kiểm định t theo seed không xác định khi độ phân tán bằng 0. `p_for_holm = 1` là slot bảo thủ, không phải p-value hợp lệ. Không bác bỏ H0 không chứng minh tương đương.
- T600: DQN có score cao hơn nhưng mean T và mean p99 episode cao hơn baseline. Base và R0,5 cũng có mean p99 của DQN cao hơn. Bảng tail mới không có kiểm định riêng nên không gắn nhãn ý nghĩa thống kê.
- F/f_rel là proxy, khác state fidelity và Z-success. Mean p99 episode khác p99 của toàn bộ task gộp chung.
- Aer: proxy có readout, proxy gate-only và luật luôn chọn Perth cùng khớp 17/18 trên panel hai fake backend. Không có bằng chứng proxy vượt luật cố định này.
- 12 đối chiếu retrained–frozen dùng cùng điều kiện đánh giá, HP và ngân sách cấu hình nhưng khác nguồn driver huấn luyện. Đây là mô tả hậu kiểm, không phải ablation nhân quả một yếu tố.
- Bộ cũ đã có nghiên cứu bổ sung. Ô chưa hạch toán đủ không được hiểu là chưa thực hiện hoặc bằng 0.
- Truy CLOPS/19,95 tới code QSimPy không xác thực nguồn đo phần cứng. Aer không tự kiểm chứng runtime.
- Historical test đã được xem. Đổi workload seed không tạo một tập test mù mới; external cũng tái sử dụng ít mạch sau lọc.

## Quy tắc bố cục Word cho lượt chỉnh sửa sau

- A4 dọc là chủ đạo. Chia bảng theo nhóm cột, policy hoặc DRL trước khi dùng trang ngang. Chỉ giữ trang ngang nếu chia bảng làm mất quan hệ cần đọc.
- Xóa page break/section break thừa. Giữ section khi thật sự cần đổi hướng giấy hoặc header/footer. Gộp bảng ngắn với phần giải thích, tránh một trang chỉ vài dòng.
- Chỉ dùng Heading cho tiêu đề thật. Dùng keep-with-next cho tiêu đề và chú thích. Không để tiêu đề đứng riêng hoặc phụ lục bắt đầu ở cuối trang hình.
- Lặp header bảng khi sang trang, tránh cắt hàng. Căn số và đơn vị nhất quán. Dùng tên hiển thị ngắn cùng bảng ánh xạ identifier, không bẻ identifier tùy tiện.
- Gộp hình theo câu hỏi, giữ nhãn, trục và vùng tô đọc được. Vùng tô là SD giữa seed nếu nguồn ghi như vậy, không tự đổi thành CI.
- Giữ Equation native. Định nghĩa từng ký hiệu/chỉ số/tập chỉ số và đơn vị sát công thức. Phân biệt công thức kế thừa, phần thích nghi và phần nhóm tự thiết kế. Không dùng một nguồn chung cho chi tiết nguồn đó không hỗ trợ.
- Phần chính phải tự đủ để hiểu kết luận. Chuyển chi tiết truy vết sang gói bằng chứng, không chuyển cả phần giải thích quan trọng ra ngoài báo cáo.
- Sau biên tập mới cập nhật TOC/PAGE/cross-reference, render và kiểm toàn bộ trang. Bản PDF hiện tại không chứng nhận phân trang cho bản đã sửa tiếp.
