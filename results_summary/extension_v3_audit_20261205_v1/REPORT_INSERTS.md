# Nội dung có thể đưa vào báo cáo sau kiểm toán

Đọc RESULTS_REVIEW.md cùng CSV. Không tự đưa kết luận chưa kiểm định hoặc gộp short/long với main63.

Bộ mở rộng dài đã huấn luyện 180 trajectory, mỗi trajectory đạt1.000.064bước, trên ba kịch bản và10seed mỗi nhóm. SJF-PPO cao hơnFIFO-PPO vềscore ởcảba case. Huấn luyệnPPO trongdowntime chưa tạo cải thiện cóýnghĩa soPPOFIFO frozen. Local bids không cho bằng chứng tốt hơn global hoặc categorical. Đối chứngheuristic mạnh vẫn có kết quả thuận lợi hơn phần lớn policy.

PanelAer gồm636cấu hình duy nhất,106mạch nguồn,3fakebackend và2layout. FixedPerth được chọn trênvalidation có accuracy/regret mô tả tốt hơn các proxy thử trênconfirmation. Đây là kết quả âm cóýnghĩa đối với giới hạnproxy, không phải lýdo tìm thêm panel để ép proxy thắng. Aer giữ riêng khỏi scheduler vàkhông xácthực runtime phầncứng.

Khi biên tập, báo đủ delta/CI/p_Holm và ngưỡng0,005 ởcảhai phía. Giữ meanrepeat trước thốngkêseed, không gọi500workload là500mạch độc lập. Shortdeterministic kháclongstochastic nên không quy cải thiện chỉcho tăngbudget. Không sửa kếtquả main22/20/20/1.
