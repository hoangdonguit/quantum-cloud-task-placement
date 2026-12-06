"""Write readable Vietnamese review and verify the evidence ZIP, after build_review.py."""
from pathlib import Path
import hashlib,json,zipfile
import pandas as pd
O=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def table(f):
    f=f.copy()
    for k in f.select_dtypes('number'):f[k]=f[k].map(lambda x:f'{x:.6g}')
    return '| '+' | '.join(f.columns)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in f.itertuples(index=False,name=None))+'\n'

c=pd.read_csv(O/'recomputed/summary/long/comparisons.csv');m=pd.read_csv(O/'priority_metrics.csv')
text='''# Kết quả tải cao v4b đã kiểm toán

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

'''+table(c[['policy','scenario','control','control_scenario','delta','ci_lo','ci_hi','p_holm','label']])+'''
SJF cao hơn FIFO về score với delta +0,794494, CI [0,744075; 0,850684], p sau Holm khoảng 4,78×10⁻¹⁰. Đây là so hai agent được train và đánh giá riêng dưới hai discipline, không phải chỉ thay hàng đợi cho cùng checkpoint.

Train trong downtime có delta +0,015339 so với PPO FIFO frozen, nhưng CI [−0,056703; 0,084331] và p=0,7004. Chưa đủ bằng chứng cải thiện.

Local − Global là +0,000343, Local − Categorical là −0,002565. Cả hai chưa bác bỏ H0 và point estimate không đạt ngưỡng 0,005. Không có bằng chứng local bids vượt các control trong điều kiện này.

Tất cả tám phép so với baseline đều thấp hơn có ý nghĩa thống kê và độ lớn vượt 0,005. SJF tốt hơn FIFO không có nghĩa PPO SJF đã vượt heuristic SJF được chọn bằng validation. Giữ toàn bộ kết quả bất lợi này.

## Metrics và đánh đổi

Bảng sau lấy trung bình repeat, rồi cân bằng training seed và workload. T, wait, exec, p95 và p99 có đơn vị giây. p95/p99 là trung bình phân vị trong từng episode, không phải phân vị của tất cả task gộp chung. F, f_rel và score không có đơn vị. Fallback và WAIT là số lượt mỗi episode, không tự gọi là tỷ lệ. Các metric ngoài score ở đây là mô tả, không tự gắn ý nghĩa thống kê.

'''+table(m)+'''
PPO SJF có f_rel trung bình khoảng 0,7703, cao hơn baseline SJF khoảng 0,7268. Tuy nhiên T trung bình của PPO khoảng 218,73 giây, cao hơn baseline khoảng 174,13 giây, và score thấp hơn. Đây là một đánh đổi chất lượng/thời gian, không thể kết luận chỉ từ một metric.

Trong FIFO, local/global/categorical có T trung bình khoảng 692–696 giây, trong khi baseline khoảng 323,67 giây. Chênh lệch score lớn đi cùng các khác biệt thời gian và chất lượng. Không suy ngược chính xác score từ mean T và mean f_rel.

SD giữa seed và SD workload của trung bình qua seed được lưu riêng trong metrics_mean_sd.csv. Với heuristic cố định, SD training seed không áp dụng; không thay giá trị thiếu bằng 0.

## Thời gian, giới hạn và việc tiếp theo

Wall time từ bắt đầu đến hết evaluation khoảng 3,869 giờ, tức 3 giờ 52 phút. Training qua ba phase mất khoảng 2,23 giờ; evaluation khoảng 1,60 giờ. Đây là elapsed với sáu worker, không phải tổng worker time hay CPU time. Các phase không ghi nhận failure.

V4b là nghiên cứu thăm dò sau khi đã xem kết quả v3, tái sử dụng nhóm mạch và seed. Không gọi đây là xác nhận mù mới. V3 dùng 1M bước, v4b dùng 500k nên không quy chênh lệch trực tiếp giữa hai bộ riêng cho arrival rate. Các đối chiếu trong v4b vẫn ghép cặp và cùng ngân sách.

Local bids dùng actor chia sẻ tham số, critic toàn cục và arbiter tập trung; không gọi là MAPPO. Các control khác thông tin, số tham số và cơ chế hành động nên không quy mọi khác biệt cho riêng đa tác tử. Observation vẫn được khai báo quan sát một phần. Downtime schedule cố định, calibration tĩnh và chưa xác thực runtime/CLOPS/19,95 bằng phần cứng.

Bộ chính 22/20/20/1 và kết quả v3 không thay đổi. Không cần chạy lại để đủ thiết kế v4b. Bước tiếp theo là biên tập nội dung và demo dựa trên các bộ bằng chứng tách biệt. Chưa chỉnh DOCX/PDF, chưa stage, commit hoặc push.
'''
(O/'RESULTS_REVIEW.md').write_text(text)
(O/'REPORT_INSERTS.md').write_text(text)
(O/'README.md').write_text('''# Gói bằng chứng tải cao v4b

Đọc RESULTS_REVIEW.md trước, dùng REPORT_INSERTS.md để biên tập báo cáo. Kết quả v3 và main lịch sử giữ riêng, không trộn họ Holm.

Nguồn gốc: results/extensions_20261205_highload_v4b. Bộ này đủ 60 model, 180 checkpoint tại các mốc và 86 tệp evaluation. checks/VERIFIED.json ghi phạm vi kiểm thực tế. FINAL_CHECKS.json ghi kiểm thống kê.

## Tái tạo

Dùng môi trường nt409-v2 và repo gốc. Chạy verify_saved.py --repo /path/repo --root /path/v4b --out /new/checks. build_review.py dùng đường dẫn output cố định và từ chối nếu recomputed đã tồn tại, nên đổi đích trong bản sao khi tái tạo. Sau build_review.py chạy finalize_package.py để tạo bản diễn giải và ZIP hiện hành. summary_engine_v3.py là bản tham chiếu của engine tính bảng được dùng; không chạy trực tiếp như runner campaign.

highload_500k.py và manage.py là bản sao tham chiếu; để vận hành cần dùng bản tại scripts/extension_v4 trong repo. RUN_COMMANDS.sh là danh mục lệnh, không chạy cả file liên hoàn.

## Phụ thuộc ngoài ZIP

ZIP không chứa checkpoint weights, bank NPZ hoặc toàn bộ raw. Tái tính từ raw cần thư mục campaign gốc, corpus parent, calibration và code được chỉ bởi metadata/PROTOCOL_LOCK.json. checks/raw_checks.csv và checkpoint_checks.csv lưu đường dẫn/hash. Đây là gói hỗ trợ biên tập và truy vết, không phải backup đầy đủ độc lập. Không tuyên bố có backup ngoài máy.

CSV giữ độ chính xác gốc. Bảng Markdown chỉ làm tròn để đọc. Chưa chỉnh DOCX/PDF, không có thực nghiệm mới trong lượt kiểm toán.
''')
files={str(p.relative_to(O)):sha(p) for p in O.rglob('*') if p.is_file() and p.name not in ['MANIFEST.json','SHA256SUMS'] and p.suffix not in ['.zip','.pyc'] and '__pycache__' not in str(p)}
(O/'MANIFEST.json').write_text(json.dumps({'version':'v4b-audit-v1','source_root':'results/extensions_20261205_highload_v4b','files':files},indent=2)+'\n')
files['MANIFEST.json']=sha(O/'MANIFEST.json');(O/'SHA256SUMS').write_text(''.join(f'{h}  {p}\n' for p,h in sorted(files.items())))
archive=O/'NT409_highload_v4b_audited_20261205.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in list(files)+['SHA256SUMS']:z.write(O/p,p)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for p,h in files.items():assert hashlib.sha256(z.read(p)).hexdigest()==h
print('ZIP verified:',archive,'SHA256:',sha(archive),'bytes:',archive.stat().st_size)
