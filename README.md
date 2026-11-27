# Quantum Cloud Task Placement

Đồ án học phần **NT409 — Quantum Computing and Applications**, Project 6: **Task Placement Policies: Heuristics versus Deep Reinforcement Learning**.

**Giảng viên hướng dẫn:** Thạc sĩ Phan Trung Phát.

| Thành viên | MSSV |
|---|---|
| Nguyễn Đăng Khoa | 24520820 |
| Nguyễn Thành Nghĩa | 24521147 |
| Hoàng Xuân Đồng | 23520297 |

Nhóm nghiên cứu bài toán phân bổ tác vụ lượng tử trực tuyến, so sánh heuristic với học tăng cường sâu trên cùng điều kiện mô phỏng. Mục tiêu là xác định điều kiện áp dụng và các đánh đổi giữa thời gian hoàn thành và chất lượng ước lượng.

## Trạng thái thực nghiệm

Báo cáo và demo hiện hành trình bày **bộ kết quả lịch sử**. Bộ thực nghiệm mở rộng bắt đầu ngày 23/11/2026 đang được thực hiện; chưa dùng các kết quả tạm thời để thay thế kết luận trong báo cáo. Hướng dẫn chạy, dừng an toàn và tiếp tục bộ mới nằm trong [REBUILD_HANDOFF.md](docs/REBUILD_HANDOFF.md). Chỉ cập nhật nội dung thực nghiệm sau khi hoàn tất kiểm tra artifact và tổng hợp kết quả.

Bộ mới sử dụng dữ liệu CSV canonical, observation compact58 và replay buffer 50.000 phần tử. Đánh giá trên nhóm dữ liệu lịch sử vẫn mang tính hồi cứu; tập mạch MQT bổ sung được báo cáo riêng, không gọi toàn bộ nghiên cứu là đánh giá trên một tập test chưa từng được xem.

## Bản hiện hành

Báo cáo duy nhất dùng để chốt nội dung: [NT409_Project6.docx](docs/release_20261118/NT409_Project6.docx).
Các bản báo cáo trước được lưu trong archive/snapshot lịch sử ngoài cây tài liệu hiện hành. Bản PDF tương ứng chưa được nghiệm thu; cần cập nhật mục lục, trường tham chiếu và rà bản xuất trước khi nộp.

Demo chính: [mở docs/demo/demo.html](docs/demo/demo.html), có case thắng cục bộ và case thua. [Hướng dẫn demo](docs/DEMO_GUIDE.md).
Khôi phục source → evidence → overlay: [HANDOFF.md](docs/HANDOFF.md).
Danh mục dọn dẹp duy nhất: [CLEANUP_CATALOG.json](results_summary/cleanup_20261119/CLEANUP_CATALOG.json).

T-test chính dùng 10 mean chênh lệch training seed, điều kiện trên 200 workload cố định. CI crossed bootstrap theo seed và workload chưa hiệu chỉnh; p đã Holm63. Test đã được xem trong phát triển: đây là phân tích hồi cứu, không phải xác nhận trên test mù mới. Sensitivity chỉ dùng hai seed và năm workload validation, không chứng minh robustness rộng hoặc nguồn đo vật lý.

```bash
conda activate nt409-v2
python -m pip install -r requirements-report.txt
python -m pip check
python -m unittest discover -s tests -v
python scripts/check_delivery.py --models
python scripts/validate_release_artifacts.py
python scripts/build_speed_table.py --output /tmp/nt409_speed_table.csv
python scripts/build_review_tables.py --out results_summary/local_rebuild
# Tùy chọn: inference demo mới; không train hoặc full evaluation:
python scripts/demo_saved_models.py --cases rate_r0.5 tasks_t600 --out results/local_demo
```

Trong VS Code: **Python: Select Interpreter**, chọn môi trường có cùng `sys.executable` như terminal đã kiểm.
Công cụ báo cáo cần distribution `python-docx==1.2.0` (import `docx`) và `lxml==6.1.3`; không cài package `docx`.
Không commit đường dẫn interpreter cá nhân. Chưa có selector interpreter trong `.vscode/settings.json`; file riêng của nhóm được giữ nguyên.
LibreOffice/UNO là môi trường render riêng, không phải dependency train. Các script render/repair thất bại đã chuyển sang archive ngoài repo; xem danh mục dọn dẹp. Không dùng lại để ghi đè DOCX hiện hành.

So sánh heuristic và DRL trên cùng môi trường đặt tác vụ lượng tử trực tuyến, cùng thông tin đầu vào, reward và workload. Mục tiêu là xác định **điều kiện nào DRL có lợi**, không giả định trước DRL luôn thắng.

Trong các bảng, **PPO** là tên rút gọn của **MaskablePPO**.

## Kết quả chính của bộ lịch sử

Đợt thực nghiệm ngày 09/11/2026 đã hoàn thành **108 lượt tuning + 630 lượt train chính**. Có 21 kịch bản, 3 DRL, 10 training seed/cặp case–thuật toán, 200 test workload/model; tổng cộng 126.000 dòng đánh giá DRL chính.

| So sánh với baseline chọn trên validation | Thắng sau Holm | Thua | Chưa bác bỏ H₀ |
|---|---:|---:|---:|
| PPO | 0 | 11 | 10 |
| DQN | 2 | 5 | 14 |
| DDQN3 | 1 | 6 | 14 |

DQN/DDQN3 thắng tại `rate_r0.5` với Δ score +0,00742/+0,00785. DQN có thêm một chiến thắng ở `reward_legacy`, thuộc mục tiêu khác. **Chưa có bằng chứng DRL vượt heuristic tinh chỉnh một cách tổng quát.** Không bác bỏ H₀ không chứng minh tương đương.

| Base | Score trung bình | T trung bình (giây mô phỏng) |
|---|---:|---:|
| Baseline chọn trên validation | 0,76297 | 12,07 |
| DQN | 0,76246 | 15,17 |
| DDQN3 | 0,75914 | 16,12 |
| PPO | 0,75412 | 16,14 |
| GreedyFlow | 0,68957 | 9,32 |

Các bảng truy vết ở [`results_summary/`](results_summary/). Hình learning curve dùng đúng workload validation cho agent và baseline.

![Learning curve base](results_summary/figures/learning_base.png)

## Bài toán và giả định của bộ được báo cáo

- FIFO trên từng QPU, một tác vụ được đặt ở mỗi quyết định; action masking loại node không đủ qubit.
- Observation có `5 + 10N` chiều (55 chiều khi N=5), gồm task, sức chứa/chất lượng node, hàng đợi và ước lượng exec/fidelity tương đối.
- `exec = transpiled_depth × shots / D1CPS`, với `D1CPS = CLOPS × 19.95` là phép quy đổi của mô hình.
- Proxy `F` là tích `(1-error)` theo số cổng/phép đo và lỗi median theo node; `f_rel = F / max_feasible(F)` được tính trong log space.
- Reward chính: `f_rel − beta × log1p(T/t_max)/log(2)`, beta=1, t_max=120s. Score còn trừ penalty reschedule. Hai ablation dùng cost thời gian clipped/linear; không so raw score giữa các reward như cùng mục tiêu.
- Heuristic và agent có cùng thông tin hiện tại. Exec/f_rel chính xác theo simulator; không phải dự báo bất định phần cứng thực. Observation tóm tắt hàng đợi chưa được chứng minh là trạng thái Markov đầy đủ.

## Dữ liệu

Dataset QSimPy chứa đặc trưng MQT Bench đã transpile cho các lớp ibmq7/16/27/127. Gộp hai CSV nguồn rồi chia theo **(họ thuật toán, độ rộng)**, giữ mọi bản ghi cùng nhóm trong một tập:

| Tập | Bản ghi | Nhóm |
|---|---:|---:|
| Train | 45.236 | 444 |
| Validation | 7.334 | 72 |
| Test | 7.430 | 72 |

Các nhóm không giao nhau. Đây là test trên cặp thuật toán–độ rộng chưa thấy; **chưa phải họ thuật toán hoàn toàn mới**. Test đã được xem trong quá trình phát triển, không phải nghiên cứu mù đăng ký trước. Các bản ghi lặp không phải các ứng dụng độc lập.

Calibration là snapshot tĩnh từ IBM Qiskit fake backends. CLOPS/QV và mô hình runtime là tham số mô phỏng; không gọi toàn bộ dữ liệu là phép đo thật trên QPU. Đặc trưng scheduler theo lớp sức chứa, chưa transpile riêng cho từng topology node.

## Các chính sách

12 heuristic: Random, RoundRobin, DRLQ_GreedyWait, FastestNode, BestFidelity, GreedyWait, LeastQueue, GreedyFlow, HybridQueueSpeed, HybridFidelityQueue, HybridEfficiencyRatio, GreedyScore.

`SelectedBaseline` chọn trên 100 workload validation từ 12 heuristic + 30 cấu hình GreedyScoreTuned, rồi đóng băng khi test. Lưới m={1,1.5,2,3,4,6}, lambda={0,0.25,0.5,1,2}; mục tiêu `f_rel − m*beta*cost(T) − lambda*exec/t_max`.

DRL: MaskablePPO (sb3-contrib), DQN và DDQN3 (PyTorch). DDQN3 kết hợp Double, Dueling và 3-step; không phải đầy đủ Rainbow. MLP 128×128. Tuning 4 ứng viên/algorithm ×3 seed ×3 anchor, 20k bước/lượt, validation-only. Cấu hình chọn: PPO lr=3e-4/clip=.2; DQN/DDQN3 lr=5e-4/gamma=.9. Tuning ngắn và lưới nhỏ là giới hạn.

DRLQ_GreedyWait là đối chứng capacity-unaware chẩn đoán reschedule; không tuyên bố tái hiện đầy đủ baseline DRLQ.

## Ma trận thực nghiệm

Base: 5 node, width≤27, 60 task, Poisson .2 task/s, 1024 shots, 100k bước.

| Trục | Các mức gồm base |
|---|---|
| Width cap | 7 / 16 / 27 / 50 qubit |
| Nodes | 3 / 5 / 10 |
| Tasks/episode | 20 / 60 / 120 / 300 / 600 |
| Arrival rate | .05 / .1 / .2 / .5 / 1 task/s |
| Training steps | 20k / 50k / 100k / 300k |
| Interaction | wide_busy: width50, tasks300, rate.5, hai node127; overload: tasks600, rate1 |
| Reward | log1p / legacy_clip / linear |

OFAT tái sử dụng base một lần, cộng interaction và reward thành 21 case; không phải full factorial. Các case train riêng. OOD giữ nguyên model base: 1 ID +7 shift (rate, task, width, burstiness, calibration drift, node slowdown).

## Thống kê và giới hạn diễn giải

- Test workload seed 30000–30199 ghép cặp giữa policy; training seed 0–9.
- CI 95% crossed bootstrap 5000 mẫu lấy lại cả seed và workload; CI chưa hiệu chỉnh đa so sánh.
- T-test trên 10 trung bình seed, có điều kiện trên 200 workload cố định; Holm chung 63 so sánh chính. CI và p-value có phạm vi bất định khác nhau.
- SD giữa training seed tách khỏi SD workload; p95/p99 là trung bình percentile của từng workload, không phải percentile gộp task.
- OOD dùng baseline đã chọn ở base rồi đóng băng. “Best heuristic on OOD” là tham chiếu hậu nghiệm, không phải baseline được chọn trên validation.
- Importance là permutation theo nhóm feature, không chứng minh quan hệ nhân quả; features có thông tin dư thừa.
- Đã bổ sung feature ablation có retraining và beta cho DQN; chưa có ablation từng thành phần DDQN3, masking, node_static hoặc beta PPO/DDQN3; chưa đo thời gian cloud end-to-end hay chạy QPU thật.

## Aer và liên hệ Lab 01

360 cấu hình: Perth/Lagos/Nairobi × n=2..7 × GHZ chain/star × optimization0/2 × seed409..413, 8192 shots. n=2 là Bell, chain/star khi đó trùng mạch.

Bộ số liệu Aer được phân tích là ** `quantum_validation_repaired/`**: density_matrix, một luồng, timeout 120s/cấu hình, checkpoint riêng; xác minh cổng native và lỗi theo physical tuple. `scripts/repair_quantum.py` giữ ở repo root.

Success trong cơ sở Z là tần suất `00...0` hoặc `11...1`; **không đồng nhất fidelity trạng thái hay chứng nhận entanglement**. Wilson CI chỉ bao gồm nhiễu lấy mẫu shots. MAE so với success: layout .01794, median .03963 gộp 360 cấu hình; median tốt hơn tại Perth/Nairobi, layout tốt rõ ở Lagos. Kiểm tra hạng trên 3 backend chỉ có tính khám phá. Aer nhỏ chưa thay mô hình median trong scheduler.

## Cài đặt

Môi trường chạy chính: Python 3.12; các phiên bản thư viện ở `requirements.txt`. Dùng CPU và giới hạn luồng khi so timing.

```bash
conda create -n nt409-v2 python=3.12 -y
conda activate nt409-v2
python -m pip install -r requirements.txt
python experiments/official.py --check
```

Tên conda `nt409-v2` chỉ là tên môi trường đã dùng, không phải phiên bản đồ án. Không thay thư viện/source trong khi train; fingerprint kiểm tra code, data, config và runtime.

## Dùng kết quả đã có

Repo chứa code và bảng/hình gọn ở `results_summary/`; kết quả đầy đủ/model được giữ ngoài Git thông thường. Sau khi tải gói có model, khôi phục cấu trúc:

```text
results/official/
  selected_config.json
  protocol_fingerprint.txt
  ladder/base/case_config.json
  ladder/base/baseline_selection.json
  ladder/base/PPO_seed0/model.zip
  ladder/base/DQN_seed0/model.pt
  ladder/base/DDQN3_seed0/model.pt
  ... các seed và case khác ...
  ladder/tables/ood_per_workload_base.csv
```

Gói `official_return_20261109_070458.zip` **không chứa trọng số**; dùng backup `official_with_models_*.tar.gz` để phục hồi model. Chưa có URL model được xác minh trong repo: không coi clone là đã có pretrained weights.

## Phân tích bổ sung trước hạn nộp

`scripts/supplementary.py` ở root để không đổi fingerprint của core đã train. Không huấn luyện lại; không ghi đè `results/official`. Mỗi lần tạo output có timestamp riêng.

```bash
# Smoke trên model thật: base, 2 seed, 3 workload; OOD vẫn dùng đủ 10×200 dữ liệu có sẵn.
bash scripts/run_supplementary.sh --cases base --n-seeds 2 --workloads 3 --timing-states 5 --timing-repeats 2 --bootstrap 1000

# Đợt đầy đủ: bốn case tiêu biểu, 10 seed, 200 workload.
bash scripts/run_supplementary.sh --n-seeds 10 --workloads 200 --bootstrap 5000

# OOD riêng không cần model; đọc kết quả đã lưu.
bash scripts/run_supplementary.sh --mode ood --bootstrap 5000
```

Output chính:

| File | Ý nghĩa |
|---|---|
| `diagnostics_summary.csv` | Score, T, wait, exec, F theo policy/case, tổng hợp từ từng seed |
| `node_allocation_summary.csv` | Tỷ lệ chọn node, tổng exec được giao, mean width/wait/f_rel và bất đồng với baseline |
| `decision_traces.csv` | Trace seed0 và heuristic trên hai workload đầu; baseline action tính tại trạng thái agent, không phải counterfactual dài hạn |
| `decision_latency_per_seed.csv` | Mean/median/p95 của policy call từng seed, batch1, warmup, CPU một luồng |
| `observation_latency.csv` | Thời gian dựng observation, báo riêng với policy call |
| `ood_inference.csv` | CI crossed bootstrap + conditional seed t-test/Holm trên họ bổ sung 24 so sánh ID/OOD |
| `protocol.json` | Tham số, nền tảng và hash đầu vào/script |

Timing dùng cùng trạng thái trên quỹ đạo baseline, xáo thứ tự đo policy, không gồm load model hay cập nhật simulator; không gọi là độ trễ cloud end-to-end. Tổng exec được giao không phải utilization theo thời gian; muốn utilization cần thêm mẫu số thời gian quan sát. Không sửa kết luận 63 kiểm định chính bằng p-value của họ OOD khác. Ví dụ PPO-ID có thể qua Holm24 mà không qua Holm63 do số so sánh khác nhau.

## Tái tạo từ đầu khi cần

Phần này mô tả cách tái tạo bộ lịch sử, tách biệt với bộ mở rộng đang chạy. Không ghi kết quả tái tạo vào thư mục kết quả gốc. `scripts/run_experiments.sh`/`experiments/official.py` lưu giao thức lịch sử, có stage Aer cũ; stage đó chưa được thay đổi để bảo toàn fingerprint. Đường Aer hoàn tất thực tế là script sửa độc lập tại root.

Có thể tái tạo phần classical với cấu hình siêu tham số đã chọn, **không chạy lại tuning**, tại một root mới:

```bash
python experiments/run_ladder.py --config results_summary/selected_config.json --out results/reproduction/ladder --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 4
python experiments/report.py --root results/reproduction/ladder --n-val 100 --bootstrap 5000
python experiments/summarize_metrics.py --root results/reproduction/ladder
python experiments/explain.py --root results/reproduction/ladder --case base --repeats 3
python experiments/ood.py --root results/reproduction/ladder --case base
```

Để lặp nguyên giao thức tuning108, xem `experiments/official.py` và `configs/official.json`; không thay root lịch sử đang lưu kết quả. `scripts/repair_quantum.py` hiện giả định working directory là repo và root `results/official` đã có 630 run; không chạy trên một root khác mà chưa điều chỉnh giao thức. Đây là giới hạn điều phối hiện tại, không phải một lệnh tái tạo end-to-end duy nhất.

## Lưu trữ và nguồn tham khảo

Commit code, cấu hình và bảng/hình gọn. Giữ checkpoint đầy đủ, raw results và backup ngoài Git thông thường; phát hành model qua GitHub Releases hoặc Git LFS khi cần, kèm checksum, cấu hình và hướng dẫn tải. Không commit `.env`, credential, conda environment, cache hay log dài. Quyền sử dụng dataset/mã nguồn kế thừa phải tuân theo giấy phép nguồn; không tự nhận toàn bộ là dữ liệu/mã do nhóm tạo.

- DRLQ: https://arxiv.org/abs/2407.02748
- QFOR: https://arxiv.org/abs/2508.04974
- QSimPy và dataset: https://github.com/Cloudslab/qsimpy ; https://arxiv.org/abs/2405.01021
- MQT Bench: Quantum 7, 1062 (2023).
- Lab 01 và đề Project 6, học phần NT409, UIT, 2026.


## Protocol, nguồn và tài liệu hiện hành

[Protocol/bản đồ bằng chứng](docs/STUDY_PROTOCOL.md) gom bộ chính, OOD frozen/retuned, feature, beta, gamma, Aer và sensitivity. [Nguồn mô hình](docs/MODEL_PROVENANCE.md), [bố cục repo](docs/REPOSITORY_LAYOUT.md), [khôi phục/bàn giao](docs/HANDOFF.md).

Hồ sơ review/checklist/DOCX cũ đã archive ngoài repo theo CLEANUP_CATALOG.json; không cần chúng để chạy demo/test/validator. Bản PDF đã nộp và raw/checkpoint vẫn giữ trong evidence. Không dùng nguồn DOCX lịch sử để ghi đè báo cáo hiện hành.

![Sơ đồ tổng quan](docs/system.svg)

Nguồn chỉnh sửa: docs/system.dot. Sơ đồ tổng quan không thay thế protocol chi tiết; Aer chạy riêng, không quyết định reward scheduler.
