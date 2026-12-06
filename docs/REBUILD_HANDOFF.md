> Ghi chú cập nhật 05/12: tài liệu này giữ nhật ký kỹ thuật theo thời điểm, không phải trạng thái kết quả hiện tại. Expanded120 đã evaluation, v3/v4b đã kiểm toán. Xem [bàn giao hiện hành](current/HANDOFF.md). Các đường dẫn backup/ lịch sử đã được ánh xạ ra recovery ngoài repo trong MOVED_FILES.csv. Không dùng các câu “chưa evaluation” bên dưới làm trạng thái hiện hành.

# NT409 rebuild — bàn giao chạy dài ngày 23/11/2026

## Trạng thái hiện tại

Đã nghiệm thu đủ27pilot MQT, mỗi run1Mstep; không cần train lại pilot theo các kiểm tra artifact. Budget chung được chọn đúng rule là1M. Tuning324/main630/auxiliary720 chưa chạy. Người dùng yêu cầu giữ nguyên toàn bộ, không áp dụng phương án cắt giảm. Không có score final mới hoặc báo cáo mới. DOCX nhóm đang sửa và .vscode được giữ nguyên. Không stage/commit/push.

- Primary: `results/rebuild_20261123_mqt_v3/`.
- Auxiliary sẽ tạo sau model selection: `results/rebuild_20261123_mqt_aux_v3/`.
- External: `results/rebuild_20261123_external_mqt_v2/` — đã có38mạch validation/54mạch confirmation từ6family chính thức MQT; chưa score policy trên confirmation.
- Bảng/hình mới sẽ vào `results_summary/rebuild_20261123_mqt_v3/`.
- Primary protocol SHA256: `59b9e17b0c3ca16e53bfe394e5902a77bd3eb7e120221e9d1444a6d9681bb8ef`.
- Primary source/runtime fingerprint: `34b7225cd97d5406fdf9822336362c9a5aaf24a2f9a560586f711953cf807a43`.
- `OPERATIONS_LOCK.json` khóa controller/helper; external và auxiliary có source/hash riêng. Không sửa code/config/data đã khóa khi chạy. Sửa báo cáo/tài liệu không thuộc hash được phép.

## Lệnh chạy đầy đủ — terminal riêng

Dùng môi trường CPU đã kiểm, không cần cài MQT vào môi trường train. Chạy foreground để Ctrl+C truyền yêu cầu dừng an toàn:

```bash
cd /home/xuandong/3_Quantum/Doan/quantum-cloud-task-placement
conda activate nt409-v2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u scripts/rebuild_full.py \
  --root results/rebuild_20261123_mqt_v3 \
  --aux results/rebuild_20261123_mqt_aux_v3 \
  --external results/rebuild_20261123_external_mqt_v2 \
  --out results_summary/rebuild_20261123_mqt_v3
```

Nếu Conda không nằm trong shell, dùng trực tiếp `/home/xuandong/miniforge3/envs/nt409-v2/bin/python` thay `python`. Đường dẫn này là hướng dẫn riêng cho máy, không cấu hình interpreter tuyệt đối trong VS Code.

Controller thực hiện preflight/recovery ->27pilot100k/300k/1M ->324tuning ->model selection ->630main ->720auxiliary ->khóa auxiliary + external baseline/model ->khóa primary ->evaluation primary/aux/external ->bảng/hình ->checker raw/matrix/delta/Holm. Chọn budget/hyperparameter bằng validation theo rule đã khóa; không dừng/chọn lại theo final. SelectedBaseline là đối chứng cốt lõi, chọn trong68ứng viên trên validation, không lấy max test.

Controller mới được seal/preflight và kiểm các thành phần bằng fixture/smoke; **chưa có bằng chứng chạy end-to-end toàn1701job**. Nếu lỗi, nó dừng ở pha lỗi và giữ artifact. Không được diễn giải script tồn tại là nghiên cứu đã hoàn tất.

## Theo dõi, dừng và tiếp tục

```bash
cat results/rebuild_20261123_mqt_v3/FULL_STATUS.json
python scripts/rebuild.py status --root results/rebuild_20261123_mqt_v3
# Sau khi worker được tạo:
tail -f results/rebuild_20261123_mqt_v3/jobs/pilot/base/PPO_c0_s1000/worker.log
```

Log từng pha là `full_<phase>.log` ở primary root; log từng worker ở cạnh JOB.json. Auxiliary có STATUS riêng và `python scripts/rebuild_auxiliary.py status --root results/rebuild_20261123_mqt_aux_v3`.

Dừng bằng Ctrl+C tại terminal đang chạy; chờ controller thoát và worker checkpoint xong. Không SIGKILL/kill-9. Chạy lại **đúng lệnh trên** để resume: giữ optimizer/target/replay/n-step/env/RNG; các job completed được bỏ qua. Nguồn/config/data sai hash thì dừng, không tự trộn phiên bản. Sau3lần lỗi một worker phải đọc log/diagnose.

Baseline selection lưu cache mỗi case/điều kiện, nên có thể tiếp tục phần selection bị ngắt. Nếu derived summary dở dang và thư mục output đã tồn tại nhưng không đủ COMPLETE/scope, giữ bản dở để rà và dùng một output version mới sau xác định nguyên nhân; không xóa raw hoặc retrain mặc định. Mất điện/hỏng filesystem không được bảo đảm tuyệt đối; hash lỗi phải đối chiếu bản lưu, không bỏ qua checker.

Thành công cuối controller là `completed_results_pending_review` và có `RESULTS_CHECK.json`. Đây là hoàn tất dữ liệu/bảng/hình, **chưa hoàn tất nghiệm thu khoa học, cập nhật DOCX/PDF hoặc bàn giao**. Gửi FULL_STATUS.json, RESULTS_CHECK.json, BUDGET_SELECTION.json, MODEL_SELECTION.json và đường dẫn/log pha nếu lỗi; không cần gửi toàn bộ weights qua chat.

## Thời lượng và tài nguyên

Đo thật9run10k tại3anchor với hp/network thật, một process mới/run: train khoảng5.2–6.8s/10k; validation100workload của tasks600 khoảng6.2–16.9s; peak RSS khoảng410–435MB/process. Probe10k chưa làm đầy buffer50k; payload replay đầy tính từ shape, không giả vờ đã đo peak khi đầy.

Pilot27×1M ước4–8giờ với2worker/1thread mỗi worker. Tổng training là38.1triệu +1584×B bước, B thuộc100k/300k/1M do validation chọn; main vẫn giữ riêng steps20k/50k/300k. Cả bộ có thể khoảng2–12ngày tùy B/nhiệt máy/validation/evaluation; đây là ngoại suy từ3anchor, không cam kết benchmark21case. Dự trù30–60GB; hiện còn hơn260GB. GPU RTX2050 có nhưng env Torch hiện CPU; không tự đổi device giữa run.

## Dữ liệu và phạm vi kết luận

Primary xuất đúng train45236/val7334/historical-test7430 từ haiCSV canonical, không đổi thứ tự hay multiplicity. Tên file `confirmation.npz` của primary là token phase: dữ liệu này **đã từng được xem**, nên kết quả primary vẫn hồi cứu. Tăng workload lên500 không làm nó thành tập hoàn toàn chưa xem.

External dùng6family mới về nhãn so với12family lịch sử, chia family-width val/confirmation không giao, có QASM/hash và compiler được ghi. Agents frozen từ primary; đối chứng frozen và retuned trên external validation báo riêng. Đây là chuyển phân phối family + compilation, không phải bản lặp IID hoặc xác nhận phần cứng. CSV cũ không có QASM nên không chứng minh tuyệt đối không trùng mạch vật lý/semantics.54mạch được tái sử dụng trong500workload; không gọi500workload là500mạch mới.

Kiểm định trên10training-seed means, điều kiện theo workload panel; bootstrap crossed seed/workload; CI95% chưa hiệu chỉnh, p hiệu chỉnh Holm theo từng họ. Main63/original189, aux195 theo7họ, external retuned63/frozen63/original189 tách riêng. Không trộn score giữa beta/reward objectives; chưa bác bỏ H0 không chứng minh tương đương. F/f_rel là proxy, khác state fidelity và Z-success.

Tái sinh độc lập đủ92mạch đã khớp toàn bộ feature số và hàngNPZ.83QASM khớp nguyênbyte;9Draper QFT adder chỉ khác tên gate dạng `_circuit_<counter>` do Qiskit đặt theo process. Sau đổi tên identifier tương ứng,92/92body khớp. Đây là kiểm tái sinh ngữ nghĩa/feature; live manifests vẫn kiểm nguyênbyte QASM đã lưu, không nới hash.

## Môi trường sinh MQT

Đã dùng env bổ sung riêng `/tmp/nt409_mqt_survey_env`, có system-site-packages từ nt409-v2 + requirements-corpus.txt; **không gọi đây là fresh installation của toàn dự án**. Import/generation/Aer đã chạy thật. Runtime full chỉ cần NPZ/QASM đã lưu, không phụ thuộc env /tmp này còn tồn tại.

Nếu cần dựng lại generator, tạo env riêng bằng Python dự án và cài requirements-corpus.txt; giữ đúng Qiskit/NumPy từ requirements.txt. `prepare` external hỗ trợ cache circuit, nhưng mọi version/hash phải khớp. Không nâng package hàng loạt. pip check của env dùng chung còn lỗi netmiko/rich (pyserial/markdown-it-py/pygments thiếu), ngoài phạm vi NT409; không sửa lan chúng. Dependency cần cho NT409 đã qua import, tests và các run thực tế.

## Lịch sử và dọn dẹp

Backup trước sửa: `backup/20261123T044138Z/`,8458file/631617519byte, từng file đã so SHA. Hai backup trước đó vẫn nguyên. Snapshot sau dọn `backup/20261123T075558Z/` có8562file/567279216byte, đã so hash và thử restore/source-seal từ thư mục trống bằng interpreter hiện có; xem RESTORE_CHECK.json trong summary. Snapshot bao gồm dữ liệu/kết quả/code trên đĩa, không bao gồm Conda hay buffer editor chưa Save.

Đã archive và bỏ6thư mục engineering dư: smoke_v1–v4, preflight_final và survey MQT lỗi API đầu. Archive ngoài repo: `/home/xuandong/3_Quantum/Doan/quantum-results-backup/cleanup_20261123_rebuild/obsolete_engineering_v1.tar.gz`,445file/86279116byte gốc, kiểm từng member trước xóa. Danh mục duy nhất: results_summary/cleanup_20261119/CLEANUP_CATALOG.json. Restore vào thư mục trống rồi chọn đúng đường dẫn gốc; không overlay live repo mù quáng.

Giữ official/raw/checkpoint/report cũ vì vẫn phục vụ báo cáo/demo lịch sử và đối chiếu. Pilot v1/v2 và design-screen có bằng chứng riêng, không pool vào v3. Source/runtime fingerprint mới khác v2 theo chủ ý; code v2 nằm trong backup/source_snapshot, metadata cũ không sửa. Các bản lưu/archives vẫn cùng máy, chưa có backup ngoài máy được xác minh.

## Việc sau khi chạy

Đọc kết quả cả thắng/thua, kiểm effect size/CI/Holm và học được gì; dựng DOCX mới từ bản nhóm đang chỉnh, giữ Equation native; không giữ kết luận cũ nếu raw mới khác. Cập nhật demo sau khi model/results mới đã nghiệm thu; demo hiện hành vẫn là bộ lịch sử. Render/PDF, bảng ngang/mục lục, package/restore và danh sách commit thực hiện sau đó. Không auto commit/push.

## Tái chuẩn bị từ Git/source khi không có raw hiện hành

Thiết kế khai báo ở configs/rebuild_mqt_study.json; scripts/prepare_rebuild_study.py tạo **root mới** bằng --root/--external/--generation-python. Nó tạo primary protocol, gắn hash thiết kế/source vào external plan và gọi generator riêng, không train. Không áp dụng helper lên run hiện hành đã khóa. Script wrapper đã kiểm CLI; các hàm export/generation được kiểm bằng các bank thực đã tạo. Một lần tái chạy cùng seed/bank sau khi đã xem final không trở thành test mới chưa từng xem.

Bản copy PROTOCOL/EXTERNAL_PLAN/OPERATIONS_LOCK nằm trong results_summary/rebuild_20261123_mqt_v3 để Git/source vẫn có thiết kế khi raw/weights bị ignore. Runtime đầy đủ vẫn cần CSV/calibration, external NPZ/QASM và môi trường đúng phiên bản; snapshot backup đã giữ chúng. Khi training xong cần snapshot/evidence mới chứa weights/raw mới, không gọi backup trước run là bản lưu của kết quả tương lai.

Danh sách commit được cập nhật ở docs/COMMIT_FILES.txt theo toàn bộ Git diff/untracked hiện tại, gồm DOCX nhóm đang sửa để nhóm tự review; .vscode bị loại. Không có backup/raw/weights lớn trong danh sách. Không stage/commit/push trong phiên này; kiểm lại diff và file list sau đợt chạy trước khi dùng.

## Thử concurrency riêng, không thay khóa lịch sử (25/11)

`scripts/rebuild_worker_probe.py --root results/rebuild_20261123_mqt_v3 --jobs 4 --seconds 600` phải chạy bằng interpreter nt409-v2, sau khi Ctrl+C một lần ở terminal full và chờ toàn bộ worker thoát. Launcher lấy cả FULL_PIPELINE.lock và PIPELINE.lock, xác minh fingerprint/operations cũ, gọi nguyên `_worker` trên các tuning job chưa hoàn tất, giữ mỗi worker một thread. Không sửa protocol/selection hay nguồn runtime đã khóa. Sau 600 giây gửi SIGTERM và chờ snapshot; tiến độ dùng tiếp được. Kết quả ở root/worker_probes/<UTC>_4workers/RESULT.json gồm số bước/giây tổng, RAM, nhiệt độ nếu OS cung cấp, exit codes và trạng thái sau lưu. Đây là probe vận hành với job có thể khác nhau, không phải phép đo speedup có kiểm soát. Chưa tự động phê duyệt 6 worker. Controller full cũ vẫn cố định 2 worker; chạy lại nó sẽ resume bằng 2, không tự dùng mức mới. Launcher đã qua syntax/hash check và kiểm từ chối khóa khi controller đang chạy; chưa có kết quả 4-worker thật trước khi người dùng chạy.

## Tiếp tục bằng bốn worker (25/11)

Dùng `python -u scripts/rebuild_full_parallel.py --root results/rebuild_20261123_mqt_v3 --aux results/rebuild_20261123_mqt_aux_v3 --external results/rebuild_20261123_external_mqt_v2 --out results_summary/rebuild_20261123_mqt_v3` bằng interpreter nt409-v2. Controller lịch sử giữ nguyên; bản mới chỉ đổi điều phối training sang scripts/rebuild_parallel.py (4 process, mỗi process 1 thread). Worker, protocol, selection, final gates và thống kê không đổi. PARALLEL_OPERATIONS_V1.json khóa hash hai file điều phối mới, liên kết khóa lịch sử; không cập nhật metadata cũ. Dừng Ctrl+C một lần, chờ lưu/thoát rồi chạy lại đúng lệnh. Probe4 đã lưu 2000400 step/617.55s,4 exit0 và4 latest snapshot hash khớp. CPU peak96C và phần lớn mẫu >=90C ở ít nhất một sensor: chưa phê duyệt6 worker, cần theo dõi tản nhiệt khi chạy dài. Preflight/seal và subprocess smoke completion/stop/failure đạt; chưa tuyên bố đã chạy end-to-end toàn bộ controller mới.

## Đợt nâng cấp mở rộng6worker — 02/12/2026

Root hiện hành riêng: results/extensions_20261202_expanded_v2 (không dùng v1). Một lệnh: `python -u scripts/extension_expand.py run --root results/extensions_20261202_expanded_v2`.120job=2case(rate.5/tasks60 và600)×6cells(PPO FIFO/SJF/retrained downtime;local/global/categorical bids FIFO)×10seed4300–4309,49152step/job. Tổng5898240step; đã giữ98304step smoke. Chỉ một terminal controller; nó tự quản lý6worker/1CPUthread mỗiworker/nice5.

Theo dõi `tail -f results/extensions_20261202_expanded_v2/run.log`; thống kê nhanh `python scripts/extension_expand.py status --root results/extensions_20261202_expanded_v2`. Ctrl+C một lần tại controller, chờ current4096-step chunk và snapshot xong/dấu nhắc; chạy lại đúng lệnh đểresume. RUN.lock chống chạy trùng, source/banks/protocol/baseline/checkpoint bindings được kiểm. Worker từchối job ngoài sealedinventory hoặc sau final lock; tối đa3failures rồi diagnose. Snapshot giữ cácgeneration đểtruy vết.

28extensiontests đạt; full-bank128episode×tasks6006worker probe4096 rồi restore→8192đạt; SIGTERM controller smokeexit0/paused;12latest checkpoint hashes đạt. Nhiệt đo tới94C trongprobe ngắn, RAMavailable thấp nhất17.2GiB; không gọi đây là sustained thermal test. RUN_STATUS ghi latestresource; memoryguard dừng an toàn nếu available<2GiB;không tựtắt khi nóng. STATUS key peak_rss_bytes hiện là RSS tại cuối attempt, không phải peak đo đầy đủ; dùng resource samples cho bối cảnh,không báo nó như peak tuyệt đối.

Lệnh trên CHỈ TRAINING; thành công=training_complete_pending_evaluation, chưa evaluator/statistics/report. Dùng nguồn/data/masterprotocol mới riêng, không sửa/reselect bộ đã khóa. Rootv1 chỉ là chuẩn bị kỹ thuật trước làm sạchmetadata và guard, chưa scientifictrain; giữ snapshot riêng. Templateprotocol từ reduced-studyv1 vẫn là dependency của prepare, checksum ghi trongmaster; bộ đang chuẩn bị đã có toànbanks/hash, không cần template đểrun. Ngân sách chung là transition, không bằng nhau episode count/optimizerupdates giữa thuật toán. Tập lịch sử đã được xem,nghiên cứu bổ sung hậu nghiệm; không independentconfirmation hoặc gộp Holm cũ.
