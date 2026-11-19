# Đầu vào canonical

Không đổi tên, thứ tự hàng hoặc sinh lại các file sau: chúng nằm trong fingerprint checkpoint.

| File | Vai trò | SHA256 |
|---|---|---|
| synds_800_sub_60_trainset.csv | CSV nguồn QSimPy,48.000 hàng | ca028ed847dbc65d4c649ad1b630f38017f65ecf7af316b1b71b8aab559742b4 |
| synds_200_sub_60_testset.csv | CSV nguồn QSimPy,12.000 hàng | 5e43df6539f78b622dfde34d0a8c83f419ebaf02d23ba749a7ed80a09daf0394 |
| calibration.json | Snapshot10 node dùng cho simulator/checkpoint | 23f54e304f6c2799759e6ba3262fa01cd33bf4953e9211de8f902666461d761a |

Hai CSV khác hash/nội dung và đều được src/data.py sử dụng. Tên trainset/testset là tên nguồn; protocol chính `circuit` ghép hai CSV rồi chia theo nhóm family/width. Chia train/validation/test thực tế được ghi tại `results/official/split_manifest.json`; không bỏ một CSV vì đã huấn luyện xong.

Nguồn dữ liệu: QSimPy, `qdataset/traintest/`, đặc trưng mạch MQT Bench đã transpile cho ibmq7/16/27/127. File trong repo và hash trên là mốc đã dùng; chưa có bằng chứng rằng tải URL HEAD hôm nay sẽ cho đúng bytes này. Giữ bản gốc trong source/evidence đã kiểm checksum. Xem README nguồn dự án và giấy phép upstream; snapshot mã upstream cùng LICENSE ở `results_summary/finalization_20261118/upstream/`. Không tự suy giấy phép riêng của dataset chỉ từ giấy phép mã.

Calibration là snapshot ngoại tuyến: `tools/make_calibration.py` và fake backends, không phải phép đo QPU mới. Bảng nguồn/đơn vị/class/hash/giới hạn ở `docs/MODEL_PROVENANCE.md` và `results_summary/finalization_20261118/`. Không chạy lại make_calibration.py bằng package mới để thay snapshot.

Hai file cache_*.npz đã được bỏ sau khi tái tạo từ đúng CSV bằng parser-v2 và so khớp mọi mảng/fingerprint. Cache được src/data.py:_parse_csv tạo tự động lần load đầu; không là split mới hoặc dữ liệu mới. Sau test/demo có thể xuất hiện lại; chúng đã được Git ignore. Không cần tải cache ngoài repo.

Không có symlink/partial/download lỗi trong inventory trước dọn. Dữ liệu canonical, nguồn dùng và hash trước/sau được kê trong danh mục dọn duy nhất: `results_summary/cleanup_20261119/CLEANUP_CATALOG.json`.
