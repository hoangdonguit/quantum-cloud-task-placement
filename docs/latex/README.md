# Task Placement Policies: Heuristics versus Deep Reinforcement Learning

**Task Placement Policies: Heuristics versus Deep Reinforcement Learning**

## Biên dịch

Mở `main.tex` bằng XeLaTeX. Trên Overleaf, chọn **XeLaTeX** ở thiết lập trình biên dịch và **main.tex** làm tệp chính. Có thể tải cả tệp ZIP lên dưới dạng một dự án LaTeX.

Trên máy cá nhân có TeX Live hoặc MiKTeX với các gói trong `project.cls`, đứng tại thư mục chứa `main.tex` và dùng lệnh sau.

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

Nếu chưa cài `latexmk`, chạy `xelatex -interaction=nonstopmode -halt-on-error main.tex` ba lần để cập nhật mục lục, danh mục và liên kết. Bản PDF ngày 06/12/2026 nằm tại [docs/current](../current/NT409_Project6_Report_20261206.pdf), không giữ bản PDF thứ hai trong thư mục nguồn LaTeX.

Nội dung đặt trong `chapters/`, hình trong `graphics/` và thông tin bìa trong `main.tex`. Khổ giấy A4 dọc, nội dung chính cỡ 13 pt. Mẫu chọn Times New Roman khi máy có font này. PDF đi kèm dùng Liberation Serif. Phương trình dùng Latin Modern Math.

## Nguồn bố cục

- Khoa Mạng máy tính và Truyền thông UIT giới thiệu nền tảng LaTeX của khoa trong bài viết seminar. Cổng LaTeX không cho tải mẫu trực tiếp trong lượt chuẩn bị này. [Thông báo của khoa](https://nc.uit.edu.vn/nckh/nghien-cuu/khoa-mmttt-to-chuc-seminar-huong-dan-soan-thao-bao-cao-bang-latex.html)
- Bố cục LaTeX điều chỉnh từ mẫu đồ án chuyên ngành công khai của SVUIT-MMTT. Mẫu cộng đồng kế thừa HCMUIT_thesistemplate của Son Nguyen-Hong. Giấy phép nguồn gốc đóng kèm trong `LICENSE-template.txt`. [Trang mẫu](https://svuit.org/mmtt/docs/Templates/doanchuyennganh.html) · [Mã mẫu](https://github.com/SVUIT/report-templates/tree/main/specialized-project) · [Mẫu gốc HCMUIT](https://github.com/sonnh-uit/HCMUIT_thesistemplate)
- Bìa, tên các danh mục và cách trình bày tham khảo mẫu báo cáo môn học và các báo cáo nhóm NT531, NT533 được chia sẻ công khai. [Mẫu môn học](https://svuit.org/mmtt/docs/Templates/doanmonhoc.html) · [NT531](https://github.com/duonghh/NT531-DanhGiaHieuNangMangMayTinh) · [NT533](https://github.com/duonghh/NT533-HeTinhToanPhanBo)
