# Quyết định chuẩn bị dữ liệu PTB-XL

Line xác nhận D1–D6 ngày 2026-11-25. Quy trình tải dữ liệu, dựng metadata, kiểm tra waveform, tạo mảng và xác minh đầu ra qua các bước `00`–`04`.

| Mã | Quyết định và lý do | Nguồn |
| --- | --- | --- |
| D1 | Một trong năm nhóm dương khi `scp_codes` có ít nhất một mã với `diagnostic == 1` và `diagnostic_class` tương ứng. Likelihood 0 vẫn có thể là dương. Báo cáo thêm số ca dương ở ngưỡng `>= 30` để so sánh với notebook cũ. | `label_mapper.py` và cấu hình của Đức Anh, quy tắc EDA về likelihood 0 của Phúc, `aggregate_diagnostic` trong `example_physionet.py` chính thức. |
| D2 | Giữ mọi `ecg_id` trong bảng để đối chiếu với nguồn. Dùng `included=False` và `exclusion_reason=no_superclass` khi không có nhóm chẩn đoán. | Bảng nhãn của Đức Anh và yêu cầu truy vết của Line. |
| D3 | Dùng tín hiệu mV chưa lọc làm đầu vào chính để dễ so sánh với benchmark PTB-XL của Strodthoff và cộng sự, đồng thời giữ nhiễu cho nghiên cứu độ bền. Tạo biến thể Butterworth bandpass 0,5–40 Hz bậc 3, zero-phase bằng `sosfiltfilt`, để đo ảnh hưởng của lọc. Lưu cả hai ở mV và chuẩn hóa lúc nạp. | Báo cáo dự án, benchmark PTB-XL và quyết định của Line. |
| D4 | Chỉ loại waveform khi không đọc được, sai hợp đồng header WFDB hoặc có NaN/inf. Lead phẳng, biên độ cực đoan, plateau/clipping và phương sai cao được ghi cờ trong `qc_report.csv` và metadata từng tập. Giữ các ECG này để bảo toàn các dạng sóng bất thường cần nghiên cứu. | Báo cáo dự án, phát hiện lead phẳng và phương sai cao của Hữu Bằng, kiểm tra header và bài học “bad signal saved as ok” của Line. |
| D5 | Tính z-score theo từng lead, với 12 mean và 12 std lấy từ train folds 1–8. Mỗi biến thể có `norm_stats_<variant>.json` riêng. Dùng thống kê đã lưu khi nạp train, validation và test để tránh rò rỉ. | Cấu hình và chuẩn hóa theo lead của Đức Anh, kiểm tra bệnh nhân tách tập của Line. |
| D6 | Lấy `develop` làm nhánh gốc của nhóm, từ `origin/main` tại commit `1fb553f`. Tạo nhánh công việc với tên `feat/...`, `fix/...` hoặc `docs/...` theo quy tắc hiện có. | Quy tắc đóng góp của nhóm và quyết định của Line. |

## Truy vết dữ liệu

- Bước `00` tải hoặc sao chép đúng byte của bản PTB-XL 1.0.3 và xác minh SHA256 trước khi đưa file vào `data/raw/`. Bản dữ liệu mới được giữ ngoài Git. Checkout Windows của dữ liệu từng lưu trong Git đã đổi LF thành CRLF và làm đổi SHA256. `.gitattributes` áp dụng `data/** -text` để Git giữ nguyên byte dưới `data/`.
- Bước `01` xác minh SHA256 của manifest và hai CSV nguồn trước khi đọc dữ liệu. Cột `has_<col>` cho biết có chú thích sau khi bỏ khoảng trắng. Ô trống hoặc NaN có nghĩa là thiếu chú thích. Giữ nguyên tuổi `300` và thêm `age_over_89` cho mã bảo mật tuổi trên 89. Nguồn là phần phân tích cách đọc cờ của Hữu Bằng và quy tắc EDA của Phúc.
- Bước `02` ghi `qc_report.csv` cho toàn bộ ECG. Bước `03` chỉ đưa vào mảng các hàng có `included=True` và `status=ok`, đồng thời kiểm tra mỗi `patient_id` thuộc đúng một tập.
- Bước `03` thay thế từng file đầu ra bằng thao tác nguyên tử và công bố `manifest.json` sau cùng. Manifest ghi SHA256 của cấu hình, CSV nguồn và các file đầu ra. Lần dựng lại sau khi đổi cấu hình hoặc CSV nguồn yêu cầu `--force`. Chạy lại bước `02` nếu đổi cấu hình QC.
- Bước `04` ghi `verify_report.json` và `DATASET_CARD.md` sau khi đối chiếu các tập, checksum, số đếm và thống kê chuẩn hóa tính lại từ train.

## Ý tưởng đã loại

Loại cách lọc có điều kiện theo cờ chất lượng như trong notebook 500 Hz. Chú thích có thể vắng mặt lúc suy luận, các ECG sẽ bị xử lý khác nhau và bộ dữ liệu sẽ mất nhiễu cần thiết để đánh giá độ bền của mô hình. D3 dùng cùng một quy trình cho mọi ECG trong từng biến thể.
