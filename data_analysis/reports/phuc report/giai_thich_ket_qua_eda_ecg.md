# Hiểu toàn bộ kết quả khảo sát dữ liệu ECG từ đầu đến cuối

Tài liệu này giải thích kết quả đã thu được trên PTB-XL 1.0.3, từ cấu trúc metadata đến tín hiệu 500 Hz, hệ mã, đặc điểm quần thể và kiểm tra waveform. LUDB 1.0.1 được dùng riêng để đối chiếu thuật toán với chú giải chuyên gia. Phạm vi là kết quả đã nghiệm thu trước khi tái cấu trúc repository; các phép đo thuật toán không phải chẩn đoán lâm sàng.

Một **bản ghi ECG** là một lần ghi tín hiệu; một **bệnh nhân** có thể có nhiều bản ghi. Một **lead** là một góc nhìn của hoạt động điện tim. Nắm ba đơn vị này giúp đọc đúng các bảng và hình trong toàn tài liệu.

## Mục lục

[Hướng nghiên cứu](#huong-nghien-cuu) · [1. Dữ liệu](#eda-1) · [2. Metadata](#eda-2) · [3. Ý nghĩa cột](#eda-3) · [4. Toàn vẹn](#eda-4) · [5. Bệnh nhân và split](#eda-5) · [6. Hệ nhãn](#eda-6) · [7. Train](#eda-7) · [8. Validation và test](#eda-8) · [9. Toàn dataset](#eda-9) · [10. Một waveform](#eda-10) · [11. Nhiều waveform](#eda-11) · [12. Chất lượng và LUDB](#eda-12) · [Tổng hợp](#eda-summary) · [Phụ lục](#phu-luc)

<a id="huong-nghien-cuu"></a>
## Hướng nghiên cứu và phạm vi của kết quả

Hướng đang tìm hiểu là xây dựng mô hình phân loại từ ECG và dùng Explainable AI (XAI) để khảo sát thông tin ảnh hưởng đến dự đoán. Theo định hướng ban đầu, MIMIC-IV-ECG được dự kiến là nguồn chính, PTB-XL 500 Hz giúp khảo sát và thử phương pháp, còn LUDB được dùng riêng để kiểm chứng các thuật toán tìm nhịp và phân định sóng.

Kết quả trong tài liệu này là khảo sát PTB-XL và kiểm chứng thuật toán trên LUDB; **chưa có kết quả EDA MIMIC-IV-ECG**. Nhãn dự đoán cuối, việc có dùng metadata hay đặc trưng từng nhịp, và cách dùng hai bộ trong huấn luyện/đánh giá chưa được chốt. Năm class trình bày dưới đây là cấu trúc của PTB-XL, không mặc nhiên là bài toán cuối của nhóm.

<a id="eda-1"></a>
## 1. Dữ liệu ECG đã nhận gồm những gì?

Nguồn khảo sát là PTB-XL phiên bản 1.0.3. Một điện tâm đồ (ECG) ghi lại sự thay đổi điện thế liên quan đến hoạt động điện của tim theo thời gian. Bộ dữ liệu gồm bảng mô tả, danh mục mã và các file tín hiệu, trong đó mỗi loại trả lời một câu hỏi khác nhau. [Nguồn PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/)

| Thành phần | Vai trò |
| --- | --- |
| `ptbxl_database.csv` | Mỗi hàng mô tả một lần ghi ECG, thông tin bệnh nhân, báo cáo, mã, fold và đường dẫn. |
| `scp_statements.csv` | Danh mục tra cứu ý nghĩa và phân nhóm mã xuất hiện trong `scp_codes`. |
| `RECORDS` | Danh sách tên gốc bản ghi tín hiệu. |
| `records100`, `records500` | Hai phiên bản tín hiệu của cùng các ECG, tương ứng 100 và 500 mẫu mỗi giây. |
| `.hea`, `.dat` | Header mô tả cách lưu và hiệu chuẩn; file dữ liệu chứa các mẫu tín hiệu được lưu theo định dạng WFDB. |

Hai phiên bản 100 Hz và 500 Hz của cùng một ECG không phải là hai bệnh nhân hay hai lần ghi độc lập. PTB-XL là dữ liệu nghiên cứu chính trong phần này; LUDB được dùng riêng để kiểm chứng thuật toán ở phần sau. Không có kết quả phân tích MIMIC-IV-ECG trong tài liệu này.

<a id="eda-2"></a>
## 2. Mỗi hàng metadata đại diện cho điều gì?

Bảng chính có **21.799 hàng và 28 cột**. Một hàng tương ứng một lần ghi ECG, không phải một bệnh nhân duy nhất. `ecg_id` xác định bản ghi, còn `patient_id` liên kết các bản ghi thuộc cùng một người; ID là tên định danh, dù được lưu dưới dạng số. Ví dụ `ecg_id=1` liên kết với `patient_id=15709`, và các cột đường dẫn dẫn đến hai phiên bản tín hiệu của bản ghi đó.

Kiểu dữ liệu pandas nhận diện mô tả cách lưu trong bộ nhớ, không quyết định ý nghĩa. Chẳng hạn một ID có dạng `15709.0` vẫn là định danh, không phải một phép đo có phần thập phân; `sex=0` là một mã, không có nghĩa là thiếu. `scp_codes` được lưu thành chuỗi có dạng dictionary và cần đọc theo cấu trúc của nó. `report` là văn bản diễn giải, không phải waveform. [Nguồn giải thích metadata](https://physionet.org/content/ptb-xl/1.0.3/)

<a id="eda-3"></a>
## 3. Cách đọc 28 cột metadata

ECG biểu diễn hoạt động điện, không đo trực tiếp lực co bóp. Sóng P liên quan khử cực tâm nhĩ, QRS liên quan khử cực tâm thất, còn T liên quan tái cực tâm thất. Điện cực là cảm biến tiếp xúc cơ thể; chuyển đạo là một cách quan sát tín hiệu điện, không đồng nghĩa một điện cực đơn lẻ. [MedlinePlus](https://medlineplus.gov/lab-tests/electrocardiogram/); [MSD Manual](https://www.msdmanuals.com/professional/cardiovascular-disorders/cardiovascular-tests-and-procedures/electrocardiography)

| Cột | Ý nghĩa và cách đọc |
| --- | --- |
| `ecg_id` | ID bản ghi, không phải số đo hay vị trí hàng pandas. |
| `patient_id` | ID bệnh nhân; lặp khi người đó có nhiều bản ghi. |
| `age` | Tuổi theo năm; giá trị 300 trong bản hiện tại là quy ước bảo vệ riêng tư, không phải tuổi chính xác. |
| `sex` | Mã theo PTB-XL: 0 là nam, 1 là nữ. |
| `height` | Chiều cao ghi nhận, cm; ô thiếu không phải 0 cm. |
| `weight` | Cân nặng ghi nhận, kg; ô thiếu không phải 0 kg. |
| `nurse` | Mã người thu thập đã giả danh; không phải điểm đánh giá nhân sự. |
| `site` | Mã nhóm nguồn thu thập; không suy nguyên nhân từ khác biệt giữa mã. |
| `device` | Chuỗi mô tả thiết bị; giữ nguyên khoảng trắng và cách viết. |
| `recording_date` | Ngày giờ đã dịch để bảo vệ riêng tư; không dùng năm giữa các bệnh nhân làm xu hướng thu thập thật. |
| `report` | Báo cáo diễn giải, khác tín hiệu và khác chẩn đoán xác nhận đầy đủ. |
| `scp_codes` | Chuỗi mô tả các cặp mã và likelihood; số 0 không tự là nhãn âm tính. |
| `heart_axis` | Mã mô tả hướng trục điện tim, không phải vị trí giải phẫu tim hay số độ đo trực tiếp. |
| `infarction_stadium1` | Thông tin stadium được trích từ báo cáo theo hệ mã dataset, không xác định chính xác thời điểm biến cố. |
| `infarction_stadium2` | Trường stadium bổ sung; không tự coi là một lần khám khác. |
| `validated_by` | Mã giả danh liên quan người kiểm duyệt. |
| `second_opinion` | Cờ về ý kiến bổ sung; `False` là một giá trị, không phải ô thiếu. |
| `initial_autogenerated_report` | Cờ cho biết nguồn báo cáo ban đầu có tự động tạo hay không theo quy ước nguồn. |
| `validated_by_human` | Cờ kiểm duyệt của con người, được xác định từ metadata quy trình; không bảo đảm mọi nhận định đúng. |
| `baseline_drift` | Ghi chú về đường nền trôi, tức thay đổi chậm của mức nền tín hiệu. |
| `static_noise` | Ghi chú nhiễu tĩnh; không mặc định chính là nhiễu điện lưới. |
| `burst_noise` | Ghi chú về nhiễu theo đợt; bản thân ô không phải phép đo thời lượng chuẩn. |
| `electrodes_problems` | Ghi chú vấn đề điện cực, chưa xác định mức ảnh hưởng lên từng lead. |
| `extra_beats` | Ghi chú nhịp thêm hoặc ngoại tâm thu, không phải cột đếm số nguyên thuần túy. |
| `pacemaker` | Ghi chú liên quan máy tạo nhịp; văn bản có dấu hỏi phải giữ mức chưa chắc chắn. |
| `strat_fold` | Fold từ 1 đến 10 do dataset cung cấp. |
| `filename_lr` | Đường dẫn tương đối tới tên gốc bản 100 Hz. |
| `filename_hr` | Đường dẫn tương đối tới tên gốc bản 500 Hz. |

Một ô thiếu chỉ nói thông tin không được ghi theo cách đọc hiện tại; không chứng minh không có nhiễu, ngoại tâm thu hoặc máy tạo nhịp. Chuỗi `unknown`, chữ `nan` bên trong một đoạn văn, chuỗi khoảng trắng và ô trống là những trạng thái khác nhau. Đối với tuổi trên 89, quy ước tác giả đưa giá trị vào vùng khoảng 300 để bảo vệ riêng tư, nên không thể khôi phục tuổi thật từ số này. [Từ điển cột đầy đủ](D:/DA-Project/outputs/refactor/baseline/files/docs/data_dictionary.md)

### Đọc cụ thể trục điện, stadium và trạng thái kiểm duyệt

**Trục điện tim** mô tả hướng tổng hợp của hoạt động điện; đây không phải tọa độ giải phẫu của quả tim. Mã do tác giả PTB-XL quy định và không phải trực tiếp số đo góc. Bảng dưới có tổng **21.799 ECG**; số lượng tính trên bảng metadata, không phải số người độc lập.

| Mã | Cách hiểu theo nguồn | ECG trong bản khảo sát |
| --- | --- | ---: |
| `MID` | Nhóm trục bình thường | 7.687 |
| `LAD` | Nhóm lệch trái | 3.764 |
| `ALAD` | Lệch trái rõ/cực trái | 1.382 |
| `RAD` | Nhóm lệch phải | 221 |
| `ARAD` | Lệch phải rõ/cực phải | 122 |
| `AXL` | Trục nằm ngang | 101 |
| `AXR` | Trục thẳng đứng | 51 |
| `SAG` | Kiểu sagittal, mẫu S1–S2–S3 theo mô tả tác giả | 3 |
| `UNK` | Không rõ theo hệ mã; được định nghĩa nhưng không thấy ở cột này trong bản khảo sát | 0 |
| Ô thiếu | Không có giá trị đọc được | 8.468 |

Giá trị `UNK` và ô thiếu là hai trạng thái khác nhau. Không thay mã bằng số góc hoặc tự suy chẩn đoán chỉ từ nhãn trục. [Quy ước trục và stadium PTB-XL](https://pmc.ncbi.nlm.nih.gov/articles/PMC7248071/).

**Stadium** là nội dung mô tả giai đoạn nhồi máu được trích từ báo cáo. Bảng sau kết hợp định nghĩa và số lượng quan sát ở từng cột; hai cột cùng thuộc một ECG, không tự là hai lần khám.

| Giá trị | Cách hiểu theo mô tả nguồn | `stadium1`: ECG | `stadium2`: ECG |
| --- | --- | ---: | ---: |
| `Stadium I` | Sớm/cấp | 166 | 19 |
| `Stadium I-II` | Trung gian cấp–bán cấp | 5 | 0 |
| `Stadium II` | Gần đây/bán cấp | 88 | 19 |
| `Stadium II-III` | Trung gian bán cấp–mạn | 943 | 0 |
| `Stadium III` | Cũ/mạn | 980 | 65 |
| `unknown` | Có ghi là không rõ hoặc không chắc | 3.430 | 0 |
| Ô thiếu | Không có giá trị đọc được | 16.187 | 21.696 |

Mỗi cột có mẫu số 21.799 ECG. Chẳng hạn có 51 ECG được ghi `Stadium III` ở cả hai cột; đây là tổ hợp trên cùng hàng. Stadium không cho biết chính xác ngày khởi phát, mức độ nặng hay phân loại STEMI/NSTEMI. `unknown` và thiếu không đồng nghĩa không có nhồi máu.

**Các trường kiểm duyệt** ghi nhận dấu vết quy trình, không phải điểm chính xác. `validated_by` là mã giả danh gắn với việc gán thông tin ban đầu; `second_opinion=True` ghi nhận thông tin ý kiến bổ sung; `initial_autogenerated_report=True` cho biết báo cáo ban đầu được đánh dấu do máy tạo. Một báo cáo bắt đầu từ máy vẫn có thể có dấu vết người kiểm duyệt sau đó.

Trong quy ước đã đối chiếu, `validated_by_human=True` khi **có `validated_by` hoặc báo cáo ban đầu không được đánh dấu tự sinh hoặc có `second_opinion`**. Trên bản khảo sát có **0/21.799 hàng** lệch phép đối chiếu này. Cờ True không bảo đảm mọi nhận định đúng; False cũng không chứng minh chắc chắn chưa từng có bác sĩ xem.

| `second_opinion` | Báo cáo ban đầu do máy | Cờ kiểm duyệt con người | ECG |
| --- | --- | --- | ---: |
| False | False | True | 14.538 |
| False | True | False | 5.743 |
| False | True | True | 963 |
| True | False | True | 448 |
| True | True | True | 107 |

Ví dụ ghi chú: ECG **144** có `pacemaker='ja, pacemaker'`, còn ECG **1625** có `'PACE????, nan'`. Dấu hỏi ở ví dụ thứ hai thể hiện sự chưa chắc chắn trong văn bản; chữ `nan` nằm trong chuỗi không khiến toàn ô trở thành ô thiếu. Cả hai chỉ phản ánh thông tin được ghi, không tự xác nhận tình trạng thiết bị cấy hoặc chất lượng waveform.

<a id="eda-4"></a>
## 4. Metadata và file có nhất quán không?

Đã kiểm tra hai chiều giữa metadata, `RECORDS` và file có trên đĩa. Mỗi phiên bản lấy mẫu có **21.799 file `.hea` và 21.799 file `.dat`**. Tổng cộng hai phiên bản có **43.598 tên gốc**, tương ứng **87.196 file**. Các tên trong metadata và danh sách file khớp theo phạm vi kiểm tra; không có ID ECG thiếu hoặc lặp, không có hàng metadata trùng hoàn toàn, và không phát hiện cặp file bắt buộc thiếu hay rỗng.

Một điểm cần đọc đúng là checksum của `RECORDS` khác bản tham chiếu. Danh mục đã được chỉnh tách dòng ở ranh giới hai danh sách; nội dung hiện tại khớp metadata và file thực tế. Chưa đối chiếu bản trước chỉnh để xác nhận mọi byte thay đổi, và khác checksum danh mục không chứng minh tín hiệu hỏng. Việc file tồn tại và không rỗng cũng chưa đủ để chứng minh nó giải mã được hoặc có chất lượng tốt; nội dung waveform được kiểm tra ở các phần sau. [Bằng chứng kiểm tra](D:/DA-Project/outputs/refactor/baseline/files/docs/metadata_integrity.md)

<a id="eda-5"></a>
## 5. Một bệnh nhân có thể đóng góp bao nhiêu ECG?

Trong **18.869 bệnh nhân**, có **16.758 người có đúng một ECG** và **2.111 người có nhiều ECG**. Nhóm nhiều ECG đóng góp 5.041 bản ghi; người có nhiều nhất có 10 bản ghi. Vì vậy thống kê theo ECG cho người có nhiều bản ghi trọng số lớn hơn thống kê theo bệnh nhân. Sự lặp lại `patient_id` phản ánh quan hệ một người–nhiều lần ghi, không tự là dữ liệu trùng cần xóa.

| Tập | Fold | ECG | Bệnh nhân |
| --- | --- | ---: | ---: |
| Train | 1–8 | 17.418 | 15.023 |
| Validation | 9 | 2.183 | 1.942 |
| Test | 10 | 2.198 | 1.904 |

Trong bản hiện tại, không có bệnh nhân hoặc ECG ID xuất hiện ở nhiều tập; không có ID thiếu hay fold ngoài 1–10. Đây là kiểm tra cách gán tập theo ID, không chứng minh hai waveform khác bệnh nhân chắc chắn không giống nhau. [Chi tiết phân chia](D:/DA-Project/outputs/refactor/baseline/files/docs/patients_and_splits.md)

<a id="eda-6"></a>
## 6. Hệ mã ECG và các nhãn được ghi nhận trong train

`report` là diễn giải bằng văn bản; `scp_codes` ghi các cặp mã–likelihood; `scp_statements.csv` tra mô tả và nhóm. Một ECG có thể mang nhiều mã. Các mã đã ghi là thông tin chú giải, còn nhãn dùng huấn luyện cần quy tắc riêng và chưa được quyết định ở đây.

Có **71 mã khác nhau**: 44 mã thuộc diagnostic, 19 thuộc form, 12 thuộc rhythm. Bốn mã `NDT`, `NST_`, `DIG`, `LNGQT` thuộc cả diagnostic lẫn form, vì vậy 44 + 19 + 12 không phải 75 mã độc lập. Mã diagnostic được tổ chức qua **23 subclass và 5 class**; các mã không thuộc diagnostic không bắt buộc có cấp này. Diagnostic là nhóm nhận định chẩn đoán theo dataset; form mô tả hình dạng/khoảng/biên độ; rhythm mô tả nhịp. [Quy ước PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/)

Likelihood là mức thông tin trích theo quy ước từ cách diễn đạt báo cáo, không phải xác suất dự đoán của mô hình đã được hiệu chuẩn. Mã hiện diện với likelihood `0` nghĩa là trường này không cung cấp mức likelihood; không đồng nghĩa hiện tượng chắc chắn vắng mặt. Mã không xuất hiện cũng không tự xác nhận âm tính y khoa. Giá trị ít gặp như 10, 14, 30, 34 giữ nguyên và cần nguồn bổ sung trước khi diễn giải cụ thể.

| Class | Đọc đơn giản | ECG train có mã thuộc class | Bệnh nhân train có ít nhất một ECG thuộc class |
| --- | --- | ---: | ---: |
| NORM | Báo cáo có nhận định ECG bình thường | 7.596 | 7.109 |
| MI | Nhóm mã liên quan nhồi máu/tổn thương theo hệ phân loại | 4.379 | 3.708 |
| STTC | Thay đổi ST và T | 4.186 | 3.629 |
| CD | Rối loạn dẫn truyền điện tim | 3.907 | 3.407 |
| HYP | Phì đại, quá tải hoặc lớn buồng tim theo nhóm dataset | 2.119 | 1.893 |

Mẫu số là 17.418 ECG hoặc 15.023 bệnh nhân train tương ứng; các nhóm giao nhau nên không cộng thành tổng số ECG. Trong train, 8.989 ECG có đúng hai mã, 4.005 có ba mã, 554 có một mã và sáu ECG có chín mã. Nếu hai mã cùng quy về MI ở một ECG, ECG đó được đếm một lần trong MI. `SR` là nhịp xoang không đồng nghĩa `NORM`; HYP không đồng nghĩa tăng huyết áp; AMI trong bảng này nghĩa là **anterior myocardial infarction**, không mặc định là acute. [Từ điển mã và nguồn y khoa](D:/DA-Project/outputs/refactor/baseline/files/docs/label_dictionary.md)

Chi tiết tên, nhóm và số ECG train của đủ 71 mã nằm ở [phụ lục bảng tra](#phu-luc-71-ma).

### Subclass, đồng xuất hiện và likelihood trong train

Mã diagnostic được gộp theo subclass trước, rồi theo class. Bảng dưới tính từ **17.418 ECG/15.023 bệnh nhân train**; mỗi ECG được đếm một lần trong cùng subclass ngay cả khi có nhiều mã cùng dẫn đến nó. Cột `ecg_pct` là phần trăm trên 17.418 ECG, không phải tỷ lệ bệnh trong dân số.

| diagnostic_class | diagnostic_subclass | n_ecg | n_patients | ecg_pct |
| --- | --- | --- | --- | --- |
| CD | CLBBB | 428 | 341 | 2,457 |
| CD | CRBBB | 432 | 370 | 2,48 |
| CD | ILBBB | 62 | 59 | 0,356 |
| CD | IRBBB | 894 | 834 | 5,133 |
| CD | IVCD | 630 | 595 | 3,617 |
| CD | LAFB/LPFB | 1.437 | 1.288 | 8,25 |
| CD | WPW | 64 | 47 | 0,367 |
| CD | _AVB | 658 | 568 | 3,778 |
| HYP | LAO/LAE | 341 | 326 | 1,958 |
| HYP | LVH | 1.708 | 1.511 | 9,806 |
| HYP | RAO/RAE | 79 | 71 | 0,454 |
| HYP | RVH | 102 | 96 | 0,586 |
| HYP | SEHYP | 24 | 24 | 0,138 |
| MI | AMI | 2.466 | 2.118 | 14,158 |
| MI | IMI | 2.618 | 2.214 | 15,03 |
| MI | LMI | 161 | 147 | 0,924 |
| MI | PMI | 13 | 13 | 0,075 |
| NORM | NORM | 7.596 | 7.109 | 43,61 |
| STTC | ISCA | 756 | 691 | 4,34 |
| STTC | ISCI | 318 | 276 | 1,826 |
| STTC | ISC_ | 1.019 | 880 | 5,85 |
| STTC | NST_ | 615 | 580 | 3,531 |
| STTC | STTC | 1.792 | 1.675 | 10,288 |

Các subclass có thể giao nhau, vì vậy tổng các dòng không phải tổng ECG. `AMI` ở đây là nhóm vị trí **anterior myocardial infarction**, không phải mặc định “nhồi máu cấp”. `PMI` có 13 ECG trong train, ít hơn nhiều so với `IMI` có 2.618 ECG; cả số ECG và bệnh nhân cần được xét khi cân nhắc một bài toán về sau.

Bảng sau đếm **ECG có đồng thời hai class** trong train. Đường chéo là số ECG có class tương ứng; ví dụ 1.434 ECG có cả CD và MI, còn 332 ECG có cả NORM và CD. Các cặp không loại trừ nhau và bảng không cho thấy quan hệ nhân quả.

| class | CD | HYP | MI | NORM | STTC |
| --- | --- | --- | --- | --- | --- |
| CD | 3.907 | 625 | 1.434 | 332 | 857 |
| HYP | 625 | 2.119 | 650 | 2 | 1.222 |
| MI | 1.434 | 650 | 4.379 | 1 | 1.055 |
| NORM | 332 | 2 | 1 | 7.596 | 24 |
| STTC | 857 | 1.222 | 1.055 | 24 | 4.186 |

Một ví dụ gốc là ECG **3677**: `{'NORM': 34.0, 'IVCD': 100.0, 'LVOLT': 0.0, 'SR': 0.0}`. Trong chuỗi này LVOLT và SR **có mặt** dù likelihood bằng 0; không tự chuyển chúng thành âm tính. Các giá trị 10, 14, 30 và 34 đều có xuất hiện trong train, lần lượt có thể truy về ECG **13569, 16120, 19056, 3677**. Nguồn hiện tại chưa giải thích đủ tại sao từng trường hợp nhận đúng các mức này; giữ nguyên, không làm tròn hoặc tự gán nghĩa. Likelihood không phải xác suất dự đoán được hiệu chuẩn của mô hình.

Một số mã cần đọc thận trọng: `DIG` mô tả hiệu ứng digitalis, không tự chứng minh ngộ độc; `LNGQT` là QT dài theo mã, không tự chứng minh hội chứng bẩm sinh; `QWAVE` không đủ riêng lẻ để xác nhận nhồi máu. `SR` nói về nhịp xoang, còn `NORM` là nhận định ECG bình thường trong hệ mã; hai khái niệm không thay thế nhau. [Từ điển mã và nguồn y khoa](../DA-Project/outputs/refactor/baseline/files/docs/label_dictionary.md).

<a id="eda-7"></a>
## 7. Nhân khẩu học trong tập train

Sau khi hiểu cách các bản ghi được chia, câu hỏi tiếp theo là những người xuất hiện trong tập train có đặc điểm được ghi nhận như thế nào. Phần này dùng toàn bộ **17.418 ECG của 15.023 bệnh nhân thuộc fold 1–8**; không chọn ECG theo nhãn, chất lượng tín hiệu hay việc có đủ số đo. Nguồn số liệu là [phân tích train](D:/DA-Project/outputs/refactor/baseline/files/docs/demographics.md).

Trong các bảng sau, một ECG đóng góp một quan sát theo bản ghi. Một người có thể đóng góp nhiều ECG; vì vậy, các thống kê theo ECG không tự là thống kê theo người. Trong train, **1.694 người có nhiều ECG**. Tuổi hoặc cân nặng có thể thay đổi qua các lần ghi; việc lấy ECG đầu tiên hoặc trung bình mỗi người sẽ thêm một giả định không nằm trong phép phân tích này.

### 7.1. Tuổi đã được ghi nhận như thế nào?

Tuổi trong khoảng **0–89** được dùng để mô tả bằng số học. Tuổi ghi là **300** được tách riêng theo quy ước ẩn danh của PTB-XL; không được hiểu là 300 tuổi, hay thay bằng một tuổi sinh học cụ thể. Tuổi thông thường vẫn có thể xuất hiện cùng giá trị 300 ở các lần ghi khác nhau của cùng người. [Nguồn quy ước PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/).

| Trạng thái tuổi trong train | ECG | Bệnh nhân có ít nhất một ECG trong trạng thái |
| --- | ---: | ---: |
| 0–89 | 17.201 | 14.832 |
| 300 | 217 | 195 |
| Thiếu hoặc cần xác minh | 0 | 0 |

Số bệnh nhân ở hai dòng đầu không cộng thành tổng bệnh nhân vì có **4 người** xuất hiện ở cả hai trạng thái. Trên **17.201 ECG** có tuổi thông thường, trung vị là **61 tuổi**, trung bình **59,35**, tứ phân vị 25%–75% là **50–72 tuổi**, và khoảng quan sát là **2–89 tuổi**. Trung vị là giá trị ở giữa khi sắp các tuổi; tứ phân vị chia phần dữ liệu đã sắp thành bốn phần. Các số này mô tả ECG có tuổi thông thường, không mô tả tuổi thật của nhóm ghi 300.

| Nhóm tuổi | Số ECG | Tỷ lệ trên 17.418 ECG |
| --- | ---: | ---: |
| Dưới 18 | 111 | 0,64% |
| 18–39 | 2.168 | 12,45% |
| 40–59 | 5.593 | 32,11% |
| 60–79 | 7.476 | 42,92% |
| 80–89 | 1.853 | 10,64% |
| Ẩn danh 300 | 217 | 1,25% |

![Biểu đồ từ 07_demographics](EDA_ECG_hinh_minh_hoa/07_demographics_cell8_image2.png)

Histogram chia tuổi thành các khoảng rồi đếm số ECG trong từng khoảng. Cột cao hơn chỉ cho thấy có nhiều ECG hơn trong khoảng đó. Dãy tuổi 300 được tách khỏi histogram tuổi thông thường; nếu gộp vào phép tính, giá trị 300 sẽ kéo trung bình sai ý nghĩa. Nhóm 60–79 chiếm nhiều ECG nhất theo phân nhóm trên, nhưng không thể từ đó suy ra cơ cấu tuổi của dân số nói chung.

### 7.2. Sex theo bản ghi và theo bệnh nhân

Trong bảng nguồn, `sex=0` được mô tả là nam và `sex=1` là nữ. Đây là trường được ghi trong dataset; mã 0 là một giá trị hợp lệ, không phải ô thiếu. Ở mức người, các bản ghi của cùng bệnh nhân được xem cùng nhau; nếu chỉ có một mã hợp lệ thì dùng mã đã thấy. Có cả hai mã sẽ được để riêng để xác minh, không chọn theo đa số.

| Đơn vị | Nam | Nữ | Tổng |
| --- | ---: | ---: | ---: |
| ECG | 9.089 (52,18%) | 8.329 (47,82%) | 17.418 |
| Bệnh nhân | 7.668 (51,04%) | 7.355 (48,96%) | 15.023 |

![Biểu đồ từ 07_demographics](EDA_ECG_hinh_minh_hoa/07_demographics_cell10_image1.png)

Mẫu số của hai biểu đồ khác nhau. Tỷ lệ nam theo ECG cao hơn theo người vì mỗi người không đóng góp cùng số ECG; bảng không tự giải thích nguyên nhân khác biệt. Không có bệnh nhân train nào có cả hai mã hợp lệ trong kiểm tra này.

### 7.3. Chiều cao, cân nặng và những giá trị ở rìa

Chiều cao có đơn vị cm, cân nặng kg. Các thống kê sau sử dụng số hữu hạn dương được ghi nhận; một ô có giá trị không tự đảm bảo giá trị đó đúng. Q1–Q3 là khoảng từ phân vị 25% đến 75%.

| Trường | ECG có số hữu hạn dương | Trung vị | Q1–Q3 | Nhỏ nhất–lớn nhất | ECG thiếu |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chiều cao | 5.558 | 166 cm | 160–174 cm | 6–209 cm | 11.860 (68,09%) |
| Cân nặng | 7.237 | 70 kg | 60–80 kg | 5–210 kg | 10.181 (58,45%) |

![Biểu đồ từ 07_demographics](EDA_ECG_hinh_minh_hoa/07_demographics_cell12_image1.png)

Histogram cho biết số ECG theo khoảng số đo. Trong biểu đồ hộp, đường giữa hộp là trung vị, hai cạnh hộp là Q1 và Q3; điểm ngoài râu theo quy tắc 1,5 lần khoảng tứ phân vị **IQR = Q3 − Q1** là điểm nổi bật về thống kê, chưa chứng minh sai. Có hai ECG train ghi chiều cao **6 cm**, chẳng hạn ECG 9317 và 9384. Chúng cần được đối chiếu nguồn và bối cảnh; không có căn cứ từ bảng này để sửa thành 160 cm hay tự loại. Chiều cao và cân nặng của trẻ em cũng cần được đọc trong ngữ cảnh tuổi.

### 7.4. Thiếu dữ liệu và hai số đo cùng xuất hiện

| Tổ hợp ô chiều cao/cân nặng | ECG train | Tỷ lệ trên 17.418 ECG |
| --- | ---: | ---: |
| Có cả hai | 5.378 | 30,88% |
| Có chiều cao, thiếu cân nặng | 180 | 1,03% |
| Thiếu chiều cao, có cân nặng | 1.859 | 10,67% |
| Thiếu cả hai | 10.001 | 57,42% |

![Biểu đồ từ 07_demographics](EDA_ECG_hinh_minh_hoa/07_demographics_cell14_image2.png)

Mỗi ô trong hình thiếu theo tuổi–sex cần được đọc cùng số ECG của nhóm đó. Ví dụ, ở nam 18–39 tuổi có **866/1.086 ECG** thiếu chiều cao (79,74%); ở nữ cùng nhóm tuổi có **860/1.082** (79,48%). Sự khác nhau giữa nhóm mô tả cách thông tin được ghi trong bộ dữ liệu, chưa xác định tại sao bị thiếu. Một nhóm không có ECG không có tỷ lệ để tính, khác với nhóm có ECG nhưng tỷ lệ thiếu bằng 0%.

![Biểu đồ từ 07_demographics](EDA_ECG_hinh_minh_hoa/07_demographics_cell16_image1.png)

Biểu đồ phân tán đặt chiều cao trên một trục, cân nặng trên trục kia; mỗi điểm là một ECG có cả hai số đo hữu hạn dương. Hình dùng **5.378 ECG của 5.108 người**. Một người có thể xuất hiện nhiều điểm; hình chỉ mô tả phần có đủ hai số đo, không chứng minh quan hệ nhân quả và không đại diện chắc chắn cho toàn train.


### Hình bổ sung — Train

![Train: age_state](EDA_ECG_hinh_minh_hoa/train_age_state.png)

Train: 17.201 ECG có tuổi thông thường và 217 ECG ghi tuổi 300, trên tổng 17.418 ECG; tuổi 300 được đếm riêng.

![Train: missing](EDA_ECG_hinh_minh_hoa/train_missing.png)

Train: 11.860/17.418 ECG thiếu chiều cao và 10.181/17.418 thiếu cân nặng. Theo người, tương ứng 9.743/15.023 và 8.214/15.023 thiếu toàn bộ trường qua các ECG.

<a id="eda-8"></a>
## 8. Nhân khẩu học của validation và test

Validation là **fold 9**; test là **fold 10**. Hai tập được phân tích độc lập bằng cùng định nghĩa như train; không loại một ECG khỏi thống kê tuổi vì thiếu cân nặng. Nguồn lần lượt là [validation](D:/DA-Project/outputs/refactor/baseline/files/docs/demographics_validation.md) và [test](D:/DA-Project/outputs/refactor/baseline/files/docs/demographics_test.md).

### 8.1. Validation

Validation có **2.183 ECG của 1.942 người**, trong đó **189 người** có nhiều ECG. Có **42 ECG của 35 người** ghi tuổi 300; trên **2.141 ECG tuổi thông thường**, trung vị là **62**, Q1–Q3 là **49–73**, khoảng quan sát **3–89 tuổi**. Nhóm tuổi 60–79 chiếm **932/2.183 ECG**, hay 42,69%.

Theo ECG, nam chiếm **1.133/2.183 (51,90%)**, nữ **1.050/2.183 (48,10%)**. Theo bệnh nhân, nam **1.003/1.942 (51,65%)**, nữ **939/1.942 (48,35%)**. Không có người nào có nhiều hơn một mã sex hợp lệ theo phép kiểm tra này.

| Số đo validation | Có số hữu hạn dương | Trung vị | Q1–Q3 | Nhỏ nhất–lớn nhất | Thiếu trong 2.183 ECG |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chiều cao | 717 | 167 cm | 160–174 | 80–190 cm | 1.466 (67,16%) |
| Cân nặng | 1.109 | 71 kg | 62–80 | 5–180 kg | 1.074 (49,20%) |

![Biểu đồ từ 08_validation_test_demographics](EDA_ECG_hinh_minh_hoa/08_validation_test_demographics_cell27_image1.png)

Trong validation có **692 ECG** có cả hai số đo, **25** có chiều cao nhưng thiếu cân nặng, **417** thiếu chiều cao nhưng có cân nặng và **1.049** thiếu cả hai. Một giá trị 5 kg được giữ trong kết quả và cần xét tuổi, nguồn cùng bối cảnh; bản thân giá trị nhỏ không đủ để khẳng định sai.

![Biểu đồ từ 08_validation_test_demographics](EDA_ECG_hinh_minh_hoa/08_validation_test_demographics_cell29_image2.png)

Ví dụ về nhóm nhỏ: nữ dưới 18 tuổi trong validation chỉ có **5 ECG**, trong đó 2 ECG thiếu chiều cao. Tỷ lệ 40% đi cùng mẫu số 5 và không nên được diễn giải như ước lượng ổn định cho mọi trẻ nữ.


### Hình bổ sung — Validation

![Validation: age_state](EDA_ECG_hinh_minh_hoa/validation_age_state.png)

Validation: 2.141/2.183 ECG có tuổi thông thường; 42 ECG ghi 300 và không được đưa vào thống kê tuổi chính xác.

![Validation: age_hist](EDA_ECG_hinh_minh_hoa/validation_age_hist.png)

Validation: histogram dùng 2.141 ECG tuổi thông thường; trung vị 62 tuổi và nhóm 60–79 có 932 ECG.

![Validation: sex](EDA_ECG_hinh_minh_hoa/validation_sex.png)

Validation: nam chiếm 1.133/2.183 ECG và 1.003/1.942 bệnh nhân; hai biểu đồ dùng hai mẫu số khác nhau.

![Validation: missing](EDA_ECG_hinh_minh_hoa/validation_missing.png)

Validation: 1.466/2.183 ECG thiếu height và 1.074/2.183 thiếu weight; bảng theo người xem từng bệnh nhân qua các ECG.

![Validation: scatter](EDA_ECG_hinh_minh_hoa/validation_scatter.png)

Validation: 692 ECG của 662 bệnh nhân có cả hai số đo hữu hạn dương; mỗi điểm là một ECG và một người có thể đóng góp nhiều điểm.

### 8.2. Test

Test có **2.198 ECG của 1.904 người**, trong đó **228 người** có nhiều ECG. Tuổi 300 xuất hiện ở **34 ECG của 32 người**; trên **2.164 ECG tuổi thông thường**, trung vị **63**, Q1–Q3 **50–74**, khoảng quan sát **4–89 tuổi**. Nhóm 60–79 có **933/2.198 ECG**, tức 42,45%.

Theo ECG, nam có **1.132/2.198 (51,50%)**, nữ **1.066/2.198 (48,50%)**. Theo bệnh nhân, nam **969/1.904 (50,89%)**, nữ **935/1.904 (49,11%)**. Không có người nào có nhiều hơn một mã sex hợp lệ theo phép kiểm tra.

| Số đo test | Có số hữu hạn dương | Trung vị | Q1–Q3 | Nhỏ nhất–lớn nhất | Thiếu trong 2.198 ECG |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chiều cao | 699 | 165 cm | 160–174 | 6–197 cm | 1.499 (68,20%) |
| Cân nặng | 1.075 | 71 kg | 61–81 | 15–250 kg | 1.123 (51,09%) |

![Biểu đồ từ 08_validation_test_demographics](EDA_ECG_hinh_minh_hoa/08_validation_test_demographics_cell47_image1.png)

Biểu đồ giữ toàn bộ miền số đo quan sát, kể cả 6 cm và 250 kg. Đây là các giá trị cần kiểm tra, không phải bằng chứng đủ để tự sửa hoặc loại. Test có **678 ECG** có cả hai số đo hữu hạn dương; các ECG thiếu một số đo vẫn tham gia các phép phân tích phù hợp ở cột còn lại. Tỷ lệ thiếu và trung vị trong từng tập mô tả dữ liệu được ghi; chúng không xác định nguyên nhân thiếu hoặc khả năng tổng quát hóa của mô hình.


### Hình bổ sung — Test

![Test: age_state](EDA_ECG_hinh_minh_hoa/test_age_state.png)

Test: 2.164/2.198 ECG có tuổi thông thường; 34 ECG ghi 300 được đếm riêng.

![Test: age_hist](EDA_ECG_hinh_minh_hoa/test_age_hist.png)

Test: histogram dùng 2.164 ECG tuổi thông thường; trung vị 63 tuổi và 933 ECG thuộc nhóm 60–79.

![Test: sex](EDA_ECG_hinh_minh_hoa/test_sex.png)

Test: nam chiếm 1.132/2.198 ECG và 969/1.904 bệnh nhân; tỷ lệ theo ECG và người không dùng chung mẫu số.

![Test: missing](EDA_ECG_hinh_minh_hoa/test_missing.png)

Test: 1.499/2.198 ECG thiếu height và 1.123/2.198 thiếu weight; trạng thái theo người được tổng hợp qua các ECG.

![Test: heatmap](EDA_ECG_hinh_minh_hoa/test_heatmap.png)

Test: mỗi ô cho tỷ lệ thiếu height hoặc weight trong một nhóm tuổi–sex, kèm số ECG của nhóm; ô ít ECG cần được đọc thận trọng.

![Test: scatter](EDA_ECG_hinh_minh_hoa/test_scatter.png)

Test: 678 ECG của 641 bệnh nhân có cả hai số đo hữu hạn dương; số đo biên vẫn nằm trên hình.

### Thiếu theo bệnh nhân và các tổ hợp hai số đo

Theo bệnh nhân, “không thiếu” nghĩa là mọi ECG của người đó trong phạm vi đang xét đều có ô được ghi; “thiếu toàn bộ” nghĩa là mọi ECG đều thiếu; “thiếu một phần” nghĩa là có ECG thiếu và có ECG không thiếu. Đối với chiều cao và cân nặng, bản khảo sát ghi nhận **0 người thiếu một phần** ở cả ba tập. Điều đó chỉ mô tả bản metadata này, không giải thích nguyên nhân thiếu.

| Phạm vi | Người | Height không thiếu / thiếu toàn bộ | Weight không thiếu / thiếu toàn bộ |
| --- | ---: | ---: | ---: |
| Train | 15.023 | 5.280 / 9.743 | 6.809 / 8.214 |
| Validation | 1.942 | 685 / 1.257 | 1.039 / 903 |
| Test | 1.904 | 662 / 1.242 | 982 / 922 |
| Toàn dataset | 18.869 | 6.627 / 12.242 | 8.830 / 10.039 |

Bảng tiếp theo đếm **ECG**, dùng `isna()` trên hai ô nguồn. “Có” chỉ nghĩa là ô được ghi nhận; nó chưa xác nhận số đo hợp lý. Các tổ hợp cộng thành tổng ECG trong từng phạm vi.

| Phạm vi | Có cả hai | Có height, thiếu weight | Thiếu height, có weight | Thiếu cả hai | Tổng ECG |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 5.378 | 180 | 1.859 | 10.001 | 17.418 |
| Validation | 692 | 25 | 417 | 1.049 | 2.183 |
| Test | 678 | 21 | 397 | 1.102 | 2.198 |
| Toàn dataset | 6.748 | 226 | 2.673 | 12.152 | 21.799 |

Chẳng hạn, một ECG thiếu weight vẫn được tính trong thống kê tuổi và trong cột “có height, thiếu weight”. Không thể dùng tỷ lệ thiếu theo ECG để thay tỷ lệ thiếu theo người. [Bảng toàn bộ](../DA-Project/outputs/refactor/baseline/files/docs/metadata_overview.md).

<a id="eda-9"></a>
## 9. Toàn cảnh metadata của PTB-XL

Sau khi xem riêng từng tập, phần này tính trực tiếp trên **21.799 ECG của 18.869 bệnh nhân**, không lấy trung bình các tỷ lệ của train, validation và test. Mọi số liệu dưới đây lấy từ [báo cáo toàn cảnh metadata](D:/DA-Project/outputs/refactor/baseline/files/docs/metadata_overview.md).

### 9.1. Độ đầy đủ và nhân khẩu học toàn bộ

Có **293 ECG của 262 người** ghi tuổi 300. Với **21.506 ECG tuổi thông thường**, tuổi trung vị là **61**. Không thấy ô tuổi hoặc sex thiếu theo cách đọc bảng này. Chiều cao thiếu **14.825/21.799 ECG (68,01%)**; cân nặng thiếu **12.378/21.799 (56,78%)**. Hai số đo hữu hạn dương cùng xuất hiện ở **6.748 ECG**. Nhóm thiếu cả hai có **12.152 ECG**; có chiều cao nhưng thiếu cân nặng là **226**, còn thiếu chiều cao nhưng có cân nặng là **2.673**.

![Biểu đồ từ 09_metadata_overview](EDA_ECG_hinh_minh_hoa/09_metadata_overview_cell7_image1.png)

Biểu đồ bao phủ 28 cột. Thanh càng dài cho thấy cột càng thường thiếu theo ECG; thiếu được tính từ ô nguồn mà pandas nhận là thiếu. Cần đọc tên cột trước khi suy nghĩa: thiếu cân nặng khác thiếu một ghi chú ngoại tâm thu, và ô ghi chú trống không chứng minh chắc chắn không có hiện tượng đó. Một số chuỗi nguyên bản có chữ `nan`, khoảng trắng hoặc dấu hỏi; chúng không tự biến cả ô thành giá trị thiếu.

![Biểu đồ từ 09_metadata_overview](EDA_ECG_hinh_minh_hoa/09_metadata_overview_cell19_image2.png)

Hình tuổi toàn bộ được tính từ các ECG trong toàn bảng. Trung vị 61 không bao gồm nhóm 300 và không đại diện một tuổi duy nhất cho mỗi người. Chiều cao/cân nặng có độ thiếu cao, vì thế các biểu đồ mô tả người có số đo cần được hiểu cùng độ bao phủ; không có đủ bằng chứng để khẳng định nhóm được đo đại diện cho toàn bộ bộ dữ liệu.

### 9.2. Nguồn thu thập, thiết bị và thông tin kiểm duyệt

Trong bản hiện tại có **51 mã site** và **11 chuỗi thiết bị**. Site `0.0` đóng góp **8.940/21.799 ECG (41,01%)**, còn chuỗi thiết bị `CS100    3` xuất hiện ở **6.140/21.799 (28,17%)**. Khoảng trắng là một phần của chuỗi gốc; hai chuỗi gần giống chưa chắc có thể tự gộp thành một thiết bị.

![Biểu đồ từ 09_metadata_overview](EDA_ECG_hinh_minh_hoa/09_metadata_overview_cell34_image1.png)

Hình trình bày số ECG theo nhóm nguồn. Nhóm lớn có nhiều bản ghi đóng góp cho thống kê tổng hơn; điều đó không tự chứng minh chất lượng thu tín hiệu tốt hoặc kém hơn. Một bệnh nhân có thể có ECG ở nhiều site hoặc thiết bị, nên tổng số người cộng qua các nhóm có thể lớn hơn tổng số người khác nhau.

Có **16.056/21.799 ECG** có `validated_by_human=True`. Đây là thông tin về quy trình ghi nhận/xác nhận trong metadata, không phải bằng chứng từng nhận định đều chính xác. `second_opinion`, `initial_autogenerated_report` và `validated_by` mô tả những khía cạnh khác nhau; không được cộng thành một điểm tin cậy chung.

Ngày hiển thị đã được dịch theo từng bệnh nhân để bảo vệ riêng tư. Có **2.930 cặp ECG liên tiếp cùng người**, trong đó **1 cặp** có khoảng cách ngày bằng 0. Có **1.316 văn bản báo cáo được lặp nguyên dạng**. Cùng ngày hoặc cùng câu báo cáo không chứng minh hai waveform giống nhau; năm giữa những người khác nhau không dùng để suy ra xu hướng thu thập thực tế.

### 9.3. Ghi chú tín hiệu và văn bản báo cáo

Những trường như `baseline_drift`, `static_noise`, `burst_noise` và `electrodes_problems` ghi chú về thu tín hiệu. `extra_beats` mô tả nhịp phụ, còn `pacemaker` liên quan máy tạo nhịp; không gộp sáu cột thành sáu loại nhiễu. Một ghi chú có dấu hỏi giữ nguyên mức chưa chắc chắn của văn bản. Một ô rỗng có nghĩa không có nội dung được ghi theo cách đọc này, không xác nhận hiện tượng không xảy ra.

Nhóm NORM có **769/9.514 ECG (8,08%)** ghi nội dung ở `baseline_drift`, và **1.278/9.514 (13,43%)** ở `static_noise`. Đây là số ECG có nội dung trong trường, không phải tỷ lệ waveform được xác minh có nhiễu. So sánh giữa nhóm còn chịu ảnh hưởng của thành phần bệnh nhân, thiết bị và cách ghi chú.

### 9.4. Nhãn ghi nhận trên toàn bộ dữ liệu

Tất cả **21.799 ECG** đủ điều kiện đọc mã theo kiểm tra cấu trúc. Có **28.992 cặp ECG–mã có likelihood 0** vẫn hiện diện. Các mã được gộp theo class ở đây để mô tả sự xuất hiện trong báo cáo; đây chưa phải ma trận nhãn huấn luyện hay chẩn đoán bệnh được xác nhận.

| Class được ghi | ECG | Bệnh nhân | Tuổi thông thường: trung vị; số ECG có tuổi thông thường | ECG thiếu chiều cao | ECG thiếu cân nặng |
| --- | ---: | ---: | --- | ---: | ---: |
| NORM | 9.514 | 8.896 | 54 tuổi; 9.483 ECG | 65,80% | 44,67% |
| MI | 5.469 | 4.670 | 67 tuổi; 5.348 ECG | 74,24% | 71,80% |
| STTC | 5.235 | 4.577 | 67 tuổi; 5.099 ECG | 63,90% | 61,81% |
| CD | 4.898 | 4.295 | 67 tuổi; 4.756 ECG | 68,01% | 62,88% |
| HYP | 2.649 | 2.384 | 67 tuổi; 2.593 ECG | 60,89% | 59,46% |

![Trong từng class, ECG đến từ những site nào](EDA_ECG_hinh_minh_hoa/09_metadata_overview_cell45_image1.png)

Hình này biểu diễn tỷ lệ ECG theo site **trong từng class**; ví dụ ô MI tại site 0.0 là 43,7%. Hình chỉ hiển thị một phần danh sách site, nên cần xem bảng nguồn để có đầy đủ các site. Đây không phải biểu đồ tổng số ECG của từng class.

Mỗi tỷ lệ thiếu trong bảng lấy tổng ECG của chính class làm mẫu số. Các class giao nhau nên số ECG hoặc bệnh nhân trong năm dòng không cộng thành tổng dataset. Tuổi trung vị thấp hơn trong NORM là khác biệt mô tả ở các ECG có tuổi thông thường; không thể từ đó kết luận nguyên nhân hay mức nguy cơ cho một cá nhân.

Ví dụ về đơn vị đếm: MI có **3.407/5.469 ECG nam (62,30%)**, nhưng **2.866/4.670 bệnh nhân nam (61,37%)**. Chênh lệch xuất hiện vì số bản ghi mỗi người không giống nhau. NORM có **445 ECG** đồng thời thuộc ít nhất một class khác. Riêng **415/9.514 ECG NORM** cũng có mã quy về CD. Đây là quan sát về chú giải; không tự xóa một mã hoặc coi mọi nhóm class là loại trừ nhau.

Cùng một bảng chéo site–class có thể trả lời hai câu hỏi khác nhau. Trong **5.469 ECG MI**, có **2.390** thuộc site `0.0`, tức **43,70% của nhóm MI**. Nếu hỏi **trong site 0.0 có bao nhiêu ECG được ghi MI**, mẫu số là **8.940 ECG của site đó**, cho kết quả **2.390/8.940 = 26,73%**. Hai tỷ lệ có cùng tử số nhưng mô tả hai hướng khác nhau; các class có thể giao nhau và không nhất thiết cộng thành 100%.

Các bảng chi tiết theo từng mã, subclass, class, nguồn và các trường metadata được giữ trong [phụ lục phân tích toàn cảnh](D:/DA-Project/outputs/refactor/baseline/files/docs/metadata_overview.md). Nhóm có ít ECG vẫn cần đọc cùng số quan sát, không rút kết luận mạnh chỉ từ một tỷ lệ lớn. Các thống kê là mô tả dữ liệu và ghi chú, không chứng minh nguyên nhân hay hiệu năng mô hình.



### Hình bổ sung — Toàn dataset

![Toàn dataset: sex](EDA_ECG_hinh_minh_hoa/all_sex.png)

Toàn dataset: 11.354/21.799 ECG và 9.640/18.869 bệnh nhân được ghi mã nam; hai mẫu số không thay thế nhau.

![Toàn dataset: measurements](EDA_ECG_hinh_minh_hoa/all_measurements.png)

Toàn dataset: hình mô tả 6.974 ECG có height và 9.421 ECG có weight; các giá trị biên được giữ trong phân bố.

![Toàn dataset: missing_demographics](EDA_ECG_hinh_minh_hoa/all_missing_demographics.png)

Toàn dataset: 14.825/21.799 ECG thiếu height và 12.378/21.799 thiếu weight; phần theo bệnh nhân dùng 18.869 người làm mẫu số.

![Toàn dataset: heatmap](EDA_ECG_hinh_minh_hoa/all_heatmap.png)

Toàn dataset: tỷ lệ thiếu số đo được chia theo tuổi–sex; mỗi ô cần đọc cùng số ECG để nhận biết nhóm nhỏ.

![Toàn dataset: scatter](EDA_ECG_hinh_minh_hoa/all_scatter.png)

Toàn dataset: hình gồm 6.748 ECG của 6.411 bệnh nhân có cả hai số đo hữu hạn dương; đây không phải mẫu đại diện ngẫu nhiên của mọi người.

### Thời gian, báo cáo và tổ hợp ghi chú

Trong nhóm bệnh nhân có nhiều ECG có **2.930 khoảng** giữa hai lần ghi liên tiếp sau khi sắp xếp thời gian hợp lệ. Trung vị khoảng cách là **10,93 ngày**, tứ phân vị thứ nhất–thứ ba khoảng **3,04–85,71 ngày**, nhỏ nhất 0 và lớn nhất khoảng 1.707,12 ngày. Một cặp cùng thời điểm không tự chứng minh tín hiệu giống nhau. Ngày đã dịch theo từng người: chỉ dùng chênh lệch **trong cùng người** theo quy ước nguồn, không suy xu hướng thu thập chung từ năm hiển thị giữa những người khác nhau.

Trên 21.799 ECG có **9.887 chuỗi `report` khác nhau**, trong đó **1.316 chuỗi xuất hiện hơn một lần**; **13.228 ECG** thuộc nhóm có báo cáo lặp nguyên văn. Có 2 báo cáo rỗng theo phép đếm văn bản. Một câu báo cáo phổ biến có thể dùng cho nhiều waveform; trùng văn bản không chứng minh trùng tín hiệu hoặc bệnh nhân.

Sáu cột ghi chú không có vai trò giống nhau: bốn cột đầu liên quan thu tín hiệu, `extra_beats` liên quan nhịp thêm và `pacemaker` là ghi chú về máy tạo nhịp. Ví dụ có **303 ECG** có nội dung ở cả `baseline_drift` và `static_noise`; **50 ECG** có nội dung ở cả `extra_beats` và `pacemaker`. Chỉ đang đếm **ô có nội dung**, chưa định mức độ nhiễu hay xác nhận bệnh. Một ECG có thể nằm trong nhiều tổ hợp. [Các bảng thời gian, báo cáo và ghi chú](../DA-Project/outputs/refactor/baseline/files/docs/metadata_overview.md).

<a id="eda-10"></a>
## 10. Từ metadata đến một tín hiệu ECG cụ thể

Sau khi đã hiểu metadata và các nhóm mã, cần xem tín hiệu thật để biết một đường biểu diễn được tạo ra từ dữ liệu nào. Ví dụ dưới đây dùng **ECG 1**, thuộc bệnh nhân 15709, fold 3 của train. Bản ghi được chọn vì có ECG ID nhỏ nhất trong train, không phải vì tín hiệu có hình dạng đẹp hay đã được xác nhận là bình thường.

### 10.1. Từ hàng metadata đến file

Ở hàng này, `filename_hr` có giá trị `records500/00000/00001_hr`. Đây là đường dẫn tương đối, chưa có đuôi file. Ghép với thư mục gốc PTB-XL sẽ tìm được hai file cùng tên gốc:

- `00001_hr.hea` là **header**, chứa thông tin mô tả và hướng dẫn đọc bản ghi.
- `00001_hr.dat` chứa các giá trị tín hiệu số được lưu theo định dạng WFDB.

Metadata còn chứa `report` và `scp_codes`. Với ECG 1, mã nguồn là `{'NORM': 100.0, 'LVOLT': 0.0, 'SR': 0.0}`. Chúng cho biết những mã được ghi trong dữ liệu; đặc biệt, `0.0` không có nghĩa mã tương ứng là âm tính. Không thể dùng việc đọc được waveform để tự xác nhận các mã đó. [Nguồn: kết quả đọc ECG 1](../DA-Project/outputs/refactor/baseline/files/docs/single_waveform.md).

### 10.2. Header nói gì?

Dòng đầu của header là `00001_hr 12 500 5000`. Bốn thành phần lần lượt là tên bản ghi, **12 chuyển đạo**, tần số lấy mẫu **500 Hz** và **5.000 mẫu trên mỗi chuyển đạo**. Các dòng sau ghi tên từng chuyển đạo, file dữ liệu, định dạng lưu, đơn vị và hệ số hiệu chuẩn. Tất cả 12 chuyển đạo của bản ghi này cùng dùng file `00001_hr.dat`; không cần có 12 file `.dat` riêng.

Một **chuyển đạo** là một góc nhìn của hoạt động điện được ghi, không đồng nghĩa với một điện cực riêng. Tên theo header lần lượt là I, II, III, AVR, AVL, AVF, V1 đến V6. Các tên AVR, AVL, AVF được giữ đúng cách viết trong nguồn; trong tài liệu y khoa cũng thường gặp cách viết aVR, aVL, aVF. [WFDB — định dạng header](https://physionet.org/physiotools/wag/header-5.htm).

Ở ECG 1, mỗi lead có 5.000 mẫu và được lấy mẫu 500 lần mỗi giây. Thời lượng tính từ số mẫu là `5.000 / 500 = 10 giây`. Cùng một tần số lấy mẫu không có nghĩa tim đập 500 lần mỗi giây; tần số lấy mẫu nói về mật độ số liệu được lưu.

### 10.3. Mảng tín hiệu có hai chiều như thế nào?

Sau khi WFDB đọc bản ghi, mảng biên độ vật lý có hình dạng `(5000, 12)`: **hàng là thời điểm lấy mẫu, cột là chuyển đạo**. Vì vậy có 5.000 × 12 = 60.000 giá trị, nhưng vẫn chỉ có 5.000 thời điểm lấy mẫu cho mỗi lead.

| Cách đọc | Đối tượng nhận được | Ý nghĩa |
| --- | --- | --- |
| `X[0, :]` | 12 giá trị | Biên độ của cả 12 lead tại mẫu đầu |
| `X[:, 1]` | 5.000 giá trị | Toàn bộ lead II, vì II ở cột 1 của header này |
| `X[0, 1]` | Một giá trị | Biên độ lead II tại mẫu đầu, là **−0,050 mV** |
| `X[:5, :]` | 5 hàng × 12 cột | Năm thời điểm đầu, giữ đủ các lead |

Chỉ số Python bắt đầu từ 0. Không mặc định cột 1 luôn là lead II cho mọi bộ dữ liệu; ở đây thứ tự đã được đọc từ header. `float64` và `int64` là kiểu biểu diễn các mảng được đọc vào bộ nhớ trong lần phân tích; `format 16` là cách dữ liệu được lưu trong file. Chúng mô tả các tầng khác nhau.

### 10.4. Từ chỉ số mẫu sang thời gian

Với chỉ số mẫu `k` và tần số `fs`, thời gian tương đối từ đầu bản ghi là **`t = k / fs`**. Ở 500 Hz, hai mẫu liên tiếp cách `1/500` giây, tức **0,002 giây hay 2 ms**.

| Chỉ số | Thời điểm | Biên độ lead II |
| ---: | ---: | ---: |
| 0 | 0 giây | −0,050 mV |
| 1 | 0,002 giây | −0,050 mV |
| 500 | 1 giây | 0,010 mV |
| 4.999 | 9,998 giây | 0,205 mV |

Mẫu cuối ở **9,998 giây**, dù thời lượng bản ghi là **10 giây**. Hai số không mâu thuẫn: chỉ số đi từ 0 đến 4.999, còn thời lượng được tính bằng số mẫu nhân với khoảng cách lấy mẫu. Một lát cắt từ 0 đến trước 1 giây có 500 mẫu, kết thúc ở mẫu 0,998 giây.

### 10.5. Giá trị trong file trở thành mV ra sao?

Header mô tả `gain = 1.000` đơn vị số trên mỗi mV và `baseline = 0` cho từng lead trong ECG này. Biên độ vật lý được tính theo công thức:

**Biên độ mV = (giá trị digital − baseline) / gain.**

Ví dụ, mẫu đầu của lead II có giá trị digital −50. Áp dụng `(−50 − 0) / 1.000` được **−0,050 mV**, đúng với giá trị WFDB trả về. Gain và baseline phải được lấy riêng cho từng lead trong header; không mặc định mọi bản ghi đều giống ví dụ này. Baseline dùng để hiệu chuẩn số cũng khác khái niệm đường nền tín hiệu trôi theo thời gian.

Với gain 1.000, một bước digital tương ứng 0,001 mV. Đó là **bước biểu diễn**, không tự xác nhận độ chính xác đo lường của thiết bị. Với WFDB format 16, mã digital −32768 biểu thị mẫu không hợp lệ; không đưa mã đó vào phép chia như một biên độ thật.

Trong bản ghi này, cả **60.000/60.000** phần tử đều hợp lệ để đối chiếu, không thấy NaN/Inf, và sai số tuyệt đối lớn nhất giữa phép đổi trên và mảng vật lý WFDB là **0 mV**. Giá trị đầu và checksum WFDB của từng lead cũng khớp header. Các kiểm tra xác nhận cách đọc và hiệu chuẩn của ví dụ, không chứng minh chất lượng sinh lý hoặc chẩn đoán. [WFDB Python](https://wfdb.readthedocs.io/en/latest/wfdb.html).

### 10.6. Đọc waveform trên hình

![ECG 1, lead II trong hai giây đầu](EDA_ECG_hinh_minh_hoa/bfd2ecce31_ecg_00001_II_0-2s.png)

**Hình 10.1 — ECG 1, chuyển đạo II, từ 0 đến trước 2 giây.** Đường màu cam nối 1.000 mẫu; trục ngang là thời gian, trục dọc là biên độ mV. Hai biến đổi hẹp nổi bật gần 0,22 và 1,15 giây là các đặc điểm hình dạng có thể dùng làm điểm bắt đầu quan sát. Hình không gắn nhãn chuyên gia cho từng sóng và không đủ để kết luận bệnh.

![ECG 1 với đủ 12 chuyển đạo](EDA_ECG_hinh_minh_hoa/0974efe62e_ecg_00001_12lead.png)

**Hình 10.2 — ECG 1, toàn bộ 10 giây ở 12 chuyển đạo.** Mỗi ô là một lead và các ô dùng chung thang biên độ trong ECG này. Một số biến đổi cùng thời điểm có hướng và độ lớn khác nhau giữa các lead; chẳng hạn đỉnh nổi bật ở I hướng lên, còn V2 có thành phần hướng xuống sâu hơn. Đây là các góc nhìn khác nhau của cùng bản ghi, không phải 12 bệnh nhân hay 12 bản ghi độc lập. Cùng thang trục giúp đối chiếu độ lớn trong hình, nhưng không xác nhận nguyên nhân của hình dạng.

<a id="eda-11"></a>
## 11. Quan sát nhiều ECG để hiểu sự đa dạng

Một ECG đầu tiên giúp hiểu định dạng dữ liệu, nhưng không đại diện cho tất cả cách tín hiệu có thể xuất hiện. Vì vậy thư viện ví dụ được chọn theo nhiều tiêu chí và tách riêng các tập. Từ mỗi tập, 50 ECG được chọn ngẫu nhiên không hoàn lại bằng seed cố định; sau đó bổ sung các ECG để phủ các nhóm mã, ghi chú, thiết bị, site, tuổi, sex và kiểm duyệt đã quan sát. Một ECG thỏa nhiều tiêu chí vẫn chỉ được tính một lần. Việc phủ là phủ **các đặc điểm metadata đã định nghĩa**, không bảo đảm đã thấy mọi dạng waveform.

| Tập | Seed | ECG toàn tập | ECG được chọn sau khử trùng | ECG đã tạo hình | ECG còn lại chưa tạo hình |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 42 | 17.418 | 115 | 115 | 17.303 |
| Validation | 43 | 2.183 | 113 | 113 | 2.070 |
| Test | 44 | 2.198 | 117 | 117 | 2.081 |

Trong mỗi tập, hình được tạo cho mọi ECG đã chọn ở đợt này, không có ca tạo hình thất bại được báo cáo. **Đã tạo hình không đồng nghĩa người đọc đã mở hoặc đánh giá hình.** Danh mục lưu cả ID, split và lý do chọn để truy lại; một kết quả bất thường nhìn bằng mắt vẫn cần bằng chứng trước khi kết luận. [Nguồn: thư viện waveform](../DA-Project/outputs/refactor/baseline/files/docs/waveform_gallery.md).

### 11.1. So hai bản ghi và chú ý thang đo

![ECG 146, đủ 12 chuyển đạo](EDA_ECG_hinh_minh_hoa/4c114426e5_ecg_00146_12lead.png)

**Hình 11.1 — ECG 146 thuộc train, được chọn trong nhóm phủ metadata.** So với ECG 1 ở Hình 10.2, hình này có các biến đổi nổi bật theo hình dạng và biên độ khác nhau. Tuy nhiên, thang dọc được dùng chung **trong từng ECG**, không bắt buộc giống giữa hai ECG: cần đọc các con số mV trên trục trước khi so chiều cao đường vẽ. Chỉ quan sát bằng mắt hoặc so chiều cao trên màn hình có thể gây hiểu lầm.

Metadata của ECG 146 ghi các mã `IMI`, `ISCLA`, `SEHYP`, `SR`, với likelihood tương ứng trong bảng nguồn. Đây là bối cảnh giúp chọn một ví dụ có mã khác ECG 1; hình ở trên không xác minh độc lập từng mã. Đối chiếu nhiều lead có thể gợi câu hỏi để kiểm tra tiếp, không thay cho phân tích theo chú giải và quy trình y khoa.

### 11.2. Một bệnh nhân có thể có nhiều waveform

Trong test, ECG **3497** và **5816** cùng có `patient_id = 21068` và fold 10, nhưng là hai bản ghi với hai ECG ID. Metadata ghi device lần lượt là `CS-12` và `AT-60    3`. Đây là ví dụ về một người có nhiều lần ghi, đồng thời minh họa rằng nguồn thiết bị có thể khác nhau.

![ECG 3497, test, đủ 12 chuyển đạo](EDA_ECG_hinh_minh_hoa/04e5aac4f5_ecg_03497_12lead.png)

![ECG 5816, test, đủ 12 chuyển đạo](EDA_ECG_hinh_minh_hoa/e46d0d9f09_ecg_05816_12lead.png)

**Hình 11.2 — Hai ECG của cùng patient ID 21068.** Tên ECG và trục trong từng hình giúp nối lại với đúng bản ghi. Hình có thang dọc riêng theo từng bản ghi; vì vậy muốn so biên độ phải đọc số mV. Khác hình hoặc khác thiết bị chưa chứng minh nguyên nhân do máy, thay đổi tình trạng người bệnh hay lỗi thu. Cùng một patient ID cũng không làm hai ECG này trở thành hai người độc lập khi thống kê theo bệnh nhân.

Hai phần vừa rồi cho thấy waveform là dữ liệu nhiều chiều có thể truy về từng bản ghi và từng lead. Bước tiếp theo cần kiểm tra có hệ thống trên toàn phạm vi, tách các vấn đề kỹ thuật xác định được khỏi những đặc điểm cần quan sát và các kết quả thuật toán chỉ mang tính ước lượng.


<a id="eda-12"></a>
## 12. Chất lượng waveform, tìm QRS và phân tích từng nhịp

### Các thuật ngữ cần biết trước khi đọc kết quả

Phạm vi PTB-XL gồm 21.799 ECG, tương ứng **261.588 lượt ECG–lead** khi tính 12 lead mỗi ECG; LUDB có 200 ECG tương ứng 2.400 lượt ECG–lead và được báo cáo riêng. Đây là số lượt được đưa vào phạm vi kiểm tra, không phải số chu kỳ tim độc lập. Các bảng khoảng đo sử dụng quy tắc dẫn xuất `interval-local-v1` đã nghiệm thu.

Trong các bảng khoa học, `dataset` là bộ dữ liệu, `split` là tập, `n_ecg` là số bản ghi, `n_patients` là số bệnh nhân và `lead_runs` là số lượt ECG–lead–phương pháp. `n_finite` là số quan sát có giá trị hữu hạn; `q25` và `q75` là hai tứ phân vị. `n_reference` là số mốc hoặc khoảng tham chiếu; `n_paired` là số cặp đủ điều kiện so sai số. Các tỷ lệ `percent` ở thang 0–100, còn giá trị đồng thuận, sensitivity hoặc F1 ở thang 0–1. Đọc tên bảng và mẫu số trước khi so các con số.

**Detector** là thuật toán đề xuất vị trí phức bộ QRS trong tín hiệu; XQRS và GQRS là hai detector được so sánh. Một **anchor** là mốc dùng để căn cửa sổ quanh nhịp. Mốc detector không mặc nhiên trùng chính xác đỉnh R: có lead có phức bộ chủ yếu âm hoặc hình dạng khác.

**Phân định sóng** là việc ước lượng vị trí đỉnh và ranh giới của các sóng. `onset` là điểm bắt đầu, `offset` là điểm kết thúc, còn `peak` là đỉnh. **DWT** là phương pháp dùng biến đổi wavelet rời rạc để khảo sát tín hiệu ở nhiều thang; **Prominence** dùng đặc điểm độ nổi bật và vùng tìm kiếm. Đây là đầu ra thuật toán, không phải hai chú giải bác sĩ. XQRS được dùng làm mốc đầu vào cho hai phương pháp trên PTB-XL; LUDB còn có nhánh dùng mốc tham chiếu để kiểm chứng riêng.

Ví dụ minh họa cách tính: nếu QRS onset ở mẫu 1.000 và offset ở mẫu 1.050 trên tín hiệu 500 Hz, khoảng cách là 50 mẫu, tương ứng **50 / 500 = 0,1 giây = 100 ms**. Phép tính này đúng về đơn vị, nhưng chỉ có ý nghĩa nếu hai mốc đã được gắn đúng loại sóng, đúng nhịp và đúng thứ tự. [WFDB — Processing](https://wfdb.readthedocs.io/en/latest/processing.html); [NeuroKit2 — phân định](https://github.com/neuropsychology/NeuroKit/blob/v0.2.13/neurokit2/ecg/ecg_delineate.py).

### Nguồn nào đã được xử lý, và mỗi số đang đếm điều gì?

Đơn vị **ECG–lead** là một lead trong một bản ghi; cùng một ECG có 12 lượt lead. **ECG–lead–nhịp** còn có chỉ số nhịp trong lead đó. Cộng nhịp giữa 12 lead không phải số chu kỳ tim độc lập. LUDB dùng 200 ECG làm bộ riêng; không cộng vào 21.799 ECG PTB-XL.

| dataset | split | n_ecg | n_patients | expected_leads |
| --- | --- | --- | --- | --- |
| ptbxl | train | 17418 | 15023 | 209016 |
| ptbxl | validation | 2183 | 1942 | 26196 |
| ptbxl | test | 2198 | 1904 | 26376 |
| ludb | benchmark | 200 | 200 | 2400 |

**Điều bảng cho thấy:** Các split có số ECG, bệnh nhân và số lead kỳ vọng riêng. Train gồm fold 1–8, validation fold 9, test fold 10.

**Cách hiểu:** Mẫu số cho tỷ lệ theo ECG lấy n_ecg; tỷ lệ theo lượt lead lấy expected_leads. Không lấy trung bình tỷ lệ ba split để thay tỷ lệ toàn bộ.

| dataset | split | stage | n_ecg | n_parts | failed_records | expected_ecg |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | base | 17418 | 175 | 0 | 17418 |
| ptbxl | train | heavy | 17418 | 697 | 0 | 17418 |
| ptbxl | validation | base | 2183 | 22 | 0 | 2183 |
| ptbxl | validation | heavy | 2183 | 88 | 0 | 2183 |
| ptbxl | test | base | 2198 | 22 | 0 | 2198 |
| ptbxl | test | heavy | 2198 | 88 | 0 | 2198 |
| ludb | benchmark | base | 200 | 2 | 0 | 200 |
| ludb | benchmark | heavy | 200 | 8 | 0 | 200 |

**Điều bảng cho thấy:** Mỗi giai đoạn base/heavy đã có đủ ID kỳ vọng, không có failed_record_ids. Base là kiểm tra kỹ thuật/chỉ số waveform; heavy là detector, nhịp và phân định sóng.

**Cách hiểu:** Hoàn thành lô nghĩa là đã thử xử lý đủ phạm vi. Một thuật toán chạy xong vẫn có thể trả 0 mốc hoặc không áp dụng được.

Các nguồn gốc: [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) và [LUDB 1.0.1](https://physionet.org/content/ludb/1.0.1/). Cặp .hea/.dat, metadata và chú giải được giữ nguyên; báo cáo chỉ đọc đầu ra đã nghiệm thu. Những thông số kỹ thuật quan sát được nằm trong bảng dưới.

| dataset | split | status | fs_hz | n_samples | n_leads | duration_s | n_ecg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ludb | benchmark | complete | 500 | 5000 | 12 | 10 | 200 |
| ptbxl | test | complete | 500 | 5000 | 12 | 10 | 2198 |
| ptbxl | train | complete | 500 | 5000 | 12 | 10 | 17418 |
| ptbxl | validation | complete | 500 | 5000 | 12 | 10 | 2183 |

**Điều bảng cho thấy:** dòng cùng tổ hợp thông số được gộp số ECG, không chỉ xem bản ghi đầu tiên.

**Cách hiểu:** 500 Hz × 10 s = 5.000 mẫu mỗi lead; 12 lead là 12 cột cùng bản ghi. Đủ chiều dài không chứng minh từng lead có tín hiệu hữu ích.


### Đầu vào nào được dùng cho từng phép tính?

| Nhánh | Hiểu đơn giản | Dùng cho |
| --- | --- | --- |
| Digital nguyên bản | Số nguyên sau giải mã file | Mã mẫu thiếu, chuỗi bằng nhau, giới hạn lưu, checksum |
| Physical nguyên bản | Biên độ đã đổi qua gain/baseline, ở đây mV | Biên độ, chất lượng kỹ thuật, hình gốc, biên độ tại mốc |
| Nhánh hỗ trợ phân định | Thông cao 0,5 Hz, Butterworth bậc 5, SOS, hai chiều | Đầu vào cố định DWT/Prominence và so sánh hình dạng đã lưu |
| Cửa sổ quanh mốc | Một lát cắt thời gian, có thể chạm biên | Quan sát nhịp và so hình dạng; không tự là một chu kỳ đầy đủ |

**Điều bảng cho thấy:** phép đo chất lượng và hình nguồn dùng waveform physical nguyên bản, còn phân định sóng dùng một nhánh đã lọc.

**Cách hiểu:** **Gain** là hệ số hiệu chuẩn: physical = (digital − baseline số)/gain. **Baseline số** khác trôi đường nền theo thời gian. **Thông cao** giảm thành phần biến thiên chậm; **Butterworth** là họ thiết kế bộ lọc; **bậc 5** quy định độ dốc đặc tính lọc; **SOS** chia bộ lọc thành các phần bậc hai để tính ổn định; **hai chiều** lọc xuôi/ngược và có thể ảnh hưởng biên. Không thêm notch 50/60 Hz, không gọi nhánh này là bản ECG sạch cuối cùng.

### Hiểu chỉ số chất lượng trước khi xem chúng

Với x là biên độ hữu hạn của một lead, N là số mẫu, mean là trung bình, median là trung vị. **Phân vị q_p** là mức mà khoảng p phần dữ liệu không vượt quá; **IQR** = q75 − q25. Các giá trị tính trên mẫu hữu hạn, không tự điền mẫu thiếu.

| Chỉ số / nhóm chỉ số | Đơn vị | Cách tính đang dùng | Điều kiện và giới hạn |
| --- | --- | --- | --- |
| min / max / ptp | mV | Nhỏ nhất / lớn nhất / max−min | Có ≥1 mẫu hữu hạn; không tự phân biệt bệnh lý với nhiễu |
| mean / median / các q005…q995 | mV | Trung bình / giá trị giữa / các phân vị 0,5…99,5% | Mô tả offset và phân bố; không tự là đường đẳng điện |
| std | mV | Căn tổng (x−mean)²/(N−1) | N≥2; độ lệch chuẩn phụ thuộc biên độ và hình dạng |
| RMS / AC-RMS | mV | Căn mean(x²) / căn mean((x−mean)²) | AC-RMS bỏ offset trung bình; không phải điểm chất lượng |
| IQR / MAD | mV | q75−q25 / median(\|x−median(x)\|) | Độ phân tán; MAD ở đây chưa nhân hệ số chuẩn hóa |
| skew / kurtosis_pearson | không đơn vị | Độ lệch / độ nhọn phân bố, hiệu chỉnh bias theo SciPy | Skew cần ≥ 3, kurtosis≥ 4 mẫu và không hằng; chuẩn Pearson có mốc khoảng 3 |
| longest_constant_run_s / longest_zero_run_s | s | Chuỗi digital bằng nhau / bằng 0 dài nhất chia f_s | Chỉ dùng mẫu hợp lệ; ≥0,2 s đưa vào danh sách xem, chưa khẳng định mất tín hiệu |
| constant_entire_lead | đúng/sai | Toàn lead hữu hạn và digital không thay đổi | Phẳng toàn lead khác một đoạn ngắn ít biến thiên |
| storage_limit_fraction | tỷ phần 0–1 | Tỷ lệ digital chạm−32767 hoặc 32767 với format 16 | −32768 là mã không hợp lệ; chạm biên lưu chưa xác nhận bão hòa máy |
| fraction_observed_minmax | tỷ phần 0–1 | Tỷ lệ mẫu bằng min hoặc max quan sát của lead | Min/max quan sát khác giới hạn lưu; waveform bình thường cũng có min/max |
| max_abs_dx / mean_abs_dx | mV | Max / mean \|x[k]−x[k−1]\| | Không sai phân qua khoảng thiếu; QRS thật cũng đổi nhanh |
| max_abs_slope / linear_slope | mV/s | max_abs_dx × f_s / hệ số dốc đường thẳng theo thời gian | Mô tả thay đổi nhanh/xu hướng; không chứng minh nguồn gây ra |
| window_median_range | mV | Max−min các median cửa sổ 1 s, bước 0,5 s | Đổi nền hoặc thành phần mẫu trong cửa sổ đều ảnh hưởng |
| burst_ac_rms_ratio | không đơn vị | Max AC-RMS cửa sổ / median AC-RMS cửa sổ | Mẫu số phải dương; một nhịp lớn thật cũng làm tỷ số tăng |
| nearflat_window_fraction | tỷ phần 0–1 | Tỷ lệ cửa sổ có ptp≤5 ×bước lượng tử | Cửa sổ phải hữu hạn; quy tắc thăm dò, chưa phải ngưỡng loại |

**Điều bảng cho thấy:** mỗi chỉ số chỉ mô tả một khía cạnh. Không cộng chúng thành điểm chất lượng tổng hợp. Bảng đầy đủ theo ECG–lead nằm trong `lead_quality` của các checkpoint base; cửa sổ/đoạn có vị trí mẫu nằm trong `window_quality` và `quality_events`.

**Quan hệ giữa các lead:** tương quan Pearson đo mức hai chuỗi biến thiên cùng nhau sau trừ trung bình, trong khoảng −1 đến +1; lead hằng không tính được tương quan. Hai lead giống từng mẫu khác với chỉ có tương quan cao. Các lead ECG có quan hệ sinh lý và cách dựng chuyển đạo, nên tương quan cao không tự là lỗi sao chép. Hash waveform chỉ dùng gom ứng viên giống hệt; còn phải so lại tín hiệu và đối chiếu ID/bệnh nhân/fold trước khi gọi trùng.


### Phổ là gì, và dải 50 Hz nói được đến đâu?

**Phổ** cho biết biến thiên tín hiệu phân bố theo tần số. **PSD** là mật độ công suất phổ, đơn vị mV²/Hz. **Welch** chia tín hiệu thành các đoạn chồng lấp, tính phổ từng đoạn rồi lấy trung bình; ở đây dùng Hann 4 s, chồng 50%, trừ mean mỗi đoạn, một phía, không zero-padding thêm. **Hann** là cửa sổ trọng số để giảm hiệu ứng mép đoạn. Với 500 Hz, **Nyquist** là 250 Hz, tần số cao nhất biểu diễn được theo điều kiện lấy mẫu. Độ rộng ô phổ là 0,25 Hz. [SciPy — Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html).

**Công suất dải** là tổng PSD×độ rộng ô trong dải; **tỷ trọng** chia công suất dải cho tổng công suất trên f>0. Pipeline dùng đầu trái có lấy, đầu phải không lấy, và bỏ 0 Hz. Các dải 49–51/59–61 Hz vì vậy dùng f<51/f<61. Những dải này nằm bên trong các dải rộng, không cộng mọi dòng thành 100%.

| Chỉ số | Đơn vị | Cách tính |
| --- | --- | --- |
| power_lt05, power_05_5, power_5_15, power_15_40, power_40_100, power_100_nyquist | mV² | Tổng PSD×df trên (0;0,5),[0,5;5),[5;15),[15;40),[40;100),[100;Nyquist] |
| power_49_51, power_59_61, power_5_40, total_ac_power | mV² | Dải quanh 49–51/59–61, dải 5–40 và toàn f>0 |
| ratio_* | không đơn vị | power_* / total_ac_power; mẫu số phải>0 |
| ratio_5_15_over_5_40 | không đơn vị | power_5_15 / power_5_40; mẫu số phải>0 |
| spectral_entropy | không đơn vị | −Σp log(p)/log(K), p là tỷ trọng từng ô phổ, K số ô f>0 |
| spectral_flatness | không đơn vị | Trung bình nhân PSD / trung bình cộng PSD; có ô 0 thì quy 0 khi tổng>0 |
| spectral_centroid_hz / rolloff 95_hz | Hz | Σf×p / ô đầu tiên có tổng tích lũy p≥95% |

![Test, ECG 19330, lead III: PSD cùng biến động cửa sổ, nguồn nguyên bản.](EDA_ECG_hinh_minh_hoa/5aedc9001d_spectrum.png)

Test, ECG 19330, lead III: PSD cùng biến động cửa sổ, nguồn nguyên bản.

**Điều hình cho thấy:** có các đỉnh hẹp gần 50 Hz và 150 Hz; waveform cùng ca có dao động nhanh. Bộ lọc thông cao 0,5 Hz không loại dải này.

**Cách hiểu:** đây là bằng chứng thành phần tuần hoàn cần xem, chưa xác nhận nguồn điện lưới, cơ hay thiết bị. Lead hằng số có thể tính PSD bằng 0 nhưng entropy/tỷ trọng thiếu vì không có công suất dương; thiếu chỉ số đó không phải lỗi đọc file.


### Kết quả kỹ thuật và các phát hiện theo từng split

| finding | affected_ecg | denominator_ecg | percent |
| --- | --- | --- | --- |
| Có NaN/Inf/mã mẫu không hợp lệ | 0 | 17418 | 0 |
| Có lead hằng suốt bản ghi | 1 | 17418 | 0,0057 |
| Có cửa sổ gần phẳng | 2 | 17418 | 0,0115 |
| Có chuỗi digital lặp≥0,2s | 2113 | 17418 | 12,1311 |
| Có lead XQRS trả0 | 7029 | 17418 | 40,3548 |
| Có lead GQRS trả0 | 1213 | 17418 | 6,9641 |
| Có lead hai detector chưa ghép hết tại100ms | 17409 | 17418 | 99,9483 |
| Có lead chưa đủ5 cửa sổ tạo mẫu đối chiếu | 1089 | 17418 | 6,2522 |
| Có cửa sổ QRS chạm biên | 1793 | 17418 | 10,2939 |
| Có liên kết mốc mơ hồ | 17336 | 17418 | 99,5292 |
| Có vi phạm thứ tự ở ít nhất một nhịp/lead | 17418 | 17418 | 100 |
| Có cảnh báo thư viện đã lưu | 17396 | 17418 | 99,8737 |

**Điều bảng cho thấy:** train: số ở mỗi dòng là ECG có ít nhất một lead/nhịp thuộc nhóm đó. Các nhóm có giao nhau.

**Cách hiểu:** Không cộng các dòng thành tổng ECG lỗi. Vi phạm thứ tự ở một mốc không đồng nghĩa mọi khoảng của ECG đều vô hiệu. Cảnh báo thư viện phải đọc nội dung trước khi kết luận lỗi hệ thống.

| finding | affected_ecg | denominator_ecg | percent |
| --- | --- | --- | --- |
| Có NaN/Inf/mã mẫu không hợp lệ | 0 | 2183 | 0 |
| Có lead hằng suốt bản ghi | 0 | 2183 | 0 |
| Có cửa sổ gần phẳng | 0 | 2183 | 0 |
| Có chuỗi digital lặp≥0,2s | 267 | 2183 | 12,2309 |
| Có lead XQRS trả0 | 878 | 2183 | 40,2199 |
| Có lead GQRS trả0 | 154 | 2183 | 7,0545 |
| Có lead hai detector chưa ghép hết tại100ms | 2182 | 2183 | 99,9542 |
| Có lead chưa đủ5 cửa sổ tạo mẫu đối chiếu | 149 | 2183 | 6,8255 |
| Có cửa sổ QRS chạm biên | 217 | 2183 | 9,9404 |
| Có liên kết mốc mơ hồ | 2173 | 2183 | 99,5419 |
| Có vi phạm thứ tự ở ít nhất một nhịp/lead | 2183 | 2183 | 100 |
| Có cảnh báo thư viện đã lưu | 2181 | 2183 | 99,9084 |

**Điều bảng cho thấy:** validation: số ở mỗi dòng là ECG có ít nhất một lead/nhịp thuộc nhóm đó. Các nhóm có giao nhau.

**Cách hiểu:** Không cộng các dòng thành tổng ECG lỗi. Vi phạm thứ tự ở một mốc không đồng nghĩa mọi khoảng của ECG đều vô hiệu. Cảnh báo thư viện phải đọc nội dung trước khi kết luận lỗi hệ thống.

| finding | affected_ecg | denominator_ecg | percent |
| --- | --- | --- | --- |
| Có NaN/Inf/mã mẫu không hợp lệ | 0 | 2198 | 0 |
| Có lead hằng suốt bản ghi | 0 | 2198 | 0 |
| Có cửa sổ gần phẳng | 0 | 2198 | 0 |
| Có chuỗi digital lặp≥0,2s | 273 | 2198 | 12,4204 |
| Có lead XQRS trả0 | 897 | 2198 | 40,8098 |
| Có lead GQRS trả0 | 160 | 2198 | 7,2793 |
| Có lead hai detector chưa ghép hết tại100ms | 2197 | 2198 | 99,9545 |
| Có lead chưa đủ5 cửa sổ tạo mẫu đối chiếu | 151 | 2198 | 6,8699 |
| Có cửa sổ QRS chạm biên | 240 | 2198 | 10,919 |
| Có liên kết mốc mơ hồ | 2183 | 2198 | 99,3176 |
| Có vi phạm thứ tự ở ít nhất một nhịp/lead | 2197 | 2198 | 99,9545 |
| Có cảnh báo thư viện đã lưu | 2197 | 2198 | 99,9545 |

**Điều bảng cho thấy:** test: số ở mỗi dòng là ECG có ít nhất một lead/nhịp thuộc nhóm đó. Các nhóm có giao nhau.

**Cách hiểu:** Không cộng các dòng thành tổng ECG lỗi. Vi phạm thứ tự ở một mốc không đồng nghĩa mọi khoảng của ECG đều vô hiệu. Cảnh báo thư viện phải đọc nội dung trước khi kết luận lỗi hệ thống.

![Train, ECG 12722: đủ 12 lead dùng cùng thang mV.](EDA_ECG_hinh_minh_hoa/65be6c5002_12lead_qrs.png)

Train, ECG 12722: đủ 12 lead dùng cùng thang mV.

**Điều hình cho thấy:** V5 nằm ngang suốt bản ghi; V4 có đoạn phẳng về cuối, còn nhiều lead khác vẫn có phức bộ.

**Cách hiểu:** kết quả kiểm kê xác nhận V5 digital bằng 0 suốt 10 s và hash khớp nguồn. Chạy lại cùng file không tái tạo được thông tin đã không có. Chưa vì một lead này mà tự loại toàn ECG.

| dataset | split | lead | n_leads | n_ptp | median_ptp_mV | median_rms_mV | max_ptp_mV | median_ratio49_51 | median_ratio59_61 | median_spectral_entropy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | I | 17418 | 17418 | 1,096 | 0,1305 | 65,408 | 0,0004 | 0,0002 | 0,6074 |
| ptbxl | train | II | 17418 | 17418 | 1,125 | 0,1332 | 20,505 | 0,0004 | 0,0002 | 0,5964 |
| ptbxl | train | III | 17418 | 17418 | 0,971 | 0,1083 | 35,402 | 0,0008 | 0,0004 | 0,5938 |
| ptbxl | train | AVR | 17418 | 17418 | 1,006 | 0,1224 | 17,681 | 0,0003 | 0,0002 | 0,6053 |
| ptbxl | train | AVL | 17418 | 17418 | 0,879 | 0,0991 | 35,392 | 0,0006 | 0,0003 | 0,6028 |
| ptbxl | train | AVF | 17418 | 17418 | 0,885 | 0,1019 | 17,71 | 0,0007 | 0,0003 | 0,5873 |
| ptbxl | train | V1 | 17418 | 17418 | 1,29 | 0,159 | 20,434 | 0,0002 | 0,0001 | 0,5795 |
| ptbxl | train | V2 | 17418 | 17418 | 2,058 | 0,249 | 46,826 | 0,0002 | 0,0001 | 0,562 |
| ptbxl | train | V3 | 17418 | 17418 | 2,119 | 0,2467 | 47,642 | 0,0003 | 0,0001 | 0,5844 |
| ptbxl | train | V4 | 17418 | 17418 | 2,187 | 0,2396 | 15,104 | 0,0004 | 0,0001 | 0,6219 |
| ptbxl | train | V5 | 17418 | 17418 | 1,89 | 0,2153 | 60,113 | 0,0003 | 0,0001 | 0,6197 |
| ptbxl | train | V6 | 17418 | 17418 | 1,449 | 0,1748 | 47,59 | 0,0002 | 0,0001 | 0,6027 |

**Điều bảng cho thấy:** train: mỗi dòng gộp các ECG của một lead; n_leads là số lượt đầu vào, n_ptp là số có peak-to-peak tính được. media n_ptp_mV và median_rms_mV là trung vị các chỉ số theo bản ghi, max_ptp_mV là giá trị lớn nhất.

**Cách hiểu:** Tỷ trọng quanh 49–51/59–61 Hz ở thang 0–1; số nhỏ không được đọc như phần trăm nếu chưa nhân 100. Một giá trị lớn nhất không mô tả bản ghi điển hình. Bảng này không lấy trung bình các waveform.

| dataset | split | lead | n_leads | n_ptp | median_ptp_mV | median_rms_mV | max_ptp_mV | median_ratio49_51 | median_ratio59_61 | median_spectral_entropy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | validation | I | 2183 | 2183 | 1,096 | 0,1296 | 31,871 | 0,0005 | 0,0002 | 0,6095 |
| ptbxl | validation | II | 2183 | 2183 | 1,134 | 0,1371 | 31,866 | 0,0005 | 0,0002 | 0,5933 |
| ptbxl | validation | III | 2183 | 2183 | 0,993 | 0,1125 | 8,677 | 0,0009 | 0,0004 | 0,5881 |
| ptbxl | validation | AVR | 2183 | 2183 | 1,017 | 0,1218 | 31,868 | 0,0004 | 0,0002 | 0,6064 |
| ptbxl | validation | AVL | 2183 | 2183 | 0,875 | 0,0995 | 15,937 | 0,0008 | 0,0004 | 0,6025 |
| ptbxl | validation | AVF | 2183 | 2183 | 0,908 | 0,1067 | 15,929 | 0,0007 | 0,0004 | 0,582 |
| ptbxl | validation | V1 | 2183 | 2183 | 1,271 | 0,1566 | 8,396 | 0,0002 | 0,0001 | 0,5784 |
| ptbxl | validation | V2 | 2183 | 2183 | 2,031 | 0,2474 | 11,899 | 0,0002 | 0,0001 | 0,5621 |
| ptbxl | validation | V3 | 2183 | 2183 | 2,136 | 0,2489 | 13,446 | 0,0003 | 0,0001 | 0,5827 |
| ptbxl | validation | V4 | 2183 | 2183 | 2,201 | 0,2397 | 19,963 | 0,0004 | 0,0001 | 0,6199 |
| ptbxl | validation | V5 | 2183 | 2183 | 1,913 | 0,2154 | 10,82 | 0,0003 | 0,0001 | 0,6191 |
| ptbxl | validation | V6 | 2183 | 2183 | 1,507 | 0,1787 | 10,774 | 0,0002 | 0,0001 | 0,6022 |

**Điều bảng cho thấy:** validation: mỗi dòng gộp các ECG của một lead; n_leads là số lượt đầu vào, n_ptp là số có peak-to-peak tính được. media n_ptp_mV và median_rms_mV là trung vị các chỉ số theo bản ghi, max_ptp_mV là giá trị lớn nhất.

**Cách hiểu:** Tỷ trọng quanh 49–51/59–61 Hz ở thang 0–1; số nhỏ không được đọc như phần trăm nếu chưa nhân 100. Một giá trị lớn nhất không mô tả bản ghi điển hình. Bảng này không lấy trung bình các waveform.

| dataset | split | lead | n_leads | n_ptp | median_ptp_mV | median_rms_mV | max_ptp_mV | median_ratio49_51 | median_ratio59_61 | median_spectral_entropy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | test | I | 2198 | 2198 | 1,103 | 0,1321 | 4,122 | 0,0004 | 0,0002 | 0,6072 |
| ptbxl | test | II | 2198 | 2198 | 1,14 | 0,137 | 5,434 | 0,0005 | 0,0002 | 0,5951 |
| ptbxl | test | III | 2198 | 2198 | 1,0095 | 0,1131 | 6,062 | 0,0008 | 0,0004 | 0,5878 |
| ptbxl | test | AVR | 2198 | 2198 | 1,0155 | 0,1236 | 4,179 | 0,0004 | 0,0002 | 0,6065 |
| ptbxl | test | AVL | 2198 | 2198 | 0,8925 | 0,1019 | 4,189 | 0,0007 | 0,0003 | 0,6004 |
| ptbxl | test | AVF | 2198 | 2198 | 0,8975 | 0,1068 | 5,164 | 0,0007 | 0,0003 | 0,5811 |
| ptbxl | test | V1 | 2198 | 2198 | 1,279 | 0,1572 | 15,382 | 0,0002 | 0,0001 | 0,5804 |
| ptbxl | test | V2 | 2198 | 2198 | 2,058 | 0,251 | 11,158 | 0,0002 | 0,0001 | 0,5616 |
| ptbxl | test | V3 | 2198 | 2198 | 2,1335 | 0,2499 | 13,128 | 0,0003 | 0,0001 | 0,5835 |
| ptbxl | test | V4 | 2198 | 2198 | 2,2025 | 0,2404 | 13,473 | 0,0004 | 0,0001 | 0,623 |
| ptbxl | test | V5 | 2198 | 2198 | 1,911 | 0,2175 | 18,726 | 0,0003 | 0,0001 | 0,6202 |
| ptbxl | test | V6 | 2198 | 2198 | 1,5165 | 0,1842 | 31,878 | 0,0002 | 0,0001 | 0,6003 |

**Điều bảng cho thấy:** test: mỗi dòng gộp các ECG của một lead; n_leads là số lượt đầu vào, n_ptp là số có peak-to-peak tính được. media n_ptp_mV và median_rms_mV là trung vị các chỉ số theo bản ghi, max_ptp_mV là giá trị lớn nhất.

**Cách hiểu:** Tỷ trọng quanh 49–51/59–61 Hz ở thang 0–1; số nhỏ không được đọc như phần trăm nếu chưa nhân 100. Một giá trị lớn nhất không mô tả bản ghi điển hình. Bảng này không lấy trung bình các waveform.


### Tìm QRS và hiểu đồng thuận giữa hai detector

**Ghép một–một** nghĩa là một mốc chỉ ghép với tối đa một mốc bên kia. **Dung sai 100 ms** là độ lệch lớn nhất cho phép để ghép, không phải sai số bác sĩ chấp nhận. Pipeline ưu tiên nhiều cặp nhất rồi ít tổng độ lệch nhất. Đối chiếu thêm 50/150 ms, giữ mốc gốc.

Nếu M là số cặp ghép, N_A/N_B là số mốc mỗi detector, mức đồng thuận đối xứng A=2 M/(N_A+N_B). Hai phía cùng rỗng để NA. **Full** là toàn bản ghi; **central** bỏ 0,5 s đầu/cuối. So sánh giữa các lead là phép đối chiếu khác; lead II chỉ là điểm hiển thị, không tự là chân lý tham chiếu.

Hai detector nhận cùng waveform physical nguyên bản; các bước lọc/thích nghi nội bộ của mỗi detector vẫn do WFDB thực hiện theo cấu hình đã lưu. XQRS có giai đoạn thích nghi ngay trong bản ghi đang đọc; đó không phải huấn luyện classifier trên toàn dataset. GQRS là phương pháp nền cũ, không được WFDB tiếp tục phát triển. Giữ các mốc gốc thay vì kéo chúng tới cực trị rồi gọi là cùng một phép đánh giá. Cực trị cục bộ trong ±50 ms chỉ dùng để minh họa sự khác nhau giữa mốc detector và đỉnh waveform. [WFDB — Processing](https://wfdb.readthedocs.io/en/latest/processing.html).

![Tỷ lệ trả 0 theo ECG–lead–detector, mẫu số riêng mỗi split và lead; trục 0–100%.](EDA_ECG_hinh_minh_hoa/7ac7509bc8_zero_qrs_by_lead.png)

Tỷ lệ trả 0 theo ECG–lead–detector, mẫu số riêng mỗi split và lead; trục 0–100%.

**Điều hình cho thấy:** tỷ lệ không tìm mốc khác nhau giữa lead và detector, dù tất cả lượt gọi đều có trạng thái chạy xong.

**Cách hiểu:** `complete` của detector nói hàm đã chạy, không bảo đảm tìm đủ nhịp. Nhãn ECG không xác nhận vị trí từng nhịp. Không dùng GQRS tự động lấp đầu vào thiếu của XQRS.

[Xem đầy đủ bảng 1 — Tìm QRS và hiểu đồng thuận giữa hai detector](#bang-chi-tiet-1).


![Median đồng thuận ở 100 ms theo 12 lead, full/central, ba split riêng.](EDA_ECG_hinh_minh_hoa/963fda515f_agreement_full_central.png)

Median đồng thuận ở 100 ms theo 12 lead, full/central, ba split riêng.

[Xem đầy đủ bảng 2 — Tìm QRS và hiểu đồng thuận giữa hai detector](#bang-chi-tiet-2).


**Điều bảng cho thấy:** Bảng lead II cho đủ 50/100/150 ms và full/central; n_finite là số ECG–lead có A xác định. Các lead khác có trong CSV agreement_summary.

**Cách hiểu:** Median và tứ phân vị chỉ tính trên giá trị xác định. A cao không chứng minh hai detector cùng đúng, A thấp chưa chứng minh waveform hỏng.

![Validation, ECG 19811/II: cùng waveform với hai bộ mốc gốc.](EDA_ECG_hinh_minh_hoa/e68690ba99_qrs_match.png)

Validation, ECG 19811/II: cùng waveform với hai bộ mốc gốc.

**Điều hình cho thấy:** XQRS không trả mốc ở lead II trong ca này, còn GQRS có một số mốc; các lead khác của ECG vẫn có kết quả detector.

**Cách hiểu:** không có mốc từ một detector không đồng nghĩa không có hoạt động điện tim. Đây là ví dụ để hiểu giới hạn, chưa là bằng chứng cho một quy tắc thay detector. Cần xem đủ 12 lead trong thư viện khi học tiếp.


### Khoảng RR và hình dạng nhịp

**RR** = khoảng giữa hai mốc QRS liên tiếp của cùng detector; đơn vị giây = chênh mẫu/f_s. Nhịp tim tức thời ước lượng =60/RR, đơn vị nhịp/phút (**bpm**). Mất mốc có thể làm RR dài, mốc dư làm RR ngắn; nhịp thật cũng có thể thay đổi. Đếm nhịp trong 10 s khác lấy 60/RR vì các nhịp ở biên. Chưa diễn giải chuỗi 10 s thành một đánh giá biến thiên nhịp tim lâm sàng đầy đủ.

**Morphology/hình dạng nhịp** là hình đường sóng quanh mốc. **Template/mẫu đối chiếu** là median tại từng vị trí mẫu; cần≥ 5 cửa sổ QRS đầy đủ. Khi chấm một nhịp, mẫu đối chiếu lấy từ những nhịp còn lại (**leave-one-out**) để tránh nhịp tự so với chính nó. **Tương quan** đo độ giống hình dạng sau bỏ mean và chuẩn hóa L2; **RMSE** là căn mean bình phương sai khác trên hai cửa sổ chuẩn hóa, không có đơn vị mV. Không kéo giãn thời gian.

Cửa sổ QRS từ−120 đến+160 ms; cửa sổ quan sát rộng từ−300 đến+500 ms. Cửa sổ rộng có thể chứa nhịp bên cạnh; chạm biên hai loại cửa sổ phải được đếm riêng.

| dataset | split | algorithm | n_record_leads | n_with_rr | median_of_lead_rr_s | median_of_lead_hr_bpm |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | GQRS | 207412 | 207412 | 0,844 | 71,09 |
| ptbxl | train | XQRS | 198987 | 198987 | 0,843 | 71,2589 |
| ptbxl | validation | GQRS | 25983 | 25983 | 0,842 | 71,2589 |
| ptbxl | validation | XQRS | 24896 | 24896 | 0,84 | 71,4336 |
| ptbxl | test | GQRS | 26150 | 26150 | 0,848 | 70,7882 |
| ptbxl | test | XQRS | 25086 | 25086 | 0,844 | 71,09 |

**Điều bảng cho thấy:** n_record_leads là số ECG–lead đã có ít nhất một RR trong bảng dẫn xuất; không gồm các lead không tạo được RR.

**Cách hiểu:** Median trong bảng là median của median theo ECG–lead, không phải nhịp tim trung bình của quần thể và không cân mỗi bệnh nhân như nhau.

![Trạng thái cửa sổ QRS; cửa sổ rộng chạm biên là cờ riêng, không cộng vào mẫu số biểu đồ.](EDA_ECG_hinh_minh_hoa/f0da094796_morphology_coverage.png)

Trạng thái cửa sổ QRS; cửa sổ rộng chạm biên là cờ riêng, không cộng vào mẫu số biểu đồ.

| dataset | split | status | n_windows |
| --- | --- | --- | --- |
| ptbxl | train | complete | 2339102 |
| ptbxl | train | record_boundary | 13268 |
| ptbxl | train | fewer_than_5_complete_windows | 3124 |
| ptbxl | train | view_boundary_true | 120530 |
| ptbxl | validation | complete | 293137 |
| ptbxl | validation | record_boundary | 1598 |
| ptbxl | validation | fewer_than_5_complete_windows | 417 |
| ptbxl | validation | view_boundary_true | 14882 |
| ptbxl | test | complete | 295004 |
| ptbxl | test | record_boundary | 1845 |
| ptbxl | test | fewer_than_5_complete_windows | 434 |
| ptbxl | test | view_boundary_true | 14954 |
| ludb | benchmark | complete | 23799 |
| ludb | benchmark | record_boundary | 496 |
| ludb | benchmark | fewer_than_5_complete_windows | 55 |
| ludb | benchmark | view_boundary_true | 1351 |

**Điều bảng cho thấy:** complete, record_boundary và fewer_than_5_complete_windows phân chia trạng thái cửa sổ QRS quan sát được. view_boundary_true là cờ cửa sổ rộng có thể giao các nhóm khác.

**Cách hiểu:** Hình dạng không đủ điều kiện vẫn giữ bản ghi và lý do; không điền độ tương quan bằng 0.

![Test, ECG 20902/V1: raw mV ở trên; nhánh hỗ trợ bỏ mean/chuẩn hóa L2 ở dưới.](EDA_ECG_hinh_minh_hoa/daa3e6066f_beat_morphology.png)

Test, ECG 20902/V1: raw mV ở trên; nhánh hỗ trợ bỏ mean/chuẩn hóa L2 ở dưới.

**Điều hình cho thấy:** một cửa sổ có cực tính và hình dạng khác median rõ; cùng ECG có RR ngắn rồi dài, và khác hình dạng hiện ở nhiều lead.

**Cách hiểu:** khác hình dạng có thể là biến thiên thật, ngoại tâm thu hoặc sai căn mốc. Hình này chưa tự xác định nguyên nhân và không đủ để loại nhịp.


### Từ mốc P/QRS/T đến khoảng đo: cần đúng những mốc nào?

| Khoảng | Hai mốc bắt buộc | Kiểm tra liên quan |
| --- | --- | --- |
| PR | P onset → QRS onset | P phải gắn đúng nhịp trướcQRS |
| QRS | QRS onset → QRS offset | Hai đầu bao quanh mốcQRS được liên kết |
| QT | QRS onset → T offset | T phải gắn cùng nhịp, không lẫn nhịp sau |
| P_duration | P onset → P offset | PeakP nằm giữa hai đầu khi có |
| T_duration | T onset → T offset | PeakT nằm giữa hai đầu khi có |

**Điều bảng cho thấy:** mỗi khoảng cần hai loại mốc riêng; thiếu onset QRS không được lấyR-peak thay để tính QT. Khóa `ECG_R_Onsets/Offsets` của NeuroKit2 được dùng cho ranh giới QRS trong API, không có nghĩa chỉ đo riêng phầnR.

**Cách hiểu:** công thức chung là(end_sample−start_sample)× 1.000/f_s. Mỗi khoảng có kiểm tra riêng về thiếu, liên kết mơ hồ, thứ tự và xung đột liên quan. P hoặc T có vấn đề không tự chặn QRS nếu các mốc QRS qua kiểm tra riêng. Không sửa thứ tự mốc cho vừa quy tắc.

`eligible_estimate` = đã qua quy tắc cấu trúc/liên kết để tính một ước lượng; chưa chứng minh đúng sinh lý. `unresolved` = thiếu hoặc chưa xác định rõ; `rejected_conflict` = có xung đột liên quan. Các mốc thô vẫn giữ để truy vết. DWT cần≥ 4 anchor theo nhánh đã kiểm chứng của 0.2.13; Prominence giữ≥ 3 theo cấu hình pipeline, cùng điều kiện≥ 4 s/toàn lead hữu hạn. Biên độ tại mốc dùng physical nguyên bản. Biên độ tương đối đường nền và local_PR_baseline chưa được xác minh theo cùng chính sách khoảng đo; không diễn giải chúng như độ lệch ST lâm sàng. Không tính QTc hoặc gộp thành một PR/QRS/QT chuẩn duy nhất cho 12 lead.

DWT có xử lý nội suy ở tần số nội bộ cao hơn; các mốc cuối phải quy về chỉ số mẫu của nguồn 500 Hz. Nội suy không tự làm phép đo gốc chính xác hơn khoảng lấy mẫu 2 ms. Nếu một sóng không được phân định, chưa thể kết luận sóng đó không tồn tại về mặt sinh lý. [NeuroKit2 0.2.13 — mã phân định](https://github.com/neuropsychology/NeuroKit/blob/v0.2.13/neurokit2/ecg/ecg_delineate.py).

[Xem đầy đủ bảng 3 — Từ mốc P/QRS/T đến khoảng đo: cần đúng những mốc nào?](#bang-chi-tiet-3).


**Điều bảng cho thấy:** Các trạng thái hiện hành đã áp dụng điều kiện riêng từng phương pháp; n_ecg_with_status có thể giao nhau giữa các trạng thái.

**Cách hiểu:** Một lead không đủ anchor không phải lỗi thực thi ngẫu nhiên. Chạy lại nguyên cấu hình không làm xuất hiện thêm mốc.


### Có bao nhiêu khoảng tính được, và còn thiếu ở đâu?

**Độ bao phủ** ở đây là số hàng có giá trị hữu hạn chia số hàng khoảng thực sự được tạo cho phương pháp đó. Những lead không đủ điều kiện phân định có thể không có hàng khoảng; vì vậy phải đọc thêm bảng trạng thái và số anchor dưới đây, không gọi tỷ lệ này là tỷ lệ đo được trên toàn bộ nhịp tim.

![Độ bao phủ có điều kiện trên các hàng khoảng; không phải tỷ lệ đúng theo bác sĩ.](EDA_ECG_hinh_minh_hoa/a39de0774f_interval_coverage.png)

Độ bao phủ có điều kiện trên các hàng khoảng; không phải tỷ lệ đúng theo bác sĩ.

| dataset | split | method | path | measure | n_interval_rows | n_finite | n_missing | coverage_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | dwt | automatic | PR | 2353652 | 1417633 | 936019 | 60,2312 |
| ptbxl | train | dwt | automatic | P_duration | 2353652 | 2259533 | 94119 | 96,0012 |
| ptbxl | train | dwt | automatic | QRS | 2353652 | 1783066 | 570586 | 75,7574 |
| ptbxl | train | dwt | automatic | QT | 2353652 | 1641464 | 712188 | 69,7412 |
| ptbxl | train | dwt | automatic | T_duration | 2353652 | 2088926 | 264726 | 88,7525 |
| ptbxl | train | prominence | automatic | PR | 2354483 | 1930041 | 424442 | 81,973 |
| ptbxl | train | prominence | automatic | P_duration | 2354483 | 2328271 | 26212 | 98,8867 |
| ptbxl | train | prominence | automatic | QRS | 2354483 | 1936395 | 418088 | 82,2429 |
| ptbxl | train | prominence | automatic | QT | 2354483 | 1866183 | 488300 | 79,2608 |
| ptbxl | train | prominence | automatic | T_duration | 2354483 | 2260573 | 93910 | 96,0114 |

**Điều bảng cho thấy:** train: n_interval_rows, n_finite và n_missing là số hàng ECG–lead–nhịp của từng phương pháp.

**Cách hiểu:** Các khoảng thiếu được giữ. Không so tỷ lệ hai phương pháp mà bỏ qua việc số hàng đầu vào của chúng có thể khác nhau.

| dataset | split | method | path | measure | n_interval_rows | n_finite | n_missing | coverage_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | validation | dwt | automatic | PR | 294896 | 180505 | 114391 | 61,2097 |
| ptbxl | validation | dwt | automatic | P_duration | 294896 | 283908 | 10988 | 96,2739 |
| ptbxl | validation | dwt | automatic | QRS | 294896 | 226428 | 68468 | 76,7823 |
| ptbxl | validation | dwt | automatic | QT | 294896 | 209117 | 85779 | 70,9121 |
| ptbxl | validation | dwt | automatic | T_duration | 294896 | 263201 | 31695 | 89,2521 |
| ptbxl | validation | prominence | automatic | PR | 295028 | 241172 | 53856 | 81,7455 |
| ptbxl | validation | prominence | automatic | P_duration | 295028 | 291817 | 3211 | 98,9116 |
| ptbxl | validation | prominence | automatic | QRS | 295028 | 241487 | 53541 | 81,8522 |
| ptbxl | validation | prominence | automatic | QT | 295028 | 233180 | 61848 | 79,0366 |
| ptbxl | validation | prominence | automatic | T_duration | 295028 | 283655 | 11373 | 96,1451 |

**Điều bảng cho thấy:** validation: n_interval_rows, n_finite và n_missing là số hàng ECG–lead–nhịp của từng phương pháp.

**Cách hiểu:** Các khoảng thiếu được giữ. Không so tỷ lệ hai phương pháp mà bỏ qua việc số hàng đầu vào của chúng có thể khác nhau.

| dataset | split | method | path | measure | n_interval_rows | n_finite | n_missing | coverage_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | test | dwt | automatic | PR | 297032 | 181408 | 115624 | 61,0736 |
| ptbxl | test | dwt | automatic | P_duration | 297032 | 285320 | 11712 | 96,057 |
| ptbxl | test | dwt | automatic | QRS | 297032 | 227521 | 69511 | 76,5981 |
| ptbxl | test | dwt | automatic | QT | 297032 | 210355 | 86677 | 70,819 |
| ptbxl | test | dwt | automatic | T_duration | 297032 | 264198 | 32834 | 88,946 |
| ptbxl | test | prominence | automatic | PR | 297176 | 243853 | 53323 | 82,0568 |
| ptbxl | test | prominence | automatic | P_duration | 297176 | 294112 | 3064 | 98,969 |
| ptbxl | test | prominence | automatic | QRS | 297176 | 244077 | 53099 | 82,1321 |
| ptbxl | test | prominence | automatic | QT | 297176 | 235141 | 62035 | 79,1252 |
| ptbxl | test | prominence | automatic | T_duration | 297176 | 284916 | 12260 | 95,8745 |

**Điều bảng cho thấy:** test: n_interval_rows, n_finite và n_missing là số hàng ECG–lead–nhịp của từng phương pháp.

**Cách hiểu:** Các khoảng thiếu được giữ. Không so tỷ lệ hai phương pháp mà bỏ qua việc số hàng đầu vào của chúng có thể khác nhau.

| split | xqrs_anchor_windows | anchors_with_at_least_one_interval_output | anchors_with_no_interval_output |
| --- | --- | --- | --- |
| test | 297283 | 297176 | 107 |
| train | 2355494 | 2354483 | 1011 |
| validation | 295152 | 295028 | 124 |

**Điều bảng cho thấy:** Có anchor/cửa sổ nhưng không sinh được bảng khoảng ở một số trường hợp; số này không được âm thầm thêm vào nhóm kết quả âm tính.

**Cách hiểu:** Bảng so hai phương pháp dùng những anchor có ít nhất một đầu ra; các trạng thái không áp dụng vẫn được giữ trong bảng độ bao phủ.

[Xem đầy đủ bảng 4 — Có bao nhiêu khoảng tính được, và còn thiếu ở đâu?](#bang-chi-tiet-4).


**Điều bảng cho thấy:** Không có ECG PTB-XL nào thiếu hoàn toàn một trong năm đại lượng khi cho phép tìm ở bất kỳ lead/nhịp và một trong hai phương pháp. LUDB tự động có 3 ECG không có các khoảng ở cả hai phương pháp.

**Cách hiểu:** Có ít nhất một giá trị trong ECG là tiêu chí rất lỏng; các giá trị có thể khác lead, nhịp, phương pháp, và chưa được xác nhận đúng. Không dùng kết quả này để tuyên bố mọi ECG đo PQRST thành công.

CSV `interval_missing_reasons.csv` giữ đủ nhóm lý do theo split/phương pháp/khoảng. Ví dụ: thiếu mốc bắt buộc, liên kết mơ hồ và xung đột liên quan vẫn khác nhau. Kết quả số thiếu ở audit lịch sử chưa áp dụng quy tắc khoảngv1 không được trộn với bảng hiện hành này.

**Đọc lý do thiếu:** `required_landmark_missing` là không có mốc bắt buộc; `ambiguous_relevant_mapping` là liên kết cần cho khoảng chưa rõ; `related_landmark_conflict` là xung đột ở mốc liên quan. Một hàng có thể ghi nhiều lý do, vì vậy tổng lượt lý do có thể lớn hơn số khoảng thiếu. Không lấy bảng lý do làm số ECG hỏng.

[Xem đầy đủ bảng 5 — Có bao nhiêu khoảng tính được, và còn thiếu ở đâu?](#bang-chi-tiet-5).


**Điều bảng cho thấy:** train giữ riêng phương pháp, đại lượng và từng lý do; n_rows là lượt hàng khoảng mang lý do đó.

**Cách hiểu:** đây là thiếu kết quả dẫn xuất. Không tự kết luận waveform nguồn bị mất mẫu hoặc mốc y khoa thực sự không tồn tại.

[Xem đầy đủ bảng 6 — Có bao nhiêu khoảng tính được, và còn thiếu ở đâu?](#bang-chi-tiet-6).


**Điều bảng cho thấy:** validation giữ riêng phương pháp, đại lượng và từng lý do; n_rows là lượt hàng khoảng mang lý do đó.

**Cách hiểu:** đây là thiếu kết quả dẫn xuất. Không tự kết luận waveform nguồn bị mất mẫu hoặc mốc y khoa thực sự không tồn tại.

[Xem đầy đủ bảng 7 — Có bao nhiêu khoảng tính được, và còn thiếu ở đâu?](#bang-chi-tiet-7).


**Điều bảng cho thấy:** test giữ riêng phương pháp, đại lượng và từng lý do; n_rows là lượt hàng khoảng mang lý do đó.

**Cách hiểu:** đây là thiếu kết quả dẫn xuất. Không tự kết luận waveform nguồn bị mất mẫu hoặc mốc y khoa thực sự không tồn tại.

**So hai phương pháp trên cùng mốc căn:** `paired` nghĩa cả hai có kết quả, `dwt_only`/`prominence_only` nghĩa chỉ một bên có; `both_missing` nghĩa cả hai thiếu trong những hàng đã được tạo. Với mốc là so thời điểm; với khoảng là so độ dài. Các hàng này không đại diện những lead chưa đủ điều kiện tạo đầu ra ở cả hai bên.

[Xem đầy đủ bảng 8 — Có bao nhiêu khoảng tính được, và còn thiếu ở đâu?](#bang-chi-tiet-8).


**Điều bảng cho thấy:** Bảng tách số hàng đối chiếu mốc và khoảng, riêng từng split và trạng thái.

**Cách hiểu:** Đồng thời có giá trị chưa chứng minh hai phương pháp cùng đúng. Các sai khác theo mili giây và ID từng nhịp được lưu ở những file dẫn xuất của phần 4; có thể tra tiếp từ chỉ mục cuối báo cáo.


### LUDB: detector đúng tới đâu so với chú giải chuyên gia?

Khi có tham chiếu, **sensitivity/độ nhạy** = số mốc ghép được/số mốc chuyên gia; **precision/độ chính xác trong mốc tìm được** = số ghép/số mốc tự động trong vùng chấm; **F1** =2 ×precision×sensitivity/(precision+sensitivity). Precision khác accuracy phân loại. **Micro** cộng số mốc rồi tính tỷ lệ; **macro** tính F1 từng ECG–lead rồi lấy trung bình. Không dùng các tên này cho đồng thuận giữa hai detector trên PTB-XL.

Phạm vi chấm là vùng chú giải xác định theo từng lead. Không coi các mốc tự động ngoài vùng đó là sai chỉ vì không có chú giải. Mốc QRS tham chiếu còn dùng được khi thiếu một ranh giới; thiếu chú giải P/T không tự thành âm tính.

| lead | category | method | path | measure | tolerance_ms | n_record_lead_runs | n_reference | n_predicted | n_matched | micro_sensitivity | micro_precision | micro_f1 | macro_mean_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | QRS | GQRS | automatic | detection | 50 | 2400 | 21965 | 20996 | 19690 | 0,8964 | 0,9378 | 0,9166 | 0,908 |
| ALL | QRS | GQRS | automatic | detection | 100 | 2400 | 21965 | 20996 | 20923 | 0,9526 | 0,9965 | 0,974 | 0,9657 |
| ALL | QRS | GQRS | automatic | detection | 150 | 2400 | 21965 | 20996 | 20980 | 0,9552 | 0,9992 | 0,9767 | 0,9689 |
| ALL | QRS | XQRS | automatic | detection | 50 | 2400 | 21965 | 20216 | 20044 | 0,9125 | 0,9915 | 0,9504 | 0,9143 |
| ALL | QRS | XQRS | automatic | detection | 100 | 2400 | 21965 | 20216 | 20205 | 0,9199 | 0,9995 | 0,958 | 0,9226 |
| ALL | QRS | XQRS | automatic | detection | 150 | 2400 | 21965 | 20216 | 20210 | 0,9201 | 0,9997 | 0,9583 | 0,9228 |

**Điều bảng cho thấy:** Ở 100 ms: XQRS có F1 micro≈0,9580 và GQRS≈0,9740. Ở 50 ms thứ tự đổi: XQRS≈0,9504, GQRS≈0,9166.

**Cách hiểu:** Xếp hạng phụ thuộc dung sai; số liệu không đủ để thay detector chính. Một số lead/ECG có kết quả thấp vẫn nằm trong mẫu số.

![LUDB: F1 micro theo dung sai và đủ 12 lead ở 100 ms; trục 0–1.](EDA_ECG_hinh_minh_hoa/973ef19b0f_ludb_qrs_f1.png)

LUDB: F1 micro theo dung sai và đủ 12 lead ở 100 ms; trục 0–1.

| lead | category | method | path | measure | tolerance_ms | n_record_lead_runs | n_reference | n_predicted | n_matched | micro_sensitivity | micro_precision | micro_f1 | macro_mean_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| III | QRS | XQRS | automatic | detection | 100 | 200 | 1831 | 1581 | 1581 | 0,8635 | 1 | 0,9267 | 0,8764 |
| AVF | QRS | XQRS | automatic | detection | 100 | 200 | 1831 | 1592 | 1592 | 0,8695 | 1 | 0,9302 | 0,8799 |
| III | QRS | GQRS | automatic | detection | 100 | 200 | 1831 | 1644 | 1637 | 0,894 | 0,9957 | 0,9422 | 0,9265 |
| V1 | QRS | XQRS | automatic | detection | 100 | 200 | 1831 | 1638 | 1638 | 0,8946 | 1 | 0,9444 | 0,8916 |
| AVL | QRS | XQRS | automatic | detection | 100 | 200 | 1831 | 1641 | 1641 | 0,8962 | 1 | 0,9453 | 0,8897 |
| II | QRS | XQRS | automatic | detection | 100 | 200 | 1831 | 1661 | 1661 | 0,9072 | 1 | 0,9513 | 0,9115 |

**Điều bảng cho thấy:** Đây là 6 tổ hợp lead–detector có F1 micro thấp nhất ở 100 ms, xếp tăng dần; toàn bộ 24 tổ hợp có trong CSV. XQRS/III thấp nhất trong bảng này.

**Cách hiểu:** Precision gần 1 vẫn đi cùng sensitivity thấp hơn khi detector bỏ mốc. Lead có nhiều ca khó không bị bỏ khỏi báo cáo để làm đẹp số.

| status | n_record_leads |
| --- | --- |
| complete | 2368 |
| partial | 32 |

**Điều bảng cho thấy:** Chú giải có thể partial khi không đủ bộ ranh giới hoặc liên kết, dù vẫn có peak dùng được.

**Cách hiểu:** Không suy rằng thiếu một loại chú giải nghĩa là sóng đó chắc chắn không có.

![LUDB 110/II: mốc detector và chú giải chuyên gia trên cùng trục thời gian.](EDA_ECG_hinh_minh_hoa/f97e3f10ba_qrs_match.png)

LUDB 110/II: mốc detector và chú giải chuyên gia trên cùng trục thời gian.

**Điều hình cho thấy:** nhiều mốc chuyên gia nằm ở các phức bộ nhỏ; XQRS trả 0 và GQRS chỉ có 1 mốc trong lead này. Một phức bộ biên độ lớn nổi bật hơn phần còn lại.

**Cách hiểu:** đây là ca có bằng chứng bỏ sót so với chú giải, khác phép đồng thuận không có tham chiếu ở PTB-XL. Hình được chọn vì khó, không dùng một ca để suy ra tỷ lệ sai của toàn LUDB.


### LUDB: sai số PR/QRS/QT và các mốc khác

Có hai đường kiểm chứng: **automatic** dùng QRS do XQRS tìm rồi phân định; **reference_anchor** dùng QRS chuyên gia để xem phần phân định còn sai bao nhiêu. Chúng dùng cùng cấu hình phân định và cùng nhánh hỗ trợ.

**Sai số có dấu** = ước lượng − tham chiếu; dương nghĩa khoảng dài hơn. **Sai số tuyệt đối** bỏ dấu; **MAE** là trung bình sai số tuyệt đối; **median tuyệt đối** là giá trị giữa; **p 95** là mức mà 95% sai số tuyệt đối không vượt quá. n_paired là mẫu số của sai số, n_reference là mẫu số độ bao phủ. Không tính sai số cho mốc thiếu; các trường hợp đó vẫn được đếm thiếu.

Ví dụ hai khoảng có sai số+100 và−100 ms có mean sai số bằng 0 nhưng cả hai vẫn lệch 100 ms. Vì vậy phải đọc đồng thời độ bao phủ, sai số có dấu, tuyệt đối và phần đuôi.

| method | path | measure | n_reference | n_paired | n_reference_missing_prediction | signed_median_ms | abs_median_ms | abs_q95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dwt | automatic | PR | 16779 | 12989 | 3790 | -10 | 28 | 100 |
| dwt | automatic | QRS | 21843 | 17103 | 4740 | 2 | 20 | 110 |
| dwt | automatic | QT | 19537 | 14770 | 4767 | -18 | 38 | 250 |
| dwt | reference_anchor | PR | 16779 | 15533 | 1246 | -6 | 28 | 96 |
| dwt | reference_anchor | QRS | 21843 | 20096 | 1747 | 0 | 16 | 94 |
| dwt | reference_anchor | QT | 19537 | 16817 | 2720 | -18 | 36 | 256,4 |
| prominence | automatic | PR | 16779 | 13315 | 3464 | 4 | 16 | 134 |
| prominence | automatic | QRS | 21843 | 16947 | 4896 | -36 | 36 | 92 |
| prominence | automatic | QT | 19537 | 15100 | 4437 | -6 | 14 | 90 |
| prominence | reference_anchor | PR | 16779 | 16379 | 400 | -2 | 16 | 144 |
| prominence | reference_anchor | QRS | 21843 | 21800 | 43 | -32 | 32 | 74 |
| prominence | reference_anchor | QT | 19537 | 19366 | 171 | -2 | 16 | 92 |

**Điều bảng cho thấy:** Ví dụ automatic/DWT/QT: 14.770/19.537 khoảng ghép được; median|sai số|38 ms, p 95=250 ms. Automatic/Prominence/QT: 15.100/19.537, median 14 ms, p 95=90 ms.

**Cách hiểu:** Sai số chỉ trên cặp đủ mốc, không đại diện các khoảng bị thiếu. Kết quả QT tốt hơn ở một thống kê không chứng minh mọi loại mốc của cùng phương pháp tốt hơn.

![Median|sai số| và p95 của PR/QRS/QT; hai đường kiểm chứng tách riêng, ms.](EDA_ECG_hinh_minh_hoa/125f895930_ludb_interval_errors.png)

Median|sai số| và p95 của PR/QRS/QT; hai đường kiểm chứng tách riêng, ms.

**Điều hình cho thấy:** DWT có đuôi sai số QT lớn; Prominence có độ lệch QRS theo hướng ngắn hơn ở bảng có dấu. Dùng anchor chuyên gia cải thiện độ bao phủ một số khoảng nhưng không làm mất toàn bộ sai số phân định.

**Cách hiểu:** chưa thể lấy một ngưỡng đơn giản hoặc chọn một phương pháp cho mọi lead/nhịp. Bảng CSV chứa đủ peak/onset/offset, thời gian P/T và 12 lead, kể cả kết quả thấp hoặc thiếu.

[Xem đầy đủ bảng 9 — LUDB: sai số PR/QRS/QT và các mốc khác](#bang-chi-tiet-9).



### Ví dụ đối chiếu đầu mốc với chuyên gia

![LUDB 160/AVF — hai đầu khoảng QRS](EDA_ECG_hinh_minh_hoa/dbd690c05c_expert_endpoint_zoom.png)

LUDB 160/AVF — hai đầu khoảng QRS

**Điều hình cho thấy:** Chuyên gia 94 ms, DWT 432 ms (+338), Prominence 98 ms (+4). DWT lấy đầu gần vùng P và cuối gần T trong cửa sổ này.

**Cách hiểu:** hai đầu mốc đủ để làm phép trừ vẫn có thể nằm sai thành phần sóng. Hình chỉ minh họa ca được chọn theo sai số lớn, không phải tần suất sai số này trong toàn LUDB.

![LUDB 66/I — hai đầu khoảng PR](EDA_ECG_hinh_minh_hoa/025f0c5d05_expert_endpoint_zoom.png)

LUDB 66/I — hai đầu khoảng PR

**Điều hình cho thấy:** Chuyên gia 80 ms, DWT 454 ms (+374), Prominence 106 ms (+26). P onset DWT nằm sớm hơn vùng P chuyên gia của nhịp.

**Cách hiểu:** hai đầu mốc đủ để làm phép trừ vẫn có thể nằm sai thành phần sóng. Hình chỉ minh họa ca được chọn theo sai số lớn, không phải tần suất sai số này trong toàn LUDB.

![LUDB 125/AVR — hai đầu khoảng QT](EDA_ECG_hinh_minh_hoa/23eb9ae3d3_expert_endpoint_zoom.png)

LUDB 125/AVR — hai đầu khoảng QT

**Điều hình cho thấy:** Chuyên gia 462 ms, DWT 614 ms (+152), Prominence 1.378 ms (+916). Khoảng Prominence kéo tới vùng phức bộ sau.

**Cách hiểu:** hai đầu mốc đủ để làm phép trừ vẫn có thể nằm sai thành phần sóng. Hình chỉ minh họa ca được chọn theo sai số lớn, không phải tần suất sai số này trong toàn LUDB.

### Đọc một ca từ waveform tới detector, RR và khoảng đo

Ca dưới là test/ECG 21819/V6, được chọn vì biên độ và thay đổi cục bộ lớn; không dùng ca này để chỉnh detector. Trước tiên nhìn waveform và trục, rồi mới nhìn các mốc và số suy ra.

![Đủ 12 lead, cùng thang mV, toàn 10 s](EDA_ECG_hinh_minh_hoa/7beab891a6_12lead_qrs.png)

Đủ 12 lead, cùng thang mV, toàn 10 s

**Điều hình cho thấy:** Cuối V6 có bước nhảy gần 30 mV; các lead khác bị nén khi dùng cùng thang.

**Cách hiểu:** Đường trông phẳng trên hình này có thể chỉ do thang quá rộng. Không kết luận lead khác mất tín hiệu.

![V6 cùng mốc XQRS/GQRS, dung sai 100 ms](EDA_ECG_hinh_minh_hoa/eeeaa9a08b_qrs_match.png)

V6 cùng mốc XQRS/GQRS, dung sai 100 ms

**Điều hình cho thấy:** XQRS có một mốc cuối không ghép với GQRS cạnh bước nhảy.

**Cách hiểu:** Mốc chưa ghép là bất đồng; không có chú giải nhịp PTB-XL để gọi ngay detector nào đúng.

![RR và 60/RR của từng detector](EDA_ECG_hinh_minh_hoa/1dd90c4c4f_rr.png)

RR và 60/RR của từng detector

**Điều hình cho thấy:** RR cuối XQRS giảm mạnh; chuỗi GQRS trước đó gần đều.

**Cách hiểu:** Một mốc thêm tại bước nhảy có thể tạo nhịp tim tức thời tăng mạnh mà chưa phải nhịp tim sinh lý tăng.

![Waveform nguyên bản và nhánh hỗ trợ, cùng thang](EDA_ECG_hinh_minh_hoa/324426454e_raw_vs_analysis.png)

Waveform nguyên bản và nhánh hỗ trợ, cùng thang

**Điều hình cho thấy:** Nhánh thông cao có dao động biên lớn quanh bước nhảy cuối.

**Cách hiểu:** Lọc hai chiều có ảnh hưởng ở biên; chưa dùng nhánh này làm bản cleaning cuối.

![Cửa sổ giữa bản ghi với thang mV cục bộ](EDA_ECG_hinh_minh_hoa/21f6cb9b93_pqrst_intervals.png)

Cửa sổ giữa bản ghi với thang mV cục bộ

**Điều hình cho thấy:** Các nhịp nhỏ giữa bản ghi vẫn thấy được; hai phương pháp có ranh giới khác nhau dù QT tại nhịp xem gần nhau.

**Cách hiểu:** Phóng to là cách xem, không xóa đoạn cuối hoặc thay giá trị nguồn.



### Quan hệ giữa lead, ứng viên waveform trùng và phạm vi xem hình

**Tương quan Pearson** mô tả mức hai dãy biến thiên cùng nhau, từ −1 đến +1, sau khi xét sự thay đổi quanh trung bình. Tương quan cao không đồng nghĩa hai lead giống từng mẫu; các chuyển đạo vốn có quan hệ điện học. Lead hằng số không có độ biến thiên nên tương quan theo cách này không xác định. Không suy lỗi sao chép hoặc loại lead chỉ vì tương quan cao.

Để tìm ứng viên waveform giống hệt, kết quả dùng hash tín hiệu vật lý rồi xác minh lại các ứng viên. Bảng ứng viên đã nghiệm thu không có nhóm trùng hoàn toàn được xác minh trong phạm vi kiểm tra này. Kết quả không chứng minh không tồn tại các cặp **gần giống**, phiên bản đã biến đổi hoặc trùng chưa được bao phủ bởi phép so sánh.

Đối chiếu với bốn cột ghi chú thu tín hiệu cho kết quả sau. “Có cả hai” là có ít nhất một phát hiện tự động trong tập quy tắc đã dùng và có ghi chú thu tín hiệu; “phát hiện nhưng không có ghi chú” là bốn ô ghi chú đó đều trống.

| Tập PTB-XL | Phát hiện tự động và có ghi chú | Phát hiện tự động, không có ghi chú | Tổng ECG |
| --- | ---: | ---: | ---: |
| Train | 3,938 | 13,480 | 17,418 |
| Validation | 544 | 1,639 | 2,183 |
| Test | 528 | 1,670 | 2,198 |

Các phát hiện bao gồm nhiều loại, kể cả bất đồng thuật toán, không phải tất cả đều là nhiễu. Hai hàng trong mỗi tập cộng bằng tổng đầu vào của phép đối chiếu; kết quả này không đo sensitivity/precision của một bộ phát hiện nhiễu. Ô ghi chú trống không chứng minh tín hiệu sạch, còn ghi chú có nội dung không chứng minh cần loại ECG. [Bảng đối chiếu](../DA-Project/outputs/waveform_quality/report_part6/note_detection.csv).

Phạm vi đã thử xử lý và phạm vi xem trực quan khác nhau. Hồ sơ kiểm tra trước tái cấu trúc ghi nhận **84 tổ hợp ECG–lead thuộc 82 ECG khác nhau** đã được trợ lý xem: train 23 tổ hợp/23 ECG, validation 24/22, test 24/24 và LUDB 13/13. Hàng đợi gồm 244 ECG, không phải 244 ECG đều đã được xem. Việc tạo hình không tự xác nhận người đọc đã xem hình, và xem một mẫu không kiểm chứng lâm sàng tất cả waveform. [Hồ sơ kiểm tra hình](../DA-Project/outputs/waveform_quality/visual_review_part5/result.json).

### Tham chiếu train và đối chiếu ghi chú

Các phân vị 0,5% và 99,5% được tính theo lead và chỉ số từ train, khi có ít nhất 200 giá trị hợp lệ. Chúng giúp ưu tiên trường hợp cần xem, không phải ngưỡng chẩn đoán hay tiêu chuẩn loại ECG. Những tham chiếu này được giữ nguyên khi đối chiếu validation và test. Ghi chú metadata và phát hiện thuật toán không phải nhãn chuẩn của nhau; một ECG không có ghi chú vẫn có thể có đặc điểm đáng xem.

### Bằng chứng nào cần mang sang khi thiết kế cleaning?

| Phát hiện | Bằng chứng | Ảnh hưởng có thể có | Hướng xem xét, chưa phải quy tắc đã chốt | Cần kiểm chứng |
| --- | --- | --- | --- | --- |
| Height/weight thiếu nhiều | Height thiếu 14.825, weight thiếu 12.378/21.799 ECG | Giảm độ bao phủ nếu sử dụng số đo | Chỉ thiết kế xử lý nếu trường tham gia bài toán | Tỷ lệ thiếu theo nhóm; tác động của từng phương án |
| Tuổi 300 | 293 ECG theo quy ước ẩn danh | Không dùng làm tuổi chính xác | Giữ trạng thái ẩn danh riêng | Cách biểu diễn nếu tuổi là đầu vào |
| Một lead hằng | ECG 12722/V5 có digital 0 suốt 10 s | Có thể không đáp ứng mô hình cần đủ 12 lead hữu ích | Xem theo lead, giữ nguồn và trạng thái | Mô hình nhận lead thiếu thế nào, tác động lên nhãn và XAI |
| Không có QRS hoặc khoảng đo | Có các lead detector trả 0 và các mốc thiếu | Hạn chế đặc trưng RR/PQRST ở đúng lead/nhịp | Ghi rõ trạng thái, không tự loại ECG waveform | Nguyên nhân theo ca và độ phù hợp với tác vụ |
| Bước nhảy lớn | ECG 21819/V6, hình và mốc ở phần 12 | Detector/nhánh lọc có thể bị ảnh hưởng tại biên | Xem vùng nguồn và phép biến đổi | Thời điểm, mức ảnh hưởng và phương án trước/sau |
| Hai phương pháp sai lệch | Ví dụ LUDB 160/AVF, 66/I, 125/AVR | Khoảng có số vẫn có thể sai đầu mốc | Không dùng trực tiếp như nhãn chuyên gia | Sai số theo phương pháp, lead và dữ liệu đích |
| Nhiều mã và likelihood 0 | 28.992 cặp ECG–mã likelihood 0 toàn PTB-XL; class có thể giao nhau | Lọc máy móc có thể mất thông tin hoặc tạo nhãn âm sai | Định nghĩa ánh xạ theo mục tiêu | Ý nghĩa nhãn, nguồn báo cáo và quy ước âm/chưa rõ |
| Hai nguồn dữ liệu | PTB-XL có mã SCP; MIMIC có cấu trúc báo cáo/đo máy riêng | Cùng tần số không bảo đảm tương đương nhãn | Khảo sát riêng rồi đối chiếu định nghĩa | Chất lượng và khả năng ghép trên bản MIMIC thực tế |

Các mục này là câu hỏi cần quyết định trên cơ sở dữ liệu; không tự thực hiện điền thiếu, lọc hoặc loại bản ghi. [Lộ trình chuẩn bị dữ liệu](Lo_trinh_chuan_bi_du_lieu_ECG_VI.md) giải thích thứ tự, lý do và điều kiện nghiệm thu cho từng bước.

<a id="eda-summary"></a>
## Tổng hợp những điều đã biết và giới hạn trước khi quyết định xử lý

PTB-XL có 21.799 ECG từ 18.869 bệnh nhân; thông tin một người có thể xuất hiện ở nhiều bản ghi. Hai bản 100 Hz và 500 Hz là hai phiên bản của cùng ECG. Metadata và các cặp file được đối chiếu; bước quét 500 Hz cho biết phạm vi đã xử lý, không tự bảo đảm mọi lead hữu ích hoặc mọi ước lượng đúng.

Chiều cao và cân nặng thiếu ở nhiều bản ghi. Tuổi 300 là quy ước ẩn danh, không phải tuổi thật. Những số đo rất nhỏ hoặc lớn cần xác minh, không thể tự sửa dựa vào trực giác. Mã được ghi nhận cho biết nội dung chú giải của dataset, chưa tự chứng minh một chẩn đoán; nhiều mã hoặc class có thể cùng xuất hiện.

Ở waveform, lead V5 của ECG 12722 hằng suốt bản ghi là một phát hiện cụ thể; các đoạn lặp ngắn, phổ bất thường hay detector bất đồng cần đọc cùng waveform và điều kiện tính. Không thể suy từ một điểm nổi bật rằng toàn ECG sai. XQRS và GQRS có hiệu năng khác nhau theo lead và dung sai trên LUDB. Cả DWT và Prominence có các khoảng tính được nhưng vẫn có sai số và mốc thiếu khi đối chiếu chuyên gia.

Những bằng chứng này đặt nền cho việc thảo luận quy tắc chất lượng và preprocessing: đơn vị xử lý là bản ghi hay lead, cần giữ/loại thông tin nào, cách kiểm chứng ảnh hưởng theo nhóm và cách đo trước–sau. Chưa có quy tắc điền thiếu, loại ECG, thay detector hay xác nhận chẩn đoán được suy ra tự động từ các quan sát trên.


<a id="phu-luc"></a>
## Phụ lục bảng tra và kết quả chi tiết

<a id="phu-luc-71-ma"></a>
### Bảng tra 71 mã và phân cấp

Tên tiếng Việt dưới đây là cách diễn giải để đọc dữ liệu, giữ tên gốc và cách phân nhóm của PTB-XL. Dấu — nghĩa là bảng nguồn không gán class/subclass diagnostic cho mã đó. Tên mã hoặc nhóm không đủ để xác nhận chẩn đoán cho từng bệnh nhân.

| Mã | Ý nghĩa tiếng Việt | Nhóm | Subclass → class | ECG train |
| --- | --- | --- | --- | ---: |
| `NDT` | Bất thường sóng T chưa đủ tính chẩn đoán | diagnostic/form | STTC → STTC | 1.461 |
| `NST_` | Thay đổi ST không đặc hiệu | diagnostic/form | NST_ → STTC | 615 |
| `DIG` | Biến đổi do tác dụng digitalis | diagnostic/form | STTC → STTC | 145 |
| `LNGQT` | Khoảng QT kéo dài | diagnostic/form | STTC → STTC | 94 |
| `NORM` | ECG được mô tả bình thường | diagnostic | NORM → NORM | 7.596 |
| `IMI` | Nhồi máu cơ tim vùng dưới | diagnostic | IMI → MI | 2.143 |
| `ASMI` | Nhồi máu cơ tim trước–vách | diagnostic | AMI → MI | 1.887 |
| `LVH` | Phì đại thất trái | diagnostic | LVH → HYP | 1.708 |
| `LAFB` | Block phân nhánh trước trái | diagnostic | LAFB/LPFB → CD | 1.298 |
| `ISC_` | Thiếu máu cơ tim không đặc hiệu | diagnostic | ISC_ → STTC | 1.019 |
| `IRBBB` | Block nhánh phải không hoàn toàn | diagnostic | IRBBB → CD | 894 |
| `1AVB` | Block nhĩ thất độ I | diagnostic | _AVB → CD | 634 |
| `IVCD` | Rối loạn dẫn truyền trong thất không đặc hiệu | diagnostic | IVCD → CD | 630 |
| `ISCAL` | Nhận định thiếu máu trên các chuyển đạo trước–bên | diagnostic | ISCA → STTC | 527 |
| `CRBBB` | Block nhánh phải hoàn toàn | diagnostic | CRBBB → CD | 432 |
| `CLBBB` | Block nhánh trái hoàn toàn | diagnostic | CLBBB → CD | 428 |
| `ILMI` | Nhồi máu cơ tim dưới–bên | diagnostic | IMI → MI | 383 |
| `LAO/LAE` | Quá tải/lớn nhĩ trái | diagnostic | LAO/LAE → HYP | 341 |
| `AMI` | Nhồi máu cơ tim vùng trước | diagnostic | AMI → MI | 282 |
| `ALMI` | Nhồi máu cơ tim trước–bên | diagnostic | AMI → MI | 232 |
| `ISCIN` | Nhận định thiếu máu trên các chuyển đạo dưới | diagnostic | ISCI → STTC | 175 |
| `INJAS` | Nhận định tổn thương dưới nội tâm mạc trước–vách | diagnostic | AMI → MI | 171 |
| `LMI` | Nhồi máu cơ tim vùng bên | diagnostic | LMI → MI | 161 |
| `ISCIL` | Nhận định thiếu máu trên các chuyển đạo dưới–bên | diagnostic | ISCI → STTC | 143 |
| `LPFB` | Block phân nhánh sau trái | diagnostic | LAFB/LPFB → CD | 141 |
| `ISCAS` | Nhận định thiếu máu trên các chuyển đạo trước–vách | diagnostic | ISCA → STTC | 135 |
| `INJAL` | Nhận định tổn thương dưới nội tâm mạc trước–bên | diagnostic | AMI → MI | 116 |
| `ISCLA` | Nhận định thiếu máu trên các chuyển đạo bên | diagnostic | ISCA → STTC | 113 |
| `RVH` | Phì đại thất phải | diagnostic | RVH → HYP | 102 |
| `ANEUR` | Thay đổi ST–T phù hợp với phình thất | diagnostic | STTC → STTC | 84 |
| `RAO/RAE` | Quá tải/lớn nhĩ phải | diagnostic | RAO/RAE → HYP | 79 |
| `EL` | Biến đổi gợi rối loạn điện giải hoặc tác dụng thuốc | diagnostic | STTC → STTC | 77 |
| `WPW` | Hội chứng Wolff–Parkinson–White theo mã nguồn | diagnostic | WPW → CD | 64 |
| `ILBBB` | Block nhánh trái không hoàn toàn | diagnostic | ILBBB → CD | 62 |
| `IPLMI` | Nhồi máu cơ tim dưới–sau–bên | diagnostic | IMI → MI | 41 |
| `ISCAN` | Nhận định thiếu máu trên các chuyển đạo trước | diagnostic | ISCA → STTC | 35 |
| `IPMI` | Nhồi máu cơ tim dưới–sau | diagnostic | IMI → MI | 26 |
| `SEHYP` | Phì đại vách liên thất | diagnostic | SEHYP → HYP | 24 |
| `INJIN` | Nhận định tổn thương dưới nội tâm mạc vùng dưới | diagnostic | IMI → MI | 14 |
| `INJLA` | Nhận định tổn thương dưới nội tâm mạc vùng bên | diagnostic | AMI → MI | 13 |
| `PMI` | Nhồi máu cơ tim vùng sau | diagnostic | PMI → MI | 13 |
| `3AVB` | Block nhĩ thất độ III | diagnostic | _AVB → CD | 12 |
| `INJIL` | Nhận định tổn thương dưới nội tâm mạc dưới–bên | diagnostic | IMI → MI | 11 |
| `2AVB` | Block nhĩ thất độ II | diagnostic | _AVB → CD | 12 |
| `ABQRS` | Phức bộ QRS bất thường | form | — | 2.683 |
| `PVC` | Ngoại tâm thu thất | form | — | 915 |
| `STD_` | ST chênh xuống không đặc hiệu | form | — | 807 |
| `VCLVH` | Đạt tiêu chí điện thế QRS gợi phì đại thất trái | form | — | 701 |
| `QWAVE` | Có sóng Q | form | — | 438 |
| `LOWT` | Sóng T biên độ thấp | form | — | 350 |
| `NT_` | Thay đổi sóng T không đặc hiệu | form | — | 340 |
| `PAC` | Ngoại tâm thu nhĩ | form | — | 318 |
| `LPR` | Khoảng PR kéo dài | form | — | 272 |
| `INVT` | Sóng T đảo | form | — | 235 |
| `LVOLT` | Điện thế QRS thấp ở chuyển đạo chi và ngực | form | — | 145 |
| `HVOLT` | Điện thế QRS cao | form | — | 49 |
| `TAB_` | Bất thường sóng T | form | — | 28 |
| `STE_` | ST chênh lên không đặc hiệu | form | — | 22 |
| `PRC(S)` | Phức bộ/nhịp đến sớm chưa chỉ rõ nguồn | form | — | 8 |
| `SR` | Nhịp xoang | rhythm | — | 13.404 |
| `AFIB` | Rung nhĩ | rhythm | — | 1.211 |
| `STACH` | Nhịp nhanh xoang | rhythm | — | 661 |
| `SARRH` | Loạn nhịp xoang | rhythm | — | 618 |
| `SBRAD` | Nhịp chậm xoang | rhythm | — | 509 |
| `PACE` | Nhịp máy tạo nhịp được báo cáo hoạt động bình thường | rhythm | — | 237 |
| `SVARR` | Rối loạn nhịp trên thất | rhythm | — | 128 |
| `BIGU` | Kiểu nhịp đôi, chưa xác định nguồn | rhythm | — | 66 |
| `AFLT` | Cuồng nhĩ | rhythm | — | 59 |
| `SVTAC` | Nhịp nhanh trên thất | rhythm | — | 21 |
| `PSVT` | Nhịp nhanh kịch phát trên thất | rhythm | — | 19 |
| `TRIGU` | Kiểu nhịp ba, chưa xác định nguồn | rhythm | — | 16 |

Số ECG trong bảng đếm bản ghi train có mã hiện diện, kể cả likelihood 0; mẫu số 17.418 ECG. Một ECG có thể được tính trong nhiều dòng. Ý nghĩa đầy đủ, ví dụ, giới hạn và các nguồn y khoa cho từng mã có trong [từ điển mã PTB-XL đã đối chiếu](D:/DA-Project/outputs/refactor/baseline/files/docs/label_dictionary.md).

<a id="bang-chi-tiet-1"></a>
### Bảng 1 — Tìm QRS và hiểu đồng thuận giữa hai detector

| dataset | split | algorithm | lead | n_lead_runs | zero_qrs | one_to_three_qrs | median_n_qrs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | XQRS | I | 17418 | 593 | 62 | 11 |
| ptbxl | train | GQRS | I | 17418 | 24 | 37 | 10 |
| ptbxl | train | XQRS | II | 17418 | 655 | 71 | 11 |
| ptbxl | train | GQRS | II | 17418 | 34 | 85 | 10 |
| ptbxl | train | XQRS | III | 17418 | 1836 | 235 | 11 |
| ptbxl | train | GQRS | III | 17418 | 282 | 425 | 10 |
| ptbxl | train | XQRS | AVR | 17418 | 707 | 59 | 11 |
| ptbxl | train | GQRS | AVR | 17418 | 31 | 54 | 10 |
| ptbxl | train | XQRS | AVL | 17418 | 2417 | 209 | 11 |
| ptbxl | train | GQRS | AVL | 17418 | 455 | 397 | 10 |
| ptbxl | train | XQRS | AVF | 17418 | 2558 | 215 | 11 |
| ptbxl | train | GQRS | AVF | 17418 | 373 | 429 | 10 |
| ptbxl | train | XQRS | V1 | 17418 | 347 | 42 | 11 |
| ptbxl | train | GQRS | V1 | 17418 | 12 | 40 | 10 |
| ptbxl | train | XQRS | V2 | 17418 | 43 | 9 | 11 |
| ptbxl | train | GQRS | V2 | 17418 | 2 | 6 | 10 |
| ptbxl | train | XQRS | V3 | 17418 | 37 | 11 | 11 |
| ptbxl | train | GQRS | V3 | 17418 | 1 | 6 | 10 |
| ptbxl | train | XQRS | V4 | 17418 | 63 | 8 | 11 |
| ptbxl | train | GQRS | V4 | 17418 | 0 | 5 | 10 |
| ptbxl | train | XQRS | V5 | 17418 | 125 | 21 | 11 |
| ptbxl | train | GQRS | V5 | 17418 | 9 | 6 | 10 |
| ptbxl | train | XQRS | V6 | 17418 | 257 | 36 | 11 |
| ptbxl | train | GQRS | V6 | 17418 | 8 | 17 | 10 |
| ptbxl | validation | XQRS | I | 2183 | 67 | 11 | 11 |
| ptbxl | validation | GQRS | I | 2183 | 0 | 6 | 10 |
| ptbxl | validation | XQRS | II | 2183 | 66 | 9 | 11 |
| ptbxl | validation | GQRS | II | 2183 | 3 | 10 | 10 |
| ptbxl | validation | XQRS | III | 2183 | 245 | 37 | 11 |
| ptbxl | validation | GQRS | III | 2183 | 36 | 57 | 10 |
| ptbxl | validation | XQRS | AVR | 2183 | 89 | 13 | 11 |
| ptbxl | validation | GQRS | AVR | 2183 | 3 | 8 | 10 |
| ptbxl | validation | XQRS | AVL | 2183 | 317 | 21 | 11 |
| ptbxl | validation | GQRS | AVL | 2183 | 57 | 52 | 10 |
| ptbxl | validation | XQRS | AVF | 2183 | 313 | 30 | 11 |
| ptbxl | validation | GQRS | AVF | 2183 | 48 | 62 | 10 |
| ptbxl | validation | XQRS | V1 | 2183 | 60 | 5 | 11 |
| ptbxl | validation | GQRS | V1 | 2183 | 4 | 5 | 10 |
| ptbxl | validation | XQRS | V2 | 2183 | 7 | 0 | 12 |
| ptbxl | validation | GQRS | V2 | 2183 | 1 | 1 | 10 |
| ptbxl | validation | XQRS | V3 | 2183 | 4 | 1 | 12 |
| ptbxl | validation | GQRS | V3 | 2183 | 0 | 1 | 10 |
| ptbxl | validation | XQRS | V4 | 2183 | 10 | 1 | 12 |
| ptbxl | validation | GQRS | V4 | 2183 | 1 | 0 | 10 |
| ptbxl | validation | XQRS | V5 | 2183 | 26 | 2 | 11 |
| ptbxl | validation | GQRS | V5 | 2183 | 1 | 3 | 10 |
| ptbxl | validation | XQRS | V6 | 2183 | 40 | 4 | 11 |
| ptbxl | validation | GQRS | V6 | 2183 | 2 | 3 | 10 |
| ptbxl | test | XQRS | I | 2198 | 87 | 9 | 11 |
| ptbxl | test | GQRS | I | 2198 | 2 | 8 | 10 |
| ptbxl | test | XQRS | II | 2198 | 84 | 12 | 11 |
| ptbxl | test | GQRS | II | 2198 | 2 | 18 | 10 |
| ptbxl | test | XQRS | III | 2198 | 227 | 28 | 11 |
| ptbxl | test | GQRS | III | 2198 | 30 | 62 | 10 |
| ptbxl | test | XQRS | AVR | 2198 | 83 | 7 | 11 |
| ptbxl | test | GQRS | AVR | 2198 | 4 | 5 | 10 |
| ptbxl | test | XQRS | AVL | 2198 | 308 | 32 | 11 |
| ptbxl | test | GQRS | AVL | 2198 | 64 | 56 | 10 |
| ptbxl | test | XQRS | AVF | 2198 | 333 | 20 | 11 |
| ptbxl | test | GQRS | AVF | 2198 | 57 | 60 | 10 |
| ptbxl | test | XQRS | V1 | 2198 | 40 | 3 | 11 |
| ptbxl | test | GQRS | V1 | 2198 | 1 | 5 | 10 |
| ptbxl | test | XQRS | V2 | 2198 | 6 | 2 | 12 |
| ptbxl | test | GQRS | V2 | 2198 | 0 | 0 | 10 |
| ptbxl | test | XQRS | V3 | 2198 | 4 | 5 | 12 |
| ptbxl | test | GQRS | V3 | 2198 | 0 | 0 | 10 |
| ptbxl | test | XQRS | V4 | 2198 | 11 | 1 | 12 |
| ptbxl | test | GQRS | V4 | 2198 | 0 | 1 | 10 |
| ptbxl | test | XQRS | V5 | 2198 | 18 | 2 | 11 |
| ptbxl | test | GQRS | V5 | 2198 | 0 | 1 | 10 |
| ptbxl | test | XQRS | V6 | 2198 | 38 | 6 | 11 |
| ptbxl | test | GQRS | V6 | 2198 | 1 | 3 | 10 |

<a id="bang-chi-tiet-2"></a>
### Bảng 2 — Tìm QRS và hiểu đồng thuận giữa hai detector

| dataset | split | region | tolerance_ms | lead | n_finite | median | q25 | q75 | minimum |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | full | 50 | II | 17384 | 0,9524 | 0,9412 | 0,96 | 0 |
| ptbxl | train | full | 100 | II | 17384 | 0,9524 | 0,9412 | 0,96 | 0 |
| ptbxl | train | full | 150 | II | 17384 | 0,9524 | 0,9412 | 0,96 | 0 |
| ptbxl | train | central | 50 | II | 17384 | 0,96 | 0,9412 | 1 | 0 |
| ptbxl | train | central | 100 | II | 17384 | 0,96 | 0,9474 | 1 | 0 |
| ptbxl | train | central | 150 | II | 17384 | 0,96 | 0,9474 | 1 | 0 |
| ptbxl | validation | full | 50 | II | 2180 | 0,9524 | 0,9375 | 0,96 | 0 |
| ptbxl | validation | full | 100 | II | 2180 | 0,9524 | 0,9412 | 0,96 | 0 |
| ptbxl | validation | full | 150 | II | 2180 | 0,9524 | 0,9412 | 0,96 | 0 |
| ptbxl | validation | central | 50 | II | 2180 | 0,9583 | 0,9466 | 1 | 0 |
| ptbxl | validation | central | 100 | II | 2180 | 0,96 | 0,9474 | 1 | 0 |
| ptbxl | validation | central | 150 | II | 2180 | 0,96 | 0,9474 | 1 | 0 |
| ptbxl | test | full | 50 | II | 2196 | 0,9524 | 0,9333 | 0,9565 | 0 |
| ptbxl | test | full | 100 | II | 2196 | 0,9524 | 0,9412 | 0,96 | 0 |
| ptbxl | test | full | 150 | II | 2196 | 0,9524 | 0,9412 | 0,96 | 0 |
| ptbxl | test | central | 50 | II | 2196 | 0,9565 | 0,9412 | 1 | 0 |
| ptbxl | test | central | 100 | II | 2196 | 0,96 | 0,9474 | 1 | 0 |
| ptbxl | test | central | 150 | II | 2196 | 0,96 | 0,9474 | 1 | 0 |

<a id="bang-chi-tiet-3"></a>
### Bảng 3 — Từ mốc P/QRS/T đến khoảng đo: cần đúng những mốc nào?

| dataset | split | stage | method_or_algorithm | path | status | lead_runs | n_ecg_with_status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | detector_status | XQRS | automatic | complete | 209016 | 17418 |
| ptbxl | train | detector_status | GQRS | automatic | complete | 209016 | 17418 |
| ptbxl | train | delineation_status | dwt | automatic | complete | 198400 | 17418 |
| ptbxl | train | delineation_status | prominence | automatic | complete | 198677 | 17418 |
| ptbxl | train | delineation_status | dwt | automatic | not_applicable | 10616 | 7558 |
| ptbxl | train | delineation_status | prominence | automatic | not_applicable | 10339 | 7417 |
| ptbxl | validation | detector_status | XQRS | automatic | complete | 26196 | 2183 |
| ptbxl | validation | detector_status | GQRS | automatic | complete | 26196 | 2183 |
| ptbxl | validation | delineation_status | dwt | automatic | complete | 24818 | 2183 |
| ptbxl | validation | delineation_status | prominence | automatic | complete | 24862 | 2183 |
| ptbxl | validation | delineation_status | dwt | automatic | not_applicable | 1378 | 950 |
| ptbxl | validation | delineation_status | prominence | automatic | not_applicable | 1334 | 922 |
| ptbxl | test | detector_status | XQRS | automatic | complete | 26376 | 2198 |
| ptbxl | test | detector_status | GQRS | automatic | complete | 26376 | 2198 |
| ptbxl | test | delineation_status | dwt | automatic | complete | 25010 | 2198 |
| ptbxl | test | delineation_status | prominence | automatic | complete | 25058 | 2198 |
| ptbxl | test | delineation_status | dwt | automatic | not_applicable | 1366 | 967 |
| ptbxl | test | delineation_status | prominence | automatic | not_applicable | 1318 | 941 |
| ludb | benchmark | detector_status | XQRS | automatic | complete | 2400 | 200 |
| ludb | benchmark | detector_status | GQRS | automatic | complete | 2400 | 200 |
| ludb | benchmark | delineation_status | dwt | automatic | complete | 2224 | 197 |
| ludb | benchmark | delineation_status | prominence | automatic | complete | 2229 | 197 |
| ludb | benchmark | delineation_status | dwt | reference_anchor | complete | 2400 | 200 |
| ludb | benchmark | delineation_status | prominence | reference_anchor | complete | 2400 | 200 |
| ludb | benchmark | delineation_status | dwt | automatic | not_applicable | 176 | 44 |
| ludb | benchmark | delineation_status | prominence | automatic | not_applicable | 171 | 42 |

<a id="bang-chi-tiet-4"></a>
### Bảng 4 — Có bao nhiêu khoảng tính được, và còn thiếu ở đâu?

| dataset | split | measure | n_ecg | ecg_with_dwt | ecg_with_prominence | ecg_without_either |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | PR | 17418 | 17418 | 17418 | 0 |
| ptbxl | train | QRS | 17418 | 17417 | 17418 | 0 |
| ptbxl | train | QT | 17418 | 17416 | 17418 | 0 |
| ptbxl | train | P_duration | 17418 | 17418 | 17418 | 0 |
| ptbxl | train | T_duration | 17418 | 17418 | 17418 | 0 |
| ptbxl | validation | PR | 2183 | 2183 | 2183 | 0 |
| ptbxl | validation | QRS | 2183 | 2183 | 2183 | 0 |
| ptbxl | validation | QT | 2183 | 2183 | 2182 | 0 |
| ptbxl | validation | P_duration | 2183 | 2183 | 2183 | 0 |
| ptbxl | validation | T_duration | 2183 | 2183 | 2182 | 0 |
| ptbxl | test | PR | 2198 | 2198 | 2198 | 0 |
| ptbxl | test | QRS | 2198 | 2198 | 2198 | 0 |
| ptbxl | test | QT | 2198 | 2198 | 2198 | 0 |
| ptbxl | test | P_duration | 2198 | 2198 | 2198 | 0 |
| ptbxl | test | T_duration | 2198 | 2198 | 2198 | 0 |
| ludb | benchmark | PR | 200 | 197 | 197 | 3 |
| ludb | benchmark | QRS | 200 | 197 | 197 | 3 |
| ludb | benchmark | QT | 200 | 197 | 197 | 3 |
| ludb | benchmark | P_duration | 200 | 197 | 197 | 3 |
| ludb | benchmark | T_duration | 200 | 197 | 197 | 3 |

<a id="bang-chi-tiet-5"></a>
### Bảng 5 — Có bao nhiêu khoảng tính được, và còn thiếu ở đâu?

| dataset | split | method | path | measure | reason | n_rows |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | train | dwt | automatic | PR | related_landmark_conflict | 496533 |
| ptbxl | train | dwt | automatic | PR | required_landmark_missing | 434543 |
| ptbxl | train | dwt | automatic | PR | ambiguous_relevant_mapping | 4943 |
| ptbxl | train | dwt | automatic | QRS | required_landmark_missing | 568876 |
| ptbxl | train | dwt | automatic | QT | required_landmark_missing | 557457 |
| ptbxl | train | dwt | automatic | QT | related_landmark_conflict | 112605 |
| ptbxl | train | dwt | automatic | QT | ambiguous_relevant_mapping | 42126 |
| ptbxl | train | dwt | automatic | P_duration | required_landmark_missing | 90610 |
| ptbxl | train | dwt | automatic | P_duration | ambiguous_relevant_mapping | 3509 |
| ptbxl | train | dwt | automatic | T_duration | required_landmark_missing | 224245 |
| ptbxl | train | dwt | automatic | T_duration | ambiguous_relevant_mapping | 40481 |
| ptbxl | train | prominence | automatic | PR | related_landmark_conflict | 289294 |
| ptbxl | train | prominence | automatic | PR | ambiguous_relevant_mapping | 97545 |
| ptbxl | train | prominence | automatic | PR | zero_duration_unresolved | 36277 |
| ptbxl | train | prominence | automatic | QRS | ambiguous_relevant_mapping | 418087 |
| ptbxl | train | prominence | automatic | QT | ambiguous_relevant_mapping | 418087 |
| ptbxl | train | prominence | automatic | QT | required_landmark_missing | 70197 |
| ptbxl | train | prominence | automatic | P_duration | ambiguous_relevant_mapping | 24851 |
| ptbxl | train | prominence | automatic | T_duration | required_landmark_missing | 93910 |
| ptbxl | train | prominence | automatic | PR | required_landmark_missing | 1294 |
| ptbxl | train | prominence | automatic | P_duration | required_landmark_missing | 1361 |
| ptbxl | train | dwt | automatic | QRS | ambiguous_relevant_mapping | 1710 |
| ptbxl | train | prominence | automatic | PR | endpoint_order_invalid | 32 |
| ptbxl | train | prominence | automatic | QT | related_landmark_conflict | 16 |
| ptbxl | train | prominence | automatic | QRS | required_landmark_missing | 1 |

<a id="bang-chi-tiet-6"></a>
### Bảng 6 — Có bao nhiêu khoảng tính được, và còn thiếu ở đâu?

| dataset | split | method | path | measure | reason | n_rows |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | validation | dwt | automatic | PR | required_landmark_missing | 52373 |
| ptbxl | validation | dwt | automatic | PR | related_landmark_conflict | 61428 |
| ptbxl | validation | dwt | automatic | PR | ambiguous_relevant_mapping | 590 |
| ptbxl | validation | dwt | automatic | QRS | required_landmark_missing | 68313 |
| ptbxl | validation | dwt | automatic | QT | required_landmark_missing | 66953 |
| ptbxl | validation | dwt | automatic | QT | related_landmark_conflict | 13450 |
| ptbxl | validation | dwt | automatic | QT | ambiguous_relevant_mapping | 5376 |
| ptbxl | validation | dwt | automatic | P_duration | required_landmark_missing | 10538 |
| ptbxl | validation | dwt | automatic | P_duration | ambiguous_relevant_mapping | 450 |
| ptbxl | validation | dwt | automatic | T_duration | required_landmark_missing | 26470 |
| ptbxl | validation | dwt | automatic | T_duration | ambiguous_relevant_mapping | 5225 |
| ptbxl | validation | prominence | automatic | PR | related_landmark_conflict | 36542 |
| ptbxl | validation | prominence | automatic | PR | ambiguous_relevant_mapping | 12714 |
| ptbxl | validation | prominence | automatic | PR | zero_duration_unresolved | 4485 |
| ptbxl | validation | prominence | automatic | PR | required_landmark_missing | 111 |
| ptbxl | validation | prominence | automatic | QRS | ambiguous_relevant_mapping | 53541 |
| ptbxl | validation | prominence | automatic | QT | ambiguous_relevant_mapping | 53541 |
| ptbxl | validation | prominence | automatic | QT | required_landmark_missing | 8303 |
| ptbxl | validation | prominence | automatic | P_duration | ambiguous_relevant_mapping | 3092 |
| ptbxl | validation | prominence | automatic | P_duration | required_landmark_missing | 119 |
| ptbxl | validation | prominence | automatic | T_duration | required_landmark_missing | 11373 |
| ptbxl | validation | dwt | automatic | QRS | ambiguous_relevant_mapping | 155 |
| ptbxl | validation | prominence | automatic | PR | endpoint_order_invalid | 4 |
| ptbxl | validation | prominence | automatic | QT | related_landmark_conflict | 4 |

<a id="bang-chi-tiet-7"></a>
### Bảng 7 — Có bao nhiêu khoảng tính được, và còn thiếu ở đâu?

| dataset | split | method | path | measure | reason | n_rows |
| --- | --- | --- | --- | --- | --- | --- |
| ptbxl | test | dwt | automatic | PR | related_landmark_conflict | 62431 |
| ptbxl | test | dwt | automatic | PR | required_landmark_missing | 52616 |
| ptbxl | test | dwt | automatic | PR | ambiguous_relevant_mapping | 577 |
| ptbxl | test | dwt | automatic | QRS | required_landmark_missing | 69312 |
| ptbxl | test | dwt | automatic | QT | required_landmark_missing | 68083 |
| ptbxl | test | dwt | automatic | QT | related_landmark_conflict | 13468 |
| ptbxl | test | dwt | automatic | QT | ambiguous_relevant_mapping | 5126 |
| ptbxl | test | dwt | automatic | P_duration | required_landmark_missing | 11311 |
| ptbxl | test | dwt | automatic | P_duration | ambiguous_relevant_mapping | 401 |
| ptbxl | test | dwt | automatic | T_duration | required_landmark_missing | 27903 |
| ptbxl | test | dwt | automatic | T_duration | ambiguous_relevant_mapping | 4931 |
| ptbxl | test | prominence | automatic | PR | related_landmark_conflict | 37008 |
| ptbxl | test | prominence | automatic | PR | ambiguous_relevant_mapping | 11607 |
| ptbxl | test | prominence | automatic | PR | zero_duration_unresolved | 4572 |
| ptbxl | test | prominence | automatic | QRS | ambiguous_relevant_mapping | 53099 |
| ptbxl | test | prominence | automatic | QT | ambiguous_relevant_mapping | 53099 |
| ptbxl | test | prominence | automatic | QT | required_landmark_missing | 8933 |
| ptbxl | test | prominence | automatic | P_duration | ambiguous_relevant_mapping | 2922 |
| ptbxl | test | prominence | automatic | T_duration | required_landmark_missing | 12260 |
| ptbxl | test | prominence | automatic | PR | required_landmark_missing | 129 |
| ptbxl | test | prominence | automatic | P_duration | required_landmark_missing | 142 |
| ptbxl | test | dwt | automatic | QRS | ambiguous_relevant_mapping | 199 |
| ptbxl | test | prominence | automatic | PR | endpoint_order_invalid | 7 |
| ptbxl | test | prominence | automatic | QT | related_landmark_conflict | 3 |

<a id="bang-chi-tiet-8"></a>
### Bảng 8 — Có bao nhiêu khoảng tính được, và còn thiếu ở đâu?

| split | table | status | rows |
| --- | --- | --- | --- |
| test | interval_method_comparison | both_missing | 85284 |
| test | interval_method_comparison | dwt_only | 98497 |
| test | interval_method_comparison | paired | 1070305 |
| test | interval_method_comparison | prominence_only | 231794 |
| test | landmark_method_comparison | both_missing | 22806 |
| test | landmark_method_comparison | dwt_only | 70333 |
| test | landmark_method_comparison | paired | 2631798 |
| test | landmark_method_comparison | prominence_only | 246823 |
| train | interval_method_comparison | both_missing | 687856 |
| train | interval_method_comparison | dwt_only | 763096 |
| train | interval_method_comparison | paired | 8427526 |
| train | interval_method_comparison | prominence_only | 1893937 |
| train | landmark_method_comparison | both_missing | 176946 |
| train | landmark_method_comparison | dwt_only | 550875 |
| train | landmark_method_comparison | paired | 20799639 |
| train | landmark_method_comparison | prominence_only | 2017370 |
| validation | interval_method_comparison | both_missing | 85783 |
| validation | interval_method_comparison | dwt_only | 98046 |
| validation | interval_method_comparison | paired | 1065113 |
| validation | interval_method_comparison | prominence_only | 226198 |
| validation | landmark_method_comparison | both_missing | 21605 |
| validation | landmark_method_comparison | dwt_only | 69412 |
| validation | landmark_method_comparison | paired | 2618742 |
| validation | landmark_method_comparison | prominence_only | 240521 |

<a id="bang-chi-tiet-9"></a>
### Bảng 9 — LUDB: sai số PR/QRS/QT và các mốc khác

| method | path | measure | n_reference | n_paired | n_reference_missing_prediction | signed_median_ms | abs_median_ms | abs_q95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dwt | automatic | ECG_P_Offsets | 16794 | 16088 | 706 | -24 | 27 | 122 |
| dwt | automatic | ECG_P_Onsets | 16794 | 16080 | 714 | 4 | 20 | 88 |
| dwt | automatic | ECG_P_Peaks | 16795 | 16090 | 705 | 0 | 4 | 102 |
| dwt | automatic | ECG_R_Offsets | 21843 | 19242 | 2601 | -6 | 8 | 48 |
| dwt | automatic | ECG_R_Onsets | 21843 | 17886 | 3957 | -4 | 10 | 126 |
| dwt | automatic | ECG_T_Offsets | 19648 | 17288 | 2360 | -22 | 26 | 260 |
| dwt | automatic | ECG_T_Onsets | 19648 | 17124 | 2524 | 28 | 56 | 160 |
| dwt | automatic | ECG_T_Peaks | 19649 | 17291 | 2358 | -2 | 4 | 204 |
| dwt | reference_anchor | ECG_P_Offsets | 16794 | 16743 | 51 | -30 | 32 | 132 |
| dwt | reference_anchor | ECG_P_Onsets | 16794 | 16732 | 62 | 4 | 22 | 102 |
| dwt | reference_anchor | ECG_P_Peaks | 16795 | 16744 | 51 | 0 | 4 | 112 |
| dwt | reference_anchor | ECG_R_Offsets | 21843 | 20925 | 918 | -4 | 8 | 54 |
| dwt | reference_anchor | ECG_R_Onsets | 21843 | 20955 | 888 | -2 | 8 | 94 |
| dwt | reference_anchor | ECG_T_Offsets | 19648 | 18895 | 753 | -24 | 28 | 270 |
| dwt | reference_anchor | ECG_T_Onsets | 19648 | 18892 | 756 | 26 | 58 | 174 |
| dwt | reference_anchor | ECG_T_Peaks | 19649 | 18898 | 751 | -2 | 4 | 212 |
| prominence | automatic | ECG_P_Offsets | 16794 | 15874 | 920 | 4 | 14 | 142 |
| prominence | automatic | ECG_P_Onsets | 16794 | 16119 | 675 | 10 | 16 | 176 |
| prominence | automatic | ECG_P_Peaks | 16795 | 16120 | 675 | 4 | 6 | 162 |
| prominence | automatic | ECG_R_Offsets | 21843 | 17606 | 4237 | -22 | 22 | 56 |
| prominence | automatic | ECG_R_Onsets | 21843 | 19501 | 2342 | 16 | 16 | 50 |
| prominence | automatic | ECG_T_Offsets | 19648 | 17910 | 1738 | 10 | 14 | 80 |
| prominence | automatic | ECG_T_Onsets | 19648 | 17910 | 1738 | 6 | 18 | 98 |
| prominence | automatic | ECG_T_Peaks | 19649 | 17910 | 1739 | 2 | 4 | 86 |
| prominence | reference_anchor | ECG_P_Offsets | 16794 | 16691 | 103 | 2 | 12 | 126 |
| prominence | reference_anchor | ECG_P_Onsets | 16794 | 16790 | 4 | 6 | 12 | 168 |
| prominence | reference_anchor | ECG_P_Peaks | 16795 | 16791 | 4 | 4 | 6 | 146 |
| prominence | reference_anchor | ECG_R_Offsets | 21843 | 21811 | 32 | -24 | 24 | 58 |
| prominence | reference_anchor | ECG_R_Onsets | 21843 | 21832 | 11 | 10 | 12 | 38 |
| prominence | reference_anchor | ECG_T_Offsets | 19648 | 19515 | 133 | 8 | 14 | 84 |
| prominence | reference_anchor | ECG_T_Onsets | 19648 | 19515 | 133 | 4 | 18 | 98 |
| prominence | reference_anchor | ECG_T_Peaks | 19649 | 19516 | 133 | 2 | 4 | 88 |
| dwt | automatic | P_duration | 16794 | 16079 | 715 | -36 | 36 | 86 |
| dwt | automatic | T_duration | 19648 | 17119 | 2529 | -70 | 72 | 158 |
| dwt | reference_anchor | P_duration | 16794 | 16732 | 62 | -38 | 38 | 88 |
| dwt | reference_anchor | T_duration | 19648 | 18887 | 761 | -72 | 72 | 160 |
| prominence | automatic | P_duration | 16794 | 15874 | 920 | -14 | 16 | 72 |
| prominence | automatic | T_duration | 19648 | 17910 | 1738 | 2 | 20 | 70 |
| prominence | reference_anchor | P_duration | 16794 | 16691 | 103 | -10 | 16 | 72 |
| prominence | reference_anchor | T_duration | 19648 | 19515 | 133 | 2 | 20 | 70 |
