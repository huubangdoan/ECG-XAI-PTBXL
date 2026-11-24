# Chuẩn bị dữ liệu ECG cho mô hình phân loại và Explainable AI

Tài liệu này trình bày trình tự đề xuất để chuyển từ kết quả khảo sát PTB-XL sang dữ liệu có thể dùng cho mô hình. Mỗi bước giải thích câu hỏi, cách làm, lý do và kết quả cần kiểm tra. Đây là **kế hoạch**, chưa phải kết quả cleaning hay một bộ dữ liệu huấn luyện đã được tạo.

Hướng nghiên cứu đang được tìm hiểu là sử dụng ECG để xây dựng mô hình phân loại, sau đó dùng Explainable AI (XAI) để tìm hiểu những thông tin ảnh hưởng đến dự đoán. MIMIC-IV-ECG được dự định là nguồn chính; PTB-XL 500 Hz được dùng để khảo sát và thử phương pháp; LUDB được dùng riêng để kiểm chứng thuật toán tìm nhịp và phân định sóng. Phạm vi kết quả đã khảo sát được trình bày trong [tài liệu EDA](Giai_thich_toan_bo_ket_qua_EDA_ECG_VI.md).

**Chưa chốt:** nhãn cần dự đoán, waveform có phải đầu vào duy nhất hay không, và vai trò cuối cùng của từng dataset trong huấn luyện hoặc đánh giá. Do đó, các ví dụ dưới đây minh họa cách ra quyết định, không mặc định nhóm đã chọn năm class hay một bệnh cụ thể.

## Mục lục

[Mạch chuẩn bị](#mach-chuan-bi) · [1. Bài toán](#chuan-bi-1) · [2. Nguồn và split](#chuan-bi-2) · [3. Liên kết](#chuan-bi-3) · [4. Metadata](#chuan-bi-4) · [5. Chất lượng](#chuan-bi-5) · [6. Nhãn](#chuan-bi-6) · [7. PTB-XL và MIMIC](#chuan-bi-7) · [8. Waveform](#chuan-bi-8) · [9. Biến đổi](#chuan-bi-9) · [10. Tham số train](#chuan-bi-10) · [11. Nghiệm thu](#chuan-bi-11) · [Giới hạn](#chuan-bi-gioi-han)

<a id="mach-chuan-bi"></a>
## Mạch chuẩn bị dữ liệu

Cleaning là xử lý vấn đề đã có bằng chứng; integration là liên kết thông tin đúng đối tượng và đúng ý nghĩa; preprocessing là biến đổi dữ liệu để phù hợp với đầu vào mô hình. Chúng liên quan với nhau: cần biết một bản ghi thuộc người nào và dẫn đến file nào trước khi quyết định xử lý bản ghi đó.

**Bài toán → danh mục và tập dữ liệu → liên kết → đánh giá chất lượng → định nghĩa nhãn → thống nhất đầu vào → kiểm tra trước/sau → bộ dữ liệu dẫn xuất có thể truy vết.**

<a id="chuan-bi-1"></a>
## 1. Xác định dự đoán cần làm và thông tin có tại thời điểm dự đoán

Một mẫu dự đoán có thể là một ECG 10 giây hoặc một đoạn/ngữ cảnh khác. Cần viết rõ một mẫu là gì, mô hình dự đoán điều gì và kết quả sẽ dùng để hỗ trợ câu hỏi nghiên cứu nào. Nhãn có thể là một nhóm đơn, nhiều mã đồng thời hoặc một cấp trong hệ phân cấp; lựa chọn đó chưa được quyết định.

Đồng thời xác định đầu vào: chỉ 12 lead waveform hay thêm thông tin như tuổi, sex, RR hoặc khoảng P/QRS/T. Với từng biến bổ sung cần ghi nguồn, thời điểm tạo và mức sẵn có. Nếu biến chỉ xuất hiện sau khi đã có báo cáo dùng tạo nhãn, đưa biến đó vào đầu vào có thể làm mô hình thấy một phần đáp án; đây là **rò rỉ nhãn**. Các đặc trưng đo tự động từ chính waveform là một lựa chọn nghiên cứu khác, không mặc nhiên là thông tin xác nhận bởi bác sĩ.

Một bản mô tả bài toán cần trả lời tối thiểu:

| Câu hỏi | Cần quyết định |
| --- | --- |
| Đơn vị | Một ECG, một nhịp hay một bệnh nhân? |
| Đầu ra | Những nhãn nào, một hay nhiều nhãn, định nghĩa dương/âm/chưa rõ ra sao? |
| Đầu vào | Waveform nào; có dùng metadata hoặc đặc trưng được tính sẵn không? |
| Đánh giá | Tập phát triển và tập đánh giá nào; chỉ số nào và ở cấp ECG hay người? |
| XAI | Giải thích dự đoán nào, trên lead và thời gian nào; kiểm tra tính ổn định và mức liên hệ với mô hình thế nào? |

**Vì sao:** một tín hiệu hiếm, máy tạo nhịp hoặc nhịp khác thường có thể là thông tin phục vụ dự đoán. Không thể quyết định loại hoặc biến đổi chúng trước khi biết bài toán. **Kết quả cần có:** bản đặc tả được nhóm xem xét, nêu rõ điều đã chốt và điều còn mở.

<a id="chuan-bi-2"></a>
## 2. Cố định nguồn, định danh và cách chia dữ liệu

Lập danh mục một dòng cho mỗi ECG, có tên và phiên bản dataset, ID bản ghi nguồn, ID bệnh nhân trong dataset, đường dẫn waveform, tần số, split và nguồn tạo nhãn. Dùng khóa ghép gồm **dataset + ID**, vì cùng một số ID ở hai nguồn không tự chỉ cùng một người hay cùng một ECG.

Với PTB-XL, phép khảo sát đã dùng fold 1–8 cho train, 9 cho validation và 10 cho test; kiểm tra đã không thấy một bệnh nhân có mặt ở nhiều fold trong bản dữ liệu này. Đây cũng là cách chia được tác giả gợi ý. Chỉ thay cách chia khi câu hỏi đánh giá đã được định nghĩa và ghi rõ tác động lên khả năng so sánh. [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)

Với MIMIC-IV-ECG, trước tiên kiểm kê bản thực tế và xác minh khóa bệnh nhân–lần ghi; xây hoặc sử dụng cách chia phù hợp với mục tiêu trên chính nguồn đó. Không cho các ECG của một người xuất hiện ở nhiều tập nếu mục tiêu là đánh giá trên người chưa gặp. Đối chiếu cả ứng viên waveform trùng xuyên tập trong phạm vi có thể xác minh; số ID khác nhau không tự chứng minh tín hiệu khác nhau.

**Vì sao:** nếu cùng bệnh nhân hoặc cùng tín hiệu xuất hiện trong train và test, đánh giá có thể lạc quan do mô hình đã gặp thông tin rất gần. **Kết quả cần có:** manifest được phiên bản hóa, báo cáo giao nhau bệnh nhân/ECG và quyết định xử lý ứng viên trùng.

<a id="chuan-bi-3"></a>
## 3. Liên kết các bảng trong từng nguồn

Liên kết metadata, đường dẫn, nhãn và trạng thái chất lượng bằng khóa được xác nhận. Trước và sau mỗi lần ghép cần so số hàng, số ID khác nhau, hàng không ghép được và khóa xuất hiện nhiều lần. Một bảng có nhiều dòng cho mỗi ECG không được ghép thẳng rồi xem số dòng mới là số ECG.

Ví dụ, bảng waveform có một hàng cho ECG 1; bảng lead có 12 hàng cho ECG 1. Ghép chúng tạo 12 hàng, chứ không tạo 12 ECG độc lập. Bảng nhịp/mốc còn cần các trường lead, detector, phương pháp, vị trí hoặc ID nhịp và phiên bản. Nếu cần một đặc trưng cấp ECG, phải quy định cách tổng hợp và mẫu số trước khi ghép.

Trên MIMIC-IV-ECG, `subject_id` liên quan bệnh nhân và `study_id` định danh lần ghi theo tài liệu nguồn. Machine measurements và báo cáo liên kết có nguồn khác nhau; không mặc định chúng tương đương chú giải PTB-XL. Xác nhận khóa và tính sẵn có của các bảng trên bản thực tế trước khi ghép. [MIMIC-IV-ECG 1.0](https://physionet.org/content/mimic-iv-ecg/1.0/)

**Vì sao:** ghép nhầm ID hoặc làm nhân hàng có thể tạo nhãn sai và làm sai mẫu số mà chương trình vẫn chạy. **Kết quả cần có:** bảng liên kết truy được về file nguồn và bảng kiểm tra số hàng/khóa cho từng phép ghép.

<a id="chuan-bi-4"></a>
## 4. Đánh giá và xử lý metadata theo mục đích sử dụng

Giữ giá trị nguồn cùng trạng thái của nó. Nếu cần một cột dẫn xuất, lưu cột hoặc bảng mới và ghi quy tắc biến đổi. Tuổi `300` được nhận diện là giá trị ẩn danh theo quy ước PTB-XL, không dùng như tuổi chính xác. Ô thiếu khác số 0, chuỗi `unknown` và văn bản chứa chữ `nan`.

Chiều cao và cân nặng thiếu nhiều; một số giá trị rất nhỏ hoặc lớn cần đối chiếu bối cảnh. Chưa đủ căn cứ để đoán 6 cm thành một giá trị khác, hoặc xóa toàn bộ bản ghi. Nếu một trường không tham gia đầu vào hay định nghĩa nhãn, việc thiếu trường đó không tự làm ECG không dùng được. Nếu trường đó được dùng, cần thiết kế cách biểu diễn giá trị chưa biết và xem độ bao phủ theo nhóm trước khi chọn quy tắc.

**Vì sao:** xử lý đại trà có thể làm mất bản ghi hữu ích hoặc tạo số liệu không có trong nguồn. **Kết quả cần có:** bảng vấn đề, cách biểu diễn được chọn, số ECG/người bị ảnh hưởng và dấu vết tới giá trị nguồn.

<a id="chuan-bi-5"></a>
## 5. Kiểm tra chất lượng ở cấp file, ECG, lead và đoạn

Trước tiên phân biệt file không đọc được, thiếu mẫu, đơn vị hoặc lead không xác định với các đặc điểm tín hiệu chỉ mới đáng nghi. Ở PTB-XL, ECG 12722 có lead V5 hằng ở giá trị 0 trong 10 giây; đây là bằng chứng cụ thể ở **một lead**, không xác nhận toàn bộ ECG không sử dụng được.

Một detector không tìm mốc có thể do tín hiệu, hình dạng hoặc giới hạn thuật toán. Một khoảng không tính được còn có thể do thiếu mốc, thứ tự sai hoặc liên kết mơ hồ. Các tình trạng ấy không tương đương file hỏng. Phân vị train và các ngưỡng thăm dò giúp chọn ca để xem, chưa tự là ngưỡng loại.

Sau khi biết mô hình có thể nhận lead thiếu hay không, xem xét từng phương án: giữ và gắn cờ; đưa vào danh sách cần kiểm tra; hoặc không sử dụng cho một thí nghiệm xác định nếu nó không đáp ứng đầu vào tối thiểu. Không tự tái tạo lead hay xóa nhịp khác thường. Mỗi quyết định phải có bằng chứng và đánh giá số bản ghi, người, nhãn, nguồn bị ảnh hưởng.

**Vì sao:** quy tắc chất lượng quá rộng có thể loại cả trường hợp bệnh lý mà mô hình cần học. **Kết quả cần có:** bảng trạng thái và lý do ở cấp phù hợp, cùng hình hoặc số liệu truy lại được cho các trường hợp cần xem.

<a id="chuan-bi-6"></a>
## 6. Định nghĩa nhãn huấn luyện

Trong PTB-XL, `scp_codes` ghi các mã cùng likelihood; `scp_statements.csv` tổ chức mã vào diagnostic, form, rhythm và phân cấp chẩn đoán. Một ECG có thể có nhiều mã. Mã hiện diện với likelihood `0` không được đọc thành âm tính. Mã không có trong dictionary cũng không tự là một chẩn đoán âm tính được xác nhận. [Định nghĩa dữ liệu PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/)

Khi nhãn đích đã được chọn, tạo bảng quy tắc: mã nguồn nào đóng góp cho mỗi nhãn, cách xử lý nhiều mã cùng nhóm, likelihood và các trường hợp chưa rõ. Nếu một thí nghiệm cần nhãn nhị phân, phải công bố rõ cách định nghĩa âm tính theo thông tin hiện có và những trường hợp không thể gán; không che khuất giả định ấy bằng cách điền 0 hàng loạt.

Ví dụ, hai mã diagnostic cùng ánh xạ về một class được đếm một lần cho class của ECG đó; các class khác vẫn có thể đồng thời hiện diện. Quy tắc mẫu không đồng nghĩa nhóm đã chọn bài toán năm class.

**Vì sao:** EDA đang mô tả mã được ghi, trong khi huấn luyện cần định nghĩa mục tiêu có thể kiểm tra. **Kết quả cần có:** bảng ánh xạ có phiên bản, nhãn kèm nguồn gốc, số dương/âm/chưa xác định theo từng tập và các trường hợp cần xem lại.

<a id="chuan-bi-7"></a>
## 7. Đối chiếu PTB-XL với MIMIC trước khi cân nhắc tích hợp

Trước khi gộp, làm khảo sát MIMIC tương ứng: file thực tế, metadata, lead, tần số, thời lượng, báo cáo, mức thiếu và định danh. So sánh khái niệm nhãn và nguồn hình thành nhãn: PTB-XL có hệ mã SCP, còn MIMIC-IV-ECG cung cấp waveform, thông tin máy và liên kết báo cáo theo cấu trúc riêng. Khả năng có báo cáo và quyền truy cập bản báo cáo cần được kiểm tra trên dữ liệu thực tế. [MIMIC-IV-ECG](https://physionet.org/content/mimic-iv-ecg/1.0/)

Lập bảng từng nhãn hoặc thuộc tính: định nghĩa nguồn A, định nghĩa nguồn B, bằng chứng tương đương, khác biệt và trạng thái có thể/chưa thể ánh xạ. Lưu nội dung gốc; không ép hai nhãn giống nhau chỉ vì tên tương tự. Cùng 500 Hz mới giải quyết một phần tương thích kỹ thuật, không chứng minh nhãn, quần thể hoặc thiết bị tương đương.

Có thể giữ hai bộ riêng, phát triển trên một bộ rồi đánh giá trên bộ kia, hoặc kết hợp để huấn luyện nếu mục tiêu và bằng chứng phù hợp. Lựa chọn chưa được chốt. LUDB tiếp tục là nguồn kiểm chứng mốc theo vai trò đã khảo sát, không tự thêm nhãn bệnh vào tập classifier.

**Vì sao:** tích hợp sớm khi chưa rõ ý nghĩa nhãn có thể tạo một tập lớn nhưng sai mục tiêu. **Kết quả cần có:** báo cáo tương thích, bảng ánh xạ có nguồn và quyết định vai trò các bộ dữ liệu.

<a id="chuan-bi-8"></a>
## 8. Tạo biểu diễn waveform tối thiểu

Từ header của từng bản ghi, kiểm tra tên và thứ tự lead, tần số, số mẫu, đơn vị, gain/baseline và tình trạng giá trị không hợp lệ. Chọn quy ước đầu vào được ghi rõ: tên lead, đơn vị, chiều mảng và cách biểu diễn độ dài. Nếu đổi thứ tự cột thì lưu ánh xạ từ thứ tự nguồn; nếu cần chuyển đơn vị thì lưu công thức và kiểm tra kết quả.

Với ECG 1 trong PTB-XL, mảng vật lý đã đọc có dạng `(5000, 12)`, tương ứng mẫu thời gian × lead. Một mô hình cụ thể có thể yêu cầu thứ tự chiều khác; phép chuyển đó cần được mô tả, không thay đổi ý nghĩa vị trí. Đây là ví dụ đã kiểm tra, không phải giả định được áp dụng âm thầm cho mọi nguồn.

Giữ đường dẫn về nguồn, chỉ số mẫu gốc và lead gốc. Đầu vào tối thiểu có thể là tín hiệu vật lý đã hiệu chuẩn nhưng chưa lọc bổ sung; cần xác nhận yêu cầu của từng mô hình trước khi gọi là dữ liệu cuối.

**Vì sao:** nếu đảo lead hoặc áp dụng hệ số hiệu chuẩn hai lần, mô hình và XAI sẽ giải thích sai dữ liệu. **Kết quả cần có:** mô tả định dạng, kiểm tra header–mảng và ví dụ truy vết một phần tử.

<a id="chuan-bi-9"></a>
## 9. Thử từng phép preprocessing có đối chứng

Bắt đầu từ nhánh tối thiểu, sau đó thử từng phương án có lý do như lọc hoặc chuẩn hóa. So sánh tín hiệu gốc và tín hiệu biến đổi trên các ví dụ đại diện, gồm cả ca nhịp khác thường, nhiễu đáng nghi và vùng đầu/cuối. Ghi biên độ, hình dạng, sự thay đổi các vùng quan tâm, điều kiện áp dụng, tham số và các trường hợp không xử lý được.

Bộ lọc thông cao 0,5 Hz đã dùng để hỗ trợ phân định P/QRS/T là một nhánh phục vụ phân tích đó; chưa có bằng chứng trong EDA rằng đây là phép lọc tối ưu cho classifier. Chuẩn hóa từng lead hoặc từng ECG có thể làm thay đổi thông tin biên độ. Nếu đổi tần số hay cắt đoạn, cần ghi cách đổi ngược vị trí mẫu về thời gian và lead nguồn để xem bản đồ XAI.

Chọn các phương án bằng dữ liệu phát triển và tiêu chí được quy định; không điều chỉnh dựa trên kết quả test rồi coi test vẫn hoàn toàn độc lập. Mô tả ảnh hưởng lên XAI là một phần đánh giá riêng, không suy chất lượng giải thích chỉ từ độ chính xác classifier.

**Vì sao:** biến đổi có thể giảm nhiễu nhưng cũng làm biến mất hoặc thay đổi đặc điểm quan trọng. **Kết quả cần có:** so sánh trước/sau, cấu hình, phép kiểm tra và phương án được đề xuất kèm lý do.

<a id="chuan-bi-10"></a>
## 10. Tính các tham số từ train và áp dụng nhất quán

Một số phép preprocessing phải **học tham số** từ dữ liệu, chẳng hạn trung bình/độ lệch chuẩn của tập train, mô hình điền thiếu hoặc quy tắc chọn đặc trưng. Chia tập trước; ước lượng các tham số ấy trên train, sau đó giữ nguyên để biến đổi validation/test. Khi làm cross-validation, tính lại tham số trong phần train của từng lượt chia.

Tăng cường dữ liệu hoặc lấy mẫu lại để cân bằng lớp, nếu được chọn, thực hiện trong train. Không đưa bản tăng cường của test vào train. Phép biến đổi cố định trên từng bản ghi không nhất thiết học từ toàn bộ train, nhưng vẫn phải được xác định trước khi đánh giá và áp dụng theo cùng quy tắc.

Validation hỗ trợ lựa chọn trong quá trình phát triển; test dùng đánh giá cuối. Do validation/test của PTB-XL đã được mô tả trong EDA, cần công bố việc này khi báo cáo và cân nhắc nguồn đánh giá khác nếu mục tiêu đòi hỏi kiểm chứng độc lập hơn. [Các trường hợp rò rỉ dữ liệu — scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html)

**Vì sao:** tính tham số trên mọi tập có thể đưa thông tin đánh giá vào mô hình. **Kết quả cần có:** tham số được lưu, phạm vi dùng để tính và bằng chứng áp dụng đúng cho từng tập.

<a id="chuan-bi-11"></a>
## 11. Kiểm tra trước/sau và xuất dữ liệu dẫn xuất

Đối chiếu số ECG, bệnh nhân, lead, nhãn và trạng thái thiếu trước/sau từng quy tắc; so sự thay đổi theo split, nhóm nhãn, tuổi/sex, site hoặc thiết bị khi phù hợp. Đếm người và ECG riêng; giải thích vì sao mỗi trường hợp bị loại hoặc chưa đủ điều kiện cho một tác vụ. Nhóm ít mẫu cần được trình bày cùng số lượng.

Kiểm tra tính duy nhất của khóa; patient/ECG không giao sai tập; nhãn khớp quy tắc; đầu vào có đúng đơn vị, chiều và dữ liệu hữu hạn theo hợp đồng đã chọn. Kiểm tra chạy lại trên mẫu, so giá trị và hash khi thích hợp; mọi kết quả dẫn xuất có ID nguồn, cấu hình và phiên bản code. Lưu quy tắc/giá trị học từ train để tái sử dụng.

Đầu ra nên gồm manifest, bảng nhãn, bảng trạng thái chất lượng và các thành phần preprocessing được phiên bản hóa; hình thức lưu waveform hoặc đọc trực tiếp được quyết định theo dung lượng và nhu cầu thực tế. Dữ liệu nguồn không bị ghi đè. Bàn giao một ví dụ có thể đi ngược từ đầu vào mô hình tới ECG, lead và thời gian gốc.

**Vì sao:** số lượng bản ghi đầy đủ chưa bảo đảm nhãn đúng hoặc một nhóm không bị ảnh hưởng bất cân xứng. **Kết quả cần có:** báo cáo nghiệm thu có mẫu số, các trường hợp chưa giải quyết và một phiên bản dữ liệu có thể tái lập.

<a id="chuan-bi-gioi-han"></a>
## Giới hạn và những điểm cần quan tâm khi đánh giá

| Vấn đề | Bằng chứng hiện có | Giới hạn khi đưa ra quyết định |
| --- | --- | --- |
| Bài toán cuối | Đã xác định hướng classifier và XAI; nhãn và đầu vào chưa chốt | Chưa thể khẳng định một quy tắc cleaning phù hợp cho mọi bài toán. |
| ECG 12722, lead V5 | Lead hằng 0 trên bản nguồn đã kiểm tra | Quyết định giữ/loại hoặc dùng mask phụ thuộc mô hình và kiểm chứng; không có căn cứ tự dựng tín hiệu. |
| Không tìm được QRS hoặc thiếu P/QRS/T | Có các lead/nhịp không đủ điều kiện hoặc hai phương pháp bất đồng | Không đồng nghĩa waveform hỏng hay ECG không dùng được cho classifier chỉ dùng waveform. |
| Chiều cao/cân nặng thiếu hoặc rất nhỏ | EDA ghi nhận tỷ lệ thiếu lớn và một số số đo cần xem | Không đoán số thay thế. Mức ảnh hưởng phụ thuộc việc trường có thực sự được dùng hay không. |
| Phân vị chất lượng | Tham chiếu được tính từ train theo lead và điều kiện đo | Là công cụ ưu tiên xem, chưa phải ngưỡng lâm sàng hay tiêu chuẩn loại. |
| Validation/test đã được mô tả | Đã khảo sát metadata và các ca waveform theo yêu cầu | Cần công bố phạm vi đã xem; không dùng test để chọn quy tắc rồi gọi phép đánh giá đó độc lập hoàn toàn. |
| So sánh PTB-XL–MIMIC | Cả hai có bản 500 Hz; nguồn và cấu trúc nhãn khác nhau | Cần khảo sát MIMIC và chứng minh tương thích từng nhãn trước khi gộp hoặc đánh giá chéo. |
| LUDB | Có chú giải chuyên gia để kiểm chứng detector/mốc | Sai số trên LUDB không tự xác nhận độ chính xác trên từng ECG PTB-XL hoặc MIMIC. |
| XAI | Dự kiến giải thích đầu ra classifier | Một vùng được tô nổi bật chỉ biểu thị kết quả của phương pháp giải thích trong điều kiện đó, chưa tự xác nhận nguyên nhân hay chẩn đoán. |

Một kết luận phù hợp ở giai đoạn này là **dữ liệu đã có bằng chứng để thiết kế các quy tắc**, nhưng chưa có cơ sở công bố một bộ cleaning/preprocessing cuối cho toàn bộ dự án. Nhóm cần thống nhất bài toán, kiểm tra MIMIC và đối chiếu tác động từng lựa chọn trước khi biến đề xuất thành quy trình xử lý chính thức.
