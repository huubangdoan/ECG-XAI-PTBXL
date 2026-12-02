# Bộ phân loại điện tâm đồ 12 chuyển đạo dựa vào đâu? Bản đồ attribution tính theo bệnh nhân và kiểm định độ trung thực của Integrated Gradients trên PTB-XL

Bản tiếng Anh: [PAPER.md](PAPER.md).

**Bản thảo nghiên cứu, phiên bản ngày 2026-12-02.** Dự án *Dự đoán suy tim từ ECG bằng mô hình có thể giải thích và tạo báo cáo dựa trên bằng chứng*. Mã nguồn thuộc nhánh `develop`, các commit `39b96a809` (bước 00-09), `48d122dca` (bước 10), `6793ad9d6` (bước 11), `d9e44162f` (bước 12) và `775de529d` (bước 13). Lần chạy `ptbxl_raw_v1` dùng bản lưu trọng số (checkpoint) có mã SHA256 `b7489d1b…1f86`.

> **Tình trạng kết quả.** Mục 4.2-4.9 trình bày kết quả thực chạy các bước 05-12 trên toàn bộ PTB-XL. Mọi số liệu trong bài đều là kết quả đã thu được.

---

## Tóm tắt

**Bối cảnh.** Khi báo cáo điện tâm đồ (ECG) viện dẫn dạng sóng, lời giải thích phải phản ánh đúng quyết định phân loại. Integrated Gradients (IG, gradient tích phân) có thể bám theo biên độ.

**Phương pháp.** Chúng tôi huấn luyện mạng phần dư một chiều ResNet1D với 3,85 triệu tham số trên PTB-XL 1.0.3 (100 Hz, 12 chuyển đạo, năm nhóm chẩn đoán). Chúng tôi tính IG với baseline 0 và 50 bước cho mọi lớp trên 2.146 ECG validation. Bản đồ tổng hợp attribution dương (mức đóng góp dương) theo chuyển đạo và cửa sổ, với trọng số bằng nhau cho mỗi bệnh nhân. Chúng tôi che cục bộ và che mọi nhịp, so sánh IG gốc với đặt lại tham số tích lũy và biên độ đơn thuần, rồi thử nhiễu và mất chuyển đạo trên tập test.

**Kết quả.** Trên tập test, macro AUROC đạt 0,925 (ước lượng điểm của các mô hình học sâu đối chuẩn 0,921-0,930), macro AUPRC đạt 0,820 và macro F1 đạt 0,741. Trong 2.267 cặp dương thật, QRS nhận 37-58% IG dương dù chỉ chiếm 13-15% thời gian. Hệ số làm giàu đạt 2,7-4,0 ở mọi lớp. Chỉ NORM có hệ số làm giàu T trên 1. Tỷ phần ST của STTC, CD và HYP gấp 2,1-2,3 lần NORM. HYP tập trung ở V5, V1 và V6, các chuyển đạo trong tiêu chuẩn Sokolow-Lyon. Che cửa sổ có attribution cao nhất làm xác suất giảm gấp 2,3 lần đối chứng (0,028 so với 0,012, Wilcoxon một phía p = 6,6 × 10⁻⁶ trên 98 bệnh nhân). Khi che trên mọi nhịp, chỉ QRS vượt đối chứng ở mọi lớp với cả hai cách điền. Ngoài QRS, chỉ T vượt đối chứng và chỉ ở NORM. Với STTC, che ST hoặc T làm logit (điểm trước sigmoid) giảm ít hơn đối chứng. Ở bước 12, sau khi đặt lại toàn bộ tham số, trung vị Spearman ρ của IG có dấu gần 0 ở mọi lớp. Hệ số làm giàu QRS đạt 2,99-3,22 với mạng ngẫu nhiên, 2,46-2,83 với biên độ và 2,69-3,99 với trọng số đã huấn luyện. Với mọi loại nhiễu cộng, macro AUROC thay đổi tối đa 0,004 xuống đến 12 dB (−0,056 với nhiễu tĩnh 0 dB và −0,123 khi mất 6 chuyển đạo), còn ở nhiễu tĩnh 12 dB, trung vị tương quan IG là 0,48–0,56 theo mẫu và 0,95–0,97 theo ô chuyển đạo × cửa sổ (40 cặp dương thật mỗi lớp).

**Kết luận.** IG trung thực ở mức yếu, cục bộ. Phép che xác nhận vai trò của QRS ở mọi lớp và của T ở NORM. QRS vẫn làm giàu gần 3 lần với mạng ngẫu nhiên. Với trọng số đã huấn luyện, hệ số làm giàu T của NORM và tỷ số làm giàu ST của STTC, CD và HYP so với NORM cao hơn cả hai đối chứng. Báo cáo ECG chỉ nên viện dẫn bằng chứng đã qua đối chiếu và kiểm định độ trung thực.

**Từ khóa:** điện tâm đồ, AI có thể giải thích, Integrated Gradients, độ trung thực của attribution, PTB-XL, ResNet, suy tim, tạo báo cáo.

---

## 1. Giới thiệu

### 1.1 Cơ sở lâm sàng

Hàng chục triệu người trên thế giới mắc suy tim (HF). Quá trình chẩn đoán bắt đầu bằng những thăm dò đơn giản, trong đó có ECG 12 chuyển đạo. Hướng dẫn ESC năm 2021 khuyến cáo đo ECG cho mọi bệnh nhân nghi suy tim, vì khả năng suy tim thấp khi ECG hoàn toàn bình thường [1]. Trí tuệ nhân tạo đã mở rộng đáng kể ứng dụng của ECG (AI-ECG). Một mạng tích chập phát hiện được rối loạn chức năng tâm thu thất trái chỉ từ ECG [2]. Năm 2025, một mô hình học từ hơn một triệu cặp ECG và siêu âm tim đã phát hiện được bệnh tim cấu trúc. Mô hình vượt các bác sĩ tim mạch trong thử nghiệm đọc có đối chứng và đã được đánh giá tiến cứu [3]. Trước đó, mạng học sâu đã đạt trình độ bác sĩ tim mạch trong phát hiện loạn nhịp [4] và chẩn đoán tự động từ ECG 12 chuyển đạo [5].

PTB-XL [6] là bộ dữ liệu chuẩn công khai để đánh giá phân loại đa nhãn ECG 12 chuyển đạo. Bộ dữ liệu mô tả hệ thống phân cấp nhãn, đề xuất các phần dữ liệu (fold) chia theo bệnh nhân và có kết quả đánh giá chuẩn (benchmark) đã công bố [7]. Từ năm 2024, lĩnh vực này chuyển dần sang các *mô hình nền tảng* được huấn luyện trước trên hàng triệu ECG. Ví dụ có ECGFounder (10,7 triệu ECG, NEJM AI 2025) [8], ECG-FM (JAMIA Open 2025) [9] và HuBERT-ECG (9,1 triệu ECG) [10]. Một benchmark tại ICLR 2026 đánh giá tám mô hình nền tảng trên 26 tác vụ. Chỉ ba mô hình nhất quán vượt các mô hình đối chứng mạnh học có giám sát. Một mô hình không gian trạng thái nhỏ với 3,8 triệu tham số cũng cho kết quả cạnh tranh [11]. Một nghiên cứu năm 2026 cho thấy các mô hình nền tảng dành cho 12 chuyển đạo đã công bố giảm 12-35 điểm AUROC khi chỉ có một hoặc hai chuyển đạo [12]. Chỉ biết quy mô mạng chưa đủ để biết mạng dựa vào đâu.

### 1.2 Vì sao cần kiểm chứng lời giải thích?

Hai diễn biến khiến việc kiểm chứng trở nên cấp thiết. Thứ nhất, Đạo luật AI của EU (Quy định 2024/1689) xếp phần lớn AI y tế vào nhóm rủi ro cao và yêu cầu tính minh bạch cùng sự giám sát của con người [13]. Thứ hai, các mô hình ngôn ngữ đa phương thức MEIT [14], ECG-Chat [15], PULSE [16] và GEM [17] đã tạo được báo cáo diễn giải ECG bằng văn bản tự do. GEM (NeurIPS 2025) gắn từng nhận định với đặc trưng của từng nhịp tim. Nhận định "ST chênh xuống ở V5-V6 ủng hộ dự đoán" chỉ đáng tin khi vùng đó thực sự ảnh hưởng đến quyết định của mô hình. Nếu chưa kiểm tra được điều này, nhận định dù hợp lý vẫn thiếu bằng chứng.

Bằng chứng thường đến từ các phương pháp quy đóng góp sau dự đoán, như Integrated Gradients [18]. Độ tin cậy của các phương pháp này còn là câu hỏi mở. Bản đồ vùng nổi bật có thể vẫn giữ nguyên sau khi ngẫu nhiên hóa trọng số [19], phụ thuộc mạnh vào baseline [20], hoặc thay đổi khi dịch đầu vào dù mô hình vẫn như cũ [21]. Riêng với ECG, một nghiên cứu năm 2026 so sánh 12 phương pháp trên 873.710 ECG biểu diễn bằng nhịp trung vị. Các phương pháp ít đồng thuận và cho kết quả thiếu ổn định giữa các biến thể mô hình [22]. Một nghiên cứu khác năm 2026 khảo sát 13 phương pháp dùng gradient trên PTB-XL. Các phương pháp chuyển từ thị giác máy tính sang thường bám theo biên độ hơn là ý nghĩa lâm sàng. Có 9 trong 13 phương pháp cho kết quả kém hơn mức ngẫu nhiên ở ít nhất một bệnh cảnh [23]. Người đọc thường đánh giá lời giải thích theo vẻ hợp lý, nhưng vẻ hợp lý chưa chứng minh được độ trung thực [24, 25].

### 1.3 Mục tiêu và đóng góp

Chúng tôi kiểm định IG cho một bộ phân loại 12 chuyển đạo thông dụng trên *toàn bộ tập validation*, thay vì chỉ xem từng bản đồ nhiệt (heatmap). Ba câu hỏi lấy từ đề cương dự án gồm

- **RQ1 (phân loại).** ResNet1D phân loại ECG 12 chuyển đạo vào năm nhóm chẩn đoán chính (superclass) của PTB-XL tốt đến đâu?
- **RQ2 (giải thích).** Khi tính trên mọi bệnh nhân, thay vì một số ví dụ được chọn, chuyển đạo và pha nào của chu kỳ tim nhận attribution IG dương cho từng lớp?
- **RQ3 (kiểm chứng).** Các vùng có attribution IG cao có ảnh hưởng đến đầu ra nhiều hơn vùng đối chứng không? Cách phân bố attribution có phụ thuộc vào trọng số đã huấn luyện không?

**Đóng góp của nghiên cứu**

1. **Quy trình xử lý (pipeline) có thể chạy lại và kiểm tra nguồn gốc** (bước 00-12). Mỗi bước kiểm tra mã băm của đầu vào, gồm checkpoint, ngưỡng, dự đoán, mảng đã xử lý và chỉ mục attribution. Dấu hoàn thành được ghi sau cùng để phát hiện việc trộn kết quả từ các lần chạy khác nhau (Mục 3.8).
2. **Bản đồ attribution tính theo bệnh nhân** bao phủ cả 2.146 ECG validation (10.730 bản đồ attribution). Bản đồ chia IG dương theo chuyển đạo và các cửa sổ cố định quanh đỉnh R. Chúng tôi tính *hệ số làm giàu* bằng tỷ phần attribution chia cho tỷ phần thời gian, ước lượng khoảng tin cậy bằng lấy mẫu lại (bootstrap) theo bệnh nhân và lấy trung bình các nhịp quanh đỉnh R (Mục 3.6 và 4.6).
3. **Kiểm định độ trung thực.** Che cục bộ cho thấy IG trung thực ở mức yếu (Mục 4.7, Bảng 13). Một phép thử độc lập với gradient che từng cửa sổ trên mọi nhịp bằng hai cách điền. Đối chứng là cùng mặt nạ dịch vòng, khớp về thời lượng (Mục 3.7 và 4.8).
4. **Sự phụ thuộc vào biên độ và ngẫu nhiên hóa tham số.** Từ công thức IG, chúng tôi chỉ ra vì sao baseline 0 ưu tiên mẫu có biên độ cao. Điều này có thể làm tăng tỷ phần QRS ở mọi lớp (Mục 3.5). Chúng tôi theo dõi thứ hạng mẫu, thứ hạng ô chuyển đạo × cửa sổ và hệ số làm giàu khi lần lượt ngẫu nhiên hóa các phần của mạng. Mốc so sánh là kết quả dùng riêng biên độ (Mục 3.7 và 4.9).
5. **Đọc bản đồ bằng cách đối chiếu các lớp.** Đặc điểm riêng của lớp thể hiện qua khác biệt giữa các lớp, còn tỷ phần tuyệt đối của cửa sổ chưa đủ. Khác biệt phù hợp với tiêu chuẩn ECG đã biết ở HYP và CD, phù hợp một phần ở MI và ít phù hợp ở STTC (Mục 4.11).

PTB-XL không có nhãn suy tim hay phân suất tống máu, nên bài này không dự đoán suy tim. Nhồi máu cơ tim (MI) và phì đại thất trái là hai trong số những bệnh lý nền thường gặp nhất của suy tim [1]. Các công cụ giải thích và kiểm chứng ở đây là cơ sở cho các bước nghiên cứu suy tim và tạo báo cáo trong Mục 6.

---

## 2. Nghiên cứu liên quan

### 2.1 Học sâu để phân loại ECG 12 chuyển đạo

Mạng tích chập học trực tiếp từ dạng sóng ECG thô đã trở thành phương pháp chuẩn [4, 5]. Strodthoff và cộng sự [7] đánh giá các mô hình tích chập, mạng nơ-ron hồi tiếp và wavelet trên các fold được PTB-XL khuyến nghị. Với bài toán năm superclass ở 100 Hz, các macro AUROC cao nhất trên tập test là 0,930 (`resnet1d_wang`), 0,928 (`xresnet1d101`) và 0,927 (LSTM). Huấn luyện trước bằng học tự giám sát trên ECG giúp cải thiện kết quả ở các tác vụ sau đó [26]. Chúng tôi dùng ResNet chuẩn [27], điều chỉnh cho tín hiệu một chiều. Mục tiêu chính là kiểm định lời giải thích nên chúng tôi không tối ưu để đạt kỷ lục phân loại.

### 2.2 Mô hình nền tảng cho ECG (2024-2026)

ECGFounder [8] huấn luyện một mạng tích chập kiểu RegNet có giám sát trên khoảng 10,7 triệu ECG với 150 nhãn từ cơ sở dữ liệu Harvard-Emory. ECG-FM [9] kết hợp tái tạo phần tín hiệu bị che với học tương phản. Mô hình học trên khoảng 1,5 triệu ECG và đạt AUROC 0,929 khi phát hiện phân suất tống máu thất trái (LVEF) ≤ 40%. HuBERT-ECG [10] điều chỉnh mô hình tiếng nói HuBERT cho 9,1 triệu ECG từ bốn quốc gia. Các đánh giá độc lập cho kết quả dè dặt hơn. Al-Masud và cộng sự [11] thấy rằng chỉ ba trong tám mô hình nền tảng nhất quán vượt đối chứng có giám sát khi diễn giải ECG người lớn. Khoảng cách về hiệu năng còn lớn ở các tác vụ đánh giá cấu trúc tim, kết cục và đặc điểm bệnh nhân. Với dữ liệu tại điểm chăm sóc, Coppola và cộng sự [12] ghi nhận AUROC 0,41-0,81 cho các mô hình đã công bố khi chuyển tác vụ mà không huấn luyện thêm (zero-shot). Filice và cộng sự [28] đề xuất đánh giá cả các biểu diễn mô hình học được bên cạnh độ chính xác. Những kết quả này cho thấy cần kiểm tra mô hình thực sự dùng đặc trưng nào, ở bất kỳ quy mô nào.

### 2.3 Phương pháp attribution và cách đánh giá

Các phương pháp dùng gradient gồm bản đồ vùng nổi bật [29], Grad-CAM [30], lan truyền độ liên quan theo lớp (LRP) [31] và Integrated Gradients [18]. IG có tính đầy đủ (tổng attribution bằng chênh lệch đầu ra giữa tín hiệu và baseline) và bất biến với cách triển khai [18]. Kết quả phụ thuộc vào baseline [20]. Các phép gây nhiễu như che tín hiệu [32] đo trực tiếp thay đổi đầu ra, nhưng phải tính đến việc chúng tạo ra đầu vào ngoài phân phối. Các cách đánh giá gồm ngẫu nhiên hóa tham số [19], loại bỏ đặc trưng rồi huấn luyện lại [33] và kiểm tra độ bền [21]. Doshi-Velez và Kim [25] phân biệt đánh giá dựa trên ứng dụng, con người và chức năng. Ghassemi và cộng sự [24] cảnh báo rằng trong y tế, người đọc thường coi lời giải thích là căn cứ để biện minh cho quyết định.

### 2.4 AI có thể giải thích cho ECG

Suh và cộng sự [34] đề xuất các chỉ số riêng cho ECG để đánh giá khả năng định vị và mức suy giảm đầu ra ở mười một phương pháp attribution. Wagner và cộng sự [35] kết hợp attribution cục bộ với phân tích toàn cục dựa trên khái niệm trên PTB-XL và các bộ dữ liệu kế tiếp. Họ đề xuất kiểm tra tính hợp lý của lời giải thích ECG và dùng thống kê toàn bộ dữ liệu để đối chiếu với quy tắc quyết định của bác sĩ tim mạch. Arends và cộng sự [22] (EHJ Digital Health, 2026) thấy 12 phương pháp ít đồng thuận, độ tin cậy hạn chế và khuyến nghị kiểm tra riêng cho từng tác vụ. Gumpfer và cộng sự [23] (2026) đánh giá 13 phương pháp dùng gradient theo các vùng tham chiếu rút từ hướng dẫn lâm sàng trên PTB-XL. Attribution phụ thuộc vào biên độ, với tương quan Spearman trung bình với biên độ lên tới 0,69. Đối với thiếu máu cục bộ, mức liên quan của đoạn ST dao động từ 4,6% đến 63,8% tùy phương pháp. Getnet và cộng sự [36] đề xuất baseline bất biến với phép dịch và tổng hợp mức liên quan theo pha tim.

Bản đồ của chúng tôi gần nhất với các phân tích trên toàn bộ dữ liệu của [35] và [23], với ba khác biệt. (i) Mỗi bệnh nhân có trọng số như nhau để người có nhiều ECG hoặc nhiều nhịp không chi phối kết quả. (ii) Chúng tôi chuẩn hóa theo thời lượng cửa sổ bằng hệ số làm giàu. Nhờ đó có thể phân biệt vùng mô hình tập trung với vùng có tỷ phần lớn chỉ vì kéo dài. (iii) Pipeline kiểm tra nguồn gốc dữ liệu và kiểm chứng chính những cửa sổ này bằng cách che trên mọi nhịp.

### 2.5 Mô hình ECG-ngôn ngữ và báo cáo dựa trên bằng chứng

MEIT [14] dùng các cặp ECG và báo cáo để tinh chỉnh mô hình ngôn ngữ theo chỉ dẫn tạo báo cáo. ECG-Chat [15] căn chỉnh bộ mã hóa ECG với mô hình ngôn ngữ lớn để chẩn đoán và viết báo cáo có cấu trúc. PULSE [16] xử lý *ảnh* ECG và giới thiệu benchmark ECGBench. GEM [17] kết hợp tín hiệu thô, hình vẽ ECG và văn bản, rồi huấn luyện bằng các chỉ dẫn gắn với từng nhịp tim. Các hệ thống này liên kết văn bản với *đặc trưng* tín hiệu. Chúng chưa kiểm tra quyết định của bộ phân loại có phụ thuộc vào đặc trưng được viện dẫn hay không. Theo chúng tôi, bằng chứng đưa vào báo cáo cần qua kiểm định độ trung thực như trong bài này.

### 2.6 AI-ECG trong suy tim

AI-ECG phát hiện được phân suất tống máu giảm [2]. Khi học từ tập lớn các cặp ECG và siêu âm tim, mô hình còn phát hiện được nhiều bệnh tim cấu trúc [3]. ECG-FM [9] cũng báo cáo kết quả dự đoán LVEF. Đề cương dự án mở rộng từ các superclass của PTB-XL sang các đích liên quan đến suy tim (Mục 6).

---

## 3. Phương pháp

Các bước 00–04 chuẩn bị metadata, kiểm tra dạng sóng và xác minh các mảng dữ liệu theo tập. Các bước 05–06 huấn luyện và đánh giá bộ phân loại. Các bước 07–09 tính attribution, kiểm định lời giải thích bằng phép che cục bộ và phân tích lỗi dự đoán. Các bước 10–13 lập bản đồ attribution, kiểm định độ trung thực và đánh giá độ bền với nhiễu. Trình xem Streamlit hiển thị từng ECG cùng bằng chứng theo lớp.

![Hình 1](figures/paper/pipeline.png)

*Hình 1. Quy trình từ toàn bộ 21.799 ECG nguồn đến trình xem. Mũi tên liền chỉ một số quan hệ phụ thuộc giữa các tệp. Mũi tên nét đứt chỉ thứ tự chạy.*

### 3.1 Dữ liệu

#### 3.1.1 Nguồn dữ liệu và các biến

Chúng tôi dùng PTB-XL 1.0.3 [6] ở 100 Hz. Mỗi bản ghi là một ECG 10 giây, gồm 12 chuyển đạo (I, II, III, aVR, aVL, aVF, V1-V6), lưu dưới dạng mảng 12 × 1.000.

PhysioNet cung cấp hai phiên bản 100 Hz và 500 Hz của cùng bản ghi. Bộ dữ liệu gồm 21.799 ECG của 18.869 bệnh nhân. Mỗi dòng trong `ptbxl_database.csv` liên kết bản ghi với bệnh nhân, thông tin nhân khẩu học, chiều cao và cân nặng, mã chú giải, ghi chú khi thu tín hiệu, fold và đường dẫn đến dạng sóng. Danh mục `scp_statements.csv` cho biết ý nghĩa và nhóm chẩn đoán của từng mã.

Nhiều bản ghi thiếu chiều cao và cân nặng. Mã tuổi 300 bảo mật tuổi thật của người trên 89 tuổi. Các trường chất lượng chứa ghi chú dạng văn bản tự do. Ô trống nghĩa là người chú giải không ghi nhận vấn đề nào. Mã chẩn đoán phản ánh chú giải trong báo cáo nguồn và chưa đủ để xác nhận chẩn đoán. Phụ lục G giải thích các trường dùng trong nghiên cứu.

#### 3.1.2 Quyết định gán nhãn và làm sạch dữ liệu

Năm superclass chẩn đoán là NORM (bình thường), MI (nhồi máu cơ tim), STTC (biến đổi ST-T), CD (rối loạn dẫn truyền) và HYP (phì đại). Nhãn được lấy từ `scp_codes` và `scp_statements.csv`. Một bản ghi có thể mang nhiều nhãn (Bảng 1 liệt kê số ECG dương theo superclass và tập dữ liệu). Theo quyết định D1, một superclass được tính là dương kể cả khi độ tin cậy của mã SCP bằng 0. Chúng tôi loại 411 bản ghi không có superclass chẩn đoán theo quyết định D2.

**Bảng 1.** Số ECG dương theo superclass chẩn đoán và tập dữ liệu.

| Superclass | Ca dương trên mọi tập | Ca dương validation | Ca dương test |
| --- | --- | --- | --- |
| NORM | 9.514 | 955 | 963 |
| MI | 5.469 | 540 | 550 |
| STTC | 5.235 | 528 | 521 |
| CD | 4.898 | 495 | 496 |
| HYP | 2.649 | 268 | 262 |

**Bảng 2.** Quy tắc gán nhãn, giữ lại ECG và chuẩn bị đầu vào cho mô hình.

| Quyết định | Quy tắc | Ảnh hưởng |
| --- | --- | --- |
| D1 | Khi có mã chẩn đoán, superclass tương ứng nhận nhãn dương ngay cả khi độ tin cậy bằng 0, nghĩa là báo cáo không cung cấp ước lượng độ tin cậy. Để đối chiếu với phân tích trước, D1 còn đếm số ca dương ở ngưỡng độ tin cậy ≥ 30. | Bảng 1 ghi số ca dương. Chưa thống kê số ECG có nhãn thay đổi theo quy tắc này. |
| D2 | Giữ mọi mã bản ghi nguồn trong metadata để có thể truy vết. Đánh dấu bản ghi thiếu superclass chẩn đoán bằng `included=False` và `exclusion_reason=no_superclass`. | Loại 411 ECG khỏi dữ liệu dùng cho mô hình. |
| D3 | Dùng tín hiệu mV chưa lọc để có thể so sánh với benchmark và giữ lại nhiễu khi thu tín hiệu. Để đối chiếu, áp dụng bộ lọc thông dải Butterworth bậc 3, dải tần 0,5–40 Hz, không lệch pha trên một bản sao riêng. | Chưa thống kê. |
| D4 | Loại dạng sóng không đọc được, sai quy cách header hoặc chứa giá trị không hữu hạn. Gắn cờ chuyển đạo phẳng, biên độ cực đoan, đoạn bằng, tín hiệu bị cắt ngọn và phương sai cao để giữ dạng sóng bất thường cho nghiên cứu. | Không loại ECG nào chỉ vì các cờ này. |
| D5 | Với từng phiên bản tín hiệu, tính các tham số z-score riêng cho từng chuyển đạo trên tập huấn luyện. Áp dụng các tham số này cho mọi tập để tránh rò rỉ dữ liệu. | Chưa thống kê. |

#### 3.1.3 Chia tập và kiểm soát rò rỉ dữ liệu

Trước khi loại bản ghi, tập huấn luyện gồm 17.418 ECG của 15.023 bệnh nhân, tập validation gồm 2.183 ECG của 1.942 bệnh nhân và tập test gồm 2.198 ECG của 1.904 bệnh nhân.

Dữ liệu được chia theo bệnh nhân như PTB-XL khuyến nghị. Fold 1-8 dùng để huấn luyện (17.084 ECG), fold 9 để validation (2.146) và fold 10 để test (2.158). Mỗi bệnh nhân chỉ có mặt trong một tập.

Chúng tôi dùng trung bình và độ lệch chuẩn của từng chuyển đạo trên tập huấn luyện để chuẩn hóa ECG trên tập validation và tập test.

![Hình 2](figures/paper/data_flow.png)

*Hình 2. Các fold theo bệnh nhân của toàn bộ 21.799 ECG. Sau khi loại các bản ghi thiếu superclass chẩn đoán, còn 21.388 ECG trong các tập huấn luyện, validation và test.*

### 3.2 Tiền xử lý và mô hình

Đầu vào là tín hiệu chưa lọc, đơn vị mV. Chúng tôi chuẩn hóa z-score riêng từng chuyển đạo bằng trung bình và độ lệch chuẩn của tập huấn luyện. Sau chuẩn hóa, giá trị 0 tương ứng với trung bình của chuyển đạo đó trên tập huấn luyện.

ResNet1D [27] có khối đầu vào (stem) gồm tích chập với kích thước nhân 7 và bước trượt 2, chuẩn hóa theo lô, hàm kích hoạt tuyến tính chỉnh lưu (ReLU) và phép lấy cực đại theo vùng. Tiếp theo là bốn tầng phần dư, mỗi tầng hai khối cơ bản, lần lượt có 64, 128, 256 và 512 kênh. Mỗi tầng mới giảm một nửa chiều thời gian. Phần cuối gồm phép lấy trung bình toàn cục, dropout (tắt ngẫu nhiên) với tỷ lệ 0,2 và lớp tuyến tính cho năm logit. Mạng có 3.851.397 tham số.

![Hình 3](figures/paper/resnet1d.png)

*Hình 3. ResNet1D dùng cho 21.388 ECG được đưa vào nghiên cứu. Sơ đồ cho thấy một dạng sóng đã chuẩn hóa đi qua các tầng phần dư, phép lấy trung bình theo thời gian và lớp tuyến tính để tạo logit cho từng superclass.*

### 3.3 Huấn luyện, chọn ngưỡng và đánh giá

Chúng tôi dùng AdamW để tối thiểu hóa hàm mất mát `BCEWithLogitsLoss`, với tốc độ học 10⁻³, hệ số suy giảm trọng số 10⁻⁴, kích thước lô 64 và tối đa 50 lượt học toàn bộ tập huấn luyện (epoch). Tốc độ học giảm một nửa khi macro AUROC trên validation chững lại 3 epoch. Huấn luyện dừng sau 10 epoch không cải thiện. Checkpoint được chọn ở epoch có macro AUROC validation cao nhất. Lần chạy dùng hạt giống ngẫu nhiên (seed) 42 trên RTX 3090.

Với mỗi lớp, chúng tôi chọn ngưỡng trong tập {0,05, 0,10, …, 0,95} sao cho F1 trên validation cao nhất. Nếu hòa, ưu tiên ngưỡng gần 0,5 nhất, sau đó ưu tiên ngưỡng thấp hơn. Chúng tôi báo cáo AUROC (diện tích dưới đường cong ROC), AUPRC (diện tích dưới đường cong precision-recall), F1 (trung bình điều hòa của precision và recall), precision (tỷ lệ dương thật trong các dự đoán dương), recall (tỷ lệ phát hiện ca dương) và Hamming loss (tỷ lệ nhãn dự đoán sai). Tập test chỉ được dùng một lần.

### 3.4 Integrated Gradients

Xét lớp c có logit $f_c$, đầu vào $x \in \mathbb{R}^{12 \times T}$ và baseline $x'$. IG [18] tính đóng góp của chuyển đạo $\ell$ tại mẫu $t$ theo công thức

$$
A_{\ell,t} \;=\; (x_{\ell,t} - x'_{\ell,t}) \int_0^1 \frac{\partial f_c\big(x' + \alpha (x - x')\big)}{\partial x_{\ell,t}} \, d\alpha ,
\qquad \sum_{\ell,t} A_{\ell,t} = f_c(x) - f_c(x') .
$$

Chúng tôi dùng Captum [37] để tính IG cho logit trước sigmoid với baseline 0 (trung bình huấn luyện của từng chuyển đạo) và 50 bước Gauss-Legendre. Phép tính bao phủ mọi ECG validation và mọi lớp, cho 2.146 × 5 = 10.730 bản đồ, mỗi bản đồ có kích thước 12 × 1.000.

### 3.5 Vì sao IG với baseline 0 ưu tiên biên độ cao?

Khi $x' = 0$, công thức trở thành

$$
A_{\ell,t} = x_{\ell,t} \cdot \bar g_{\ell,t}, \qquad \bar g_{\ell,t} = \int_0^1 \partial_{\ell,t} f_c(\alpha x)\, d\alpha .
$$

Attribution bằng giá trị đầu vào nhân với gradient trung bình dọc đường tích phân. Trong không gian z-score, $x_{\ell,t}$ là độ lệch so với trung bình của chuyển đạo. Các độ lệch lớn nhất nằm ở phức bộ QRS. Trừ khi $\bar g$ ở các mẫu QRS nhỏ hơn một cách có hệ thống, khối lượng attribution sẽ bám theo biên độ. Ở các vùng biên độ thấp như đoạn PR và ST, những lệch nhỏ so với đường đẳng điện mới mang ý nghĩa lâm sàng. Khi các gradient trung bình dọc đường tích phân có độ lớn tương đương nhau, độ lệch đầu vào càng nhỏ thì độ lớn của attribution càng nhỏ. Vì vậy, các vùng này thường nhận ít attribution. Đây là đặc tính dự kiến của phương pháp chứ không phải lỗi triển khai, phù hợp với kết quả về ảnh hưởng của biên độ trong [23]. Vì vậy, chúng tôi thận trọng khi diễn giải tỷ phần tuyệt đối và đối chiếu kết quả giữa các lớp (Mục 4.11).

### 3.6 Bản đồ attribution (bước 10)

**Các nhóm phân tích.** Một cặp (ECG, lớp) thuộc *nhóm được dự đoán dương* khi xác suất của lớp đạt ngưỡng đã chọn trên validation. Nếu đồng thời nhãn bằng 1, cặp đó thuộc *nhóm dương thật* (Bảng F1). Cả hai hình của bản đồ (Hình 10 và 11) dùng nhóm dương thật.

**Đỉnh R và cửa sổ.** Chúng tôi phát hiện đỉnh R trên đường bao $e_t = \sum_\ell |x_{\ell,t} - \operatorname{median}(x_\ell)|$ bằng `scipy.signal.find_peaks`. Khoảng cách tối thiểu giữa hai đỉnh là 0,3 giây, với độ nổi $0{,}35\,(P_{99}(e) - \operatorname{median}(e))$. Quanh mỗi đỉnh, các cửa sổ cố định, tính bằng ms, gồm P [−250, −120), PR [−120, −50), QRS [−50, 60), ST [60, 180) và T [180, 400). Mỗi cửa sổ lấy đầu trái và bỏ đầu phải. Khi các nhịp chồng lấn, thứ tự ưu tiên là QRS > ST > PR > T > P. Những mẫu còn lại thuộc nhóm "khác". Các cửa sổ xấp xỉ pha tim nên không xác định ranh giới từng sóng.

**Tỷ phần.** Chúng tôi chỉ tính attribution dương, $[A]_+ = \max(A, 0)$. Với cửa sổ $w$ và chuyển đạo $\ell$, các tỷ phần được tính như sau

$$
s_{\ell,w} = \frac{\sum_{t:\,w(t)=w} [A_{\ell,t}]_+}{\sum_{\ell',t'} [A_{\ell',t'}]_+}, \qquad
s_w = \sum_\ell s_{\ell,w}, \qquad
\tau_w = \frac{|\{t : w(t) = w\}|}{T}.
$$

**Trọng số theo bệnh nhân và hệ số làm giàu.** Chúng tôi lấy trung bình trong từng bệnh nhân trước, sau đó lấy trung bình giữa các bệnh nhân. Hệ số làm giàu bằng

$$
E_w = \frac{\frac{1}{P}\sum_{p} \bar s_{p,w}}{\frac{1}{P}\sum_{p} \bar \tau_{p,w}} ,
$$

trong đó $\bar s_{p,w}$ và $\bar\tau_{p,w}$ là các giá trị trung bình trong từng bệnh nhân. Khi $E_w > 1$, cửa sổ $w$ nhận được tỷ phần attribution dương lớn hơn tỷ phần thời gian nó chiếm. Nếu có ít nhất 10 bệnh nhân đủ điều kiện, chúng tôi ước lượng khoảng tin cậy 95% bằng 1.000 lần lấy mẫu bootstrap nguyên bệnh nhân [38]. Các ô chuyển đạo × cửa sổ chỉ dùng những cặp có khối lượng attribution dương và phát hiện được ít nhất 3 nhịp.

**Đường cong theo nhịp.** Với từng cặp, chúng tôi cộng attribution dương trên các chuyển đạo. Quanh mỗi nhịp đầy đủ, chúng tôi cắt đoạn từ −300 ms đến +500 ms, cộng các đoạn rồi chuẩn hóa để tổng bằng một. Sau đó lấy trung bình các đường cong trong từng bệnh nhân rồi giữa các bệnh nhân.

### 3.7 Kiểm định độ trung thực

Hình 4 cho thấy mối liên hệ giữa bản đồ và các phép kiểm định độ trung thực trên tập validation với phép thử nhiễu trên tập test.

![Hình 4](figures/paper/xai_audit.png)

*Hình 4. Các ECG trên tập validation dùng để tính bản đồ IG theo lớp, lập bản đồ attribution theo bệnh nhân và kiểm định độ trung thực. Nhánh nét đứt chỉ phép thử nhiễu tổng hợp và mất chuyển đạo trên tập test.*

**Bước 08. Che một cửa sổ cục bộ (đã hoàn tất).** Chúng tôi lấy mẫu 100 cặp từ nhóm được dự đoán dương trên validation. Với mỗi cặp, chúng tôi tìm cửa sổ 0,5 giây (50 mẫu, bước trượt 25 mẫu) có tổng attribution dương lớn nhất trên mọi chuyển đạo. Đối chứng là một cửa sổ ngẫu nhiên cùng độ dài, không chồng lấn. Khi che từng cửa sổ, chúng tôi đặt tín hiệu bằng 0 (trung bình huấn luyện) trên cả 12 chuyển đạo. Với mỗi bệnh nhân, chúng tôi lấy trung bình của mức giảm xác suất khi che cửa sổ attribution cao trừ mức giảm khi che đối chứng. Kiểm định hạng có dấu Wilcoxon một phía [39] so sánh chênh lệch này với 0.

**Bước 11. Che theo cửa sổ với đối chứng khớp thời gian.** Phép thử dùng mọi cặp dương thật có ít nhất 3 nhịp được phát hiện và tỷ phần IG hữu hạn. Từng cửa sổ $w$ quanh đỉnh R được che *đồng thời trên tất cả các nhịp và chuyển đạo*. Hai cách điền tạo ra hai dạng đầu vào ngoài phân phối khác nhau. Cách `zero` điền 0, tức trung bình huấn luyện. Cách `interp` nội suy tuyến tính qua từng đoạn bị che, xóa hình dạng sóng nhưng giữ đường nền liên tục. Tác động được đo bằng mức giảm logit $\Delta_w = f_c(x) - f_c(\tilde x_w)$ vì xác suất gần 1 ở các cặp dương thật dễ bão hòa. Với mỗi cửa sổ, chúng tôi tạo năm *đối chứng khớp thời gian* bằng cách dịch vòng cùng mặt nạ một khoảng ngẫu nhiên. Số đoạn che và độ dài từng đoạn giữ nguyên, chỉ đổi pha trong chu kỳ. Chúng tôi so hệ số làm giàu IG với mức giảm vượt đối chứng $\Delta_w - \bar\Delta_w^{\text{ctrl}}$ và với giá trị này sau khi chia cho tỷ phần thời gian $\tau_w$. Chúng tôi báo cáo trung bình theo bệnh nhân, khoảng bootstrap theo bệnh nhân và kiểm định Wilcoxon một phía có hiệu chỉnh Holm [40] cho 60 phép thử cửa sổ × lớp × cách điền. Với mỗi cặp, hệ số Spearman ρ đo mức phù hợp thứ hạng giữa tỷ phần IG theo cửa sổ và mức giảm khi che. Phép so sánh tương tự theo chuyển đạo dùng mức giảm logit thô khi chỉ che một chuyển đạo trên toàn bộ bản ghi. Chúng tôi tính lại xác suất ban đầu ở độ chính xác float32 và đối chiếu với giá trị đã công bố (Mục 3.8).

**Bước 12. Ngẫu nhiên hóa tham số lần lượt từ đầu ra về đầu vào.** Chúng tôi dùng cùng các cặp dương thật đủ điều kiện như bước 11. Bản đồ tham chiếu `trained` là IG đã lưu ở bước 07. IG tính lại từ trọng số đã huấn luyện (`trained_recomputed`) dùng để kiểm tra ảnh hưởng của độ chính xác số học. Trong một chuỗi đặt lại tích lũy [19], chúng tôi gọi `reset_parameters` cho từng mô-đun con của đầu ra (head), tiếp đến các tầng phần dư 4, 3, 2, 1 (stage4 đến stage1), cuối cùng là khối đầu vào (stem). Thống kê tích lũy của lớp chuẩn hóa theo lô (BatchNorm) cũng được đặt lại. Mỗi mức giữ nguyên các lần đặt lại trước đó, nên tới stem toàn bộ mạng đã ngẫu nhiên hóa. Các seed lần lượt là 42.001-42.006 (`xai.seed * 1000 + i`). Mốc cuối, `amplitude`, chỉ dùng trị tuyệt đối của đầu vào đã chuẩn hóa z-score ($|x|$), không cần mô hình. IG dùng cấu hình bước 07 (baseline 0, 50 bước, seed 42, lô nội bộ 64). Với mỗi cặp, chúng tôi tính tương quan Spearman ρ với IG đã lưu theo độ lớn (`rho_abs`) và giá trị có dấu (`rho_signed`) trên 12 × 1.000 mẫu. Với `rho_cell`, chúng tôi tính tương quan của khối lượng attribution dương trên 12 × 6 ô chuyển đạo × cửa sổ. Ở mỗi mốc tham chiếu, chúng tôi chia tỷ phần attribution cho tỷ phần thời gian, cả hai đều tính theo bệnh nhân như ở bước 10, rồi lấy 1.000 mẫu bootstrap theo bệnh nhân.

### 3.8 Nguồn gốc dữ liệu và khả năng tái lập

Mỗi bước ghi và kiểm tra dấu nhận dạng của đầu vào. Các mục kiểm tra gồm mã SHA256 của checkpoint, mã băm cấu hình dữ liệu, mã SHA256 của các mảng đã xử lý so với danh mục ở bước chuẩn bị, chỉ mục attribution và seed, cùng các tệp ngưỡng và dự đoán. Bước 10 còn kiểm tra hai tệp xác suất đã công bố có khớp trong dung sai 10⁻⁴ hay không. Chênh lệch lớn nhất của lần chạy này là 0,0. Xác suất đã công bố được tính trên RTX 3090 bằng phép tích chập TF32 mặc định của PyTorch. Trong lần chạy này, kết quả khác float32 đầy đủ nhiều nhất 3,6 × 10⁻⁴. Vì vậy, bước 11 tính bằng float32, tắt TF32 và yêu cầu từng xác suất tính lại khớp với giá trị công bố trong dung sai 10⁻³. Mục tiêu là phát hiện nhầm mô hình hoặc đầu vào, đồng thời chấp nhận sai khác do làm tròn. Mỗi bước xóa dấu hoàn thành cũ trước khi tính và chỉ ghi dấu mới sau cùng. Vì vậy, đầu ra của một lần chạy thất bại không thể bị hiểu nhầm là kết quả hiện hành. Mọi kết quả đều đến từ một lần huấn luyện (seed 42).

Bước 12 tính lại IG bằng float32 trên CUDA, tắt TF32 và chế độ tự động đổi độ chính xác (autocast). Trước khi thay đầu ra, bước này đối chiếu bốn mục. Mã SHA256 của toàn bộ tệp attribution lưu ở bước 07 phải khớp với dấu nhận dạng ở bước 10. Cấu hình IG trong tệp đi kèm phải khớp thông tin nguồn gốc bước 10. Xác suất từ mô hình đã huấn luyện phải khớp với giá trị công bố (dung sai 10⁻³, chênh lệch lớn nhất 3,6 × 10⁻⁴). Tỷ phần IG từng cặp tính từ bản đồ đã lưu phải khớp tệp CSV các cặp của bước 10 (chênh lệch lớn nhất 0,0). Sau khi tính hệ số làm giàu, bước này còn kiểm tra các trung bình từ trọng số đã huấn luyện có khớp bước 10 trong dung sai 10⁻⁹ hay không.

### 3.9 Độ bền với nhiễu (bước 13)

Trước khi chuẩn hóa z-score bằng thống kê tập huấn luyện, chúng tôi thêm trôi đường nền dạng sin, nhiễu tĩnh Gauss hoặc nhiễu Gauss từng đợt vào ECG test theo đơn vị mV ở 24, 18, 12, 6 và 0 dB. SNR là tỷ số giữa trung bình phương sai tín hiệu của các chuyển đạo và công suất nhiễu, biểu diễn bằng decibel. Với nhiễu từng đợt, công suất nhiễu được tính trong đợt. Chúng tôi bỏ qua nhiễu điện lưới vì 50 Hz là tần số Nyquist khi lấy mẫu ở 100 Hz. Để mô phỏng mất chuyển đạo, chúng tôi đặt 1, 3 hoặc 6 chuyển đạo ngẫu nhiên về 0 mV và giữ nguyên các chuyển đạo dẫn xuất còn lại. Trong từng loại nhiễu, mỗi ECG dùng cùng chuỗi ngẫu nhiên ở mọi mức. Các phép thử tổng hợp này đánh giá đáp ứng của mô hình mà không mô phỏng nhiễu ghi ECG thực tế hay các nhãn nhiễu do người chú giải PTB-XL gán.

Chúng tôi đo thay đổi macro AUROC và F1, tỷ lệ đổi quyết định ở ngưỡng bước 06 và thay đổi tuyệt đối trung bình của xác suất. Khoảng tin cậy 95% lấy theo phân vị từ 1.000 lần bootstrap ghép cặp theo bệnh nhân. Mọi điều kiện dùng cùng 40 cặp ECG–lớp dương thật trên tín hiệu sạch cho mỗi lớp (mỗi bệnh nhân một ECG trong từng lớp). IG dùng baseline 0, 50 bước, lô nội bộ 64 và seed 42. Chúng tôi so sánh tương quan Spearman của độ lớn IG theo mẫu (ρ<sub>abs</sub>) và của tỷ phần theo ô chuyển đạo × cửa sổ (ρ<sub>cell</sub>) giữa bản đồ sạch và bản đồ nhiễu, thay đổi tỷ phần IG dương ở QRS và ST, cùng hệ số làm giàu trong đợt nhiễu. Riêng trên tín hiệu sạch, chúng tôi so sánh mô tả macro AUROC theo nhãn nhiễu của người chú giải PTB-XL.

---

## 4. Kết quả

### 4.1 Phân tích dữ liệu khám phá

#### 4.1.1 Phân bố và mất cân bằng nhãn

Trong 21.799 ECG nguồn, 21.388 ECG có superclass chẩn đoán. Khi phân tích metadata, chúng tôi tính một lớp là dương nếu có mã chẩn đoán tương ứng, bất kể độ tin cậy của mã. Notebook phân tích khám phá đã loại các ECG có số đo cân nặng không hợp lệ nên số ECG ở mỗi lớp thấp hơn số liệu trong Bảng 1 tối đa 4 ECG (NORM có 9.510 ECG so với 9.514). Trên cả ba tập, NORM là nhãn thường gặp nhất và HYP là nhãn hiếm nhất.

![Hình 5](eda/figures/metadata_eda/superclass_distribution.png)

*Hình 5. Số ECG theo superclass chẩn đoán trong 21.380 ECG có nhãn mà notebook `notebooks/01_metadata_eda_v2.ipynb` giữ lại. Một ECG có thể xuất hiện ở nhiều cột.*

**Ý nghĩa đối với mô hình.** Macro AUROC cho mỗi lớp trọng số bằng nhau. Chúng tôi chọn ngưỡng quyết định riêng cho từng lớp trên tập validation.

#### 4.1.2 Cấu trúc đa nhãn và các nhãn đồng xuất hiện

Phần lớn ECG có nhãn mang một hoặc hai superclass (Hình 6).

![Hình 6](eda/figures/metadata_eda/superclass_multilabel_bar.png)

*Hình 6. Số nhãn superclass chẩn đoán trên mỗi ECG trong 21.791 bản ghi mà notebook `notebooks/03_data_analyst.ipynb` thống kê. Cột không nhãn gồm 411 ECG không có nhãn superclass chẩn đoán.*

**Bảng 3.** Số ECG theo số nhãn superclass trong Hình 6.

| Số nhãn superclass trên mỗi ECG | Số ECG |
| ---: | ---: |
| 0 | 411 |
| 1 | 16.237 |
| 2 | 4.068 |
| 3 | 918 |
| 4 | 157 |
| 5 | 0 |
| **Tổng** | **21.791** |

Notebook thống kê 21.791 trong tổng số 21.799 ECG nguồn, trong đó có 21.380 ECG có nhãn. Bước làm sạch trong `notebooks/01_metadata_eda_v2.ipynb` loại 8 ECG có nhãn do số đo cân nặng không hợp lệ, khớp với khoảng chênh này. Bản thân `notebooks/03_data_analyst.ipynb` không ghi lại bước loại này.

Mỗi cặp trong Bảng 4 được đọc từ trái sang phải. Trong số ECG mang nhãn HYP, 57% cũng mang nhãn STTC. Tỷ lệ theo chiều ngược lại thấp hơn vì có nhiều ECG mang nhãn STTC hơn. Phì đại có thể làm thay đổi quá trình tái cực và gây biến đổi ST/T. Nhồi máu cũng có thể ảnh hưởng đến hệ dẫn truyền, phần nào giải thích sự đồng xuất hiện của MI và CD.

**Bảng 4.** Tỷ lệ đồng xuất hiện có điều kiện trong các ECG có nhãn. Mẫu số của mỗi tỷ lệ là số ECG mang nhãn thứ nhất.

| Nhãn thứ nhất | Nhãn đi kèm | Tỷ lệ |
| --- | --- | ---: |
| HYP | STTC | 57% |
| CD | MI | 36,6% |
| MI | CD | 32,8% |
| HYP | MI | 30,9% |
| STTC | HYP | 28,8% |

**Ý nghĩa đối với mô hình.** Hàm sigmoid riêng cho từng superclass và hàm mất mát entropy chéo nhị phân (BCE) cho phép dự đoán nhiều nhãn dương trên cùng ECG. Bản đồ attribution đối chiếu từng lớp với NORM. Các nhóm được so sánh có thể có ECG chung.

#### 4.1.3 Bệnh nhân và các lần ghi lặp lại

**Bảng 5.** Số lần ghi ECG của 18.869 bệnh nhân trong toàn bộ PTB-XL.

| Số bản ghi mỗi bệnh nhân | Số bệnh nhân |
| --- | ---: |
| Một | 16.758 |
| Nhiều | 2.111 |

Một bệnh nhân có nhiều nhất 10 ECG. Nếu mỗi ECG có trọng số như nhau, bệnh nhân được ghi nhiều lần sẽ ảnh hưởng nhiều hơn đến ước lượng.

**Ý nghĩa đối với mô hình.** Chúng tôi giữ mỗi bệnh nhân trong một tập và lấy trung bình trong từng bệnh nhân trước khi ước lượng các giá trị trên bản đồ theo lớp.

#### 4.1.4 Đặc điểm nhân khẩu học và dữ liệu thiếu

Trước khi loại bản ghi, tuổi trung vị trên các ECG lần lượt là 61, 62 và 63 tuổi ở tập huấn luyện, validation và test sau khi tách riêng mã bảo mật 300. Tỷ lệ ECG của bệnh nhân nam trong các tập tương ứng là 52,18%, 51,90% và 51,50%. Trong các bản ghi có nhãn, các superclass bất thường nhìn chung xuất hiện nhiều hơn ở nhóm tuổi cao hơn (Hình 7). Kết quả EDA trên metadata cho thấy tỷ lệ MI và CD ở nữ cao hơn, nhưng chưa hiệu chỉnh theo tuổi. Trong toàn bộ 21.799 ECG, 68,01% thiếu chiều cao và 56,78% thiếu cân nặng.

![Hình 7](eda/figures/metadata_eda/superclass_age_group.png)

*Hình 7. Tỷ lệ ECG mang từng superclass trong mỗi nhóm tuổi tại thời điểm ghi ECG. Notebook `notebooks/03_data_analyst.ipynb` phân nhóm theo tuổi trên 21.380 ECG có nhãn và dùng số ECG trong từng nhóm làm mẫu số.*

**Ý nghĩa đối với mô hình.** Bộ phân loại chỉ dùng dạng sóng. Chúng tôi dùng tuổi và giới để đánh giá AUROC theo nhóm trên tập test ở Phụ lục D.

#### 4.1.5 Chú giải chất lượng tín hiệu

Bốn trường về quá trình thu tín hiệu ghi nhận trôi đường nền, nhiễu tĩnh, nhiễu từng đợt và vấn đề ở điện cực. Bảng 6 đếm các ghi chú khác rỗng trong các ECG mang nhãn NORM. Ô trống chưa đủ để kết luận về chất lượng dạng sóng. Khi kiểm tra dạng sóng, chúng tôi ghi nhận chuyển đạo V5 của ECG 12722 trên tập huấn luyện phẳng suốt bản ghi.

**Bảng 6.** Ghi chú về quá trình thu tín hiệu trong toàn bộ 9.514 ECG mang nhãn NORM.

| Trường | Số ECG có ghi chú / số ECG mang nhãn NORM | Tỷ lệ |
| --- | ---: | ---: |
| `baseline_drift` | 769/9.514 | 8,08% |
| `static_noise` | 1.278/9.514 | 13,43% |

**Ý nghĩa đối với mô hình.** Theo D3 và D4, chúng tôi giữ các ECG hợp lệ, đọc được dù có nhiễu hoặc chuyển đạo phẳng. Bước 13 kiểm tra ảnh hưởng của nhiễu tổng hợp và mất chuyển đạo đến dự đoán và IG.

#### 4.1.6 Tổng hợp phát hiện và quyết định

**Bảng 7.** Mối liên hệ giữa kết quả khám phá dữ liệu với thiết kế và đánh giá mô hình.

| Phát hiện từ EDA | Bằng chứng | Quyết định trong nghiên cứu |
| --- | --- | --- |
| Tần suất các superclass khác nhau | NORM thường gặp nhất và HYP hiếm nhất (Bảng 1). | Báo cáo macro AUROC và chọn ngưỡng riêng cho từng lớp. |
| Các nhãn đồng xuất hiện | STTC thường đi kèm HYP (Bảng 4). | Huấn luyện bằng BCE và đối chiếu các ước lượng trên bản đồ với NORM. |
| Một số bệnh nhân có nhiều ECG | Bảng 5 thống kê số bệnh nhân theo số lần ghi. | Chia tập và tính trọng số cho bản đồ theo bệnh nhân. |
| Đặc điểm nhân khẩu học thay đổi và số đo còn thiếu | Tuổi trung vị khác nhau giữa các tập. Nhiều ECG thiếu chiều cao và cân nặng. | Dùng dạng sóng làm đầu vào và đánh giá AUROC theo tuổi và giới. |
| ECG mang nhãn bình thường vẫn có thể có ghi chú về thu tín hiệu | Bảng 6 thống kê ghi chú trôi đường nền và nhiễu tĩnh trong nhóm NORM. | Giữ ECG được gắn cờ và kiểm tra độ bền với nhiễu. |

**Ý nghĩa đối với mô hình.** Mỗi dự đoán ứng với một ECG. Khi đánh giá và giải thích dự đoán, chúng tôi chia tập và tính trọng số cho bản đồ theo bệnh nhân để tính đến các lần ghi lặp lại.

### 4.2 Huấn luyện

Huấn luyện dừng sau 22 epoch. Macro AUROC validation cao nhất (0,930) ở epoch 12 nên chúng tôi chọn checkpoint này. Sau epoch 12, hàm mất mát trên tập huấn luyện tiếp tục giảm (0,223 → 0,073) trong khi trên validation lại tăng (0,276 → 0,478). Dừng sớm và chọn checkpoint đã hạn chế hiện tượng quá khớp này (Bảng A1). Huấn luyện mất 72 giây trên RTX 3090.

### 4.3 Hiệu năng phân loại (RQ1)

**Bảng 8.** Kết quả trên tập test (2.158 ECG, chỉ dùng một lần). Ngưỡng được chọn trên tập validation. Hamming loss bằng 0,121.

| Lớp | Ngưỡng | AUROC | AUPRC | F1 | Precision | Recall | Ca dương |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 0,50 | 0,944 | 0,925 | 0,859 | 0,817 | 0,904 | 963 |
| MI | 0,30 | 0,925 | 0,831 | 0,742 | 0,745 | 0,738 | 550 |
| STTC | 0,40 | 0,932 | 0,827 | 0,755 | 0,701 | 0,818 | 521 |
| CD | 0,60 | 0,920 | 0,846 | 0,748 | 0,781 | 0,718 | 496 |
| HYP | 0,20 | 0,905 | 0,669 | 0,602 | 0,570 | 0,637 | 262 |
| **Macro** | | **0,925** | **0,820** | **0,741** | | |  |

Macro AUROC đạt 0,930 trên validation và 0,925 trên test (xem so sánh với benchmark ở Bảng 9). Xét khả năng phân biệt, việc chọn checkpoint chưa cho thấy dấu hiệu quá khớp rõ rệt trên validation (AUROC không phụ thuộc vào ngưỡng). Chúng tôi tính lại các chỉ số test trong Bảng 8 một cách độc lập từ các dự đoán đã lưu và thu được kết quả khớp hoàn toàn.

**Bảng 9.** So sánh với benchmark PTB-XL [7] cho bài toán phân loại theo nhóm chẩn đoán chính ở 100 Hz, dùng macro AUROC trên test. Các nghiên cứu khác nhau về cách huấn luyện, xử lý nhãn và số lần chạy, nên đây là so sánh không kiểm soát các yếu tố đó.

| Mô hình | Macro AUROC |
| --- | --- |
| resnet1d_wang [7] | 0,930 (±0,006) |
| xresnet1d101 [7] | 0,928 (±0,006) |
| lstm [7] | 0,927 (±0,005) |
| fcn_wang [7] | 0,925 (±0,006) |
| inception1d [7] | 0,921 (±0,006) |
| **Nghiên cứu này, ResNet1D** | **0,925** |

HYP khó phân loại nhất, có ít ca dương nhất, AUPRC thấp nhất (0,669) và ngưỡng thấp nhất (0,20). Mô hình dự đoán dư NORM (195 dương giả so với 92 âm giả) và STTC (182 so với 95). Với CD, mô hình bỏ sót nhiều hơn dự đoán dư (140 âm giả so với 100 dương giả). Tổng cộng, 858 trong 2.158 ECG test (39,8%) có ít nhất một nhãn sai. Mô hình phát hiện MI ở nam tốt hơn ở nữ (F1 đạt 0,773 so với 0,704, xem AUROC theo nhóm ở Bảng D1). Hiệu năng giảm ở bệnh nhân từ 80 tuổi đối với MI, STTC và HYP. Một số nhóm có dưới 40 ca dương, nên chưa thể kết luận chắc chắn về các khác biệt này.

### 4.4 Bản đồ nhiệt của từng ECG

Hình 8 cho thấy một ECG validation được dự đoán là MI (p = 0,994). Attribution dương bám theo phức bộ QRS ở mọi nhịp, mạnh nhất tại II, III, aVF và V1-V3. Hình 9 là ECG được dự đoán NORM (p = 0,999). Một trong những vùng IG gán attribution mạnh nhất lại là bước nhảy đường nền ở V2. Bản đồ nhiệt riêng lẻ có thể trông thuyết phục ngay cả khi làm nổi bật nhiễu. Vì vậy chúng tôi phân tích attribution trên toàn bộ tập validation.

![Hình 8](figures/results/val_00184_mi.png)

*Hình 8. IG của ECG validation 184, lớp MI (p = 0,994). Màu đỏ thể hiện đóng góp làm tăng logit MI, màu xanh làm giảm logit.*

![Hình 9](figures/results/val_00062_norm.png)

*Hình 9. IG của ECG validation 62, lớp NORM (p = 0,999). Nhiễu đường nền ở V2 (0,3-1,3 giây) nhận attribution mạnh.*

### 4.5 Độ bao phủ của bản đồ

Bản đồ bao phủ toàn bộ 2.146 ECG validation. Bộ phát hiện tìm thấy ít nhất 3 nhịp ở mỗi ECG. Nhịp tim trung vị là 72,6 nhịp/phút. Hệ số biến thiên khoảng RR tính theo từng cặp có trung vị 0,028. Có 2.979 cặp được dự đoán dương và 2.267 cặp dương thật (Bảng 10). Mọi cặp đều có khối lượng attribution dương khác 0 nên không phải loại cặp nào.

**Bảng 10.** Độ bao phủ của bản đồ theo superclass và nhóm phân tích trên tập validation.

| Lớp | Cặp dương thật | Bệnh nhân (dương thật) | Cặp được dự đoán dương | Bệnh nhân (được dự đoán dương) |
| --- | --- | --- | --- | --- |
| NORM | 863 | 818 | 1.038 | 969 |
| MI | 410 | 369 | 555 | 488 |
| STTC | 440 | 397 | 621 | 556 |
| CD | 378 | 338 | 461 | 407 |
| HYP | 176 | 161 | 304 | 280 |

### 4.6 Mô hình dựa vào vùng nào? (RQ2)

**Tỷ phần và hệ số làm giàu theo cửa sổ.** Bảng 11 trình bày tỷ phần IG dương, tỷ phần thời gian và hệ số làm giàu cho từng cửa sổ. Các giá trị tính theo bệnh nhân, kèm khoảng tin cậy 95% của hệ số làm giàu từ bootstrap theo bệnh nhân.

**Bảng 11.** Nhóm dương thật. *s* là tỷ phần IG dương, *τ* là tỷ phần thời gian, *E* là hệ số làm giàu [khoảng tin cậy 95%].

| Lớp | Cửa sổ | s | τ | E [khoảng tin cậy 95%] |
| --- | --- | --- | --- | --- |
| NORM | QRS | 0,404 | 0,131 | **3,09** [3,04 đến 3,13] |
| | T | 0,300 | 0,250 | **1,20** [1,18 đến 1,22] |
| | PR | 0,055 | 0,083 | 0,66 [0,64 đến 0,69] |
| | P | 0,075 | 0,143 | 0,53 [0,52 đến 0,54] |
| | ST | 0,059 | 0,142 | 0,42 [0,41 đến 0,43] |
| | khác | 0,107 | 0,252 | 0,42 [0,41 đến 0,43] |
| MI | QRS | 0,578 | 0,145 | **3,99** [3,88 đến 4,11] |
| | PR | 0,079 | 0,092 | 0,87 [0,83 đến 0,90] |
| | ST | 0,080 | 0,157 | 0,51 [0,49 đến 0,54] |
| | T | 0,128 | 0,270 | 0,48 [0,45 đến 0,50] |
| | P | 0,065 | 0,137 | 0,48 [0,46 đến 0,49] |
| | khác | 0,069 | 0,201 | 0,34 [0,33 đến 0,36] |
| STTC | QRS | 0,407 | 0,143 | **2,85** [2,77 đến 2,93] |
| | T | 0,239 | 0,268 | 0,89 [0,86 đến 0,93] |
| | PR | 0,073 | 0,091 | 0,80 [0,77 đến 0,83] |
| | ST | 0,123 | 0,155 | 0,80 [0,77 đến 0,82] |
| | P | 0,081 | 0,139 | 0,59 [0,57 đến 0,60] |
| | khác | 0,077 | 0,205 | 0,38 [0,36 đến 0,39] |
| CD | QRS | 0,496 | 0,142 | **3,51** [3,40 đến 3,61] |
| | ST | 0,125 | 0,153 | 0,82 [0,78 đến 0,86] |
| | P | 0,099 | 0,138 | 0,72 [0,68 đến 0,76] |
| | PR | 0,062 | 0,090 | 0,69 [0,66 đến 0,72] |
| | T | 0,131 | 0,265 | 0,49 [0,48 đến 0,51] |
| | khác | 0,087 | 0,213 | 0,41 [0,39 đến 0,43] |
| HYP | QRS | 0,369 | 0,137 | **2,69** [2,58 đến 2,82] |
| | T | 0,241 | 0,260 | 0,93 [0,89 đến 0,98] |
| | ST | 0,138 | 0,149 | 0,93 [0,88 đến 0,98] |
| | P | 0,090 | 0,137 | 0,66 [0,61 đến 0,70] |
| | PR | 0,048 | 0,087 | 0,56 [0,52 đến 0,60] |
| | khác | 0,114 | 0,231 | 0,49 [0,46 đến 0,52] |

QRS có hệ số làm giàu 2,7-4,0 ở mọi lớp, kể cả NORM. Ngoài QRS, chỉ T ở NORM có hệ số trên 1 (1,20). Các khoảng tin cậy đều hẹp hơn 0,25. Độ chính xác này mô tả ước lượng *attribution của mô hình*, không cho biết độ chính xác lâm sàng. Nhóm được dự đoán dương có thêm các cặp dương giả nhưng cho giá trị gần như giống hệt (Bảng B1). Như vậy, việc tính cả các dự đoán sai không làm thay đổi kiểu phân bố quan sát được.

**Chuyển đạo.** Bảng 12 liệt kê ba chuyển đạo có tỷ phần lớn nhất. Nếu bằng nhau theo số đã làm tròn trong bảng, tất cả chuyển đạo đồng hạng đều được liệt kê. Bảng cũng cho biết các ô chuyển đạo × cửa sổ có tỷ phần cao nhất. Bảng C1 liệt kê tỷ phần của tất cả các chuyển đạo.

**Bảng 12.** Tỷ phần IG dương theo chuyển đạo ở nhóm dương thật, tính theo bệnh nhân. Tổng trên 12 chuyển đạo bằng 1. Nếu phân bố đều, mỗi chuyển đạo có tỷ phần 0,083.

| Lớp | Chuyển đạo đứng đầu (tỷ phần) | Ô có đóng góp lớn nhất (tỷ phần) |
| --- | --- | --- |
| NORM | V5 0,129, aVR 0,105, V6 0,104 | aVR-QRS 0,055, V5-QRS 0,049, V5-T 0,048 |
| MI | V1 0,111, V5 0,111, aVL 0,091, aVF 0,091 | V5-QRS 0,076, V1-QRS 0,068, III-QRS 0,054 |
| STTC | V2 0,111, V5 0,098, V1 0,093, V6 0,093 | V2-QRS 0,060, aVR-QRS 0,046, V3-QRS 0,043 |
| CD | V1 0,136, aVF 0,105, III 0,104 | V1-QRS 0,078, III-QRS 0,061, aVF-QRS 0,056 |
| HYP | V5 0,138, V1 0,121, V6 0,100 | V5-QRS 0,065, V1-QRS 0,055, V6-QRS 0,036 |

![Hình 10](figures/results/val_atlas.png)

*Hình 10. Bản đồ attribution của 2.267 cặp dương thật từ 1.865 trong 2.146 ECG validation. Mỗi ô là tỷ phần IG dương trung bình theo bệnh nhân ở một chuyển đạo (hàng) và một cửa sổ quanh R (cột). Mọi biểu đồ dùng chung thang màu.*

**Đường cong theo nhịp.** Mọi lớp đều đạt cực đại tại đỉnh R (0 ms, Hình 11). Đỉnh cao nhất ở NORM (0,143 khối lượng của đường cong trong khoảng 10 ms) và MI (0,125), thấp nhất và rộng nhất ở CD (0,073). Ở CD, đường cong nằm trên nửa độ cao đỉnh từ −20 đến +40 ms. Ở MI và HYP, khoảng này từ −10 đến +10 ms. Sau QRS có các đỉnh phụ ở NORM tại +260 ms (0,030), STTC tại +190 ms (0,020) và HYP tại +210 ms (0,018). MI và CD hầu như không có đỉnh phụ (dưới 0,009).

![Hình 11](figures/results/val_beat.png)

*Hình 11. IG dương trung bình theo nhịp quanh đỉnh R trong nhóm dương thật. Các số trong chú giải là số bệnh nhân.*

### 4.7 Độ trung thực cục bộ (RQ3, bước 08)

**Bảng 13.** Phép thử che ở bước 08 trên các cặp được dự đoán dương trong tập validation.

| Đại lượng | Giá trị |
| --- | --- |
| Cặp / bệnh nhân | 100 / 98 |
| Mức giảm xác suất trung bình khi che cửa sổ attribution cao | 0,0277 |
| Mức giảm xác suất trung bình khi che cửa sổ đối chứng | 0,0119 |
| Trung vị mức giảm, cửa sổ attribution cao / đối chứng | 0,0174 / 0,0079 |
| Cặp có mức giảm ở cửa sổ attribution cao > đối chứng | 74% |
| Wilcoxon một phía (trên trung bình từng bệnh nhân) | W = 3.655, p = 6,6 × 10⁻⁶ |

Khi xét riêng từng lớp (10-30 cặp mỗi lớp, chỉ mang tính mô tả), cửa sổ attribution cao làm xác suất giảm nhiều hơn đối chứng ở 90% cặp HYP, 80% cặp NORM và CD, 67% cặp STTC và 61% cặp MI.

### 4.8 Che theo cửa sổ (RQ3, bước 11)

Cả 2.267 trong 2.267 cặp dương thật trên validation đều đủ điều kiện cho cả hai cách điền và năm đối chứng mỗi mặt nạ (1.865 ECG, 1.689 bệnh nhân, không loại cặp nào). Phép thử chạy ở commit `6793ad9d6` trên nhánh `develop`, dùng CUDA với float32 và tắt TF32. Chênh lệch xác suất tuyệt đối lớn nhất là 3,6 × 10⁻⁴, trong dung sai 10⁻³.

**Bảng 14.** Mức giảm logit vượt đối chứng trung bình theo bệnh nhân [khoảng tin cậy 95% từ bootstrap theo bệnh nhân]. Chữ đậm đánh dấu kết quả có p < 0,05 theo kiểm định Wilcoxon một phía sau hiệu chỉnh Holm cho 60 phép thử.

| Lớp | Cách điền | Cặp / bệnh nhân | P | PR | QRS | ST | T | khác |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | zero | 863 / 818 | −0,75 [−0,80 đến −0,71] | −0,22 [−0,27 đến −0,17] | **2,63 [2,54 đến 2,71]** | −1,44 [−1,50 đến −1,37] | **2,25 [2,17 đến 2,33]** | −1,41 [−1,50 đến −1,33] |
| NORM | interp | 863 / 818 | −1,00 [−1,05 đến −0,95] | −0,53 [−0,57 đến −0,49] | **2,49 [2,39 đến 2,59]** | −1,30 [−1,35 đến −1,25] | **2,88 [2,74 đến 3,01]** | −2,24 [−2,34 đến −2,14] |
| MI | zero | 410 / 369 | −0,20 [−0,25 đến −0,15] | −0,32 [−0,38 đến −0,25] | **1,53 [1,38 đến 1,68]** | −0,31 [−0,36 đến −0,26] | −0,50 [−0,58 đến −0,42] | −0,20 [−0,27 đến −0,13] |
| MI | interp | 410 / 369 | −0,14 [−0,18 đến −0,10] | −0,16 [−0,20 đến −0,13] | **1,65 [1,49 đến 1,82]** | −0,15 [−0,19 đến −0,11] | −0,59 [−0,68 đến −0,50] | −0,42 [−0,50 đến −0,35] |
| STTC | zero | 440 / 397 | −0,40 [−0,45 đến −0,35] | −0,21 [−0,26 đến −0,16] | **1,38 [1,27 đến 1,49]** | −0,10 [−0,16 đến −0,04] | −0,52 [−0,59 đến −0,45] | −0,49 [−0,55 đến −0,43] |
| STTC | interp | 440 / 397 | −0,55 [−0,60 đến −0,51] | −0,35 [−0,38 đến −0,31] | **0,98 [0,85 đến 1,11]** | −0,47 [−0,52 đến −0,42] | −1,30 [−1,39 đến −1,21] | −0,27 [−0,33 đến −0,22] |
| CD | zero | 378 / 338 | −0,38 [−0,48 đến −0,29] | −0,42 [−0,48 đến −0,36] | **2,75 [2,55 đến 2,93]** | −0,37 [−0,47 đến −0,28] | −1,34 [−1,46 đến −1,23] | −1,02 [−1,12 đến −0,92] |
| CD | interp | 378 / 338 | −0,34 [−0,41 đến −0,27] | −0,07 [−0,12 đến −0,03] | **3,25 [3,06 đến 3,44]** | −0,15 [−0,24 đến −0,07] | −1,08 [−1,19 đến −0,99] | −0,91 [−1,01 đến −0,80] |
| HYP | zero | 176 / 161 | −0,46 [−0,54 đến −0,37] | −0,37 [−0,45 đến −0,30] | **2,87 [2,64 đến 3,13]** | −0,29 [−0,39 đến −0,19] | −1,01 [−1,15 đến −0,89] | −1,02 [−1,15 đến −0,90] |
| HYP | interp | 176 / 161 | −0,39 [−0,48 đến −0,30] | −0,41 [−0,48 đến −0,34] | **2,77 [2,49 đến 3,02]** | −0,60 [−0,68 đến −0,51] | −1,36 [−1,50 đến −1,23] | −0,92 [−1,06 đến −0,79] |

**Bảng 15.** Mức phù hợp thứ hạng Spearman giữa tỷ phần IG và mức giảm khi che, tính cho từng cặp. Mỗi ô ghi trung vị ρ. Trong ngoặc là tỷ lệ cặp có ρ > 0 và giá trị p của kiểm định Wilcoxon một phía.

| Lớp | Cửa sổ, điền zero | Cửa sổ, điền interp | 12 chuyển đạo |
| --- | --- | --- | --- |
| NORM | 0,83 (1,00; p = 10⁻¹³⁶) | 0,66 (1,00; p = 4 × 10⁻¹³⁶) | 0,42 (0,81; p = 2 × 10⁻⁸²) |
| MI | 0,26 (0,80; p = 10⁻³⁰) | 0,26 (0,78; p = 3 × 10⁻³⁰) | 0,38 (0,80; p = 2 × 10⁻³⁹) |
| STTC | 0,60 (0,84; p = 6 × 10⁻⁴⁹) | 0,14 (0,69; p = 9 × 10⁻¹⁵) | 0,47 (0,91; p = 10⁻⁶⁰) |
| CD | 0,66 (0,97; p = 7 × 10⁻⁵⁴) | 0,60 (0,97; p = 3 × 10⁻⁵⁵) | 0,59 (0,98; p = 9 × 10⁻⁵⁷) |
| HYP | 0,60 (0,94; p = 10⁻²⁶) | 0,26 (0,83; p = 8 × 10⁻²¹) | 0,65 (0,97; p = 6 × 10⁻²⁷) |

![Hình 12](figures/results/val_window.png)

*Hình 12. Mức giảm logit vượt đối chứng trên các cặp dương thật của tập validation. Giá trị này bằng mức giảm khi che một cửa sổ trên mọi nhịp và chuyển đạo trừ mức giảm trung bình của năm đối chứng khớp thời gian. Các cột thể hiện trung bình theo bệnh nhân với khoảng tin cậy 95% từ bootstrap theo bệnh nhân. Chú giải ghi số bệnh nhân.*

Hình 12 cho thấy với cả hai cách điền, chỉ QRS có mức giảm vượt đối chứng dương ở mọi lớp (0,98-3,25 đơn vị logit, p sau hiệu chỉnh Holm ≤ 7,3 × 10⁻²⁶, 79-99% số cặp có chênh lệch dương). Sau chuẩn hóa theo thời gian, chênh lệch dao động từ 7,2 đến 24,1. Với điền 0 và nội suy, các giá trị tương ứng là 20,8 và 19,8 ở NORM, 11,4 và 12,3 ở MI, 10,0 và 7,2 ở STTC, 20,6 và 24,1 ở CD, 22,7 và 21,8 ở HYP. Che mọi nhịp loại bỏ thông tin lặp lại giữa các nhịp. Khi điền 0, che QRS làm logit giảm thô 1,57-4,09 đơn vị. Bước 08 đo mức giảm xác suất 0,028 khi chỉ che một cửa sổ 0,5 giây.

Riêng NORM còn có mức giảm vượt đối chứng dương ở T (sau chuẩn hóa theo thời gian là 9,6 khi điền 0 và 12,3 khi nội suy). Với nội suy, T có chênh lệch tuyệt đối lớn hơn QRS (2,88 so với 2,49), còn QRS đứng cao hơn sau chuẩn hóa theo thời gian (19,8 so với 12,3). Ở cả STTC và HYP, mức giảm khi che ST hoặc T đều thấp hơn đối chứng. Chênh lệch dương ở QRS của HYP phù hợp với tiêu chuẩn điện thế. CD có chênh lệch QRS lớn nhất khi nội suy, phù hợp với QRS rộng hoặc bất thường. Ở MI, chỉ QRS vượt đối chứng, phù hợp với nhồi máu cơ tim đã hình thành. Trung vị ρ theo cửa sổ dương ở mọi lớp (Bảng 15). MI thấp nhất khi điền 0 (0,26). STTC thấp nhất khi nội suy (0,14 so với 0,26 ở MI). Trung vị ρ theo chuyển đạo dao động từ 0,38 đến 0,65. Mọi kiểm định theo cửa sổ và chuyển đạo đều cho p < 10⁻¹⁴.

### 4.9 Kiểm tra bằng ngẫu nhiên hóa tham số (RQ3, bước 12)

Bước 12 bao phủ cả 2.267 trong 2.267 cặp (ECG, lớp) dương thật đủ điều kiện trên tập validation. Đây chính là các cặp của bước 11 (1.865 ECG, 1.689 bệnh nhân, không loại cặp nào).

**Bảng 16.** Tương quan Spearman giữa độ lớn attribution ở từng mẫu và độ lớn IG đã lưu (`rho_abs`). Bảng ghi trung vị [tứ phân vị q25; q75] trên các cặp.

| Lớp | Cặp / bệnh nhân | trained_recomputed | head | stage4 | stage3 | stage2 | stage1 | stem | amplitude |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 863 / 818 | 1,00 [1,00; 1,00] | 0,65 [0,63; 0,68] | 0,54 [0,52; 0,57] | 0,52 [0,50; 0,55] | 0,51 [0,49; 0,53] | 0,51 [0,49; 0,53] | 0,50 [0,48; 0,52] | 0,67 [0,65; 0,69] |
| MI | 410 / 369 | 1,00 [1,00; 1,00] | 0,65 [0,62; 0,68] | 0,58 [0,56; 0,60] | 0,54 [0,52; 0,57] | 0,52 [0,50; 0,55] | 0,53 [0,50; 0,55] | 0,51 [0,49; 0,54] | 0,66 [0,64; 0,69] |
| STTC | 440 / 397 | 1,00 [1,00; 1,00] | 0,64 [0,61; 0,67] | 0,62 [0,59; 0,64] | 0,53 [0,51; 0,55] | 0,54 [0,52; 0,57] | 0,54 [0,52; 0,57] | 0,52 [0,50; 0,54] | 0,69 [0,67; 0,71] |
| CD | 378 / 338 | 1,00 [1,00; 1,00] | 0,61 [0,58; 0,64] | 0,57 [0,55; 0,59] | 0,55 [0,52; 0,57] | 0,54 [0,51; 0,56] | 0,54 [0,52; 0,57] | 0,53 [0,50; 0,55] | 0,68 [0,65; 0,70] |
| HYP | 176 / 161 | 1,00 [1,00; 1,00] | 0,60 [0,57; 0,63] | 0,58 [0,55; 0,61] | 0,55 [0,52; 0,58] | 0,55 [0,51; 0,58] | 0,55 [0,51; 0,58] | 0,52 [0,48; 0,55] | 0,69 [0,65; 0,72] |

**Bảng 17.** Hệ số làm giàu của từng cửa sổ theo mốc tham chiếu, tính trung bình theo bệnh nhân [khoảng tin cậy 95% từ bootstrap theo bệnh nhân ở bước 12].

| Lớp | Cửa sổ | trained | head | stage4 | stem | amplitude |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | QRS | 3,09 [3,04 đến 3,13] | 2,97 [2,93 đến 3,01] | 1,75 [1,72 đến 1,77] | 3,08 [3,04 đến 3,12] | 2,46 [2,43 đến 2,49] |
| NORM | ST | 0,42 [0,41 đến 0,43] | 0,40 [0,39 đến 0,41] | 0,65 [0,64 đến 0,66] | 0,58 [0,57 đến 0,59] | 0,70 [0,69 đến 0,71] |
| NORM | T | 1,20 [1,18 đến 1,22] | 1,13 [1,11 đến 1,15] | 1,20 [1,19 đến 1,21] | 0,90 [0,89 đến 0,92] | 1,02 [1,01 đến 1,04] |
| MI | QRS | 3,99 [3,89 đến 4,10] | 2,92 [2,85 đến 3,01] | 2,21 [2,16 đến 2,27] | 3,20 [3,11 đến 3,29] | 2,55 [2,48 đến 2,61] |
| MI | ST | 0,51 [0,49 đến 0,54] | 0,60 [0,58 đến 0,62] | 0,80 [0,78 đến 0,83] | 0,66 [0,65 đến 0,68] | 0,84 [0,82 đến 0,86] |
| MI | T | 0,48 [0,45 đến 0,50] | 0,94 [0,91 đến 0,98] | 0,84 [0,83 đến 0,86] | 0,74 [0,72 đến 0,76] | 0,88 [0,86 đến 0,90] |
| STTC | QRS | 2,85 [2,76 đến 2,93] | 2,58 [2,50 đến 2,65] | 2,66 [2,60 đến 2,72] | 3,03 [2,95 đến 3,10] | 2,68 [2,61 đến 2,74] |
| STTC | ST | 0,80 [0,77 đến 0,82] | 1,00 [0,97 đến 1,04] | 0,79 [0,76 đến 0,81] | 0,77 [0,76 đến 0,79] | 0,87 [0,85 đến 0,88] |
| STTC | T | 0,89 [0,86 đến 0,93] | 0,69 [0,67 đến 0,72] | 0,87 [0,85 đến 0,90] | 0,71 [0,69 đến 0,72] | 0,79 [0,78 đến 0,81] |
| CD | QRS | 3,51 [3,40 đến 3,61] | 3,29 [3,22 đến 3,37] | 1,92 [1,87 đến 1,97] | 2,99 [2,91 đến 3,07] | 2,60 [2,54 đến 2,66] |
| CD | ST | 0,82 [0,78 đến 0,86] | 0,57 [0,54 đến 0,61] | 0,66 [0,63 đến 0,68] | 0,75 [0,72 đến 0,77] | 0,84 [0,82 đến 0,86] |
| CD | T | 0,49 [0,48 đến 0,51] | 0,77 [0,74 đến 0,80] | 0,93 [0,91 đến 0,95] | 0,82 [0,80 đến 0,84] | 0,92 [0,90 đến 0,94] |
| HYP | QRS | 2,69 [2,58 đến 2,82] | 2,57 [2,44 đến 2,70] | 2,19 [2,11 đến 2,27] | 3,22 [3,10 đến 3,34] | 2,83 [2,73 đến 2,93] |
| HYP | ST | 0,93 [0,87 đến 0,98] | 0,98 [0,93 đến 1,05] | 0,77 [0,73 đến 0,81] | 0,76 [0,73 đến 0,79] | 0,85 [0,82 đến 0,87] |
| HYP | T | 0,93 [0,89 đến 0,97] | 0,87 [0,81 đến 0,95] | 0,96 [0,93 đến 0,99] | 0,77 [0,73 đến 0,80] | 0,87 [0,83 đến 0,90] |

**Bảng 18.** Hệ số làm giàu của cửa sổ QRS tại từng mức ngẫu nhiên hóa, tính trung bình theo bệnh nhân [khoảng tin cậy 95% từ bootstrap theo bệnh nhân ở bước 12].

| Lớp | trained | head | stage4 | stage3 | stage2 | stage1 | stem | amplitude |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 3,09 [3,04 đến 3,13] | 2,97 [2,93 đến 3,01] | 1,75 [1,72 đến 1,77] | 2,22 [2,20 đến 2,24] | 2,35 [2,32 đến 2,38] | 3,34 [3,28 đến 3,38] | 3,08 [3,04 đến 3,12] | 2,46 [2,43 đến 2,49] |
| MI | 3,99 [3,89 đến 4,10] | 2,92 [2,85 đến 3,01] | 2,21 [2,16 đến 2,27] | 2,27 [2,22 đến 2,33] | 2,28 [2,22 đến 2,33] | 3,15 [3,08 đến 3,24] | 3,20 [3,11 đến 3,29] | 2,55 [2,48 đến 2,61] |
| STTC | 2,85 [2,76 đến 2,93] | 2,58 [2,50 đến 2,65] | 2,66 [2,60 đến 2,72] | 1,75 [1,71 đến 1,78] | 2,11 [2,06 đến 2,16] | 3,07 [2,99 đến 3,15] | 3,03 [2,95 đến 3,10] | 2,68 [2,61 đến 2,74] |
| CD | 3,51 [3,40 đến 3,61] | 3,29 [3,22 đến 3,37] | 1,92 [1,87 đến 1,97] | 2,29 [2,24 đến 2,33] | 2,22 [2,17 đến 2,26] | 2,86 [2,79 đến 2,94] | 2,99 [2,91 đến 3,07] | 2,60 [2,54 đến 2,66] |
| HYP | 2,69 [2,58 đến 2,82] | 2,57 [2,44 đến 2,70] | 2,19 [2,11 đến 2,27] | 2,04 [1,98 đến 2,11] | 2,16 [2,10 đến 2,23] | 3,02 [2,92 đến 3,14] | 3,22 [3,10 đến 3,34] | 2,83 [2,73 đến 2,93] |

Ở mọi ô, hệ số làm giàu của `trained_recomputed` khớp với `trained` đến hai chữ số thập phân. Bước 12 lấy mẫu bootstrap riêng. Các trung bình từ trọng số đã huấn luyện khớp bước 10, nhưng hai bước có thể cho khoảng tin cậy hơi khác nhau.

**Bảng 19.** Trung vị tương quan Spearman với IG đã lưu trên các cặp. Hai đại lượng được so sánh là giá trị có dấu ở từng mẫu (`rho_signed`) và khối lượng dương trong từng ô chuyển đạo × cửa sổ (`rho_cell`).

| Lớp | Cặp / bệnh nhân | Chỉ số | trained_recomputed | head | stage4 | stage3 | stage2 | stage1 | stem | amplitude |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 863 / 818 | `rho_signed` | 1,00 | 0,38 | −0,04 | 0,14 | −0,01 | −0,01 | 0,00 | 0,10 |
| NORM | 863 / 818 | `rho_cell` | 1,00 | 0,91 | 0,81 | 0,86 | 0,82 | 0,83 | 0,84 | 0,86 |
| MI | 410 / 369 | `rho_signed` | 1,00 | −0,43 | −0,11 | 0,08 | 0,04 | 0,01 | 0,00 | 0,00 |
| MI | 410 / 369 | `rho_cell` | 1,00 | 0,76 | 0,76 | 0,78 | 0,76 | 0,80 | 0,80 | 0,81 |
| STTC | 440 / 397 | `rho_signed` | 1,00 | −0,36 | 0,25 | −0,03 | −0,03 | 0,00 | 0,00 | −0,03 |
| STTC | 440 / 397 | `rho_cell` | 1,00 | 0,74 | 0,88 | 0,77 | 0,80 | 0,84 | 0,83 | 0,85 |
| CD | 378 / 338 | `rho_signed` | 1,00 | −0,07 | −0,04 | 0,12 | −0,01 | 0,02 | −0,01 | 0,03 |
| CD | 378 / 338 | `rho_cell` | 1,00 | 0,79 | 0,76 | 0,77 | 0,79 | 0,81 | 0,80 | 0,81 |
| HYP | 176 / 161 | `rho_signed` | 1,00 | −0,06 | 0,08 | −0,06 | −0,04 | 0,00 | 0,00 | 0,06 |
| HYP | 176 / 161 | `rho_cell` | 1,00 | 0,80 | 0,86 | 0,83 | 0,84 | 0,86 | 0,87 | 0,89 |

![Hình 13](figures/results/val_sanity.png)

*Hình 13. Hệ số làm giàu cửa sổ (hàng trên) và tương quan Spearman của độ lớn từng mẫu với IG đã lưu (hàng dưới) theo từng mốc tham chiếu trên tập validation. Mỗi biểu đồ ứng với một lớp. Hàng dưới thể hiện trung vị và các thanh biểu diễn khoảng tứ phân vị.*

Tính lại IG với trọng số đã huấn luyện tái tạo được các bản đồ đã lưu. Xét từng lớp, trung vị `rho_abs` nằm trong khoảng 0,9997-0,9998 (q25 ≥ 0,9995), trung vị `rho_signed` là 0,9999 và trung vị `rho_cell` là 1,0000. Chênh lệch giữa mọi hệ số làm giàu trung bình và giá trị tương ứng của IG đã lưu đều trong mức 0,0003. Ảnh hưởng của độ chính xác TF32 so với float32 là không đáng kể so với mức giảm ít nhất 0,35 của trung vị `rho_abs` sau ngẫu nhiên hóa.

Trong chuỗi đặt lại tham số này, thứ hạng của các mẫu khi giữ dấu nhạy với trọng số (Bảng 19). Trung vị `rho_signed` của các lớp dao động từ −0,43 đến 0,38 sau khi đặt lại head, từ −0,04 đến 0,04 ở tầng 2, từ −0,01 đến 0,02 ở tầng 1 và từ −0,01 đến 0,00 khi đặt lại stem.

Độ lớn của các mẫu vẫn giữ được một phần thứ hạng (Bảng 16). Trung vị `rho_abs` theo lớp là 0,60-0,65 sau khi đặt lại head, 0,50-0,53 tại stem và 0,50-0,65 trên tất cả các mức ngẫu nhiên hóa. Mốc chỉ dùng biên độ, không cần mô hình, cho 0,66-0,69, cao hơn mọi trung vị theo lớp sau ngẫu nhiên hóa. Như Mục 3.5 cho thấy, khi baseline bằng 0, thừa số đầu vào $x$ vẫn có mặt trong IG với mọi trọng số. Điều này phù hợp với thứ hạng quan sát được, nhưng các tương quan trên chưa cho biết biên độ giải thích bao nhiêu phần của thứ hạng. Thứ tự các ô chuyển đạo × cửa sổ theo khối lượng dương cũng ít thay đổi. Trung vị `rho_cell` theo lớp là 0,74-0,91 qua các mức ngẫu nhiên hóa và 0,81-0,89 khi chỉ dùng biên độ.

Hệ số làm giàu QRS theo lớp là 2,69-3,99 với trọng số đã huấn luyện, 2,99-3,22 với mạng hoàn toàn ngẫu nhiên và 2,46-2,83 khi chỉ dùng biên độ (Hình 13). Vì vậy, một hệ số tuyệt đối gần 3 chưa đủ để kết luận bộ phân loại đã học gì. Hai đối chứng chưa định lượng được biên độ làm tăng tỷ phần QRS của mô hình đã huấn luyện bao nhiêu, cũng chưa tách được ảnh hưởng của biên độ khỏi kiến trúc mạng. Bằng chứng bộ phân loại dựa vào QRS đến từ phép che không dùng gradient ở bước 11.

Ước lượng điểm của hệ số làm giàu QRS với trọng số đã huấn luyện cao hơn tại stem ở MI (3,99 [3,89 đến 4,10] so với 3,20 [3,11 đến 3,29]) và CD (3,51 [3,40 đến 3,61] so với 2,99 [2,91 đến 3,07]). Hai ước lượng gần nhau ở NORM (3,09 so với 3,08). Giá trị với trọng số đã huấn luyện thấp hơn ở STTC (2,85 so với 3,03) và HYP (2,69 so với 3,22). Đây là kết quả của một chuỗi ngẫu nhiên hóa. Mỗi khoảng tin cậy chỉ mô tả một mốc tham chiếu riêng nên không kiểm định chênh lệch ghép cặp.

Hệ số làm giàu QRS không thay đổi đơn điệu (Bảng 18). Trên các lớp, hệ số này dao động từ 1,75 đến 2,66 ở tầng 4, từ 1,75 đến 2,29 ở tầng 3, từ 2,11 đến 2,35 ở tầng 2, từ 2,86 đến 3,34 ở tầng 1 và từ 2,99 đến 3,22 tại stem. Ở STTC, hệ số tăng từ 2,58 tại head lên 2,66 ở tầng 4, rồi giảm xuống 1,75 ở tầng 3.

Với trọng số đã huấn luyện, hệ số làm giàu T ở NORM và một số tỷ số làm giàu ST giữa các lớp cao hơn (Bảng 17). Ở NORM, hệ số làm giàu T đạt 1,20 [1,18 đến 1,22] với trọng số đã huấn luyện, 0,90 tại stem và 1,02 khi chỉ dùng biên độ. Bước 11 cũng xác nhận vai trò của sóng T đối với NORM. Ở MI và CD, hệ số làm giàu T lần lượt là 0,48 và 0,49 với trọng số đã huấn luyện, so với 0,74 và 0,82 tại stem. Ở NORM, hệ số làm giàu ST là 0,42 với trọng số đã huấn luyện, 0,58 tại stem và 0,70 khi chỉ dùng biên độ. Với STTC, CD và HYP, tỷ số làm giàu ST so với NORM (tỷ số giữa các hệ số làm giàu trung bình) là 1,90-2,21 với trọng số đã huấn luyện, 1,29-1,34 tại stem và 1,21-1,24 khi chỉ dùng biên độ.

### 4.10 Độ bền với nhiễu (RQ3, bước 13)

Trên tập test sạch, macro AUROC đạt 0,925 và macro F1 đạt 0,741, khớp với kết quả đã báo cáo. Xác suất tính lại lệch tối đa 0,000521 so với bước 05, trong dung sai 0,001. Từ 24 xuống 12 dB, mức thay đổi tuyệt đối của macro AUROC không vượt quá 0,004 với cả ba loại nhiễu cộng. Ở 0 dB, chênh lệch so với tín hiệu sạch là −0,056 với nhiễu tĩnh, −0,014 với trôi đường nền và −0,003 với nhiễu từng đợt (Bảng 20). Mức 0 dB của nhiễu từng đợt tính trong đợt. Các đợt chiếm trung bình 0,170 tổng số mẫu và SNR trung bình trên toàn bản ghi là 7,8 dB.

Khi mất 1, 3 và 6 chuyển đạo, macro AUROC thay đổi lần lượt −0,007, −0,039 và −0,123. Với 6 chuyển đạo bị mất, macro F1 giảm nhiều hơn (−0,258). F1 tính trên quyết định ở ngưỡng cố định của bước 06, còn AUROC đo khả năng xếp hạng. Tỷ lệ quyết định ECG–lớp thay đổi so với tín hiệu sạch tăng theo mức nhiễu, đạt 0,156 với nhiễu tĩnh 0 dB và 0,229 khi mất 6 chuyển đạo.

**Bảng 20.** Hiệu năng trên tập test. Δ là giá trị sau gây nhiễu trừ giá trị sạch. Trong ngoặc vuông là khoảng tin cậy 95% từ bootstrap ghép cặp theo bệnh nhân.

| Điều kiện | Macro AUROC [KTC] | Δ macro AUROC [KTC] | Macro F1 | Δ macro F1 [KTC] | Tỷ lệ đổi quyết định |
| --- | --- | --- | --- | --- | --- |
| Sạch | 0,925 [0,918 đến 0,932] | 0,000 [0,000 đến 0,000] | 0,741 | 0,000 [0,000 đến 0,000] | 0,000 |
| Trôi đường nền 12 dB | 0,925 [0,917 đến 0,931] | −0,001 [−0,001 đến 0,000] | 0,740 | 0,000 [−0,005 đến 0,004] | 0,011 |
| Trôi đường nền 6 dB | 0,922 [0,914 đến 0,929] | −0,004 [−0,005 đến −0,002] | 0,730 | −0,011 [−0,018 đến −0,004] | 0,031 |
| Trôi đường nền 0 dB | 0,911 [0,903 đến 0,919] | −0,014 [−0,017 đến −0,011] | 0,708 | −0,032 [−0,042 đến −0,023] | 0,062 |
| Nhiễu tĩnh 12 dB | 0,922 [0,914 đến 0,929] | −0,004 [−0,005 đến −0,002] | 0,734 | −0,007 [−0,013 đến −0,001] | 0,026 |
| Nhiễu tĩnh 6 dB | 0,911 [0,902 đến 0,918] | −0,015 [−0,018 đến −0,011] | 0,701 | −0,040 [−0,050 đến −0,029] | 0,069 |
| Nhiễu tĩnh 0 dB | 0,870 [0,859 đến 0,880] | −0,056 [−0,064 đến −0,048] | 0,608 | −0,133 [−0,150 đến −0,117] | 0,156 |
| Nhiễu từng đợt 12 dB | 0,925 [0,917 đến 0,931] | −0,001 [−0,001 đến 0,000] | 0,739 | −0,001 [−0,005 đến 0,002] | 0,008 |
| Nhiễu từng đợt 6 dB | 0,924 [0,916 đến 0,930] | −0,002 [−0,002 đến −0,001] | 0,736 | −0,005 [−0,008 đến 0,000] | 0,013 |
| Nhiễu từng đợt 0 dB | 0,922 [0,914 đến 0,929] | −0,003 [−0,004 đến −0,002] | 0,736 | −0,005 [−0,011 đến 0,001] | 0,022 |
| Mất 1 chuyển đạo | 0,919 [0,911 đến 0,926] | −0,007 [−0,010 đến −0,004] | 0,725 | −0,016 [−0,025 đến −0,006] | 0,039 |
| Mất 3 chuyển đạo | 0,886 [0,877 đến 0,895] | −0,039 [−0,045 đến −0,033] | 0,659 | −0,081 [−0,097 đến −0,064] | 0,100 |
| Mất 6 chuyển đạo | 0,802 [0,790 đến 0,814] | −0,123 [−0,134 đến −0,112] | 0,483 | −0,258 [−0,278 đến −0,237] | 0,229 |

Trên 200 cặp ECG–lớp dương thật khi tín hiệu sạch (40 cặp mỗi lớp), thứ hạng độ lớn IG theo mẫu thay đổi ngay cả khi hiệu năng phân loại thay đổi ít (Bảng 21). Với nhiễu tĩnh 12 dB, macro AUROC thay đổi −0,004. Trung vị tương quan Spearman giữa bản đồ sạch và bản đồ nhiễu dao động từ 0,48 đến 0,56 giữa các lớp khi xét độ lớn IG theo mẫu (ρ<sub>abs</sub>), và từ 0,95 đến 0,97 khi xét tỷ phần IG dương theo ô chuyển đạo × cửa sổ tính từ đỉnh R (ρ<sub>cell</sub>). Ở 0 dB với nhiễu tĩnh, các khoảng tương ứng là 0,17 đến 0,24 và 0,70 đến 0,80. Thay đổi trung vị của tỷ phần IG dương trong cửa sổ QRS là −0,20 đến −0,10. Khi mất 6 chuyển đạo, trung vị ρ<sub>cell</sub> chỉ còn 0,28 đến 0,38.

Với nhiễu từng đợt ở 0 dB, IG dương tập trung vào các mẫu trong đợt. Hệ số làm giàu là tỷ phần IG dương trong đợt chia cho tỷ phần mẫu thuộc đợt. Dùng cùng mặt nạ, trung vị theo lớp là 1,33 đến 1,57 trên bản đồ nhiễu và 0,95 đến 1,02 trên bản đồ sạch. Hình 14 cho thấy hiệu năng và độ ổn định IG ở từng mức nhiễu.

**Bảng 21.** Độ ổn định của IG trên tập test. Mỗi ô cho biết khoảng từ trung vị thấp nhất đến trung vị cao nhất giữa các lớp (40 cặp mỗi lớp). Δ tỷ phần QRS được tính bằng tỷ phần sau gây nhiễu trừ tỷ phần sạch.

| Điều kiện | ρ<sub>abs</sub> | ρ<sub>cell</sub> | Δ tỷ phần QRS | Làm giàu trong đợt (sạch) | Làm giàu trong đợt (nhiễu) |
| --- | --- | --- | --- | --- | --- |
| Trôi đường nền 12 dB | 0,65 đến 0,72 | 0,94 đến 0,97 | −0,03 đến −0,02 | — | — |
| Trôi đường nền 6 dB | 0,46 đến 0,55 | 0,83 đến 0,91 | −0,08 đến −0,06 | — | — |
| Trôi đường nền 0 dB | 0,30 đến 0,41 | 0,68 đến 0,82 | −0,16 đến −0,10 | — | — |
| Nhiễu tĩnh 12 dB | 0,48 đến 0,56 | 0,95 đến 0,97 | −0,04 đến −0,03 | — | — |
| Nhiễu tĩnh 6 dB | 0,31 đến 0,39 | 0,84 đến 0,91 | −0,10 đến −0,08 | — | — |
| Nhiễu tĩnh 0 dB | 0,17 đến 0,24 | 0,70 đến 0,80 | −0,20 đến −0,10 | — | — |
| Nhiễu từng đợt 12 dB | 0,89 đến 0,91 | 0,99 đến 1,00 | −0,01 đến 0,00 | 0,95 đến 1,02 | 1,02 đến 1,15 |
| Nhiễu từng đợt 6 dB | 0,85 đến 0,88 | 0,98 đến 0,99 | −0,02 đến −0,01 | 0,95 đến 1,02 | 1,14 đến 1,31 |
| Nhiễu từng đợt 0 dB | 0,80 đến 0,84 | 0,95 đến 0,97 | −0,04 đến −0,03 | 0,95 đến 1,02 | 1,33 đến 1,57 |
| Mất 1 chuyển đạo | 0,71 đến 0,75 | 0,83 đến 0,85 | 0,00 đến 0,01 | — | — |
| Mất 3 chuyển đạo | 0,47 đến 0,49 | 0,53 đến 0,59 | −0,03 đến 0,02 | — | — |
| Mất 6 chuyển đạo | 0,23 đến 0,29 | 0,28 đến 0,38 | −0,04 đến 0,03 | — | — |

![Hình 14](figures/results/test_robustness.png)

*Hình 14. Trên tập test, các ô lần lượt biểu diễn macro AUROC theo SNR cho ba loại nhiễu cộng, macro AUROC theo số chuyển đạo bị mất, tỷ lệ đổi quyết định theo điều kiện và trung vị tương quan Spearman của độ lớn IG theo lớp và điều kiện.*

Trên ECG không thêm nhiễu, macro AUROC là 0,921 ở 513 ECG có ít nhất một nhãn nhiễu do người chú giải PTB-XL gán và 0,927 ở 1.645 ECG không có nhãn nhiễu. Chênh lệch là −0,006 [−0,025 đến 0,011]. So với nhóm không có nhãn nhiễu, chênh lệch là −0,001 [−0,022 đến 0,021] với nhãn trôi đường nền, −0,008 [−0,034 đến 0,013] với nhãn nhiễu tĩnh và −0,025 [−0,105 đến 0,031] với nhãn nhiễu từng đợt. Mọi khoảng tin cậy của chênh lệch đều chứa 0. Chỉ 2 ECG có nhãn `electrodes_problems` nên nhóm này không được đánh giá. Các nhãn của người chú giải khác với cờ QC của bước 02. Một ECG có thể mang nhiều nhãn nên các nhóm theo từng nhãn chồng lấp nhau, nhưng mỗi nhóm đều được so với cùng nhóm ECG không có nhãn. Thành phần ca bệnh giữa các nhóm khác nhau nên so sánh này chỉ mang tính mô tả.

### 4.11 Phân tích

**(a) Vai trò của QRS và tỷ phần IG ở QRS.** QRS có hệ số làm giàu 2,7-4,0 ở mọi lớp, kể cả NORM. IG với baseline 0 ưu tiên mẫu có biên độ cao (Mục 3.5), phù hợp với quan sát của Gumpfer và cộng sự [23] về các phương pháp dùng gradient trên PTB-XL. Bước 11 xác nhận bộ phân loại dựa vào QRS dù phép thử không dùng gradient. Hệ số làm giàu QRS đạt 2,99-3,22 với mạng hoàn toàn ngẫu nhiên và 2,46-2,83 với riêng biên độ (Mục 4.9). Do đó, giá trị tuyệt đối gần 3 chưa chứng minh được mô hình đã học đặc trưng này. So với mạng ngẫu nhiên, ước lượng điểm của mạng đã huấn luyện cao hơn ở MI và CD, gần bằng ở NORM và thấp hơn ở STTC và HYP. Cả hai đối chứng đều chưa tách được biên độ khỏi kiến trúc mạng hoặc định lượng được mức biên độ làm tăng tỷ phần QRS sau huấn luyện.

**(b) Đặc điểm riêng của từng lớp thể hiện qua đối chiếu.** Tỷ phần IG dương ở ST của MI gấp 1,36 lần NORM. Tỷ số tương ứng là 2,08 cho STTC, 2,12 cho CD và 2,34 cho HYP (các tỷ phần là 0,080, 0,123, 0,125 và 0,138, so với 0,059 ở NORM). Tỷ phần T cao nhất ở NORM (0,300), thấp nhất ở MI (0,128) và CD (0,131). Tỷ phần P cao nhất ở CD (0,099 so với 0,075 ở NORM). Trong mỗi lớp, ST có hệ số làm giàu dưới mức trung tính (E < 1). Tuy nhiên, tỷ phần ST của STTC, CD và HYP cao gấp khoảng 2 lần NORM. Chỉ riêng hệ số làm giàu tuyệt đối $E_{\mathrm{ST}}$ < 1 chưa cho biết bộ phân loại có bỏ qua đoạn ST hay không. So sánh giữa các lớp mô tả cách phân bố khối lượng IG dương. Để kiểm tra dự đoán thay đổi thế nào, chúng tôi che ST hoặc T ở mọi nhịp (Mục 4.8) và không tìm thấy bằng chứng cho thấy bộ phân loại dựa vào cửa sổ nào trong hai cửa sổ này khi dự đoán STTC. Tỷ số làm giàu ST của STTC, CD và HYP so với NORM là 1,90-2,21 với trọng số đã huấn luyện, 1,29-1,34 tại stem và 1,21-1,24 khi chỉ dùng biên độ. Tỷ số giữa các tỷ phần ST (2,08-2,34, tỷ số của $s$) khác tỷ số giữa các hệ số làm giàu (1,90-2,21, tỷ số của $E_{\mathrm{ST}}$) vì tỷ phần thời gian ST τ khác nhau giữa các lớp (0,142 ở NORM và 0,149-0,155 ở STTC, CD và HYP, Bảng 11).

**(c) Những điểm phù hợp với tiêu chuẩn ECG khi đối chiếu các lớp**
- *HYP.* Ba chuyển đạo nổi bật nhất là V5, V1 và V6. Tiêu chuẩn điện thế Sokolow-Lyon dùng tổng biên độ sóng S ở V1 và sóng R ở V5 hoặc V6 để đánh giá phì đại thất trái [41]. Mức giảm vượt đối chứng ở QRS phù hợp với tiêu chuẩn này (2,87 [2,64 đến 3,13] khi điền 0 và 2,77 [2,49 đến 3,02] khi nội suy). ST và T đều có chênh lệch âm (với hai cách điền tương ứng, ST là −0,29 và −0,60, T là −1,01 và −1,36). Phép che do đó không ủng hộ cách diễn giải tỷ phần IG ở ST và T là biểu hiện của kiểu quá tải thất (strain).
- *CD.* V1 là chuyển đạo quan trọng để phân biệt blốc nhánh phải và trái. III và aVF cho thấy các biến đổi trục điện tim, chẳng hạn trong blốc phân nhánh trái trước. Đường cong theo nhịp ở CD rộng nhất (cao hơn nửa cực đại từ −20 đến +40 ms), phù hợp với QRS kéo dài. CD cũng có tỷ phần P lớn nhất, hợp lý trong bối cảnh rối loạn dẫn truyền nhĩ thất. Tuy nhiên, tín hiệu từ cửa sổ P còn yếu (E = 0,72).
- *MI.* MI tập trung mạnh nhất ở QRS (E = 3,99, chiếm 58% IG dương). Tính trên toàn chuyển đạo, V1 và V5 có tỷ phần lớn nhất, sau đó là aVL và aVF. Trong các ô chuyển đạo × cửa sổ, III-QRS đứng thứ ba. Các chuyển đạo này bao phủ vùng trước, bên và dưới. Phân bố đó phù hợp với sóng Q và biến đổi QRS của nhồi máu cơ tim đã hình thành, thường gặp trong PTB-XL. Mô hình ít dựa vào ST để nhận diện MI (E = 0,51, tỷ số giữa các tỷ phần là 1,36 và tỷ số giữa các hệ số làm giàu là 1,22 so với NORM). Chỉ QRS có mức giảm vượt đối chứng dương (1,53 khi điền 0 và 1,65 khi nội suy). Các đối chứng khớp thời gian của QRS chỉ làm logit giảm rất ít (0,04 và 0,12). Khi điền 0, che ST hoặc T làm logit MI tăng nhẹ (mức giảm thô lần lượt là −0,28 và −0,44). Kết quả phù hợp với nhồi máu đã hình thành có sóng Q và không ủng hộ cách diễn giải ST là bằng chứng của thiếu máu cục bộ cấp.
- *NORM.* Chỉ NORM có cửa sổ T được làm giàu (1,20, với đỉnh phụ ở +260 ms). Tỷ phần theo chuyển đạo cao nhất ở V5, aVR và V6. Che T ở mọi nhịp xác nhận vai trò của sóng T. Mức giảm vượt đối chứng là 2,25 [2,17 đến 2,33] khi điền 0 và 2,88 [2,74 đến 3,01] khi nội suy. Điều này gợi ý mô hình nhận biết ECG bình thường một phần nhờ sóng T dương, hình dạng rõ ở các chuyển đạo bên và QRS thường âm ở aVR. Bằng chứng về tính bình thường này có thể hữu ích khi sàng lọc suy tim vì ECG bình thường làm giảm khả năng suy tim [1]. Ứng dụng này cần được đánh giá trên một quần thể có nhãn suy tim vì PTB-XL không có nhãn suy tim.
- *STTC.* Đây là lớp ít phù hợp nhất với tiêu chuẩn ECG. Lớp được xác định bởi biến đổi ST và T, nhưng 41% IG dương nằm trong QRS. Cả $E_{\mathrm{ST}}$ = 0,80 và $E_{\mathrm{T}}$ = 0,89 đều dưới 1. IG có đỉnh phụ ở +190 ms và tỷ số giữa tỷ phần ST của STTC và NORM là 2,08. Tuy vậy, che ST hoặc T ở mọi nhịp làm logit STTC giảm ít hơn khi che cùng thời lượng ở vị trí khác (Bảng 14). Chỉ QRS có mức giảm vượt đối chứng dương (1,38 khi điền 0 và 0,98 khi nội suy). Kết quả không ủng hộ giả thuyết rằng sự phụ thuộc của IG vào biên độ đã che khuất bằng chứng từ ST biên độ thấp. Mô hình chủ yếu dựa vào QRS, có thể vì biến đổi QRS thường đi kèm biến đổi ST-T. Đây có thể là một lối tắt của mô hình. Trong năm lớp, STTC có căn cứ sinh lý yếu nhất.

**(d) Tác động cục bộ nhỏ nhưng có ý nghĩa thống kê.** Che một cửa sổ 0,5 giây chỉ làm xác suất giảm trung bình 2,8 điểm phần trăm. Một ECG 10 giây chứa khoảng 12 nhịp nên các nhịp còn lại vẫn mang thông tin tương tự. Bước 11 loại bỏ sự lặp lại này bằng cách che QRS ở mọi nhịp. Khi điền 0, mức giảm thô 1,57-4,09 ở bước này có đơn vị logit, còn mức giảm 0,028 ở bước 08 có đơn vị xác suất.

**(e) Ý nghĩa đối với báo cáo dựa trên bằng chứng.** Nếu đưa thẳng bản đồ IG thô vào mô hình ngôn ngữ làm "bằng chứng", báo cáo sẽ viện dẫn QRS cho mọi lớp. Mỗi nhận định cần (i) đối chiếu với NORM hoặc một quần thể ghép tương ứng, (ii) tổng hợp qua các nhịp và bệnh nhân và (iii) chỉ được chấp nhận sau khi phép che xác nhận. Vì QRS vẫn làm giàu mạnh ngay cả khi không có trọng số đã huấn luyện, báo cáo chỉ nên viện dẫn một vùng làm bằng chứng cho dự đoán khi phép che xác nhận sự khác biệt đó.

**(f) Cách đọc mức giảm vượt đối chứng âm.** Phép dịch vòng có thể đưa một mặt nạ đối chứng ngắn sang sóng khác, kể cả QRS. Chênh lệch âm nghĩa là tính trung bình, che vùng đích làm logit giảm ít hơn khi đặt cùng mặt nạ ở vị trí khác trong chu kỳ. Kết quả này chưa chứng minh sóng đó gây bất lợi cho dự đoán lớp. Tín hiệu sau khi che nằm ngoài phân phối. Trong từng lớp, hai cách điền xác định cùng các cửa sổ cho chênh lệch dương. Ở mọi lớp, QRS đứng đầu về mức giảm vượt đối chứng trên một đơn vị thời gian. Sự đồng thuận này làm giảm, nhưng chưa loại trừ, lo ngại về ảnh hưởng của cách điền.

**(g) Nhiễu và cách tổng hợp bằng chứng.** Với RQ3, ở mức nhiễu tĩnh 12 dB, thứ hạng tỷ phần theo ô chuyển đạo × cửa sổ ổn định hơn thứ hạng theo từng mẫu. Ở 0 dB, IG dương tập trung vào các mẫu nằm trong đợt nhiễu. Vì vậy, báo cáo nên viện dẫn bằng chứng đã được tổng hợp theo cửa sổ và xác nhận bằng phép che. Vị trí đỉnh trên một bản đồ nhiệt có thể thay đổi khi có nhiễu.

---

## 5. Kết luận

ResNet1D chuẩn đạt hiệu năng ngang mức benchmark trên PTB-XL (macro AUROC test 0,925). Phân tích IG trên toàn bộ tập validation với trọng số theo bệnh nhân mang lại năm kết quả. (1) IG cục bộ trung thực ở mức yếu. Che cửa sổ có attribution cao nhất làm đầu ra giảm gấp 2,3 lần đối chứng. (2) Mọi lớp tập trung attribution ở QRS, nơi IG với baseline 0 ưu tiên mẫu biên độ cao. (3) Khác biệt giữa các lớp tái hiện các chuyển đạo Sokolow-Lyon trong phì đại thất và phân bố ở V1 cùng các chuyển đạo dưới trong rối loạn dẫn truyền. (4) Phép che độc lập với gradient xác nhận vai trò của QRS ở mọi lớp và vai trò của sóng T riêng ở NORM. Ở STTC, che ST hoặc T làm logit giảm ít hơn đối chứng khớp thời gian, nên nguồn bằng chứng chính vẫn là QRS. (5) QRS cũng làm giàu mạnh ở mạng hoàn toàn ngẫu nhiên và khi chỉ dùng biên độ. Với trọng số đã huấn luyện, hệ số làm giàu T của NORM và tỷ số làm giàu ST của STTC, CD và HYP so với NORM cao hơn cả hai đối chứng. Vì vậy, bản đồ attribution cung cấp *giả thuyết* về cách mô hình hoạt động. Chỉ sau khi tổng hợp, đối chiếu và kiểm tra bằng cách gây nhiễu, các giả thuyết mới trở thành *bằng chứng*. Với nhiễu tĩnh 12 dB, thứ hạng tỷ phần IG theo ô chuyển đạo × cửa sổ ổn định hơn thứ hạng độ lớn IG theo từng mẫu.

### Hạn chế

- **Một lần chạy, một kiến trúc, một tần số lấy mẫu.** Chúng tôi huấn luyện ResNet1D một lần với seed 42 trên tín hiệu 100 Hz. Ở 100 Hz, QRS trải dài khoảng 8-11 mẫu. Cần lặp lại với các seed khác và dữ liệu 500 Hz.
- **Nhãn.** Nhãn PTB-XL là chú thích, chưa phải chẩn đoán đã xác nhận. Theo quyết định D1, nghiên cứu tính cả các mã có độ tin cậy bằng 0.
- **Cửa sổ cố định.** Cửa sổ quanh R không xác định ranh giới sóng. Vị trí cửa sổ so với sóng thật thay đổi theo độ rộng QRS, khoảng PR và nhịp tim. Trong các bản ghi CD có QRS rộng, một phần QRS rơi vào cửa sổ ST. Xác định ranh giới sóng bằng phương pháp đã được thẩm định, chẳng hạn trên LUDB [42], sẽ làm bản đồ chính xác hơn.
- **Chỉ xét IG dương với một baseline.** Chúng tôi chưa phân tích bằng chứng âm. Baseline khác hoặc phương pháp khác, chẳng hạn baseline bất biến với phép dịch [36] hay các biến thể LRP [23], có thể phân bố attribution khác đi.
- **Tập validation.** Bản đồ dùng chính tập validation đã dùng để chọn checkpoint và ngưỡng. Cách làm này không gây rò rỉ thông tin vào mô hình, nhưng bản đồ mô tả mô hình trên chính tập đã dùng để tinh chỉnh.
- **Thiếu nhãn suy tim.** PTB-XL không có nhãn suy tim hoặc phân suất tống máu nên mối liên hệ với suy tim là gián tiếp.
- **Phép che.** Đầu vào bị che nằm ngoài phân phối. Mặt nạ đối chứng dịch vòng có thể trùng sóng khác, kể cả QRS. Mức giảm logit chưa được hiệu chuẩn để so sánh giữa các lớp.
- **Ngẫu nhiên hóa tham số.** Chúng tôi chỉ chạy một chuỗi ngẫu nhiên hóa với seed cố định. Chưa đặt lại từng tầng độc lập hoặc chạy lặp lại chuỗi. Mỗi khoảng tin cậy chỉ mô tả một mốc tham chiếu.
- **Độ bền với nhiễu.** Chúng tôi thử nhiễu tổng hợp với một seed cho mỗi mức. Nhiễu điện lưới và bản ghi nhiễu cơ hoặc nhiễu do điện cực chuyển động nằm ngoài phạm vi phép thử. Độ ổn định của IG được đánh giá trên 40 cặp dương thật khi tín hiệu sạch cho mỗi lớp. So sánh theo nhãn nhiễu của người chú giải PTB-XL chỉ mang tính mô tả.

---

## 6. Hướng nghiên cứu tiếp theo

1. **Mở rộng phép kiểm tra bằng ngẫu nhiên hóa tham số.**
   - Đã hoàn tất chuỗi ngẫu nhiên hóa tích lũy [19] và mốc tham chiếu biên độ không dùng mô hình ($|x|$) (Mục 4.9).
   - Lặp lại chuỗi với các seed khác, ngẫu nhiên hóa từng tầng độc lập và thực hiện cùng phép kiểm tra với các baseline IG khác.
2. **Độ bền (hướng 2 trong đề cương).** Thử nhiễu ghi thực tế, gồm bản ghi nhiễu cơ và nhiễu do điện cực chuyển động từ MIT-BIH Noise Stress Test Database. Đánh giá nhiễu điện lưới ở tần số lấy mẫu 500 Hz và so sánh huấn luyện có và không bổ sung nhiễu.
3. **Cải thiện baseline và cửa sổ.** So sánh baseline 0 với baseline bất biến với phép dịch [36], baseline làm trơn hoặc dựa trên nhịp trung vị, và phương pháp expected gradients (gradient kỳ vọng). Thay cửa sổ cố định bằng bộ xác định ranh giới sóng đã được thẩm định trên LUDB [42].
4. **Thống kê.** Dùng ít nhất năm seed, tính khoảng tin cậy bootstrap cho các chỉ số và dùng kiểm định DeLong để so sánh mô hình. Đánh giá bộ phân loại trên dữ liệu 500 Hz và các quần thể độc lập, chẳng hạn dữ liệu Ningbo/Chapman.
5. **Mở rộng sang suy tim.** Tinh chỉnh hoặc đánh giá thông tin mà bộ mã hóa đã học trên dữ liệu có nhãn siêu âm tim, chẳng hạn bộ EchoNext đã công bố [3] hoặc MIMIC-IV-ECG liên kết với báo cáo siêu âm tim. Báo cáo kết quả phát hiện LVEF ≤ 40% và kiểm tra khả năng áp dụng bản đồ đối chiếu sang bài toán mới, chẳng hạn bằng chứng MI và HYP là bệnh lý nền của suy tim.
6. **Tạo báo cáo dựa trên bằng chứng.** Dùng bằng chứng có cấu trúc đã được kiểm chứng thay cho bản đồ nhiệt thô khi tạo báo cáo. Mỗi nhận định đề xuất nêu chuyển đạo, cửa sổ, chiều tác động và mức tương phản với NORM, kèm hệ số làm giàu, khoảng bootstrap và kết quả che ở bước 11. Chỉ những nhận định vượt ngưỡng mới được đưa vào mẫu báo cáo hoặc mô hình ngôn ngữ. Theo hướng tiếp cận của GEM [17], đánh giá cả độ chính xác lâm sàng lẫn độ trung thực của báo cáo, đồng thời kiểm tra tác động khi gây nhiễu vùng được viện dẫn.
7. **Ứng dụng tương tác.** Trình xem Streamlit (sản phẩm số 4 của đề cương) hiển thị ECG được chọn, xác suất và ngưỡng từng lớp, lớp phủ IG tùy chọn cho lớp đang xem và bằng chứng hiện có của nhóm theo từng cửa sổ, gồm kết quả phép che. Có thể đánh giá với người đọc xem họ có phân biệt được đỉnh trên bản đồ nhiệt riêng lẻ với cửa sổ đã được phép che xác nhận hay không.

---

## Tài liệu tham khảo

Các tài liệu [3], [8]-[12], [14]-[17], [22]-[23], [28], [35] và [36] đã được đối chiếu với hồ sơ của tạp chí, arXiv, PubMed hoặc hội nghị vào ngày 2026-11-30 về nhan đề, tác giả đầu, nơi công bố và năm. Cụm "et al." chỉ các đồng tác giả chưa được kiểm tra. Những tài liệu còn lại là các công trình quen thuộc, được trích theo hồ sơ thư mục. Cần đối chiếu với nhà xuất bản trước khi nộp bài.

1. McDonagh TA, Metra M, Adamo M, et al. 2021 ESC Guidelines for the diagnosis and treatment of acute and chronic heart failure. *Eur Heart J.* 2021;42(36):3599-3726.
2. Attia ZI, Kapa S, Lopez-Jimenez F, et al. Screening for cardiac contractile dysfunction using an artificial intelligence-enabled electrocardiogram. *Nat Med.* 2019;25:70-74.
3. Poterucha TJ, Elias P, et al. Detecting structural heart disease from electrocardiograms using AI. *Nature.* 2025;644:221-230. doi:10.1038/s41586-025-09227-0.
4. Hannun AY, Rajpurkar P, Haghpanahi M, et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. *Nat Med.* 2019;25:65-69.
5. Ribeiro AH, Ribeiro MH, Paixão GMM, et al. Automatic diagnosis of the 12-lead ECG using a deep neural network. *Nat Commun.* 2020;11:1760.
6. Wagner P, Strodthoff N, Bousseljot RD, et al. PTB-XL, a large publicly available electrocardiography dataset. *Sci Data.* 2020;7:154.
7. Strodthoff N, Wagner P, Schaeffter T, Samek W. Deep learning for ECG analysis: benchmarks and insights from PTB-XL. *IEEE J Biomed Health Inform.* 2021;25(5):1519-1528. Benchmark values from Table II of arXiv:2004.13701.
8. Li J, …, Hong S, et al. An electrocardiogram foundation model built on over 10 million recordings. *NEJM AI.* 2025;2(7). doi:10.1056/AIoa2401033.
9. McKeen K, Masood S, Toma A, Rubin B, Wang B. ECG-FM: an open electrocardiogram foundation model. *JAMIA Open.* 2025;8(5):ooaf122. doi:10.1093/jamiaopen/ooaf122.
10. Coppola E, et al. HuBERT-ECG as a self-supervised foundation model for broad and scalable cardiac applications. *medRxiv.* 2024. doi:10.1101/2024.11.14.24317328.
11. Al-Masud MA, Lopez Alcaraz JM, Strodthoff N. Benchmarking ECG foundational models: a reality check across clinical tasks. *ICLR.* 2026. arXiv:2509.25095.
12. Coppola E, Fiorini S, Liò P, Savardi M, Signoroni A. An ECG foundation model for zero-shot transfer from hospital to point-of-care devices. arXiv:2608.03690. 2026.
13. European Parliament and Council. Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). *Off J Eur Union.* 12 July 2024.
14. Wan Z, et al. MEIT: multi-modal electrocardiogram instruction tuning on large language models for report generation. arXiv:2403.04945. 2024.
15. Zhao Y, et al. ECG-Chat: a large ECG-language model for cardiac disease diagnosis. arXiv:2408.08849. 2024.
16. Liu R, et al. Teach multimodal LLMs to comprehend electrocardiographic images. arXiv:2410.19008. 2024.
17. Lan X, et al. GEM: empowering MLLM for grounded ECG understanding with time series and images. *NeurIPS.* 2025. arXiv:2503.06073.
18. Sundararajan M, Taly A, Yan Q. Axiomatic attribution for deep networks. *Proc ICML.* 2017:3319-3328.
19. Adebayo J, Gilmer J, Muelly M, Goodfellow I, Hardt M, Kim B. Sanity checks for saliency maps. *NeurIPS.* 2018.
20. Sturmfels P, Lundberg S, Lee SI. Visualizing the impact of feature attribution baselines. *Distill.* 2020. doi:10.23915/distill.00022.
21. Kindermans PJ, Hooker S, Adebayo J, et al. The (un)reliability of saliency methods. In: *Explainable AI: Interpreting, Explaining and Visualizing Deep Learning.* LNCS 11700. Springer; 2019:267-280.
22. Arends et al. Signal or noise? Evaluating commonly used attribution methods for explaining deep neural networks in electrocardiogram classification. *Eur Heart J Digit Health.* 2026;7(3). doi:10.1093/ehjdh/ztag038.
23. Gumpfer N, Guckert M, Sossalla S, Aßmus B, Hannig J. Beyond local inspection: global, guideline-grounded evaluation of post-hoc XAI methods for ECG classification. arXiv:2607.24035. 2026.
24. Ghassemi M, Oakden-Rayner L, Beam AL. The false hope of current approaches to explainable artificial intelligence in health care. *Lancet Digit Health.* 2021;3(11):e745-e750.
25. Doshi-Velez F, Kim B. Towards a rigorous science of interpretable machine learning. arXiv:1702.08608. 2017.
26. Mehari T, Strodthoff N. Self-supervised representation learning from 12-lead ECG data. *Comput Biol Med.* 2022;141:105114.
27. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *Proc CVPR.* 2016:770-778.
28. Filice F, De Rose E, Bartucci S, Calimeri F, Perri S. Looking beyond accuracy: a holistic benchmark of ECG foundation models. arXiv:2601.21830. 2026.
29. Simonyan K, Vedaldi A, Zisserman A. Deep inside convolutional networks: visualising image classification models and saliency maps. *ICLR Workshop.* 2014.
30. Selvaraju RR, Cogswell M, Das A, et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. *Proc ICCV.* 2017:618-626.
31. Bach S, Binder A, Montavon G, Klauschen F, Müller KR, Samek W. On pixel-wise explanations for non-linear classifier decisions by layer-wise relevance propagation. *PLoS One.* 2015;10(7):e0130140.
32. Zeiler MD, Fergus R. Visualizing and understanding convolutional networks. *ECCV.* 2014:818-833.
33. Hooker S, Erhan D, Kindermans PJ, Kim B. A benchmark for interpretability methods in deep neural networks. *NeurIPS.* 2019.
34. Suh et al. Evaluating feature attribution methods for electrocardiogram. arXiv:2211.12702. 2022.
35. Wagner P, Mehari T, Haverkamp W, Strodthoff N. Explaining deep learning for ECG analysis: building blocks for auditing and knowledge discovery. *Comput Biol Med.* 2024;176:108525. doi:10.1016/j.compbiomed.2024.108525.
36. Getnet Y, Tasissa A, Dargie W. Shift-invariant feature attribution in the application of wireless electrocardiograms. arXiv:2603.20462. 2026.
37. Kokhlikyan N, Miglani V, Martin M, et al. Captum: a unified and generic model interpretability library for PyTorch. arXiv:2009.07896. 2020.
38. Efron B, Tibshirani RJ. *An Introduction to the Bootstrap.* Chapman & Hall; 1993.
39. Wilcoxon F. Individual comparisons by ranking methods. *Biometrics Bull.* 1945;1(6):80-83.
40. Holm S. A simple sequentially rejective multiple test procedure. *Scand J Stat.* 1979;6(2):65-70.
41. Sokolow M, Lyon TP. The ventricular complex in left ventricular hypertrophy as obtained by unipolar precordial and limb leads. *Am Heart J.* 1949;37(2):161-186.
42. Kalyakulina AI, et al. LUDB: a new open-access validation tool for electrocardiogram delineation algorithms. *IEEE Access.* 2020;8:186181-186190.

---

## Phụ lục

### A. Lịch sử huấn luyện

**Bảng A1.** Các chỉ số huấn luyện và validation theo epoch.

| Epoch | Hàm mất mát huấn luyện | Hàm mất mát validation | Macro AUROC validation | Macro AUPRC validation | Tốc độ học |
| --- | --- | --- | --- | --- | --- |
| 1 | 0,3491 | 0,3128 | 0,9018 | 0,7671 | 0,001 |
| 2 | 0,2985 | 0,3247 | 0,9072 | 0,7787 | 0,001 |
| 3 | 0,2800 | 0,3025 | 0,9149 | 0,7944 | 0,001 |
| 4 | 0,2721 | 0,2813 | 0,9224 | 0,8061 | 0,001 |
| 5 | 0,2625 | 0,3023 | 0,9155 | 0,7938 | 0,001 |
| 6 | 0,2559 | 0,3074 | 0,9180 | 0,7953 | 0,001 |
| 7 | 0,2503 | 0,2936 | 0,9223 | 0,7993 | 0,001 |
| 8 | 0,2452 | 0,2833 | 0,9243 | 0,8111 | 0,001 |
| 9 | 0,2388 | 0,2797 | 0,9278 | 0,8142 | 0,001 |
| 10 | 0,2356 | 0,2895 | 0,9227 | 0,8035 | 0,001 |
| 11 | 0,2291 | 0,2873 | 0,9251 | 0,8088 | 0,001 |
| **12** | **0,2229** | **0,2763** | **0,9304** | **0,8198** | **0,001** |
| 13 | 0,2177 | 0,2984 | 0,9269 | 0,8118 | 0,001 |
| 14 | 0,2134 | 0,2854 | 0,9226 | 0,8086 | 0,001 |
| 15 | 0,2072 | 0,3006 | 0,9203 | 0,8012 | 0,001 |
| 16 | 0,2012 | 0,2978 | 0,9253 | 0,8092 | 0,001 |
| 17 | 0,1694 | 0,3149 | 0,9221 | 0,8057 | 0,0005 |
| 18 | 0,1554 | 0,3255 | 0,9205 | 0,8008 | 0,0005 |
| 19 | 0,1426 | 0,3703 | 0,9132 | 0,7869 | 0,0005 |
| 20 | 0,1325 | 0,3818 | 0,9130 | 0,7849 | 0,0005 |
| 21 | 0,0926 | 0,4314 | 0,9099 | 0,7836 | 0,00025 |
| 22 | 0,0728 | 0,4776 | 0,9103 | 0,7840 | 0,00025 |

### B. Hệ số làm giàu trong nhóm được dự đoán dương

**Bảng B1.** Hệ số làm giàu theo cửa sổ trong nhóm được dự đoán dương, tính theo bệnh nhân.

| Lớp | P | PR | QRS | ST | T | khác |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | 0,53 | 0,68 | 3,04 | 0,42 | 1,20 | 0,43 |
| MI | 0,48 | 0,90 | 3,99 | 0,51 | 0,47 | 0,35 |
| STTC | 0,60 | 0,82 | 2,76 | 0,81 | 0,89 | 0,39 |
| CD | 0,75 | 0,69 | 3,47 | 0,82 | 0,50 | 0,41 |
| HYP | 0,70 | 0,61 | 2,54 | 0,96 | 0,91 | 0,51 |

Các chuyển đạo có tỷ phần cao nhất trong nhóm được dự đoán dương gồm V5, aVR, V6 ở NORM, V5, V1, aVL ở MI, V2, V3, V5 ở STTC, V1, aVF, III ở CD và V5, V1, V6 ở HYP.

### C. Tỷ phần theo chuyển đạo trong nhóm dương thật

**Bảng C1.** Tỷ phần IG dương theo chuyển đạo trong nhóm dương thật, tính theo bệnh nhân.

| Lớp | I | II | III | aVR | aVL | aVF | V1 | V2 | V3 | V4 | V5 | V6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 0,069 | 0,100 | 0,042 | 0,105 | 0,051 | 0,070 | 0,068 | 0,101 | 0,081 | 0,080 | 0,129 | 0,104 |
| MI | 0,063 | 0,079 | 0,087 | 0,057 | 0,091 | 0,091 | 0,111 | 0,090 | 0,069 | 0,078 | 0,111 | 0,074 |
| STTC | 0,064 | 0,089 | 0,061 | 0,088 | 0,068 | 0,077 | 0,093 | 0,111 | 0,088 | 0,070 | 0,098 | 0,093 |
| CD | 0,059 | 0,093 | 0,104 | 0,060 | 0,079 | 0,105 | 0,136 | 0,101 | 0,075 | 0,050 | 0,073 | 0,065 |
| HYP | 0,060 | 0,080 | 0,061 | 0,071 | 0,068 | 0,071 | 0,121 | 0,085 | 0,075 | 0,070 | 0,138 | 0,100 |

### D. Các nhóm trên tập test (AUROC)

**Bảng D1.** AUROC trên tập test theo giới và nhóm tuổi trong từng superclass.

| Lớp | Nam | Nữ | < 40 | 40-59 | 60-79 | ≥ 80 |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | 0,948 | 0,940 | 0,883 | 0,924 | 0,938 | 0,919 |
| MI | 0,934 | 0,914 | 0,962 | 0,938 | 0,896 | 0,886 |
| STTC | 0,943 | 0,919 | 0,944 | 0,938 | 0,925 | 0,877 |
| CD | 0,932 | 0,908 | 0,855 | 0,910 | 0,921 | 0,928 |
| HYP | 0,900 | 0,909 | 0,969 | 0,904 | 0,907 | 0,821 |

Bốn nhóm tuổi lần lượt có 284, 639, 914 và 321 ECG. Nhóm trẻ nhất có ít ca dương (7 MI, 10 HYP).

### E. Khả năng tái lập

Mã băm cấu hình dữ liệu là `a3a37a209fe729d1e8879566c87d35e106363d80256174c3d19d17d35322094b`. Mã SHA256 của checkpoint là `b7489d1bcb0b18a381cd2cbc50327b38d238af75d6f4a4dfe701a5f8bd021f86`. Các dấu nhận dạng của bước 10 nằm trong `xai_atlas/val_summary.json`. Bước 11 chạy với commit `6793ad9d6` trên nhánh `develop`, dùng CUDA với float32 và tắt TF32. Cả hai cách điền và năm đối chứng đều bao phủ 2.267 trong 2.267 cặp dương thật (1.865 ECG, 1.689 bệnh nhân, không loại cặp nào). Chênh lệch tuyệt đối lớn nhất so với xác suất đã công bố là 3,6 × 10⁻⁴, nằm trong dung sai 10⁻³.

Bước 12 chạy với commit `d9e44162f` trên nhánh `develop`, dùng CUDA với float32, tắt TF32 và autocast. Phép thử bao phủ cùng 2.267 cặp dương thật. Chênh lệch tuyệt đối lớn nhất so với xác suất đã công bố là 3,6 × 10⁻⁴. Khi so tỷ phần của từng cặp tính từ bản đồ IG đã lưu với tệp CSV các cặp của bước 10, chênh lệch lớn nhất là 0,0.

Bước 13 chạy trên CUDA với float32 (tắt TF32) và dùng mã nguồn của bước này giống hệt mã tại commit `775de529d`. Tệp `robustness/test_summary.json` không ghi commit. Chênh lệch tuyệt đối lớn nhất so với xác suất đã công bố trên tập test là 5,2 × 10⁻⁴, nằm trong dung sai 10⁻³.

```powershell
python scripts/prepare_data.py --config configs/data.yaml
python scripts/05_train.py --data-config configs/data.yaml --train-config configs/train.yaml --run-name ptbxl_raw_v1
python scripts/06_evaluate.py --run-dir artifacts/runs/ptbxl_raw_v1 --splits val test --device cuda
python scripts/07_explain.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/08_verify_explanations.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/09_error_analysis.py --run-dir artifacts/runs/ptbxl_raw_v1 --split test --top-k 10
python scripts/10_attribution_atlas.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml
python scripts/11_window_occlusion.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/12_sanity_check.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/13_noise_robustness.py --run-dir artifacts/runs/ptbxl_raw_v1 --robustness-config configs/robustness.yaml --explain-config configs/explain.yaml --device cuda
```

Kết quả huấn luyện trên GPU có thể khác ở những chữ số cuối khi chạy lại vì phần cứng và phiên bản thư viện khác nhau không bảo đảm khớp từng bit.

### F. Bảng thuật ngữ

**Bảng F1.** Các thuật ngữ dùng khi phân tích attribution và kiểm định độ trung thực.

| Thuật ngữ | Ý nghĩa |
| --- | --- |
| Cặp | Một tổ hợp (ECG, lớp) |
| Cặp dương thật | Xác suất ≥ ngưỡng của lớp và nhãn = 1 |
| Tỷ phần (s) | Phần IG dương của một ECG nằm trong một chuyển đạo, cửa sổ hoặc ô |
| Tỷ phần thời gian (τ) | Phần thời gian mà cửa sổ chiếm trong 10 giây |
| Hệ số làm giàu (E) | Tỷ phần IG trung bình theo bệnh nhân ÷ tỷ phần thời gian trung bình theo bệnh nhân |
| Tỷ số giữa các tỷ phần | Tỷ phần IG trong cửa sổ của một lớp chia cho tỷ phần cùng cửa sổ ở NORM |
| Tỷ số giữa các hệ số làm giàu | Hệ số làm giàu của một cửa sổ ở lớp đang xét chia cho hệ số cùng cửa sổ ở NORM |
| Độ trung thực | Mức phù hợp giữa attribution và độ nhạy thực tế của mô hình khi đầu vào bị tác động |
| Kiểm tra bằng ngẫu nhiên hóa tham số | Đối chiếu IG với IG đã lưu của mô hình đã huấn luyện khi lần lượt đặt lại trọng số từ head đến stem |
| Mốc tham chiếu biên độ | Trị tuyệt đối của đầu vào đã chuẩn hóa z-score tại từng chuyển đạo và mẫu, tính không cần mô hình |

### G. Từ điển dữ liệu

**Bảng G1.** Metadata nguồn và các trường dẫn xuất. Bộ phân loại nhận dạng sóng làm đầu vào. Các trường dưới đây dùng để nhận diện bản ghi, xác định nhãn và nhóm phân tích, kiểm tra chất lượng hoặc đánh giá theo nhóm.

| Cột | Kiểu dữ liệu | Ý nghĩa | Mục đích sử dụng |
| --- | --- | --- | --- |
| `ecg_id` | Mã định danh dạng số | Mã duy nhất của bản ghi | Liên kết metadata, dạng sóng, dự đoán và lời giải thích. |
| `patient_id` | Mã định danh dạng số | Mã chung của các bản ghi thuộc cùng bệnh nhân | Kiểm tra bệnh nhân giữa các tập và tính trọng số cho bản đồ theo bệnh nhân. |
| `age` | Số, đơn vị năm | Tuổi tại thời điểm ghi. Giá trị 300 biểu thị tuổi trên 89. | Mô tả nhóm nghiên cứu và phân nhóm kết quả test theo tuổi. |
| `sex` | Mã phân loại | Giới được ghi nhận (0 là nam, 1 là nữ) | Mô tả nhóm nghiên cứu và phân nhóm kết quả test theo giới. |
| `height` | Số, cm | Chiều cao được ghi nhận, có thể thiếu | Đánh giá mức độ đầy đủ của số đo trong EDA. |
| `weight` | Số, kg | Cân nặng được ghi nhận, có thể thiếu | Đánh giá mức độ đầy đủ của số đo trong EDA. |
| `strat_fold` | Số nguyên | Fold do PTB-XL gán theo bệnh nhân | Chia bản ghi vào tập huấn luyện, validation và test. |
| `scp_codes` | Văn bản mã hóa một từ điển | Mã SCP và độ tin cậy ghi trong báo cáo | Ánh xạ mã chẩn đoán sang nhãn superclass. |
| `filename_lr` | Chuỗi đường dẫn | Đường dẫn cơ sở tương đối của bản ghi 100 Hz | Tìm dạng sóng đầu vào cho mô hình. |
| `baseline_drift` | Văn bản tự do | Ghi chú về trôi đường nền | Gắn cờ bản ghi có chú giải trôi đường nền. |
| `static_noise` | Văn bản tự do | Ghi chú về nhiễu tĩnh | Gắn cờ bản ghi có chú giải nhiễu tĩnh. |
| `burst_noise` | Văn bản tự do | Ghi chú về nhiễu từng đợt | Gắn cờ bản ghi có chú giải nhiễu từng đợt. |
| `electrodes_problems` | Văn bản tự do | Ghi chú về vấn đề ở điện cực | Gắn cờ bản ghi có chú giải về điện cực. |
| `NORM`, `MI`, `STTC`, `CD`, `HYP` | Các biến nhị phân dẫn xuất | Sự hiện diện của mã chẩn đoán tương ứng với từng superclass theo D1 | Xác định nhãn đích cho bài toán đa nhãn. |
| `included` / `exclusion_reason` | Biến logic / văn bản dẫn xuất | Theo D2, khi thiếu superclass chẩn đoán, đặt `included=False` và ghi lý do `no_superclass`. | Chọn ECG có nhãn và truy vết bản ghi bị loại về dữ liệu nguồn. |
