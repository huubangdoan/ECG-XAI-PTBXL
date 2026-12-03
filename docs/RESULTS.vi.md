# Phân loại đa nhãn ECG có giải thích trên PTB-XL: kết quả lần chạy đầy đủ đầu tiên

Bản tiếng Anh: [RESULTS.md](RESULTS.md).

## Phát hiện chính

- Trên tập test, macro AUROC đạt 0,925, macro AUPRC đạt 0,820 và macro F1 đạt 0,741. Macro AUROC nằm trong khoảng của benchmark PTB-XL đã công bố.
- HYP là lớp yếu nhất, với AUPRC 0,669 và F1 0,602 trên tập test.
- Ở bước 08, che đoạn có IG cao nhất làm xác suất giảm nhiều hơn che đoạn ngẫu nhiên (0,028 so với 0,012, kiểm định Wilcoxon một phía, p = 6,6 × 10⁻⁶). Khi che trên mọi nhịp, mức giảm logit của QRS vượt đối chứng khớp thời gian ở mọi lớp với cả hai cách điền, còn T chỉ vượt đối chứng ở NORM. Với STTC, che ST hoặc T làm logit giảm ít hơn đối chứng.
- Hệ số làm giàu của cửa sổ QRS nằm trong khoảng 2,7-4,0 ở mọi lớp. IG với baseline 0 có xu hướng bám theo biên độ tín hiệu, nên ưu tiên phức bộ QRS.
- HYP nổi bật ở V5, V1 và V6. CD tập trung ở V1, III và aVF, với đường cong theo nhịp rộng nhất. Chỉ NORM có hệ số làm giàu của cửa sổ T lớn hơn 1. Tỷ phần attribution trong cửa sổ ST của STTC, CD và HYP gấp 2,1-2,3 lần NORM.
- Mạng hoàn toàn ngẫu nhiên vẫn cho hệ số làm giàu QRS 2,99-3,22, còn biên độ đầu vào cho 2,46-2,83. Riêng ở NORM, hệ số làm giàu T cao hơn với trọng số đã huấn luyện (1,20) so với cả hai đối chứng (0,90 và 1,02).
- Với cả ba loại nhiễu cộng, macro AUROC trên tập test thay đổi tối đa 0,004 từ 24 xuống 12 dB. Với nhiễu tĩnh 0 dB và khi mất 6 chuyển đạo, chênh lệch lần lượt là -0,056 và -0,123.

## Tóm tắt

Chúng tôi huấn luyện một mạng residual một chiều (ResNet1D) trên điện tâm đồ (ECG) 12 chuyển đạo, tần số 100 Hz, từ PTB-XL 1.0.3 để dự đoán NORM, MI, STTC, CD và HYP. Trên tập test giữ riêng (2.158 ECG), macro AUROC đạt 0,925, macro AUPRC đạt 0,820 và macro F1 đạt 0,741. Chúng tôi chọn ngưỡng từng lớp trên tập validation. Macro AUROC nằm trong khoảng benchmark đã công bố, và HYP là lớp yếu nhất (AUPRC 0,669, F1 0,602). Chúng tôi dùng Integrated Gradients (IG) để giải thích dự đoán từng lớp. Che đoạn 0,5 giây có attribution cao nhất làm xác suất dự đoán giảm trung bình 0,028, so với 0,012 khi che đoạn ngẫu nhiên cùng độ dài (74/100 cặp, kiểm định Wilcoxon một phía, p = 6,6 × 10⁻⁶ trên 98 bệnh nhân). Bản đồ attribution tính theo bệnh nhân bao phủ toàn bộ tập validation. Hệ số làm giàu của cửa sổ QRS nằm trong khoảng 2,7-4,0 ở mọi lớp, phù hợp với xu hướng IG dùng baseline 0 bám theo biên độ. Các lớp khác nhau về chuyển đạo, cửa sổ thời gian và đường cong theo nhịp. Với cả hai cách điền, chỉ QRS cho mức giảm logit vượt đối chứng ở mọi lớp khi che trên mọi nhịp. Với STTC, che ST hoặc T có tác động nhỏ hơn đối chứng khớp thời gian. Một heatmap cũng gán attribution mạnh cho nhiễu đường nền. Mọi kết quả đến từ một lần huấn luyện với seed 42.

## 1. Giới thiệu

PTB-XL là bộ dữ liệu ECG 12 chuyển đạo công khai lớn, có nhãn của chuyên gia và cách chia tập theo bệnh nhân do tác giả đề xuất. Bộ dữ liệu phù hợp cho cả bài toán phân loại lẫn việc phân tích model ra quyết định dựa trên đâu. Dự án xây dựng một pipeline đầu-cuối, chạy lại được, để trả lời ba câu hỏi nghiên cứu trong [đề cương dự án](PROJECT_PROPOSAL.md):

- **RQ1 (phân loại).** ResNet1D phân loại ECG 12 chuyển đạo vào năm superclass tốt tới mức nào?
- **RQ2 (giải thích).** Với mỗi lớp được dự đoán, chuyển đạo và khoảng thời gian nào nhận attribution IG cao?
- **RQ3 (kiểm chứng).** Khi bị che, vùng có attribution IG cao có làm thay đổi đầu ra của model nhiều hơn vùng đối chứng không?

Tài liệu này báo cáo lần chạy đầu tiên của toàn bộ pipeline (bước 00-12) trên toàn bộ dữ liệu. Bước 13 bổ sung phép thử nhiễu trên tập test. Ứng dụng tương tác (bước 7 của đề cương) hiển thị kết quả của lần chạy này. Xem bài báo đầy đủ tại [PAPER.md](PAPER.md).

## 2. Dữ liệu

Chúng tôi dùng PTB-XL 1.0.3 ở 100 Hz. Mỗi ECG là một mảng 12 × 1.000 (10 giây, các chuyển đạo I, II, III, aVR, aVL, aVF, V1-V6). Nhãn là năm superclass chẩn đoán, lấy từ `scp_codes` và `scp_statements.csv`. Một ECG có thể mang nhiều nhãn cùng lúc.

*Bảng 1. Bản ghi PTB-XL, cách chia tập theo bệnh nhân và nhãn dương.*

| Mục | Giá trị |
| --- | --- |
| Bản ghi / bệnh nhân | 21.799 / 18.869 |
| Bản ghi không có superclass chẩn đoán (loại khỏi mảng dữ liệu, quyết định D2) | 411 |
| Bản ghi bị loại khi kiểm tra tín hiệu (quyết định D4) | 0 |
| Bản ghi có ít nhất một cờ chất lượng QC (vẫn giữ lại) | 683 |
| Train, fold 1-8 | 17.084 ECG |
| Validation, fold 9 | 2.146 ECG |
| Test, fold 10 | 2.158 ECG |
| Số ca dương trên mọi tập: NORM / MI / STTC / CD / HYP | 9.514 / 5.469 / 5.235 / 4.898 / 2.649 |

Cách chia tập theo đúng đề xuất của PTB-XL, và không bệnh nhân nào nằm ở hai tập (bước 03 kiểm tra điều này). Quyết định D1 tính một superclass là dương kể cả khi độ tin cậy (likelihood) của mã SCP bằng 0. Các quyết định về dữ liệu nằm trong [DATA_DECISIONS.md](DATA_DECISIONS.md). Bước 04 đã pass cả 12 kiểm tra dữ liệu trên bản build này.

## 3. Phương pháp

### 3.1 Pipeline

Pipeline gồm mười ba bước (00-12). Mỗi bước là một script trong `scripts/`, đọc đầu ra của các bước trước và ghi đầu ra của riêng nó. Sơ đồ đọc theo hình chữ S: trái sang phải, rồi phải sang trái, rồi lại trái sang phải.

```mermaid
flowchart TB
    subgraph R1["Chuẩn bị dữ liệu"]
        direction LR
        s00["00 Tải dữ liệu<br/>PTB-XL 1.0.3, kiểm SHA256"] --> s01["01 Metadata<br/>nhãn superclass"] --> s02["02 Kiểm tra tín hiệu<br/>cờ QC"] --> s03["03 Tạo mảng<br/>chia tập theo bệnh nhân"]
    end
    subgraph R2["Model"]
        direction RL
        s04["04 Kiểm chứng<br/>12 kiểm tra dữ liệu"] --> s05["05 Huấn luyện<br/>ResNet1D"] --> s06["06 Đánh giá<br/>ngưỡng chọn trên val"]
    end
    subgraph R3["Giải thích và phân tích"]
        direction LR
        s07["07 Giải thích<br/>Integrated Gradients"] --> s08["08 Kiểm chứng giải thích<br/>thí nghiệm che"] --> s09["09 Phân tích lỗi<br/>theo nhóm"] --> s10["10 Bản đồ attribution<br/>chuyển đạo x cửa sổ quanh R"] --> s11["11 Che theo cửa sổ<br/>đối chứng khớp thời gian"]
        s10 --> s12["12 Kiểm tra sanity<br/>ngẫu nhiên hóa tham số"]
    end
    R1 --> R2 --> R3
```

*Hình 1. Pipeline từ chuẩn bị dữ liệu đến thí nghiệm che theo cửa sổ và kiểm tra sanity.*

Mỗi tập dữ liệu có đúng một vai trò. Chỉ tập train được dùng để học trọng số và thống kê chuẩn hóa. Chỉ tập validation được dùng để chọn checkpoint và ngưỡng. Tập test chỉ được dùng một lần, cho metrics cuối cùng và phân tích lỗi.

```mermaid
flowchart LR
    train["Train, fold 1-8<br/>học trọng số và<br/>thống kê chuẩn hóa"] --> val["Validation, fold 9<br/>epoch tốt nhất, ngưỡng từng lớp,<br/>IG và thí nghiệm che"] --> test["Test, fold 10<br/>metrics cuối và<br/>phân tích lỗi"]
```

*Hình 2. Vai trò của các tập train, validation và test.*

### 3.2 Tiền xử lý

Đầu vào của model là tín hiệu chưa lọc (`raw`), đơn vị mV. Khi nạp dữ liệu, mỗi chuyển đạo được chuẩn hóa z-score bằng trung bình và độ lệch chuẩn của tập train. Validation và test dùng lại thống kê của tập train. Pipeline có sẵn một biến thể đã lọc thông dải (`filt`, Butterworth 0,5-40 Hz, bậc 3, pha không) để làm ablation sau này (quyết định D3), nhưng lần chạy này không dùng.

### 3.3 Model

ResNet1D gồm một khối stem (tích chập kernel 7, stride 2, batch normalization, ReLU, max pooling) và bốn tầng residual, mỗi tầng có hai basic block. Các tầng có lần lượt 64, 128, 256 và 512 kênh. Mỗi tầng mới giảm một nửa chiều thời gian. Phần đầu ra gồm global average pooling, dropout 0,2 và một lớp tuyến tính năm đầu ra, mỗi lớp một logit. Model có 3.851.397 tham số.

### 3.4 Huấn luyện

*Bảng 2. Thiết lập huấn luyện.*

| Thiết lập | Giá trị |
| --- | --- |
| Hàm mất mát | `BCEWithLogitsLoss` (sigmoid độc lập cho từng lớp) |
| Bộ tối ưu | AdamW, learning rate 0,001, weight decay 0,0001 |
| Batch size / số epoch tối đa | 64 / 50 |
| Lịch learning rate | Giảm khi macro AUROC trên validation chững lại: hệ số 0,5, patience 3 |
| Dừng sớm | Sau 10 epoch liền macro AUROC trên validation không cải thiện |
| Checkpoint | Epoch có macro AUROC trên validation tốt nhất |
| Seed | 42 |
| Phần cứng | NVIDIA GeForce RTX 3090 (24 GB), PyTorch bản CUDA 12.8, Windows |

### 3.5 Ngưỡng và metrics

Model cho ra một xác suất cho mỗi lớp. Bước 06 chọn một ngưỡng cho mỗi lớp trên tập validation, từ lưới 0,05; 0,10; ...; 0,95, sao cho F1 lớn nhất. Khi hòa, chọn ngưỡng gần 0,5 nhất, sau đó chọn ngưỡng thấp hơn. Một lớp được dự đoán dương khi `xác suất >= ngưỡng`. Chúng tôi báo cáo AUROC, AUPRC, F1, precision và recall cho từng lớp, trung bình macro của chúng, và Hamming loss.

### 3.6 Integrated Gradients

IG gán cho mỗi mẫu đầu vào một phần đóng góp vào logit của một lớp, bằng cách tích phân gradient dọc theo đường thẳng từ một tín hiệu nền (baseline) tới tín hiệu đầu vào. Chúng tôi dùng `IntegratedGradients` của thư viện Captum trên logit của từng lớp. Baseline là toàn số 0 trong không gian z-score, tức bằng trung bình của tập train cho từng chuyển đạo. Tích phân dùng 50 bước (Gauss-Legendre).

Chúng tôi giải thích mọi ECG của tập validation cho mọi lớp: 2.146 × 5 = 10.730 bản đồ attribution, mỗi bản đồ kích thước 12 × 1.000. Với mỗi lớp, năm ECG có xác suất cao nhất được vẽ thành heatmap chồng lên dạng sóng. Thang màu đối xứng quanh 0, cắt ở phân vị 99 của giá trị tuyệt đối của attribution.

### 3.7 Thí nghiệm che (occlusion)

Thí nghiệm lấy mẫu 100 cặp (ECG, lớp) từ tập validation mà xác suất đạt ngưỡng của lớp đó. Với mỗi cặp:

- **Đoạn cao** là cửa sổ 50 mẫu (0,5 giây) có tổng attribution dương trên cả 12 chuyển đạo lớn nhất. Các vị trí cửa sổ cách nhau 25 mẫu.
- **Đoạn đối chứng** là một cửa sổ ngẫu nhiên cùng kích thước, không chồng lên đoạn cao.
- Mỗi đoạn được đặt về trung bình của tập train trên cả 12 chuyển đạo, rồi ghi lại mức giảm xác suất của lớp đó.

Kiểm định Wilcoxon signed-rank một phía so sánh trung bình theo từng bệnh nhân của (mức giảm khi che đoạn cao − mức giảm khi che đoạn đối chứng) với 0.

### 3.8 Phân tích lỗi

Bước 09 liệt kê mọi ca dương tính giả (FP) và âm tính giả (FN) trên tập test. Bước này tính metrics theo giới tính, nhóm tuổi (<40, 40-59, 60-79, ≥80) và tình trạng cờ QC, rồi xếp hạng các ca cần xem lại cho từng lớp.

### 3.9 Bản đồ attribution

Bước 10 nhóm các cặp (ECG, lớp) trong tập validation thành nhóm dự đoán, gồm các cặp có xác suất đạt ngưỡng của lớp, và nhóm dương tính thật, gồm các cặp đạt ngưỡng và có nhãn dương. Chúng tôi dùng `scipy.signal.find_peaks` để tìm đỉnh R trên đường bao, tính bằng tổng độ lệch tuyệt đối so với trung vị của từng chuyển đạo tại mỗi thời điểm. Năm cửa sổ nửa mở tính từ mỗi đỉnh R là P [−250, −120), PR [−120, −50), QRS [−50, 60), ST [60, 180) và T [180, 400) ms. Khi các nhịp chồng nhau, thứ tự ưu tiên là QRS > ST > PR > T > P, và các mẫu nằm ngoài mọi cửa sổ thuộc nhóm “khác”. Chúng tôi chỉ dùng IG dương, lấy trung bình các tỷ phần trong từng bệnh nhân rồi lấy trung bình giữa các bệnh nhân. Hệ số làm giàu bằng tỷ phần IG dương trung bình theo bệnh nhân chia cho tỷ phần thời gian trung bình theo bệnh nhân, với khoảng tin cậy 95% tính bằng bootstrap lấy mẫu lại theo bệnh nhân khi có ít nhất 10 bệnh nhân đủ điều kiện [11]. Với mỗi cặp, chúng tôi cộng IG dương qua các chuyển đạo và các nhịp có đủ dữ liệu từ −300 đến +500 ms quanh đỉnh R, chuẩn hóa tổng đường cong về 1, rồi lấy trung bình trong từng bệnh nhân và giữa các bệnh nhân.

Với baseline 0, attribution bằng giá trị đầu vào nhân với gradient trung bình dọc đường tích phân, nên có xu hướng bám theo biên độ [9].

### 3.10 Che theo cửa sổ

Bước 11 xét các cặp dương tính thật trên tập validation có ít nhất 3 nhịp được phát hiện và tỷ phần IG hữu hạn, đồng thời kiểm tra xác suất ban đầu tính lại bằng float32 với dung sai 1e-3 so với giá trị đã công bố. Chúng tôi che từng cửa sổ tính từ đỉnh R trên tất cả các nhịp và chuyển đạo cùng lúc, rồi điền 0 hoặc nội suy tuyến tính. Với mỗi cách điền, mức giảm logit vượt đối chứng bằng mức giảm khi che cửa sổ trừ mức giảm trung bình của năm đối chứng tạo bằng cách dịch vòng cùng mặt nạ. Chúng tôi lấy trung bình theo bệnh nhân và tính khoảng tin cậy 95% bằng bootstrap lấy mẫu lại theo bệnh nhân. Chúng tôi dùng kiểm định hạng có dấu Wilcoxon một phía và hiệu chỉnh Holm cho 60 kiểm định. Với từng cặp, chúng tôi tính hệ số Spearman rho giữa tỷ phần IG và mức giảm logit trước khi trừ đối chứng, riêng theo cửa sổ và theo chuyển đạo, trong đó mỗi chuyển đạo được che riêng suốt bản ghi.

### 3.11 Kiểm tra sanity

Bước 12 dùng lại các cặp đủ điều kiện ở bước 11 và so sánh IG đã lưu ở bước 07 (`trained`) với IG tính lại để kiểm tra độ chính xác số học (`trained_recomputed`, float32, tắt TF32 và autocast). Chúng tôi khởi tạo lại lần lượt head, các stage từ 4 đến 1 rồi đến stem, với seed 42001-42006 theo thứ tự và đặt lại cả thống kê của BatchNorm ở mỗi mức. Mỗi mức giữ lại các thay đổi trước đó, nên ở stem toàn bộ trọng số đã được khởi tạo lại, còn đối chứng `amplitude` chỉ dùng giá trị tuyệt đối của đầu vào đã chuẩn hóa z-score ($|x|$). Với baseline 0, 50 bước tích phân, seed 42 và batch nội bộ 64 như ở bước 07, chúng tôi so sánh từng bản đồ với IG đã lưu bằng tương quan hạng Spearman theo giá trị tuyệt đối, theo giá trị có dấu và theo tổng attribution dương trong từng ô chuyển đạo × cửa sổ. Với mỗi đối chứng, chúng tôi tính hệ số làm giàu theo bệnh nhân như ở bước 10 và lấy mẫu lại theo bệnh nhân 1.000 lần.

### 3.12 Độ bền với nhiễu

Trên tập test, chúng tôi thêm trôi đường nền, nhiễu tĩnh Gauss hoặc nhiễu Gauss từng đợt theo đơn vị mV ở 24, 18, 12, 6 và 0 dB trước khi chuẩn hóa bằng thống kê tập huấn luyện. SNR là tỷ số giữa trung bình phương sai tín hiệu của các chuyển đạo và công suất nhiễu, biểu diễn bằng decibel. Với nhiễu từng đợt, công suất nhiễu chỉ tính trong đợt. Chúng tôi đặt 1, 3 hoặc 6 chuyển đạo ngẫu nhiên về 0 mV, giữ nguyên các chuyển đạo dẫn xuất còn lại. Mỗi ECG dùng cùng chuỗi ngẫu nhiên giữa các mức của từng loại nhiễu. Chúng tôi bỏ qua nhiễu điện lưới vì 50 Hz là tần số Nyquist khi lấy mẫu ở 100 Hz. Các phép thử tổng hợp này không mô phỏng nhiễu ghi ECG thực tế hay các nhãn nhiễu do người chú giải PTB-XL gán.

Chúng tôi dùng 1.000 lần bootstrap ghép cặp theo bệnh nhân để tính khoảng tin cậy 95% theo phân vị cho các chỉ số dự đoán, gồm thay đổi macro AUROC và F1, tỷ lệ đổi quyết định ở ngưỡng cố định của bước 06 và thay đổi tuyệt đối trung bình của xác suất. Với IG, mọi điều kiện dùng cùng 40 cặp dương thật trên tín hiệu sạch cho mỗi lớp (baseline 0, 50 bước, lô nội bộ 64, seed 42). Chúng tôi so sánh thứ hạng theo mẫu và theo ô, thay đổi tỷ phần QRS/ST và hệ số làm giàu trong đợt nhiễu. Chúng tôi cũng so sánh macro AUROC trên tín hiệu sạch theo nhãn nhiễu của người chú giải.

## 4. Kết quả

### 4.1 Huấn luyện

Huấn luyện dừng sau 22 epoch. Macro AUROC tốt nhất trên validation là 0,930 ở epoch 12, và epoch đó được giữ làm checkpoint. Learning rate giảm một nửa sau epoch 16 và sau epoch 20.

Sau epoch 12, model bị overfit: train loss giảm từ 0,223 xuống 0,073, còn validation loss tăng từ 0,276 lên 0,478. Cơ chế dừng sớm đã giữ lại trọng số của epoch 12. Trên RTX 3090, mỗi epoch mất trung bình 3,3 giây, toàn bộ quá trình huấn luyện mất 72 giây. Phụ lục trình bày toàn bộ lịch sử huấn luyện (Bảng 20).

### 4.2 Hiệu năng phân loại

*Bảng 3. Tập validation (2.146 ECG), dùng để chọn checkpoint và ngưỡng.*

| Lớp | AUROC | AUPRC | F1 | Precision | Recall | Số ca dương |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | 0,947 | 0,932 | 0,866 | 0,831 | 0,904 | 955 |
| MI | 0,930 | 0,832 | 0,749 | 0,739 | 0,759 | 540 |
| STTC | 0,933 | 0,800 | 0,766 | 0,709 | 0,833 | 528 |
| CD | 0,937 | 0,870 | 0,791 | 0,820 | 0,764 | 495 |
| HYP | 0,905 | 0,665 | 0,615 | 0,579 | 0,657 | 268 |
| **Macro** | **0,930** | **0,820** | **0,757** | | | Hamming loss 0,115 |

*Bảng 4. Tập test (2.158 ECG), kết quả cuối cùng.*

| Lớp | Ngưỡng | AUROC | AUPRC | F1 | Precision | Recall | Số ca dương |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 0,50 | 0,944 | 0,925 | 0,859 | 0,817 | 0,904 | 963 |
| MI | 0,30 | 0,925 | 0,831 | 0,742 | 0,745 | 0,738 | 550 |
| STTC | 0,40 | 0,932 | 0,827 | 0,755 | 0,701 | 0,818 | 521 |
| CD | 0,60 | 0,920 | 0,846 | 0,748 | 0,781 | 0,718 | 496 |
| HYP | 0,20 | 0,905 | 0,669 | 0,602 | 0,570 | 0,637 | 262 |
| **Macro** | | **0,925** | **0,820** | **0,741** | | | Hamming loss 0,121 |

Macro AUROC trên test (0,925) gần với validation (0,930), nên việc chọn checkpoint và ngưỡng không làm model khớp riêng với tập validation một cách đáng kể. Metrics trên test đã được tính lại độc lập từ `predictions/test.csv` bằng scikit-learn, và khớp hoàn toàn với `metrics/test.json`.

**So sánh với benchmark PTB-XL.** Benchmark PTB-XL báo cáo macro AUC trên tập test cho bài toán super-diagnostic ở 100 Hz, với cách chia tập đề xuất. Các giá trị dưới đây ghi kèm khoảng tin cậy bootstrap 95% như trong bài báo:

*Bảng 5. So sánh macro AUROC trên tập test với benchmark PTB-XL.*

| Model (benchmark) | Macro AUROC |
| --- | --- |
| resnet1d_wang | 0,930 (±0,006) |
| xresnet1d101 | 0,928 (±0,006) |
| lstm | 0,927 (±0,005) |
| fcn_wang | 0,925 (±0,006) |
| inception1d | 0,921 (±0,006) |
| Wavelet + NN | 0,874 (±0,008) |
| **Dự án này, ResNet1D** | **0,925** |

Kết quả của chúng tôi nằm trong khoảng của các model học sâu trong benchmark. Đây không phải phép so sánh có kiểm soát, vì chi tiết huấn luyện, cách xử lý nhãn và số lần chạy khác nhau.

### 4.3 Lỗi theo từng lớp (test)

*Bảng 6. Số ca dương tính giả và âm tính giả theo lớp.*

| Lớp | FP | FN | Xu hướng |
| --- | --- | --- | --- |
| NORM | 195 | 92 | Hay dự đoán NORM quá tay |
| MI | 139 | 144 | Cân bằng |
| STTC | 182 | 95 | Hay dự đoán STTC quá tay |
| CD | 100 | 140 | Hay bỏ sót CD |
| HYP | 126 | 95 | Precision thấp (0,570) |

Tổng cộng có 1.308 trên 10.790 quyết định nhãn (2.158 ECG × 5 lớp) bị sai, đúng bằng Hamming loss 0,121. Có 858 trên 2.158 ECG của tập test (39,8%) sai ít nhất một nhãn.

### 4.4 Theo nhóm người (test)

*Bảng 7. AUROC và F1 theo giới tính (mã PTB-XL: 0 = nam, 1 = nữ).*

| Lớp | AUROC nam | F1 nam | AUROC nữ | F1 nữ |
| --- | --- | --- | --- | --- |
| NORM | 0,948 | 0,865 | 0,940 | 0,851 |
| MI | 0,934 | 0,773 | 0,914 | 0,704 |
| STTC | 0,943 | 0,767 | 0,919 | 0,745 |
| CD | 0,932 | 0,768 | 0,908 | 0,725 |
| HYP | 0,900 | 0,587 | 0,909 | 0,617 |

*Bảng 8. AUROC theo nhóm tuổi, số ca dương ghi trong ngoặc. Các nhóm tuổi có lần lượt 284, 639, 914 và 321 ECG.*

| Lớp | < 40 | 40-59 | 60-79 | ≥ 80 |
| --- | --- | --- | --- | --- |
| NORM | 0,883 (236) | 0,924 (388) | 0,938 (318) | 0,919 (21) |
| MI | 0,962 (7) | 0,938 (113) | 0,896 (279) | 0,886 (151) |
| STTC | 0,944 (20) | 0,938 (98) | 0,925 (260) | 0,877 (143) |
| CD | 0,855 (37) | 0,910 (104) | 0,921 (220) | 0,928 (135) |
| HYP | 0,969 (10) | 0,904 (43) | 0,907 (149) | 0,821 (60) |

**Theo cờ QC**: nhóm ECG không có cờ QC (2.087 ECG) có tỷ lệ sai 12,1% trên mỗi quyết định nhãn. Nhóm có cờ (71 ECG) sai 13,0%.

Model nhận ra MI ở nam tốt hơn ở nữ (F1 0,773 so với 0,704, recall 0,778 so với 0,692). Ở nhóm tuổi cao nhất, hiệu năng giảm với MI, STTC và HYP. Cũng ở nhóm này, NORM chỉ đạt F1 0,492 (21 ca dương, precision 0,364). Nhiều ô có dưới 40 ca dương, và nhóm có cờ QC chỉ có 71 ECG, nên các chênh lệch này chưa đủ để kết luận.

### 4.5 Heatmap Integrated Gradients

Hình 3 là ECG số 184 của tập validation, được dự đoán MI với xác suất 0,994. Attribution dương (màu đỏ) tập trung ở phức bộ QRS của từng nhịp. Attribution mạnh nhất ở các chuyển đạo vùng dưới II, III, aVF, nơi có sóng QRS âm sâu, và ở V1-V3.

![Hình 3. Heatmap IG cho ECG validation số 184, lớp MI](figures/results/val_00184_mi.png)

*Hình 3. Integrated Gradients cho ECG validation số 184, lớp MI (p = 0,994). Màu đỏ làm tăng logit MI, màu xanh làm giảm. Baseline 0, 50 bước.*

Hình 4 là ECG số 62 của tập validation, được dự đoán NORM với xác suất 0,999. Attribution vẫn bám theo phức bộ QRS và sóng T ở V4-V6. Nhưng chuyển đạo V2 có một đoạn đường nền nhảy trong khoảng 0,3-1,3 giây, và IG gán cho đoạn nhiễu đó một trong những attribution mạnh nhất của cả ECG. Chuyển đạo III bị trôi đường nền cũng nhận attribution rải rác.

![Hình 4. Heatmap IG cho ECG validation số 62, lớp NORM](figures/results/val_00062_norm.png)

*Hình 4. Integrated Gradients cho ECG validation số 62, lớp NORM (p = 0,999). Đoạn nhiễu ở V2 (0,3-1,3 giây) nhận attribution mạnh.*

Cả 25 heatmap (năm hình cho mỗi lớp) nằm trong thư mục của lần chạy, `artifacts/runs/ptbxl_raw_v1/figures/`.

### 4.6 Thí nghiệm che

*Bảng 9. Kết quả thí nghiệm che trên toàn bộ các cặp đã lấy mẫu.*

| Chỉ số | Giá trị |
| --- | --- |
| Số cặp / số bệnh nhân | 100 / 98 |
| Mức giảm xác suất trung bình, đoạn cao | 0,0277 |
| Mức giảm xác suất trung bình, đoạn đối chứng | 0,0119 |
| Trung vị mức giảm, đoạn cao / đối chứng | 0,0174 / 0,0079 |
| Tỷ lệ cặp có đoạn cao > đối chứng | 74% |
| Thống kê Wilcoxon, p một phía | 3655, p = 6,6 × 10⁻⁶ |

*Bảng 10. Thí nghiệm che theo lớp. Kết quả chỉ để mô tả vì mỗi lớp có 10-30 cặp.*

| Lớp | Số cặp | Giảm trung bình, đoạn cao | Giảm trung bình, đối chứng | Đoạn cao > đối chứng |
| --- | --- | --- | --- | --- |
| NORM | 30 | 0,0505 | 0,0372 | 80% |
| STTC | 27 | 0,0034 | −0,0137 | 67% |
| MI | 18 | 0,0070 | 0,0041 | 61% |
| CD | 15 | 0,0287 | 0,0132 | 80% |
| HYP | 10 | 0,0607 | 0,0171 | 90% |

### 4.7 Bản đồ attribution

Bản đồ bao phủ 2.146 trên 2.146 ECG của tập validation, với 2.979 cặp dự đoán và 2.267 cặp dương tính thật, ít nhất 3 nhịp phát hiện được trên mỗi ECG và nhịp tim trung vị 72,6 nhịp/phút.

*Bảng 11. Số cặp dương tính thật và số bệnh nhân theo lớp.*

| Lớp | Số cặp dương tính thật | Số bệnh nhân |
| --- | --- | --- |
| NORM | 863 | 818 |
| MI | 410 | 369 |
| STTC | 440 | 397 |
| CD | 378 | 338 |
| HYP | 176 | 161 |

*Bảng 12. Hệ số làm giàu theo cửa sổ trong nhóm dương tính thật. Dấu ngoặc vuông ghi khoảng tin cậy 95% cho QRS và hệ số cao nhất ngoài QRS của từng lớp.*

| Lớp | P | PR | QRS | ST | T | Khác |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | 0,53 | 0,66 | 3,09 [3,04 đến 3,13] | 0,42 | 1,20 [1,18 đến 1,22] | 0,42 |
| MI | 0,48 | 0,87 [0,83 đến 0,90] | 3,99 [3,88 đến 4,11] | 0,51 | 0,48 | 0,34 |
| STTC | 0,59 | 0,80 | 2,85 [2,77 đến 2,93] | 0,80 | 0,89 [0,86 đến 0,93] | 0,38 |
| CD | 0,72 | 0,69 | 3,51 [3,40 đến 3,61] | 0,82 [0,78 đến 0,86] | 0,49 | 0,41 |
| HYP | 0,66 | 0,56 | 2,69 [2,58 đến 2,82] | 0,93 [0,88 đến 0,98] | 0,93 [0,89 đến 0,98] | 0,49 |

QRS có hệ số làm giàu cao nhất ở mọi lớp. Ngoài QRS, chỉ cửa sổ T của NORM có hệ số lớn hơn 1. Nhóm dự đoán cho kết quả tương tự (Phụ lục B của [PAPER.md](PAPER.md)).

*Bảng 13. Các chuyển đạo có tỷ phần IG dương cao nhất trong nhóm dương tính thật.*

| Lớp | Chuyển đạo (tỷ phần) |
| --- | --- |
| NORM | V5 0,129, aVR 0,105, V6 0,104 |
| MI | V1 0,111, V5 0,111, aVL 0,091, aVF 0,091 |
| STTC | V2 0,111, V5 0,098, V6 0,093 |
| CD | V1 0,136, aVF 0,105, III 0,104 |
| HYP | V5 0,138, V1 0,121, V6 0,100 |

![Bản đồ attribution theo chuyển đạo và cửa sổ quanh đỉnh R](figures/results/val_atlas.png)

*Hình 5. Bản đồ attribution của nhóm dương tính thật trên tập validation. Mỗi ô biểu thị tỷ phần IG dương trung bình theo bệnh nhân cho một chuyển đạo và một cửa sổ tính từ đỉnh R. Các ô đồ thị dùng chung một thang màu.*

Ở mọi lớp, đường cong đạt cực đại tại đỉnh R (0 ms), cao nhất ở NORM (0,143 tổng attribution của đường cong trong một khoảng 10 ms) và MI (0,125). CD có đỉnh thấp nhất (0,073) và rộng nhất, duy trì trên nửa mức cực đại từ −20 đến +40 ms, so với −10 đến +10 ms ở MI và HYP. Các đỉnh phụ xuất hiện tại +260 ms với NORM (0,030), +190 ms với STTC (0,020) và +210 ms với HYP (0,018). Các đỉnh phụ của MI và CD đều dưới 0,009.

![Đường cong IG dương theo lớp, căn theo đỉnh R](figures/results/val_beat.png)

*Hình 6. IG dương trung bình theo nhịp quanh đỉnh R trong nhóm dương tính thật. Các số trong chú giải là số bệnh nhân.*

### 4.8 Che theo cửa sổ

Cả 2.267 trong số 2.267 cặp dương tính thật đều đủ điều kiện (1.865 ECG, 1.689 bệnh nhân, không loại cặp nào) cho cả hai cách điền và năm đối chứng mỗi mặt nạ tại commit `6793ad9d6` trên nhánh `develop`, với sai lệch xác suất tuyệt đối lớn nhất là 3,6e-4 trên CUDA ở float32 (tắt TF32, dung sai 1e-3).

*Bảng 14. Mức giảm logit vượt đối chứng, trung bình theo bệnh nhân [khoảng tin cậy 95% từ bootstrap theo bệnh nhân]. Các ô in đậm có p < 0,05 sau hiệu chỉnh Holm cho 60 kiểm định Wilcoxon một phía.*

| Lớp | Cách điền | Số cặp / bệnh nhân | P | PR | QRS | ST | T | Khác |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 0 | 863 / 818 | -0,75 [-0,80 đến -0,71] | -0,22 [-0,27 đến -0,17] | **2,63 [2,54 đến 2,71]** | -1,44 [-1,50 đến -1,37] | **2,25 [2,17 đến 2,33]** | -1,41 [-1,50 đến -1,33] |
| NORM | nội suy | 863 / 818 | -1,00 [-1,05 đến -0,95] | -0,53 [-0,57 đến -0,49] | **2,49 [2,39 đến 2,59]** | -1,30 [-1,35 đến -1,25] | **2,88 [2,74 đến 3,01]** | -2,24 [-2,34 đến -2,14] |
| MI | 0 | 410 / 369 | -0,20 [-0,25 đến -0,15] | -0,32 [-0,38 đến -0,25] | **1,53 [1,38 đến 1,68]** | -0,31 [-0,36 đến -0,26] | -0,50 [-0,58 đến -0,42] | -0,20 [-0,27 đến -0,13] |
| MI | nội suy | 410 / 369 | -0,14 [-0,18 đến -0,10] | -0,16 [-0,20 đến -0,13] | **1,65 [1,49 đến 1,82]** | -0,15 [-0,19 đến -0,11] | -0,59 [-0,68 đến -0,50] | -0,42 [-0,50 đến -0,35] |
| STTC | 0 | 440 / 397 | -0,40 [-0,45 đến -0,35] | -0,21 [-0,26 đến -0,16] | **1,38 [1,27 đến 1,49]** | -0,10 [-0,16 đến -0,04] | -0,52 [-0,59 đến -0,45] | -0,49 [-0,55 đến -0,43] |
| STTC | nội suy | 440 / 397 | -0,55 [-0,60 đến -0,51] | -0,35 [-0,38 đến -0,31] | **0,98 [0,85 đến 1,11]** | -0,47 [-0,52 đến -0,42] | -1,30 [-1,39 đến -1,21] | -0,27 [-0,33 đến -0,22] |
| CD | 0 | 378 / 338 | -0,38 [-0,48 đến -0,29] | -0,42 [-0,48 đến -0,36] | **2,75 [2,55 đến 2,93]** | -0,37 [-0,47 đến -0,28] | -1,34 [-1,46 đến -1,23] | -1,02 [-1,12 đến -0,92] |
| CD | nội suy | 378 / 338 | -0,34 [-0,41 đến -0,27] | -0,07 [-0,12 đến -0,03] | **3,25 [3,06 đến 3,44]** | -0,15 [-0,24 đến -0,07] | -1,08 [-1,19 đến -0,99] | -0,91 [-1,01 đến -0,80] |
| HYP | 0 | 176 / 161 | -0,46 [-0,54 đến -0,37] | -0,37 [-0,45 đến -0,30] | **2,87 [2,64 đến 3,13]** | -0,29 [-0,39 đến -0,19] | -1,01 [-1,15 đến -0,89] | -1,02 [-1,15 đến -0,90] |
| HYP | nội suy | 176 / 161 | -0,39 [-0,48 đến -0,30] | -0,41 [-0,48 đến -0,34] | **2,77 [2,49 đến 3,02]** | -0,60 [-0,68 đến -0,51] | -1,36 [-1,50 đến -1,23] | -0,92 [-1,06 đến -0,79] |

*Bảng 15. Tương quan hạng Spearman giữa tỷ phần IG và mức giảm logit khi che, tính theo từng cặp. Mỗi ô ghi trung vị rho, trong ngoặc là tỷ lệ cặp có rho > 0 và giá trị p của kiểm định Wilcoxon một phía.*

| Lớp | Cửa sổ, điền 0 | Cửa sổ, nội suy | 12 chuyển đạo |
| --- | --- | --- | --- |
| NORM | 0,83 (1,00; p = 1e-136) | 0,66 (1,00; p = 4e-136) | 0,42 (0,81; p = 2e-82) |
| MI | 0,26 (0,80; p = 1e-30) | 0,26 (0,78; p = 3e-30) | 0,38 (0,80; p = 2e-39) |
| STTC | 0,60 (0,84; p = 6e-49) | 0,14 (0,69; p = 9e-15) | 0,47 (0,91; p = 1e-60) |
| CD | 0,66 (0,97; p = 7e-54) | 0,60 (0,97; p = 3e-55) | 0,59 (0,98; p = 9e-57) |
| HYP | 0,60 (0,94; p = 1e-26) | 0,26 (0,83; p = 8e-21) | 0,65 (0,97; p = 6e-27) |

![Hình 7](figures/results/val_window.png)

*Hình 7. Mức giảm logit khi che từng cửa sổ trên mọi nhịp và chuyển đạo, sau khi trừ mức giảm trung bình của năm đối chứng khớp thời gian trong nhóm dương tính thật trên tập validation. Các cột biểu thị trung bình theo bệnh nhân kèm khoảng tin cậy 95% từ bootstrap theo bệnh nhân. Các số trong chú giải là số bệnh nhân.*

Với cả hai cách điền, chỉ cửa sổ QRS cho mức giảm logit vượt đối chứng ở mọi lớp (0,98-3,25 đơn vị logit, p sau hiệu chỉnh Holm ≤ 7,3e-26, 79-99% số cặp có chênh lệch dương). Chỉ ở NORM, cửa sổ T cũng vượt đối chứng, và khi nội suy, T vượt đối chứng nhiều hơn QRS về giá trị tuyệt đối (2,88 so với 2,49), nhưng QRS cao hơn trên mỗi đơn vị thời gian (19,8 so với 12,3). Ở STTC, che ST hoặc T làm logit giảm ít hơn đối chứng, còn ở HYP, chênh lệch âm ở cả ST và T không ủng hộ cách diễn giải theo kiểu tái cực “strain”. Mức giảm vượt đối chứng ở QRS của HYP phù hợp với tiêu chuẩn điện thế, còn CD có chênh lệch lớn nhất ở QRS khi nội suy (3,25 [3,06 đến 3,44]), phù hợp với QRS rộng hoặc bất thường. Ở MI, chỉ QRS vượt đối chứng, còn che ST hoặc T bằng cách điền 0 làm logit tăng nhẹ, phù hợp với nhồi máu cũ.

### 4.9 Kiểm tra ngẫu nhiên hóa tham số

Bước 12 xét đủ 2.267/2.267 cặp (ECG, lớp) dương tính thật đủ điều kiện trên tập validation, đúng các cặp ở bước 11 (1.865 ECG, 1.689 bệnh nhân, không loại cặp nào).

*Bảng 16. Tương quan hạng Spearman giữa giá trị tuyệt đối của attribution ở từng mẫu và giá trị tuyệt đối của IG đã lưu (`rho_abs`), trung vị [q25, q75] trên các cặp.*

| Lớp | Số cặp / bệnh nhân | trained_recomputed | head | stage4 | stage3 | stage2 | stage1 | stem | amplitude |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NORM | 863 / 818 | 1,00 [1,00 đến 1,00] | 0,65 [0,63 đến 0,68] | 0,54 [0,52 đến 0,57] | 0,52 [0,50 đến 0,55] | 0,51 [0,49 đến 0,53] | 0,51 [0,49 đến 0,53] | 0,50 [0,48 đến 0,52] | 0,67 [0,65 đến 0,69] |
| MI | 410 / 369 | 1,00 [1,00 đến 1,00] | 0,65 [0,62 đến 0,68] | 0,58 [0,56 đến 0,60] | 0,54 [0,52 đến 0,57] | 0,52 [0,50 đến 0,55] | 0,53 [0,50 đến 0,55] | 0,51 [0,49 đến 0,54] | 0,66 [0,64 đến 0,69] |
| STTC | 440 / 397 | 1,00 [1,00 đến 1,00] | 0,64 [0,61 đến 0,67] | 0,62 [0,59 đến 0,64] | 0,53 [0,51 đến 0,55] | 0,54 [0,52 đến 0,57] | 0,54 [0,52 đến 0,57] | 0,52 [0,50 đến 0,54] | 0,69 [0,67 đến 0,71] |
| CD | 378 / 338 | 1,00 [1,00 đến 1,00] | 0,61 [0,58 đến 0,64] | 0,57 [0,55 đến 0,59] | 0,55 [0,52 đến 0,57] | 0,54 [0,51 đến 0,56] | 0,54 [0,52 đến 0,57] | 0,53 [0,50 đến 0,55] | 0,68 [0,65 đến 0,70] |
| HYP | 176 / 161 | 1,00 [1,00 đến 1,00] | 0,60 [0,57 đến 0,63] | 0,58 [0,55 đến 0,61] | 0,55 [0,52 đến 0,58] | 0,55 [0,51 đến 0,58] | 0,55 [0,51 đến 0,58] | 0,52 [0,48 đến 0,55] | 0,69 [0,65 đến 0,72] |

*Bảng 17. Hệ số làm giàu theo cửa sổ cho từng đối chứng, trung bình theo bệnh nhân [khoảng tin cậy 95% từ bootstrap theo bệnh nhân ở bước 12].*

| Lớp | Cửa sổ | trained | stem | amplitude |
| --- | --- | --- | --- | --- |
| NORM | QRS | 3,09 [3,04 đến 3,13] | 3,08 [3,04 đến 3,12] | 2,46 [2,43 đến 2,49] |
| NORM | ST | 0,42 [0,41 đến 0,43] | 0,58 [0,57 đến 0,59] | 0,70 [0,69 đến 0,71] |
| NORM | T | 1,20 [1,18 đến 1,22] | 0,90 [0,89 đến 0,92] | 1,02 [1,01 đến 1,04] |
| MI | QRS | 3,99 [3,89 đến 4,10] | 3,20 [3,11 đến 3,29] | 2,55 [2,48 đến 2,61] |
| MI | ST | 0,51 [0,49 đến 0,54] | 0,66 [0,65 đến 0,68] | 0,84 [0,82 đến 0,86] |
| MI | T | 0,48 [0,45 đến 0,50] | 0,74 [0,72 đến 0,76] | 0,88 [0,86 đến 0,90] |
| STTC | QRS | 2,85 [2,76 đến 2,93] | 3,03 [2,95 đến 3,10] | 2,68 [2,61 đến 2,74] |
| STTC | ST | 0,80 [0,77 đến 0,82] | 0,77 [0,76 đến 0,79] | 0,87 [0,85 đến 0,88] |
| STTC | T | 0,89 [0,86 đến 0,93] | 0,71 [0,69 đến 0,72] | 0,79 [0,78 đến 0,81] |
| CD | QRS | 3,51 [3,40 đến 3,61] | 2,99 [2,91 đến 3,07] | 2,60 [2,54 đến 2,66] |
| CD | ST | 0,82 [0,78 đến 0,86] | 0,75 [0,72 đến 0,77] | 0,84 [0,82 đến 0,86] |
| CD | T | 0,49 [0,48 đến 0,51] | 0,82 [0,80 đến 0,84] | 0,92 [0,90 đến 0,94] |
| HYP | QRS | 2,69 [2,58 đến 2,82] | 3,22 [3,10 đến 3,34] | 2,83 [2,73 đến 2,93] |
| HYP | ST | 0,93 [0,87 đến 0,98] | 0,76 [0,73 đến 0,79] | 0,85 [0,82 đến 0,87] |
| HYP | T | 0,93 [0,89 đến 0,97] | 0,77 [0,73 đến 0,80] | 0,87 [0,83 đến 0,90] |

Hệ số làm giàu của `trained_recomputed` trùng với `trained` đến hai chữ số thập phân ở mọi ô. Bước 12 lấy mẫu lại riêng cho bootstrap. Với trọng số đã huấn luyện, các giá trị trung bình khớp với bước 10, còn các khoảng tin cậy có thể lệch nhẹ.

![Hình 8](figures/results/val_sanity.png)

*Hình 8. Mỗi ô biểu diễn một lớp trên tập validation. Hàng trên cho thấy hệ số làm giàu theo cửa sổ ở từng đối chứng. Hàng dưới cho thấy tương quan hạng Spearman theo giá trị tuyệt đối của attribution so với IG đã lưu. Các điểm là trung vị và các thanh biểu thị khoảng tứ phân vị.*

Khi tính lại IG với trọng số đã huấn luyện, trung vị `rho_abs` theo lớp là 0,9997-0,9998 (q25 ≥ 0,9995), trung vị `rho_signed` là 0,9999 và trung vị `rho_cell` là 1,0000. Ở mọi lớp và cửa sổ, hệ số làm giàu trung bình lệch không quá 0,0003 so với IG đã lưu. Ảnh hưởng của việc đổi từ TF32 sang float32 là không đáng kể so với mức giảm ít nhất 0,35 của trung vị `rho_abs` khi khởi tạo lại trọng số.

Thứ hạng theo giá trị có dấu nhạy với trọng số trong lần ngẫu nhiên hóa này. Trung vị `rho_signed` theo lớp nằm trong khoảng -0,43 đến 0,38 sau khi khởi tạo lại head, -0,04 đến 0,04 ở stage 2, -0,01 đến 0,02 ở stage 1 và -0,01 đến 0,00 ở stem.

Thứ hạng theo giá trị tuyệt đối được giữ lại một phần. Trung vị `rho_abs` theo lớp là 0,60-0,65 sau khi khởi tạo lại head, 0,50-0,53 ở stem và 0,50-0,65 khi xét tất cả các mức ngẫu nhiên hóa. Đối chứng chỉ dùng biên độ cho kết quả 0,66-0,69, cao hơn mọi trung vị theo lớp ở các mức này. Kết quả phù hợp với việc thừa số đầu vào $x$ vẫn có mặt trong IG khi dùng baseline 0, bất kể trọng số. Các hệ số tương quan này không cho biết biên độ giải thích được bao nhiêu phần của thứ hạng. Thứ hạng các ô chuyển đạo × cửa sổ theo tổng attribution dương cũng ít thay đổi. Trung vị `rho_cell` theo lớp là 0,74-0,91 ở các mức ngẫu nhiên hóa và 0,81-0,89 khi chỉ dùng biên độ.

Hệ số làm giàu QRS theo lớp là 2,69-3,99 với trọng số đã huấn luyện, 2,99-3,22 với mạng hoàn toàn ngẫu nhiên và 2,46-2,83 khi chỉ dùng biên độ. Vì vậy, riêng hệ số QRS gần 3 chưa đủ để kết luận model đã học được gì. Hai đối chứng không định lượng được biên độ làm tăng tỷ phần QRS của model đã huấn luyện bao nhiêu, cũng không tách được ảnh hưởng của biên độ khỏi ảnh hưởng của kiến trúc. Bằng chứng cho thấy model dựa vào QRS đến từ thí nghiệm che không dùng gradient ở bước 11.

So với giá trị ở stem, ước lượng điểm của hệ số QRS với trọng số đã huấn luyện cao hơn ở MI (3,99 [3,89 đến 4,10] so với 3,20 [3,11 đến 3,29]) và CD (3,51 [3,40 đến 3,61] so với 2,99 [2,91 đến 3,07]). Hai giá trị gần nhau ở NORM (3,09 so với 3,08). Giá trị với trọng số đã huấn luyện thấp hơn ở STTC (2,85 so với 3,03) và HYP (2,69 so với 3,22). Các so sánh này chỉ mô tả một lần ngẫu nhiên hóa tích lũy. Khoảng tin cậy được tính riêng cho từng đối chứng, nên không dùng để kiểm định chênh lệch theo cặp.

Hệ số làm giàu QRS không tăng hay giảm đều qua các mức. Khoảng giá trị giữa các lớp là 1,75-2,66 ở stage 4, 1,75-2,29 ở stage 3, 2,86-3,34 ở stage 1 và 2,99-3,22 ở stem. Riêng STTC tăng từ 2,58 ở head lên 2,66 ở stage 4 rồi giảm còn 1,75 ở stage 3.

Một số khác biệt ở ST và T rõ hơn với trọng số đã huấn luyện. Ở NORM, hệ số làm giàu T là 1,20 [1,18 đến 1,22] với trọng số đã huấn luyện, 0,90 ở stem và 1,02 khi chỉ dùng biên độ. Thí nghiệm che ở bước 11 cũng xác nhận model dùng sóng T làm bằng chứng cho NORM. Ở MI và CD, hệ số T lần lượt là 0,48 và 0,49 với trọng số đã huấn luyện, so với 0,74 và 0,82 ở stem. Ở NORM, hệ số ST là 0,42 với trọng số đã huấn luyện, 0,58 ở stem và 0,70 khi chỉ dùng biên độ. Khi lấy hệ số làm giàu ST trung bình của từng lớp STTC, CD và HYP chia cho giá trị của NORM, tỷ số là 1,90-2,21 với trọng số đã huấn luyện, 1,29-1,34 ở stem và 1,21-1,24 khi chỉ dùng biên độ.

### 4.10 Độ bền với nhiễu

Trên tập test sạch, macro AUROC đạt 0,925 và macro F1 đạt 0,741, khớp với kết quả đã báo cáo. Xác suất tính lại lệch tối đa 0,000521 so với bước 05, trong dung sai 0,001. Từ 24 xuống 12 dB, mức thay đổi tuyệt đối của macro AUROC không vượt quá 0,004 với cả ba loại nhiễu cộng. Ở 0 dB, chênh lệch so với tín hiệu sạch là -0,056 với nhiễu tĩnh, -0,014 với trôi đường nền và -0,003 với nhiễu từng đợt (Bảng 18). Mức 0 dB của nhiễu từng đợt tính trong đợt. Các đợt chiếm trung bình 0,170 tổng số mẫu và SNR trung bình trên toàn bản ghi là 7,8 dB.

Khi mất 1, 3 và 6 chuyển đạo, macro AUROC thay đổi lần lượt -0,007, -0,039 và -0,123. Với 6 chuyển đạo bị mất, macro F1 giảm nhiều hơn (-0,258). F1 tính trên quyết định ở ngưỡng cố định của bước 06, còn AUROC đo khả năng xếp hạng. Tỷ lệ quyết định ECG–lớp thay đổi so với tín hiệu sạch tăng theo mức nhiễu, đạt 0,156 với nhiễu tĩnh 0 dB và 0,229 khi mất 6 chuyển đạo.

*Bảng 18. Hiệu năng trên tập test. Δ là giá trị sau gây nhiễu trừ giá trị sạch. Trong ngoặc vuông là khoảng tin cậy 95% từ bootstrap ghép cặp theo bệnh nhân.*

| Điều kiện | Macro AUROC [KTC] | Δ macro AUROC [KTC] | Macro F1 | Δ macro F1 [KTC] | Tỷ lệ đổi quyết định |
| --- | --- | --- | --- | --- | --- |
| Sạch | 0,925 [0,918 đến 0,932] | 0,000 [0,000 đến 0,000] | 0,741 | 0,000 [0,000 đến 0,000] | 0,000 |
| Trôi đường nền 12 dB | 0,925 [0,917 đến 0,931] | -0,001 [-0,001 đến 0,000] | 0,740 | 0,000 [-0,005 đến 0,004] | 0,011 |
| Trôi đường nền 6 dB | 0,922 [0,914 đến 0,929] | -0,004 [-0,005 đến -0,002] | 0,730 | -0,011 [-0,018 đến -0,004] | 0,031 |
| Trôi đường nền 0 dB | 0,911 [0,903 đến 0,919] | -0,014 [-0,017 đến -0,011] | 0,708 | -0,032 [-0,042 đến -0,023] | 0,062 |
| Nhiễu tĩnh 12 dB | 0,922 [0,914 đến 0,929] | -0,004 [-0,005 đến -0,002] | 0,734 | -0,007 [-0,013 đến -0,001] | 0,026 |
| Nhiễu tĩnh 6 dB | 0,911 [0,902 đến 0,918] | -0,015 [-0,018 đến -0,011] | 0,701 | -0,040 [-0,050 đến -0,029] | 0,069 |
| Nhiễu tĩnh 0 dB | 0,870 [0,859 đến 0,880] | -0,056 [-0,064 đến -0,048] | 0,608 | -0,133 [-0,150 đến -0,117] | 0,156 |
| Nhiễu từng đợt 12 dB | 0,925 [0,917 đến 0,931] | -0,001 [-0,001 đến 0,000] | 0,739 | -0,001 [-0,005 đến 0,002] | 0,008 |
| Nhiễu từng đợt 6 dB | 0,924 [0,916 đến 0,930] | -0,002 [-0,002 đến -0,001] | 0,736 | -0,005 [-0,008 đến 0,000] | 0,013 |
| Nhiễu từng đợt 0 dB | 0,922 [0,914 đến 0,929] | -0,003 [-0,004 đến -0,002] | 0,736 | -0,005 [-0,011 đến 0,001] | 0,022 |
| Mất 1 chuyển đạo | 0,919 [0,911 đến 0,926] | -0,007 [-0,010 đến -0,004] | 0,725 | -0,016 [-0,025 đến -0,006] | 0,039 |
| Mất 3 chuyển đạo | 0,886 [0,877 đến 0,895] | -0,039 [-0,045 đến -0,033] | 0,659 | -0,081 [-0,097 đến -0,064] | 0,100 |
| Mất 6 chuyển đạo | 0,802 [0,790 đến 0,814] | -0,123 [-0,134 đến -0,112] | 0,483 | -0,258 [-0,278 đến -0,237] | 0,229 |

Trên 200 cặp ECG–lớp dương thật khi tín hiệu sạch (40 cặp mỗi lớp), thứ hạng độ lớn IG theo mẫu thay đổi ngay cả khi hiệu năng phân loại thay đổi ít (Bảng 19). Với nhiễu tĩnh 12 dB, macro AUROC thay đổi -0,004. Trung vị tương quan Spearman giữa bản đồ sạch và bản đồ nhiễu dao động từ 0,48 đến 0,56 giữa các lớp khi xét độ lớn IG theo mẫu (rho_abs), và từ 0,95 đến 0,97 khi xét tỷ phần IG dương theo ô chuyển đạo × cửa sổ tính từ đỉnh R (rho_cell). Ở 0 dB với nhiễu tĩnh, các khoảng tương ứng là 0,17 đến 0,24 và 0,70 đến 0,80. Thay đổi trung vị của tỷ phần IG dương trong cửa sổ QRS là -0,20 đến -0,10. Khi mất 6 chuyển đạo, trung vị rho_cell chỉ còn 0,28 đến 0,38.

Với nhiễu từng đợt ở 0 dB, IG dương tập trung vào các mẫu trong đợt. Hệ số làm giàu là tỷ phần IG dương trong đợt chia cho tỷ phần mẫu thuộc đợt. Dùng cùng mặt nạ, trung vị theo lớp là 1,33 đến 1,57 trên bản đồ nhiễu và 0,95 đến 1,02 trên bản đồ sạch. Hình 9 cho thấy hiệu năng và độ ổn định IG ở từng mức nhiễu.

*Bảng 19. Độ ổn định của IG trên tập test. Mỗi ô cho biết khoảng từ trung vị thấp nhất đến trung vị cao nhất giữa các lớp (40 cặp mỗi lớp). Δ tỷ phần QRS được tính bằng tỷ phần sau gây nhiễu trừ tỷ phần sạch.*

| Điều kiện | rho_abs | rho_cell | Δ tỷ phần QRS | Làm giàu trong đợt (sạch) | Làm giàu trong đợt (nhiễu) |
| --- | --- | --- | --- | --- | --- |
| Trôi đường nền 12 dB | 0,65 đến 0,72 | 0,94 đến 0,97 | -0,03 đến -0,02 | — | — |
| Trôi đường nền 6 dB | 0,46 đến 0,55 | 0,83 đến 0,91 | -0,08 đến -0,06 | — | — |
| Trôi đường nền 0 dB | 0,30 đến 0,41 | 0,68 đến 0,82 | -0,16 đến -0,10 | — | — |
| Nhiễu tĩnh 12 dB | 0,48 đến 0,56 | 0,95 đến 0,97 | -0,04 đến -0,03 | — | — |
| Nhiễu tĩnh 6 dB | 0,31 đến 0,39 | 0,84 đến 0,91 | -0,10 đến -0,08 | — | — |
| Nhiễu tĩnh 0 dB | 0,17 đến 0,24 | 0,70 đến 0,80 | -0,20 đến -0,10 | — | — |
| Nhiễu từng đợt 12 dB | 0,89 đến 0,91 | 0,99 đến 1,00 | -0,01 đến 0,00 | 0,95 đến 1,02 | 1,02 đến 1,15 |
| Nhiễu từng đợt 6 dB | 0,85 đến 0,88 | 0,98 đến 0,99 | -0,02 đến -0,01 | 0,95 đến 1,02 | 1,14 đến 1,31 |
| Nhiễu từng đợt 0 dB | 0,80 đến 0,84 | 0,95 đến 0,97 | -0,04 đến -0,03 | 0,95 đến 1,02 | 1,33 đến 1,57 |
| Mất 1 chuyển đạo | 0,71 đến 0,75 | 0,83 đến 0,85 | 0,00 đến 0,01 | — | — |
| Mất 3 chuyển đạo | 0,47 đến 0,49 | 0,53 đến 0,59 | -0,03 đến 0,02 | — | — |
| Mất 6 chuyển đạo | 0,23 đến 0,29 | 0,28 đến 0,38 | -0,04 đến 0,03 | — | — |

![Hình 9. Hiệu năng và độ ổn định IG theo điều kiện nhiễu](figures/results/test_robustness.png)

*Hình 9. Trên tập test, các ô lần lượt biểu diễn macro AUROC theo SNR cho ba loại nhiễu cộng, macro AUROC theo số chuyển đạo bị mất, tỷ lệ đổi quyết định theo điều kiện và trung vị tương quan Spearman của độ lớn IG theo lớp và điều kiện.*

Trên ECG không thêm nhiễu, macro AUROC là 0,921 ở 513 ECG có ít nhất một nhãn nhiễu do người chú giải PTB-XL gán và 0,927 ở 1.645 ECG không có nhãn nhiễu. Chênh lệch là -0,006 [-0,025 đến 0,011]. So với nhóm không có nhãn nhiễu, chênh lệch là -0,001 [-0,022 đến 0,021] với nhãn trôi đường nền, -0,008 [-0,034 đến 0,013] với nhãn nhiễu tĩnh và -0,025 [-0,105 đến 0,031] với nhãn nhiễu từng đợt. Mọi khoảng tin cậy của chênh lệch đều chứa 0. Chỉ 2 ECG có nhãn `electrodes_problems` nên nhóm này không được đánh giá. Các nhãn của người chú giải khác với cờ QC của bước 02. Một ECG có thể mang nhiều nhãn nên các nhóm theo từng nhãn chồng lấp nhau, nhưng mỗi nhóm đều được so với cùng nhóm ECG không có nhãn. Thành phần ca bệnh giữa các nhóm khác nhau nên so sánh này chỉ mang tính mô tả.

## 5. Thảo luận

**RQ1.** ResNet1D phân loại năm superclass với macro AUROC 0,925 và macro AUPRC 0,820 trên tập test, nằm trong khoảng của benchmark PTB-XL. NORM là lớp dễ nhất. HYP là lớp khó nhất: ít ca dương nhất (262 ca trong test), AUPRC thấp nhất (0,669) và ngưỡng chọn trên validation thấp nhất (0,20). Phân tích lỗi cho thấy model nghiêng về dự đoán NORM và STTC (FP nhiều hơn FN), và hay bỏ sót CD (FN nhiều hơn FP).

**RQ2.** IG với baseline 0 có xu hướng bám theo biên độ, nên QRS chiếm ưu thế ở mọi lớp [8, 9]. Khác biệt giữa các lớp thể hiện khi so sánh tỷ phần với NORM. Tỷ phần attribution trong cửa sổ ST của STTC, CD và HYP gấp 2,1-2,3 lần NORM. HYP làm nổi bật V5, V1 và V6, các chuyển đạo dùng trong tiêu chuẩn điện thế Sokolow-Lyon [10]. CD nhấn mạnh V1 và các chuyển đạo vùng dưới III và aVF, còn đường cong theo nhịp rộng hơn phù hợp với QRS kéo dài trong rối loạn dẫn truyền. MI phù hợp một phần với tiêu chuẩn ECG vì attribution tập trung mạnh ở vùng QRS, tương ứng với những thay đổi khi nhồi máu đã hình thành. STTC ít phù hợp nhất, với hệ số làm giàu của ST và T dưới 1 dù tỷ phần ST cao hơn NORM. Thí nghiệm che xác nhận model dựa vào QRS và dùng sóng T làm bằng chứng cho NORM, còn kết quả ở STTC không ủng hộ việc model dựa chủ yếu vào ST hay T. Các nghiên cứu trước về attribution trên ECG là cơ sở để so sánh trên toàn tập và kiểm tra thêm độ tin cậy [6, 7].

**RQ3.** Che đoạn có attribution cao làm xác suất giảm gấp 2,3 lần so với che đoạn đối chứng (p = 6,6 × 10⁻⁶ trên 98 bệnh nhân). Khi che mọi nhịp với cả hai cách điền, chỉ QRS vượt đối chứng ở mọi lớp (7,2-24,1 đơn vị logit trên mỗi đơn vị thời gian). Phép thử không dùng gradient xác nhận model dựa vào QRS, dù biên độ có thể làm tăng tỷ phần IG. Với STTC, che ST hoặc T có tác động nhỏ hơn đối chứng, nên model chủ yếu dựa vào QRS, có thể do biến đổi QRS đi kèm biến đổi ST-T. Trung vị rho theo cửa sổ là 0,26-0,83 khi điền 0 (thấp nhất ở MI) và 0,14-0,66 khi nội suy (thấp nhất ở STTC, 0,14 so với 0,26 ở MI). Theo chuyển đạo, trung vị rho là 0,38-0,65. Mọi kiểm định Wilcoxon một phía cho tương quan hạng (Bảng 15) đều có p < 1e-14.

Hệ số làm giàu QRS gần 3 cũng xuất hiện với mạng hoàn toàn ngẫu nhiên, nên riêng giá trị này chưa cho biết model đã học được gì. Hệ số làm giàu T ở NORM và tỷ số hệ số làm giàu ST của STTC, CD và HYP so với NORM đều cao hơn với trọng số đã huấn luyện so với cả hai đối chứng. Vì QRS vẫn có hệ số cao khi không dùng trọng số đã huấn luyện, báo cáo chỉ nên dùng một vùng làm bằng chứng cho dự đoán khi có khác biệt so với nhóm đối chiếu và thí nghiệm che xác nhận vai trò của vùng đó.

Với RQ3, ở mức nhiễu tĩnh 12 dB, thứ hạng tỷ phần theo ô chuyển đạo × cửa sổ ổn định hơn thứ hạng theo từng mẫu. Ở 0 dB, IG dương tập trung vào các mẫu nằm trong đợt nhiễu. Vì vậy, báo cáo nên viện dẫn bằng chứng đã được tổng hợp theo cửa sổ và xác nhận bằng phép che. Vị trí đỉnh trên một bản đồ nhiệt có thể thay đổi khi có nhiễu.

**Overfit.** Validation loss bắt đầu tăng sau epoch 12, trong khi validation AUROC gần như đi ngang. Dừng sớm và cách chọn checkpoint đã xử lý được việc này, nhưng các lần chạy sau có thể thử regularization mạnh hơn hoặc tăng cường dữ liệu (data augmentation).

## 6. Hạn chế

- **Một lần chạy.** Mọi kết quả đến từ một lần huấn luyện với seed 42. Bootstrap của bản đồ đo độ bất định theo bệnh nhân cho model đã huấn luyện.
- **Nhãn.** Nhãn lấy từ chú thích của PTB-XL, không phải chẩn đoán lâm sàng đã xác nhận. Quyết định D1 tính một lớp là dương kể cả khi likelihood của mã SCP bằng 0, nên một số ca dương không chắc chắn.
- **Giải thích.** Bản đồ chỉ dùng IG dương và một baseline 0. Các cửa sổ cố định tính từ đỉnh R chỉ xấp xỉ các pha của nhịp tim và không xác định ranh giới từng sóng. Thí nghiệm che cục bộ đo độ nhạy của model trên các cửa sổ đã lấy mẫu. Ý nghĩa lâm sàng của heatmap chưa được kiểm chứng.
- **Nhóm người.** Nhiều ô trong bảng theo nhóm có ít ca dương. Nhóm có cờ QC chỉ có 71 ECG, và ECG không có cờ QC vẫn có thể bị nhiễu.
- **Tập dùng để lập bản đồ.** Bản đồ dùng tập validation, cũng là tập dùng để chọn checkpoint và ngưỡng.
- **Phạm vi.** Lần chạy này chỉ dùng tín hiệu chưa lọc ở 100 Hz và một kiến trúc. Biến thể đã lọc vẫn cần được đánh giá. Trình xem Streamlit hiển thị ECG, dự đoán, bản đồ nhiệt IG tùy chọn và bằng chứng hiện có của nhóm theo cửa sổ.
- **Che theo cửa sổ.** Mặt nạ đối chứng sau khi dịch vòng có thể trùng với sóng khác, kể cả QRS. Chênh lệch âm nghĩa là logit giảm ít hơn so với mức giảm trung bình khi đặt cùng mặt nạ ở vị trí khác. Tín hiệu sau khi che nằm ngoài phân phối. Hai cách điền cho cùng tập cửa sổ có chênh lệch dương trong từng lớp và đều xếp QRS đầu tiên theo chênh lệch trên mỗi đơn vị thời gian ở mọi lớp. Sự nhất quán này làm giảm bớt lo ngại về cách điền. Mức giảm logit chưa được hiệu chuẩn để so sánh giữa các lớp.
- **Ngẫu nhiên hóa tham số.** Chúng tôi chỉ chạy một chuỗi ngẫu nhiên hóa tích lũy với một seed gốc, chưa thử khởi tạo lại từng lớp mạng độc lập hay lặp lại cả chuỗi với seed khác. Các khoảng tin cậy chỉ mô tả từng đối chứng riêng lẻ.
- **Độ bền với nhiễu.** Chúng tôi thử nhiễu tổng hợp với một seed cho mỗi mức. Nhiễu điện lưới và bản ghi nhiễu cơ hoặc nhiễu do điện cực chuyển động nằm ngoài phạm vi phép thử. Độ ổn định của IG được đánh giá trên 40 cặp dương thật khi tín hiệu sạch cho mỗi lớp. So sánh theo nhãn nhiễu của người chú giải PTB-XL chỉ mang tính mô tả.
- **Mục đích sử dụng.** Đây là code nghiên cứu. Không dùng cho quyết định lâm sàng.

## 7. Khả năng tái lập

Các bước 00-09 chạy với commit `39b96a809` của nhánh `develop`. Bước 10 chạy với commit `48d122dca` của nhánh `develop`. Bước 11 chạy với commit `6793ad9d6` của nhánh `develop` trên CUDA ở float32 (tắt TF32). Bước 12 chạy với commit `d9e44162f` của nhánh `develop` trên CUDA ở float32 (tắt TF32 và autocast). Bước 13 chạy trên CUDA ở float32 (tắt TF32) với mã nguồn của bước này giống hệt mã tại commit `775de529d`. Bản tóm tắt không ghi commit. Chênh lệch tuyệt đối lớn nhất so với xác suất đã công bố trên tập test là 5,2e-4 (dung sai 1e-3). Mã băm cấu hình dữ liệu là `a3a37a209fe729d1e8879566c87d35e106363d80256174c3d19d17d35322094b`. SHA256 của checkpoint là `b7489d1bcb0b18a381cd2cbc50327b38d238af75d6f4a4dfe701a5f8bd021f86`.

Các lệnh dưới đây chạy lại toàn bộ từ thư mục gốc của repo. Nếu dùng GPU, cài PyTorch bản CUDA trước khi cài project.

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

Huấn luyện trên GPU không cho kết quả giống hệt nhau tới từng bit giữa các phần cứng và phiên bản thư viện khác nhau, nên chạy lại có thể lệch nhẹ ở các chữ số cuối.

## 8. Kết luận

Toàn bộ pipeline đã chạy đầu-cuối trên PTB-XL. Một ResNet1D 3,9 triệu tham số đạt macro AUROC 0,925 trên tập test, tương đương benchmark đã công bố. Thí nghiệm che xác nhận Integrated Gradients làm nổi bật những phần tín hiệu mà model thực sự sử dụng. Heatmap cũng cho thấy attribution có thể rơi vào nhiễu, nên cần đọc cẩn thận. Bản đồ trên tập validation cho thấy QRS chiếm ưu thế, phù hợp với xu hướng IG dùng baseline 0 bám theo biên độ, đồng thời cho thấy khác biệt giữa các lớp về chuyển đạo, cửa sổ và đường cong theo nhịp. Che trên mọi nhịp xác nhận model dựa vào QRS ở mọi lớp và dùng sóng T làm bằng chứng cho NORM, còn ở STTC, mức giảm logit khi che ST hoặc T thấp hơn đối chứng khớp thời gian. Cả mạng hoàn toàn ngẫu nhiên lẫn biên độ đầu vào đều cho hệ số làm giàu QRS cao, còn hệ số làm giàu T ở NORM và tỷ số hệ số làm giàu ST của STTC, CD và HYP so với NORM đều cao hơn khi dùng trọng số đã huấn luyện. Từ 24 xuống 12 dB, macro AUROC trên tập test thay đổi tối đa 0,004 với cả ba loại nhiễu cộng, còn với nhiễu tĩnh 0 dB và khi mất 6 chuyển đạo, chênh lệch lần lượt là -0,056 và -0,123. Các bước tiếp theo là chạy lặp nhiều seed, ablation với tín hiệu đã lọc và thử nghiệm với nhiễu ghi thực tế.

## Tài liệu tham khảo

1. Wagner et al., 2020. "PTB-XL, a large publicly available electrocardiography dataset". Scientific Data.
2. Strodthoff et al., 2021. "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL". IEEE Journal of Biomedical and Health Informatics. Các giá trị benchmark ở mục 4.2 lấy từ Bảng II của arXiv:2004.13701 (đọc ngày 2026-11-29).
3. Sundararajan et al., 2017. "Axiomatic Attribution for Deep Networks". Proceedings of ICML.
4. He et al., 2016. "Deep Residual Learning for Image Recognition". Proceedings of CVPR.
5. Kokhlikyan et al., 2020. "Captum: A unified and generic model interpretability library for PyTorch". arXiv:2009.07896.
6. Wagner, Mehari, Haverkamp and Strodthoff, 2024. "Explaining deep learning for ECG analysis: building blocks for auditing and knowledge discovery". Comput Biol Med 176:108525.
7. Arends et al., 2026. "Signal or noise? Evaluating commonly used attribution methods for explaining deep neural networks in electrocardiogram classification". Eur Heart J Digit Health 7(3), doi:10.1093/ehjdh/ztag038.
8. Gumpfer et al., 2026. "Beyond local inspection: global, guideline-grounded evaluation of post-hoc XAI methods for ECG classification". arXiv:2607.24035.
9. Sturmfels, Lundberg and Lee, 2020. "Visualizing the impact of feature attribution baselines". Distill.
10. Sokolow and Lyon, 1949. "The ventricular complex in left ventricular hypertrophy as obtained by unipolar precordial and limb leads". Am Heart J 37:161-186.
11. Efron and Tibshirani, 1993. "An Introduction to the Bootstrap". Chapman & Hall.

## Phụ lục: lịch sử huấn luyện

*Bảng 20. Lịch sử huấn luyện theo epoch.*

| Epoch | Train loss | Val loss | Val macro AUROC | Val macro AUPRC | Learning rate |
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
