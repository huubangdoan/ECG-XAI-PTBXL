# Phân loại đa nhãn ECG có giải thích trên PTB-XL: kết quả lần chạy đầy đủ đầu tiên

Bản tiếng Anh: [RESULTS.md](RESULTS.md).

## Tóm tắt

Chúng tôi huấn luyện một mạng residual một chiều (ResNet1D) trên điện tâm đồ (ECG) 12 chuyển đạo, tần số 100 Hz, của bộ dữ liệu PTB-XL 1.0.3. Mạng dự đoán năm nhóm chẩn đoán lớn (superclass): NORM, MI, STTC, CD và HYP. Sau đó chúng tôi giải thích dự đoán bằng Integrated Gradients (IG) và kiểm chứng phần giải thích bằng thí nghiệm che (occlusion).

Trên tập test giữ riêng (2.158 ECG), model đạt macro AUROC 0,925, macro AUPRC 0,820 và macro F1 0,741. Ngưỡng của từng lớp chỉ được chọn trên tập validation. Kết quả này tương đương benchmark PTB-XL đã công bố cho cùng bài toán ở 100 Hz. Phì đại (HYP) là lớp yếu nhất (AUPRC 0,669, F1 0,602).

Trong thí nghiệm che, che đoạn 0,5 giây có attribution IG cao nhất làm xác suất dự đoán giảm nhiều hơn che một đoạn đối chứng ngẫu nhiên cùng kích thước: trung bình 0,028 so với 0,012. Đoạn attribution cao làm giảm nhiều hơn ở 74/100 cặp, kiểm định Wilcoxon một phía p = 6,6 × 10⁻⁶ trên 98 bệnh nhân. Như vậy attribution chỉ ra những phần tín hiệu mà model thực sự dùng, nhưng attribution không phải bằng chứng lâm sàng: một heatmap cho thấy attribution mạnh rơi vào nhiễu đường nền. Mọi con số đều đến từ một lần huấn luyện với seed 42.

## 1. Giới thiệu

PTB-XL là bộ dữ liệu ECG 12 chuyển đạo công khai lớn, có nhãn của chuyên gia và cách chia tập theo bệnh nhân do tác giả đề xuất. Bộ dữ liệu phù hợp cho cả bài toán phân loại lẫn việc phân tích model ra quyết định dựa trên đâu. Dự án xây dựng một pipeline đầu-cuối, chạy lại được, để trả lời ba câu hỏi nghiên cứu trong [đề cương dự án](PROJECT_PROPOSAL.md):

- **RQ1 (phân loại).** ResNet1D phân loại ECG 12 chuyển đạo vào năm superclass tốt tới mức nào?
- **RQ2 (giải thích).** Với mỗi lớp được dự đoán, chuyển đạo và khoảng thời gian nào nhận attribution IG cao?
- **RQ3 (kiểm chứng).** Khi bị che, vùng có attribution IG cao có làm thay đổi đầu ra của model nhiều hơn vùng đối chứng không?

Tài liệu này báo cáo lần chạy đầu tiên của toàn bộ pipeline (bước 00-09) trên toàn bộ dữ liệu. Ứng dụng tương tác (bước 7 của đề cương) không nằm trong lần chạy này.

## 2. Dữ liệu

Chúng tôi dùng PTB-XL 1.0.3 ở 100 Hz. Mỗi ECG là một mảng 12 × 1.000 (10 giây, các chuyển đạo I, II, III, aVR, aVL, aVF, V1-V6). Nhãn là năm superclass chẩn đoán, lấy từ `scp_codes` và `scp_statements.csv`. Một ECG có thể mang nhiều nhãn cùng lúc.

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

Pipeline gồm mười bước. Mỗi bước là một script trong `scripts/`, đọc đầu ra của các bước trước và ghi đầu ra của riêng nó. Sơ đồ đọc theo hình chữ S: trái sang phải, rồi phải sang trái, rồi lại trái sang phải.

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
        s07["07 Giải thích<br/>Integrated Gradients"] --> s08["08 Kiểm chứng giải thích<br/>thí nghiệm che"] --> s09["09 Phân tích lỗi<br/>theo nhóm"]
    end
    R1 --> R2 --> R3
```

Mỗi tập dữ liệu có đúng một vai trò. Chỉ tập train được dùng để học trọng số và thống kê chuẩn hóa. Chỉ tập validation được dùng để chọn checkpoint và ngưỡng. Tập test chỉ được dùng một lần, cho metrics cuối cùng và phân tích lỗi.

```mermaid
flowchart LR
    train["Train, fold 1-8<br/>học trọng số và<br/>thống kê chuẩn hóa"] --> val["Validation, fold 9<br/>epoch tốt nhất, ngưỡng từng lớp,<br/>IG và thí nghiệm che"] --> test["Test, fold 10<br/>metrics cuối và<br/>phân tích lỗi"]
```

### 3.2 Tiền xử lý

Đầu vào của model là tín hiệu chưa lọc (`raw`), đơn vị mV. Khi nạp dữ liệu, mỗi chuyển đạo được chuẩn hóa z-score bằng trung bình và độ lệch chuẩn của tập train. Validation và test dùng lại thống kê của tập train. Pipeline có sẵn một biến thể đã lọc thông dải (`filt`, Butterworth 0,5-40 Hz, bậc 3, pha không) để làm ablation sau này (quyết định D3), nhưng lần chạy này không dùng.

### 3.3 Model

ResNet1D gồm một khối stem (tích chập kernel 7, stride 2, batch normalization, ReLU, max pooling) và bốn tầng residual, mỗi tầng có hai basic block. Các tầng có lần lượt 64, 128, 256 và 512 kênh. Mỗi tầng mới giảm một nửa chiều thời gian. Phần đầu ra gồm global average pooling, dropout 0,2 và một lớp tuyến tính năm đầu ra, mỗi lớp một logit. Model có 3.851.397 tham số.

### 3.4 Huấn luyện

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

## 4. Kết quả

### 4.1 Huấn luyện

Huấn luyện dừng sau 22 epoch. Macro AUROC tốt nhất trên validation là 0,930 ở epoch 12, và epoch đó được giữ làm checkpoint. Learning rate giảm một nửa sau epoch 16 và sau epoch 20.

Sau epoch 12, model bị overfit: train loss giảm từ 0,223 xuống 0,073, còn validation loss tăng từ 0,276 lên 0,478. Cơ chế dừng sớm đã giữ lại trọng số của epoch 12. Trên RTX 3090, mỗi epoch mất trung bình 3,3 giây, toàn bộ quá trình huấn luyện mất 72 giây. Lịch sử đầy đủ nằm ở phụ lục.

### 4.2 Hiệu năng phân loại

**Tập validation (2.146 ECG), dùng để chọn checkpoint và ngưỡng**

| Lớp | AUROC | AUPRC | F1 | Precision | Recall | Số ca dương |
| --- | --- | --- | --- | --- | --- | --- |
| NORM | 0,947 | 0,932 | 0,866 | 0,831 | 0,904 | 955 |
| MI | 0,930 | 0,832 | 0,749 | 0,739 | 0,759 | 540 |
| STTC | 0,933 | 0,800 | 0,766 | 0,709 | 0,833 | 528 |
| CD | 0,937 | 0,870 | 0,791 | 0,820 | 0,764 | 495 |
| HYP | 0,905 | 0,665 | 0,615 | 0,579 | 0,657 | 268 |
| **Macro** | **0,930** | **0,820** | **0,757** | | | Hamming loss 0,115 |

**Tập test (2.158 ECG), kết quả cuối cùng**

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

| Lớp | FP | FN | Xu hướng |
| --- | --- | --- | --- |
| NORM | 195 | 92 | Hay dự đoán NORM quá tay |
| MI | 139 | 144 | Cân bằng |
| STTC | 182 | 95 | Hay dự đoán STTC quá tay |
| CD | 100 | 140 | Hay bỏ sót CD |
| HYP | 126 | 95 | Precision thấp (0,570) |

Tổng cộng có 1.308 trên 10.790 quyết định nhãn (2.158 ECG × 5 lớp) bị sai, đúng bằng Hamming loss 0,121. Có 858 trên 2.158 ECG của tập test (39,8%) sai ít nhất một nhãn.

### 4.4 Theo nhóm người (test)

**Theo giới tính** (mã PTB-XL: 0 = nam, 1 = nữ): AUROC và F1.

| Lớp | AUROC nam | F1 nam | AUROC nữ | F1 nữ |
| --- | --- | --- | --- | --- |
| NORM | 0,948 | 0,865 | 0,940 | 0,851 |
| MI | 0,934 | 0,773 | 0,914 | 0,704 |
| STTC | 0,943 | 0,767 | 0,919 | 0,745 |
| CD | 0,932 | 0,768 | 0,908 | 0,725 |
| HYP | 0,900 | 0,587 | 0,909 | 0,617 |

**Theo nhóm tuổi**: AUROC, số ca dương ghi trong ngoặc. Các nhóm tuổi có lần lượt 284, 639, 914 và 321 ECG.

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

Hình 1 là ECG số 184 của tập validation, được dự đoán MI với xác suất 0,994. Attribution dương (màu đỏ) tập trung ở phức bộ QRS của từng nhịp. Attribution mạnh nhất ở các chuyển đạo vùng dưới II, III, aVF, nơi có sóng QRS âm sâu, và ở V1-V3.

![Hình 1. Heatmap IG cho ECG validation số 184, lớp MI](figures/results/val_00184_mi.png)

*Hình 1. Integrated Gradients cho ECG validation số 184, lớp MI (p = 0,994). Màu đỏ làm tăng logit MI, màu xanh làm giảm. Baseline 0, 50 bước.*

Hình 2 là ECG số 62 của tập validation, được dự đoán NORM với xác suất 0,999. Attribution vẫn bám theo phức bộ QRS và sóng T ở V4-V6. Nhưng chuyển đạo V2 có một đoạn đường nền nhảy trong khoảng 0,3-1,3 giây, và IG gán cho đoạn nhiễu đó một trong những attribution mạnh nhất của cả ECG. Chuyển đạo III bị trôi đường nền cũng nhận attribution rải rác.

![Hình 2. Heatmap IG cho ECG validation số 62, lớp NORM](figures/results/val_00062_norm.png)

*Hình 2. Integrated Gradients cho ECG validation số 62, lớp NORM (p = 0,999). Đoạn nhiễu ở V2 (0,3-1,3 giây) nhận attribution mạnh.*

Cả 25 heatmap (năm hình cho mỗi lớp) nằm trong thư mục của lần chạy, `artifacts/runs/ptbxl_raw_v1/figures/`.

### 4.6 Thí nghiệm che

| Chỉ số | Giá trị |
| --- | --- |
| Số cặp / số bệnh nhân | 100 / 98 |
| Mức giảm xác suất trung bình, đoạn cao | 0,0277 |
| Mức giảm xác suất trung bình, đoạn đối chứng | 0,0119 |
| Trung vị mức giảm, đoạn cao / đối chứng | 0,0174 / 0,0079 |
| Tỷ lệ cặp có đoạn cao > đối chứng | 74% |
| Thống kê Wilcoxon, p một phía | 3655, p = 6,6 × 10⁻⁶ |

Theo từng lớp (chỉ để mô tả, vì mỗi lớp chỉ có 10-30 cặp):

| Lớp | Số cặp | Giảm trung bình, đoạn cao | Giảm trung bình, đối chứng | Đoạn cao > đối chứng |
| --- | --- | --- | --- | --- |
| NORM | 30 | 0,0505 | 0,0372 | 80% |
| STTC | 27 | 0,0034 | −0,0137 | 67% |
| MI | 18 | 0,0070 | 0,0041 | 61% |
| CD | 15 | 0,0287 | 0,0132 | 80% |
| HYP | 10 | 0,0607 | 0,0171 | 90% |

## 5. Thảo luận

**RQ1.** ResNet1D phân loại năm superclass với macro AUROC 0,925 và macro AUPRC 0,820 trên tập test, nằm trong khoảng của benchmark PTB-XL. NORM là lớp dễ nhất. HYP là lớp khó nhất: ít ca dương nhất (262 ca trong test), AUPRC thấp nhất (0,669) và ngưỡng chọn trên validation thấp nhất (0,20). Phân tích lỗi cho thấy model nghiêng về dự đoán NORM và STTC (FP nhiều hơn FN), và hay bỏ sót CD (FN nhiều hơn FP).

**RQ2.** IG đặt phần lớn attribution dương lên phức bộ QRS, và với NORM thì cả sóng T ở các chuyển đạo bên. Với ví dụ MI, các chuyển đạo vùng dưới nổi bật nhất. Attribution trải trên nhiều nhịp thay vì dồn vào một vùng, phù hợp với tính lặp lại theo chu kỳ của ECG. IG cũng gán attribution mạnh cho một đoạn nhiễu đường nền (Hình 2). Attribution cao chỉ có nghĩa là phần tín hiệu đó làm thay đổi đầu ra của model, không có nghĩa là có dấu hiệu bệnh.

**RQ3.** Che đoạn có attribution cao làm xác suất giảm nhiều gấp 2,3 lần so với che đoạn đối chứng, với p = 6,6 × 10⁻⁶ trên 98 bệnh nhân. Như vậy attribution chỉ đúng những phần tín hiệu mà model phụ thuộc vào. Mức ảnh hưởng tuyệt đối nhỏ (trung bình dưới 3 điểm phần trăm), có lẽ vì các nhịp còn lại trong bản ghi 10 giây vẫn mang cùng thông tin. Hiệu ứng rõ với HYP, CD và NORM. Hiệu ứng yếu với MI (61% số cặp), và với STTC, che đoạn đối chứng thậm chí làm xác suất tăng lên trung bình. Mỗi lớp chỉ có 10-30 cặp, nên cần thí nghiệm lớn hơn trước khi kết luận về khác biệt giữa các lớp.

**Overfit.** Validation loss bắt đầu tăng sau epoch 12, trong khi validation AUROC gần như đi ngang. Dừng sớm và cách chọn checkpoint đã xử lý được việc này, nhưng các lần chạy sau có thể thử regularization mạnh hơn hoặc tăng cường dữ liệu (data augmentation).

## 6. Hạn chế

- **Một lần chạy.** Mọi kết quả đến từ một lần huấn luyện với seed 42. Chưa chạy lặp với nhiều seed và chưa có khoảng tin cậy cho kết quả của dự án.
- **Nhãn.** Nhãn lấy từ chú thích của PTB-XL, không phải chẩn đoán lâm sàng đã xác nhận. Quyết định D1 tính một lớp là dương kể cả khi likelihood của mã SCP bằng 0, nên một số ca dương không chắc chắn.
- **Giải thích.** IG phụ thuộc vào baseline (ở đây là 0). Thí nghiệm che chỉ kiểm một quan hệ đơn giản giữa attribution và đầu ra của model. Thí nghiệm không kiểm chứng toàn bộ heatmap hay ý nghĩa lâm sàng của nó.
- **Nhóm người.** Nhiều ô trong bảng theo nhóm có ít ca dương. Nhóm có cờ QC chỉ có 71 ECG, và ECG không có cờ QC vẫn có thể bị nhiễu.
- **Phạm vi.** Lần chạy này chỉ dùng tín hiệu chưa lọc ở 100 Hz và một kiến trúc. Biến thể đã lọc, kiểm tra độ bền với nhiễu thêm vào, và ứng dụng tương tác là việc của các bước sau.
- **Mục đích sử dụng.** Đây là code nghiên cứu. Không dùng cho quyết định lâm sàng.

## 7. Khả năng tái lập

Lần chạy dùng commit `39b96a809` của nhánh `develop`. Mã băm cấu hình dữ liệu là `a3a37a209fe729d1e8879566c87d35e106363d80256174c3d19d17d35322094b`. SHA256 của checkpoint là `b7489d1bcb0b18a381cd2cbc50327b38d238af75d6f4a4dfe701a5f8bd021f86`.

Các lệnh dưới đây chạy lại toàn bộ từ thư mục gốc của repo. Nếu dùng GPU, cài PyTorch bản CUDA trước khi cài project.

```powershell
python scripts/prepare_data.py --config configs/data.yaml
python scripts/05_train.py --data-config configs/data.yaml --train-config configs/train.yaml --run-name ptbxl_raw_v1
python scripts/06_evaluate.py --run-dir artifacts/runs/ptbxl_raw_v1 --splits val test --device cuda
python scripts/07_explain.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/08_verify_explanations.py --run-dir artifacts/runs/ptbxl_raw_v1 --explain-config configs/explain.yaml --device cuda
python scripts/09_error_analysis.py --run-dir artifacts/runs/ptbxl_raw_v1 --split test --top-k 10
```

Huấn luyện trên GPU không cho kết quả giống hệt nhau tới từng bit giữa các phần cứng và phiên bản thư viện khác nhau, nên chạy lại có thể lệch nhẹ ở các chữ số cuối.

## 8. Kết luận

Toàn bộ pipeline đã chạy đầu-cuối trên PTB-XL. Một ResNet1D 3,9 triệu tham số đạt macro AUROC 0,925 trên tập test, tương đương benchmark đã công bố. Thí nghiệm che xác nhận Integrated Gradients làm nổi bật những phần tín hiệu mà model thực sự sử dụng. Heatmap cũng cho thấy attribution có thể rơi vào nhiễu, nên cần đọc cẩn thận. Các bước tiếp theo là ứng dụng xem kết quả tương tác, chạy lặp nhiều seed, ablation với tín hiệu đã lọc, và kiểm tra độ bền với nhiễu.

## Tài liệu tham khảo

1. Wagner et al., 2020. "PTB-XL, a large publicly available electrocardiography dataset". Scientific Data.
2. Strodthoff et al., 2021. "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL". IEEE Journal of Biomedical and Health Informatics. Các giá trị benchmark ở mục 4.2 lấy từ Bảng II của arXiv:2004.13701 (đọc ngày 2026-11-29).
3. Sundararajan et al., 2017. "Axiomatic Attribution for Deep Networks". Proceedings of ICML.
4. He et al., 2016. "Deep Residual Learning for Image Recognition". Proceedings of CVPR.
5. Kokhlikyan et al., 2020. "Captum: A unified and generic model interpretability library for PyTorch". arXiv:2009.07896.

## Phụ lục: lịch sử huấn luyện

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
