# Phân loại ECG đa nhãn có giải thích

Dự án dùng PTB-XL 1.0.3 ở 100 Hz để phân loại ECG 12 chuyển đạo vào năm nhóm `NORM`, `MI`, `STTC`, `CD`, `HYP`. Mỗi ECG có thể thuộc nhiều nhóm. Đầu vào mô hình có kích thước `12 × 1000`. Nhóm sẽ huấn luyện ResNet1D và dùng Integrated Gradients để giải thích dự đoán ở giai đoạn sau.

## Cấu trúc thư mục

```text
.
├── configs/                 # data.yaml và train.yaml
├── data/
│   ├── raw/                 # Bản PTB-XL gốc đã đối chiếu SHA256
│   ├── interim/             # Dữ liệu trung gian
│   └── processed/           # Bảng metadata và đầu ra xử lý
├── data_analysis/           # Notebook, hình và báo cáo EDA
├── docs/                    # Báo cáo, tài liệu tham khảo và quyết định dữ liệu
├── scripts/                 # CLI cho từng bước
├── src/ecgxai/
│   ├── data/                # Chuẩn bị, xác minh và nạp dữ liệu ECG
│   ├── evaluation/         # Metrics
│   ├── explainability/     # XAI
│   ├── models/             # Mô hình
│   └── utils/              # Tiện ích
├── tests/                   # Bộ kiểm thử offline
└── checkpoints/             # Trọng số huấn luyện cục bộ
```

## Bắt đầu

Từ thư mục gốc repository, dùng Python 3.10 trở lên.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-data.txt
python -m pip install -e .
python -m ecgxai.data.prepare --config configs/data.yaml
```

Lệnh cuối chạy các bước `download,metadata,audit,arrays,verify` theo thứ tự. Trên Linux hoặc macOS, kích hoạt môi trường bằng `source .venv/bin/activate`. Nếu có bản PTB-XL cục bộ, thêm `--source-dir` với thư mục chứa `SHA256SUMS.txt` và `records100/` để sao chép và xác minh offline.

Khi đổi cấu hình hoặc CSV nguồn, chạy lại cả quy trình với `--force`. Bước `03` bỏ qua việc dựng lại nếu cấu hình, nguồn và đầu ra còn khớp SHA256. Có thể chạy riêng từng bước khi các đầu vào tương ứng đã sẵn sàng.

```powershell
python scripts/00_download_data.py --config configs/data.yaml
python scripts/01_build_metadata.py --config configs/data.yaml
python scripts/02_audit_signals.py --config configs/data.yaml
python scripts/03_build_arrays.py --config configs/data.yaml
python scripts/04_verify_dataset.py --config configs/data.yaml
```

Cài PyTorch để dùng Dataset và chạy toàn bộ bộ kiểm thử offline. Các bước chuẩn bị `00`–`04` chỉ cần `requirements-data.txt`.

```powershell
python -m pip install -r requirements-dev.txt
python -m pip install torch
python -m pytest -q
ruff check src tests scripts
```

## Đầu ra dữ liệu

Các đầu ra từ bước `01` đến `04` nằm trong `processed_dir`, mặc định là `data/processed/ptbxl_100hz_v1/`.

| Bước | Đầu ra | Hợp đồng |
| --- | --- | --- |
| `00` / `download` | `data/raw/ptb-xl-1.0.3/` | Manifest có SHA256 cố định. Metadata và `records100/` được xác minh từng file. Lần chạy lại giữ các file có SHA256 đúng. |
| `01` / `metadata` | `data/processed/ptbxl_100hz_v1/master_metadata.csv` | 21.799 hàng trên bản chính thức, một hàng mỗi `ecg_id`, sắp xếp theo ID. Có năm cột nhãn 0/1, tập dữ liệu, trạng thái được sử dụng và cờ chú thích. |
| `01` / `metadata` | `data/processed/ptbxl_100hz_v1/label_report.json` | Số ECG, số bệnh nhân, số ECG thiếu nhóm hoặc có nhiều nhóm, số dương theo nhóm và tập, số dương ở ngưỡng báo cáo, 20 tổ hợp phổ biến nhất và số ECG mỗi tập. |
| `02` / `audit` | `qc_report.csv` | Một hàng mỗi ECG theo thứ tự `ecg_id`, kể cả ECG thiếu nhãn. Có trạng thái `ok` hoặc `excluded`, lý do loại và các cờ chất lượng. |
| `03` / `arrays` | `{split}_X_raw.npy`, `{split}_X_filt.npy` | Mảng `float32 (N, 12, 1000)` theo thứ tự chuyển đạo trong cấu hình, lưu đơn vị mV. `raw` giữ nguyên waveform và `filt` áp dụng Butterworth zero-phase. |
| `03` / `arrays` | `{split}_y.npy`, `{split}_meta.csv` | Nhãn `uint8 (N, 5)` theo thứ tự `NORM, MI, STTC, CD, HYP`. `row_index` của metadata là chỉ số hàng trong các mảng cùng tập, theo thứ tự `ecg_id`. |
| `03` / `arrays` | `norm_stats_raw.json`, `norm_stats_filt.json`, `manifest.json` | Mean/std theo chuyển đạo từ train, SHA256 của cấu hình, nguồn và đầu ra, số ECG và số nhãn dương. |
| `04` / `verify` | `verify_report.json`, `DATASET_CARD.md` | Kết quả từng kiểm tra độc lập và thẻ dữ liệu tiếng Việt. Lệnh trả mã khác 0 nếu có kiểm tra thất bại. |

Bước `03` đưa vào mảng các ECG có `included=True` từ bước `01` và `status=ok` từ bước `02`. Các tập lấy theo `strat_fold`, gồm train 1–8, validation 9 và test 10. Mỗi bệnh nhân chỉ xuất hiện trong một tập.

```python
from ecgxai.data.dataset import get_dataloaders

train, val, test = get_dataloaders("configs/data.yaml", batch_size=64, variant="raw")
x, y = next(iter(train))
```

Dataset đọc mảng bằng memory map và áp dụng z-score theo từng chuyển đạo khi lấy mẫu. Mỗi batch chứa tín hiệu `float32 (B, 12, 1000)` và nhãn `float32 (B, 5)`.

## Quyết định đã duyệt

| Mã | Quyết định |
| --- | --- |
| D1 | Một nhóm dương khi có mã SCP chẩn đoán thuộc nhóm đó, kể cả likelihood bằng 0. Ngưỡng 30 chỉ dùng để báo cáo. |
| D2 | Giữ ECG thiếu nhóm trong bảng chính với `included=False` và `exclusion_reason=no_superclass`. |
| D3 | Dùng tín hiệu mV chưa lọc làm đầu vào chính. Tạo biến thể Butterworth 0,5–40 Hz bậc 3, zero-phase, để đối chiếu. Lưu cả hai ở mV và chuẩn hóa z-score theo từng lead lúc nạp. |
| D4 | Loại waveform khi không đọc được, sai hợp đồng header WFDB hoặc có NaN/inf. Các dấu hiệu lead phẳng, biên độ cực đoan, clipping và phương sai cao được ghi cờ. |
| D5 | Tính 12 mean và 12 std từ train folds 1–8 cho mỗi biến thể, lưu trong `norm_stats_<variant>.json` và dùng lại cho validation và test. |
| D6 | Tạo nhánh `feat/...`, `fix/...`, `docs/...` từ `develop`, có gốc tại `origin/main` commit `1fb553f`. |

Xem lý do và nguồn của từng quyết định trong [DATA_DECISIONS.md](docs/DATA_DECISIONS.md).

## Đổi tên so với main cũ

| Đường dẫn cũ | Đường dẫn mới |
| --- | --- |
| `configs/config.yaml` | `configs/data.yaml` cho dữ liệu, `configs/train.yaml` cho model, training và XAI |
| `configs/processed/` | Các bước `01`–`04` ghi vào `data/processed/ptbxl_100hz_v1/`. |
| `data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/` | `data/raw/ptb-xl-1.0.3/`, tạo bằng bước `00` |
| `scripts/01_prepare_data.py` | `scripts/prepare_all.py` hoặc các script riêng cho bước `00`–`04` |
| `src/data/label_mapper.py` | `src/ecgxai/data/labels.py` |
| `src/data/dataset.py` | `src/ecgxai/data/dataset.py` |
| `src/{evaluation,utils,models,explainability}/` | `src/ecgxai/{evaluation,utils,models,explainability}/` |
| `src/__init__.py`, `src/data/__init__.py` | `src/ecgxai/__init__.py`, `src/ecgxai/data/__init__.py` |
| `script/dataPreprocessing.ipynb` | `data_analysis/notebooks/huubang_preprocessing_500hz.ipynb` |
| `contributing.md` | `CONTRIBUTING.md` |
