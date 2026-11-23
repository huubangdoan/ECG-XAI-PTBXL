# Hướng Dẫn Đóng Góp Mã Nguồn (Contributing Guidelines)

Tài liệu này định nghĩa các quy tắc thiết kế mã nguồn, phong cách lập trình (coding style) và quy trình phối hợp nhóm nhằm đảm bảo codebase của dự án **Explainable Multi-Label ECG Classification** luôn **sạch, ngắn gọn, dễ đọc, dễ kiểm thử và dễ bảo trì** khi có lỗi phát sinh.

Mọi thành viên trong nhóm (Hữu Bằng, Đức Anh và các cộng tác viên) cần tuân thủ các quy tắc dưới đây.

---

## 1. Triết Lý Thiết Kế Code (Core Design Principles)

1. **KISS (Keep It Simple, Stupid)**: Ưu tiên cách triển khai đơn giản, tường minh nhất. Tránh over-engineering, không tạo các lớp trừu tượng (classes/wrappers) phức tạp nếu chỉ cần một hàm độc lập (pure function).
2. **DRY (Don't Repeat Yourself)**: Nếu một đoạn logic (như đọc tín hiệu, lọc dải, chuẩn hóa, tính metrics) xuất hiện từ **lần thứ 2**, hãy chuyển ngay thành một hàm dùng chung trong thư mục `src/` hoặc `data_analysis/src_analysis/`.
3. **Single Responsibility Principle (SRP)**:
   - Mỗi file chỉ đảm nhận một mảng trách nhiệm.
   - Mỗi hàm chỉ thực hiện **một công việc duy nhất** và không nên dài quá **40–50 dòng**. Nếu hàm dài hơn, hãy phân rã thành các hàm phụ trợ (helper functions).
4. **Tập trung cấu hình tại `configs/config.yaml`**:
   - **Tuyệt đối không hardcode** các giá trị: đường dẫn file, sampling rate (100 Hz), số lead (12), seed (42), learning rate, batch size, danh sách fold trong code logic.
   - Mọi script và hàm phải nhận tham số từ config file hoặc CLI arguments (`argparse`).

---

## 2. Quy Chuẩn Viết Code Python (Python Coding Standards)

### A. Định danh & Đặt tên (Naming Conventions)
- **Tên biến & hàm**: Dùng `snake_case` ngắn gọn, phản ánh rõ ý nghĩa (ví dụ: `load_ecg_signal_binary()`, `compute_multilabel_metrics()`).
- **Tên lớp (Class)**: Dùng `PascalCase` (ví dụ: `ResNet1D`, `PTBXLDataset`).
- **Tên hằng số**: Dùng `UPPER_SNAKE_CASE` (ví dụ: `SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]`).
- **Tên file & thư mục**: Dùng chữ thường không dấu, không khoảng trắng, nối bằng dấu gạch dưới `_` (ví dụ: `label_mapper.py`, `01_prepare_data.py`). Không đặt tên có dấu tiếng Việt hay khoảng trắng trong codebase (tránh `phúc EDA`, `data analysis`).

### B. Bắt buộc Type Hinting & Docstring
Mọi hàm và phương thức trong thư mục `src/` bắt buộc phải có chú thích kiểu dữ liệu (Type Hints) và Docstring giải thích định dạng Tensor:

```python
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

def compute_attribution(
    model: torch.nn.Module,
    signal_tensor: torch.Tensor,
    target_class_idx: int,
    steps: int = 50,
) -> np.ndarray:
    """
    Tính ma trận attribution của phương pháp Integrated Gradients.

    Args:
        model: Mô hình ResNet1D đã huấn luyện (chế độ eval).
        signal_tensor: Tensor tín hiệu ECG đầu vào hình dạng (1, 12, 1000).
        target_class_idx: Chỉ số class cần giải thích (0 đến 4).
        steps: Số bước Riemann approximation.

    Returns:
        np.ndarray: Ma trận attribution có kích thước (12, 1000).
    """
    # Logic code...
```

---

## 3. Quy Tắc Bất Biến Về Dữ Liệu & Học Sâu ECG (Domain Invariants)

Để tránh các sai sót phổ biến trong nghiên cứu y sinh và học sâu ECG, bắt buộc tuân thủ 6 nguyên tắc sau:

### Rule 1: Chống rò rỉ dữ liệu (Strictly No Data Leakage)
- Mọi phép tính thống kê chuẩn hóa (mean, std cho Z-score) hoặc phương sai **chỉ được tính trên tập Huấn luyện (Train folds 1–8)**.
- Khi tiền xử lý cho Val (fold 9) và Test (fold 10), chỉ áp dụng các tham số đã tính từ train (lưu tại `norm_stats.json`). Tuyệt đối không tính mean/std trên toàn bộ tập dữ liệu trước khi split.

### Rule 2: Quy chuẩn kích thước Tensor (Shape Contract)
- **Đầu vào mô hình 1D-CNN**: Định dạng channels-first `(Batch, Channels, Length)` tương ứng `(N, 12, 1000)`.
- **Thứ tự 12 chuyển đạo chuẩn**:
  `["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]`.
  Không được đảo lộn thứ tự lead khi chuẩn bị dữ liệu.

### Rule 3: Quy chuẩn nhãn đa nhãn (Multi-Label Contract)
- 5 diagnostic superclasses theo đúng thứ tự: `["NORM", "MI", "STTC", "CD", "HYP"]`.
- Mô hình xuất ra **5 raw logits** (không dùng softmax ở tầng cuối).
- Loss function: `torch.nn.BCEWithLogitsLoss()`.
- Activation khi suy luận xác suất và tính XAI: `torch.sigmoid()`.

### Rule 4: Tính tái lập (Reproducibility)
- Trước khi thực hiện bất kỳ bước huấn luyện hoặc xáo trộn dữ liệu nào, luôn gọi hàm `set_seed(seed)` từ `src.utils.seed`.

### Rule 5: Bảo toàn bản sao dữ liệu thô (Raw Signal Preservation)
- Luôn giữ bản sao dữ liệu chưa chuẩn hóa (`_raw.npy`) để phục vụ kiểm thử độ bền bỉ (Robustness Analysis) với các loại nhiễu mô phỏng (Static, Burst, Baseline Drift).

---

## 4. Quy Chuẩn Làm Việc Với Jupyter Notebooks (Luôn Tái Sử Dụng Hàm Từ `src`)

Phân hệ `data_analysis/` phục vụ nhiệm vụ của Person A (Hữu Bằng) và Person B (Đức Anh). Để tránh trùng lặp code và bảo đảm dễ cập nhật/bảo trì:

### A. Nguyên tắc vàng: Tuyệt đối không viết lại logic đã có trong `src/`
- **Không copy-paste code**: Tuyệt đối không tự viết lại hàm tính Z-score, hàm lọc bandpass, hàm map nhãn hay khởi tạo mô hình trực tiếp trong notebook.
- **Tập trung vào EDA**: Notebook chỉ đảm nhận vai trò hiển thị trực quan (visualize), vẽ biểu đồ, tính toán thống kê và trình bày nhận xét. Toàn bộ logic xử lý dữ liệu nặng phải được gọi từ module `src/`.
- **Dễ bảo trì**: Khi cần sửa logic (ví dụ thay đổi ngưỡng likelihood hoặc công thức chuẩn hóa), chỉ cần sửa một lần duy nhất tại `src/`, tất cả các notebook và script huấn luyện sẽ tự động đồng bộ theo.

### B. Giữ Notebook sạch trước khi commit Git
- Trước khi commit hoặc push code lên Git, luôn chọn **Kernel -> Restart & Run All** để đảm bảo notebook chạy từ đầu đến cuối không lỗi và không phụ thuộc vào trạng thái biến cục bộ cũ.
- Xóa bớt các output in log quá dài (vd: in danh sách hàng nghìn file) để tránh làm phình dung lượng file `.ipynb`.

---

## 5. Quản Lý Môi Trường & Tránh Xung Đột Gói (Environment & Requirements)

Dự án cung cấp file [`requirements.txt`](file:///e:/Data%20Analysis/Explainable-ECG-Based-Heart-Failure-Prediction-with-Evidence-Grounded-Report-Generation/requirements.txt) với các phiên bản được ghim (pinned) để tránh conflict giữa các thư viện y sinh:

1. **Lưu ý xung đột Pandas & WFDB/Mlxtend**:
   - Sử dụng `pandas >= 2.1.0, < 3.0.0` để tương thích hoàn toàn với định dạng chuỗi của `wfdb` và `mlxtend`. Tránh dùng `pandas >= 3.0.0` do kiểu dữ liệu `ArrowStringArray` mặc định gây lỗi `TypeError: unhashable type`.
2. **Cài đặt môi trường ảo sạch**:
   ```bash
   # Tạo môi trường ảo với Python 3.10 hoặc 3.11
   python -m venv .venv
   source .venv/bin/activate  # Trên Linux/macOS
   # Hoặc trên Windows PowerShell:
   .venv\Scripts\Activate.ps1

   # Cài đặt toàn bộ thư viện đúng phiên bản
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Khi cài thêm thư viện mới**:
   - Thảo luận trước với nhóm nếu thư viện có thể làm nâng version của các gói nền tảng (Torch, NumPy, Pandas).
   - Sau khi cài đặt, cập nhật lại vào `requirements.txt` kèm theo phiên bản chặn trên/chặn dưới.

---

## 6. Quy Trình Git & Quản Lý Nhánh (Git & Collaboration Workflow)

### A. Không commit dữ liệu lớn (Enforced by `.gitignore`)
- Tuyệt đối **không commit** các file: `.npy`, `.dat`, `.hea`, `.zip`, `.pt`, `.pth`.
- Dữ liệu thô và tensors đã được tự động bỏ qua trong [`.gitignore`](file:///.gitignore).

### B. Quy tắc đặt tên nhánh (Branch Naming)
Tạo nhánh mới từ `main` theo cấu trúc:
- `feat/a1-master-table`: Thêm tính năng/nhiệm vụ mới của Track A.
- `feat/b5-preprocessing`: Thêm tính năng/nhiệm vụ mới của Track B.
- `fix/leakage-bug`: Sửa lỗi.
- `refactor/clean-resnet`: Tối ưu, làm sạch mã nguồn.
- `docs/update-eda-report`: Cập nhật tài liệu hoặc báo cáo.

### C. Quy chuẩn Commit Message (Conventional Commits)
Thông điệp commit phải ngắn gọn, nêu rõ mục đích:
- `feat: add label mapper for 5 diagnostic superclasses`
- `fix: resolve data leakage in z-score normalization`
- `docs: update research report and task distribution`
- `refactor: simplify resnet1d block implementation`

---

## 7. Gỡ Lỗi & Bảo Trì Khi Có Sự Cố (Debugging & Maintenance Protocol)

Khi phát hiện lỗi sai trong quá trình thực nghiệm:
1. **Tìm nguyên nhân ở tầng gốc**:
   - Nếu nhãn bị sai lệch: sửa tại [`src/data/label_mapper.py`](file:///e:/Data%20Analysis/Explainable-ECG-Based-Heart-Failure-Prediction-with-Evidence-Grounded-Report-Generation/src/data/label_mapper.py).
   - Nếu tín hiệu bị lỗi: sửa tại hàm nạp/lọc trong [`scripts/01_prepare_data.py`](file:///e:/Data%20Analysis/Explainable-ECG-Based-Heart-Failure-Prediction-with-Evidence-Grounded-Report-Generation/scripts/01_prepare_data.py).
   - **Không** viết mã "chữa cháy" tạm thời ở script hạ nguồn hoặc trong notebook.
2. **Chạy lại pipeline kiểm thử theo thứ tự**:
   ```bash
   # 1. Chạy lại tiền xử lý để cập nhật dữ liệu sạch
   python scripts/01_prepare_data.py --config configs/config.yaml

   # 2. Kiểm tra lại DataLoader
   python -c "from src.data.dataset import get_dataloaders; get_dataloaders()"
   ```
3. **Cập nhật tài liệu**: Nếu thay đổi cấu trúc dữ liệu hoặc siêu tham số, phải đồng bộ cập nhật vào `configs/config.yaml` và `README.md`.
