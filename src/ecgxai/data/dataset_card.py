"""Write the Vietnamese dataset card from verified output counts."""

from ecgxai.config import SPLITS, DataConfig
from ecgxai.io_utils import atomic_write_bytes


def write_dataset_card(cfg: DataConfig, splits: dict, exclusions: dict, *, passed: bool) -> None:
    """Describe the signal and label contract, counts and dataset loading."""
    duration = cfg.n_samples / cfg.sampling_rate
    settings = cfg.filter
    source = f"https://physionet.org/content/ptb-xl/{cfg.dataset_version}/"
    lines = [
        f"# Bộ dữ liệu PTB-XL {cfg.dataset_version}", "",
        f"Nguồn [PTB-XL trên PhysioNet]({source}). Giấy phép CC BY 4.0.", "",
        "Kiểm tra dữ liệu đã đạt." if passed else "Kiểm tra dữ liệu thất bại. Xem verify_report.json.", "",
        "## Một mẫu ECG", "",
        (f"Mỗi mẫu có kích thước {len(cfg.leads)} × {cfg.n_samples}, dài {duration:g} giây, "
         f"tần số {cfg.sampling_rate} Hz, đơn vị mV."),
        f"Thứ tự chuyển đạo là {', '.join(cfg.leads)}.", "",
        (f"Nhãn đa nhãn theo thứ tự {', '.join(cfg.superclasses)}. Theo D1, một nhóm nhận giá trị 1 "
         "nếu có mã SCP chẩn đoán thuộc nhóm đó, kể cả khi likelihood bằng 0."), "",
        "## Bản ghi bị loại", "",
    ]
    if exclusions:
        lines.extend(f"- `{reason}` — {count} ECG" for reason, count in exclusions.items())
    else:
        lines.append("Số đếm bằng 0." if passed else "Số đếm chưa được xác nhận.")
    lines += [
        "",
        ("`no_superclass` được tính trước nếu một ECG vừa thiếu nhãn vừa không đạt kiểm tra tín hiệu. "
         "Các bản ghi có cờ chất lượng vẫn được giữ nếu có nhãn và đạt hợp đồng tín hiệu."), "",
        "## Phân chia và số nhãn dương", "",
    ]
    if splits:
        lines.extend(_split_table(splits, cfg))
    else:
        lines.append("Số đếm chưa được xác nhận.")
    lines += [
        "", "## Biến thể và chuẩn hóa", "",
        "- `raw` giữ nguyên tín hiệu mV từ WFDB.",
        (f"- `filt` lọc Butterworth bandpass {settings['low_hz']}–{settings['high_hz']} Hz "
         f"bậc {settings['order']}, zero-phase, theo trục thời gian."),
        ("- Cả hai mảng lưu ở mV. Khi nạp, Dataset mặc định chuẩn hóa z-score theo từng chuyển đạo "
         "bằng mean và std của tập train, riêng cho mỗi biến thể. "
         f"Giá trị std tối thiểu là {cfg.normalization['std_floor']:g}."), "",
        "## Cách nạp", "", "```python",
        "from ecgxai.config import load_config",
        "from ecgxai.data.dataset import PTBXLDataset", "",
        'cfg = load_config("configs/data.yaml")',
        'dataset = PTBXLDataset(cfg.processed_dir, "train", variant="raw", return_ids=True)',
        "x, y, ecg_id = dataset[0]", "```", "",
        "## Giới hạn", "",
        "- Nhãn lấy từ bộ dữ liệu và chưa được xác nhận là chẩn đoán lâm sàng.",
        "- Ô chất lượng để trống nghĩa là thiếu chú thích chất lượng.",
        "- Tuổi `300` là mã bảo mật cho người trên 89 tuổi. Xem thêm cột `age_over_89`.", "",
    ]
    atomic_write_bytes(cfg.processed_dir / "DATASET_CARD.md", "\n".join(lines).encode("utf-8"))


def _split_table(splits: dict, cfg: DataConfig) -> list[str]:
    """Render split record counts and per-class positives."""
    headings = ("Tập", "Số ECG", *cfg.superclasses)
    lines = ["| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"]
    for split in SPLITS:
        summary = splits[split]
        cells = (split, summary["n_records"],
                 *(summary["class_positives"][label] for label in cfg.superclasses))
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    return lines
