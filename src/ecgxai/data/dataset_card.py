"""Write the English dataset card from verified output counts."""

from ecgxai.config import SPLITS, DataConfig
from ecgxai.io_utils import atomic_write_bytes


def write_dataset_card(cfg: DataConfig, splits: dict, exclusions: dict, *, passed: bool) -> None:
    """Describe the signal and label contract, counts and dataset loading."""
    duration = cfg.n_samples / cfg.sampling_rate
    settings = cfg.filter
    source = f"https://physionet.org/content/ptb-xl/{cfg.dataset_version}/"
    lines = [
        f"# PTB-XL {cfg.dataset_version} dataset", "",
        f"Source: [PTB-XL on PhysioNet]({source}). License: CC BY 4.0.", "",
        "Data checks passed." if passed else "Data checks failed. See verify_report.json.", "",
        "## One ECG sample", "",
        (f"Each sample has shape {len(cfg.leads)} x {cfg.n_samples}, lasts {duration:g} s, "
         f"has a sampling rate of {cfg.sampling_rate} Hz and uses mV."),
        f"The lead order is {', '.join(cfg.leads)}.", "",
        (f"The labels are multi-label in the order {', '.join(cfg.superclasses)}. Under D1, a class is 1 "
         "when the record has a diagnostic SCP code of that class, also when its likelihood is 0."), "",
        "## Excluded records", "",
    ]
    if exclusions:
        lines.extend(f"- `{reason}` - {count} ECGs" for reason, count in exclusions.items())
    else:
        lines.append("The count is 0." if passed else "The counts are not confirmed.")
    lines += [
        "",
        ("`no_superclass` is counted first when an ECG has no label and also fails the signal checks. "
         "An ECG with quality flags stays when it has a label and passes the signal contract."), "",
        "## Splits and positive labels", "",
    ]
    if splits:
        lines.extend(_split_table(splits, cfg))
    else:
        lines.append("The counts are not confirmed.")
    lines += [
        "", "## Variants and normalization", "",
        "- `raw` keeps the WFDB mV signal unchanged.",
        (f"- `filt` applies a Butterworth band-pass filter, {settings['low_hz']}-{settings['high_hz']} Hz, "
         f"order {settings['order']}, zero-phase, along the time axis."),
        ("- Both arrays are stored in mV. At load time, the Dataset applies a per-lead z-score "
         "with the train mean and std of each variant by default. "
         f"The minimum std is {cfg.normalization['std_floor']:g}."), "",
        "## How to load", "", "```python",
        "from ecgxai.config import load_config",
        "from ecgxai.data.dataset import PTBXLDataset", "",
        'cfg = load_config("configs/data.yaml")',
        'dataset = PTBXLDataset(cfg.processed_dir, "train", variant="raw", return_ids=True)',
        "x, y, ecg_id = dataset[0]", "```", "",
        "## Limitations", "",
        "- Labels come from the dataset. They are not confirmed clinical diagnoses.",
        "- An empty quality cell means that the quality annotation is missing.",
        "- Age `300` is a privacy code for ages over 89. See the `age_over_89` column.", "",
    ]
    atomic_write_bytes(cfg.processed_dir / "DATASET_CARD.md", "\n".join(lines).encode("utf-8"))


def _split_table(splits: dict, cfg: DataConfig) -> list[str]:
    """Render split record counts and per-class positives."""
    headings = ("Split", "ECGs", *cfg.superclasses)
    lines = ["| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"]
    for split in SPLITS:
        summary = splits[split]
        cells = (split, summary["n_records"],
                 *(summary["class_positives"][label] for label in cfg.superclasses))
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    return lines
