"""Memory-mapped PyTorch datasets for the processed PTB-XL splits."""

from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from ecgxai.config import SPLITS, DataConfig, load_config
from ecgxai.data.normalize import VARIANTS, apply_stats
from ecgxai.data.splits import split_artifact_names
from ecgxai.io_utils import read_json
from ecgxai.training.config import validate_seed
from ecgxai.utils.seed import set_seed

TRAIN_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "train.yaml"


class PTBXLDataset(Dataset):
    """Load one split as float32 ECG (leads, samples) and label (classes,) tensors."""

    def __init__(
        self, processed_dir: str | Path, split: str, variant: str = "raw",
        normalize: bool = True, return_ids: bool = False,
    ) -> None:
        """Select the signal variant and optionally return each sample's integer ECG ID."""
        if split not in SPLITS:
            raise ValueError(f"split: expected one of {SPLITS}")
        if variant not in VARIANTS:
            raise ValueError(f"variant: expected one of {VARIANTS}")
        root = Path(processed_dir)
        names = split_artifact_names(split)
        self._signal_path = root / names[variant]
        self._label_path = root / names["y"]
        self._stats = read_json(root / f"norm_stats_{variant}.json") if normalize else None
        self._ids = pd.read_csv(
            root / names["meta"], usecols=["ecg_id"])["ecg_id"].to_numpy() if return_ids else None
        self._size = len(self._signals)
        if len(self._labels) != self._size or (self._ids is not None and len(self._ids) != self._size):
            raise ValueError(f"{split}: waveform, label and ECG ID counts must agree")

    @cached_property
    def _signals(self) -> np.ndarray:
        """Memory-map the (records, leads, samples) signal array."""
        return np.load(self._signal_path, mmap_mode="r")

    @cached_property
    def _labels(self) -> np.ndarray:
        """Memory-map the (records, classes) label array."""
        return np.load(self._label_path, mmap_mode="r")

    def __getstate__(self) -> dict:
        """Let spawn-based DataLoader workers reopen mappings without pickling their contents."""
        state = self.__dict__.copy()
        state.pop("_signals", None)
        state.pop("_labels", None)
        return state

    def __len__(self) -> int:
        """Return the number of ECGs in this split."""
        return self._size

    def __getitem__(
        self, idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, int]:
        """Return float32 (leads, samples) and (classes,) tensors, optionally with ECG ID."""
        signal = self._signals[idx]
        x = apply_stats(signal, self._stats) if self._stats is not None else signal.astype(np.float32)
        y = self._labels[idx].astype(np.float32)
        sample = (torch.from_numpy(x), torch.from_numpy(y))
        return sample if self._ids is None else (*sample, int(self._ids[idx]))


def _training_seed(path: Path) -> int:
    """Read the training seed from its own configuration."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings = config.get("training") if isinstance(config, dict) else None
    seed = settings.get("seed") if isinstance(settings, dict) else None
    return validate_seed(seed, f"{path}: training.seed")


def get_dataloaders(
    cfg_path_or_cfg: str | Path | DataConfig, batch_size: int, num_workers: int = 0, variant: str = "raw",
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return train, val and test loaders, shuffling only train with a seeded generator."""
    if isinstance(cfg_path_or_cfg, DataConfig):
        cfg = cfg_path_or_cfg
        train_config = TRAIN_CONFIG
    else:
        path = Path(cfg_path_or_cfg).resolve()
        cfg = load_config(path)
        train_config = path.with_name(TRAIN_CONFIG.name)
    return build_dataloaders(cfg, batch_size, num_workers, variant, _training_seed(train_config))


def build_dataloaders(
    cfg: DataConfig, batch_size: int, num_workers: int, variant: str, seed: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, val and test loaders using the caller's seed for the training shuffle."""
    set_seed(validate_seed(seed, "seed"))
    datasets = [PTBXLDataset(cfg.processed_dir, split, variant) for split in SPLITS]
    train, val, test = datasets
    return (
        DataLoader(train, batch_size=batch_size, num_workers=num_workers, shuffle=True,
                   generator=torch.Generator().manual_seed(seed)),
        DataLoader(val, batch_size=batch_size, num_workers=num_workers),
        DataLoader(test, batch_size=batch_size, num_workers=num_workers),
    )
