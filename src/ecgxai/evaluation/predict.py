"""Load a stage 05 checkpoint and predict class probabilities for a processed split."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ecgxai.config import LEADS, SUPERCLASSES, DataConfig
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.io_utils import read_json
from ecgxai.models import build_model

_REQUIRED_KEYS = ("model_state", "model_name", "model_params", "classes", "leads", "signal_variant",
                  "data_config_hash")


def load_checkpoint(path: str | Path, device: str) -> tuple[nn.Module, dict]:
    """Rebuild the checkpoint's model in eval mode after checking its classes and leads."""
    try:
        checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    except Exception as exc:
        raise ValueError(f"{Path(path).name}: not a loadable weights-only checkpoint: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{Path(path).name}: expected a checkpoint mapping")
    missing = [key for key in _REQUIRED_KEYS if key not in checkpoint]
    if missing:
        raise ValueError(f"{Path(path).name}: missing checkpoint keys {missing}")
    if tuple(checkpoint["classes"]) != SUPERCLASSES:
        raise ValueError(f"checkpoint classes: expected {SUPERCLASSES}, got {tuple(checkpoint['classes'])}")
    if tuple(checkpoint["leads"]) != LEADS:
        raise ValueError(f"checkpoint leads: expected {LEADS}, got {tuple(checkpoint['leads'])}")
    model = build_model(checkpoint["model_name"], checkpoint["model_params"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint


def check_data_identity(checkpoint: dict, data_cfg: DataConfig) -> None:
    """Require the processed data to come from the configuration the checkpoint was trained on."""
    manifest = read_json(data_cfg.processed_dir / "manifest.json")
    expected = checkpoint.get("data_config_hash")
    found = manifest.get("config_hash") if isinstance(manifest, dict) else None
    if expected != found:
        raise ValueError(f"data_config_hash: checkpoint was trained on {expected}, "
                         f"but {data_cfg.processed_dir / 'manifest.json'} has config_hash {found}")


def prediction_loader(processed_dir: str | Path, split: str, checkpoint: dict, batch_size: int) -> DataLoader:
    """Load a split in stored order with ECG IDs and the checkpoint's signal variant."""
    dataset = PTBXLDataset(processed_dir, split, variant=checkpoint["signal_variant"], return_ids=True)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def predict(
    model: nn.Module, loader: DataLoader, device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ECG IDs, binary labels and sigmoid probabilities for every (x, y, ecg_id) batch."""
    model.eval()
    ids, targets, probabilities = [], [], []
    with torch.inference_mode():
        for signals, labels, ecg_ids in loader:
            probabilities.append(model(signals.to(device)).sigmoid().cpu().numpy())
            targets.append(labels.numpy())
            ids.append(np.asarray(ecg_ids))
    if not ids:
        raise ValueError("predict: the loader yielded no records")
    return (np.concatenate(ids).astype(np.int64), np.concatenate(targets).astype(np.int64),
            np.concatenate(probabilities).astype(np.float64))
