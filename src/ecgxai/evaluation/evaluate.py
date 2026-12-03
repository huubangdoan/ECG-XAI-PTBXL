"""Stage 06: predict with the best checkpoint, fit thresholds on val and publish split metrics."""

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ecgxai.artifacts import open_run
from ecgxai.config import SPLITS, SUPERCLASSES, DataConfig, load_config
from ecgxai.evaluation.metrics import compute_multilabel_metrics
from ecgxai.evaluation.predict import check_data_identity, load_checkpoint, predict, prediction_loader
from ecgxai.evaluation.thresholds import DEFAULT_GRID, SOURCE_SPLIT, select_thresholds, write_thresholds
from ecgxai.io_utils import atomic_write_csv, atomic_write_json, sha256_file
from ecgxai.training.config import resolve_device

BATCH_SIZE = 64


def prediction_columns() -> list[str]:
    """Return the prediction table columns: ecg_id, then true_, prob_ and pred_ for each class."""
    return ["ecg_id", *(f"{kind}_{cls}" for kind in ("true", "prob", "pred") for cls in SUPERCLASSES)]


def resolve_data_config(data_cfg: str | Path | DataConfig) -> DataConfig:
    """Accept a loaded data configuration or the path of its YAML file."""
    return data_cfg if isinstance(data_cfg, DataConfig) else load_config(data_cfg)


def _splits(splits: Sequence[str]) -> tuple[str, ...]:
    """Validate the requested evaluation splits."""
    if isinstance(splits, str) or not splits:
        raise ValueError(f"splits: expected a non-empty list from {SPLITS}")
    values = tuple(splits)
    if any(split not in SPLITS for split in values) or len(set(values)) != len(values):
        raise ValueError(f"splits: expected distinct values from {SPLITS}")
    return values


def _prediction_frame(
    ids: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray, thresholds: dict[str, float],
) -> pd.DataFrame:
    """Tabulate labels, probabilities and thresholded predictions sorted by ecg_id."""
    cutoffs = np.array([thresholds[cls] for cls in SUPERCLASSES])
    frame = pd.DataFrame({"ecg_id": ids})
    for kind, values in (("true", y_true), ("prob", y_prob), ("pred", (y_prob >= cutoffs).astype(np.int64))):
        for index, cls in enumerate(SUPERCLASSES):
            frame[f"{kind}_{cls}"] = values[:, index]
    if frame["ecg_id"].duplicated().any():
        raise ValueError("ecg_id: duplicate IDs in the predicted split")
    return frame.sort_values("ecg_id", kind="stable").reset_index(drop=True)[prediction_columns()]


def _metrics(y_true: np.ndarray, y_prob: np.ndarray, thresholds: dict[str, float]) -> dict:
    """Compute split metrics with per-class thresholds, keeping undefined values as None."""
    values = compute_multilabel_metrics(
        y_true, y_prob, list(SUPERCLASSES), threshold=[thresholds[cls] for cls in SUPERCLASSES])
    metrics = {key: None if isinstance(value, float) and not math.isfinite(value) else value
               for key, value in values.items()}
    metrics["thresholds"] = dict(thresholds)
    metrics["n_records"] = len(y_true)
    for index, cls in enumerate(SUPERCLASSES):
        metrics[f"support_{cls}"] = int(y_true[:, index].sum())
    return metrics


def evaluate_run(
    run_dir: str | Path, data_cfg: str | Path | DataConfig, *,
    splits: Sequence[str] = ("val", "test"), device: str = "cpu",
) -> dict:
    """Evaluate a stage 05 run with thresholds fitted on val, whichever splits are requested."""
    requested = _splits(splits)
    paths = open_run(run_dir)
    cfg = resolve_data_config(data_cfg)
    device = resolve_device(device)
    model, checkpoint = load_checkpoint(paths.best_checkpoint, device)
    check_data_identity(checkpoint, cfg)
    predictions = {}

    def predicted(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if split not in predictions:
            loader = prediction_loader(cfg.processed_dir, split, checkpoint, BATCH_SIZE)
            predictions[split] = predict(model, loader, device)
        return predictions[split]

    _, val_true, val_prob = predicted(SOURCE_SPLIT)
    thresholds = select_thresholds(val_true, val_prob, DEFAULT_GRID)
    write_thresholds(paths.thresholds, thresholds, DEFAULT_GRID,
                     checkpoint_sha256=sha256_file(paths.best_checkpoint))
    results = {}
    for split in requested:
        ids, y_true, y_prob = predicted(split)
        atomic_write_csv(paths.predictions(split), _prediction_frame(ids, y_true, y_prob, thresholds))
        results[split] = _metrics(y_true, y_prob, thresholds)
        atomic_write_json(paths.metrics(split), results[split])
    return {"run_dir": str(paths.root), "thresholds": thresholds, "metrics": results}
