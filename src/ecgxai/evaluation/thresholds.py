"""Per-class decision thresholds selected on the validation split and stored with a run."""

import math
import re
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np

from ecgxai.config import SUPERCLASSES
from ecgxai.io_utils import atomic_write_json, read_json

DEFAULT_GRID = tuple(float(t) for t in np.round(np.arange(1, 20) * 0.05, 2))
SOURCE_SPLIT = "val"
NO_POSITIVES_THRESHOLD = 0.5
THRESHOLDS_KEYS = ("source_split", "grid", "checkpoint_sha256", "thresholds")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def _grid(grid: Sequence[float] | None) -> tuple[float, ...]:
    """Validate a candidate grid of probabilities."""
    values = DEFAULT_GRID if grid is None else tuple(grid)
    if not values or not all(type(t) in (int, float, np.float64) and 0 <= t <= 1 for t in values):
        raise ValueError("grid: expected a non-empty list of thresholds from 0 to 1")
    return tuple(float(t) for t in values)


def _f1(truth: np.ndarray, predicted: np.ndarray) -> Fraction:
    """Return F1 exactly as 2TP / (2TP + FP + FN), or 0 when undefined, so ties compare exactly."""
    tp = int(np.sum(truth & predicted))
    fp = int(np.sum(~truth & predicted))
    fn = int(np.sum(truth & ~predicted))
    denominator = 2 * tp + fp + fn
    return Fraction(2 * tp, denominator) if denominator else Fraction(0)


def select_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray, grid: Sequence[float] | None = None,
) -> dict[str, float]:
    """Pick each class's grid threshold with maximal F1 for predictions prob >= threshold.

    Ties prefer the threshold closest to 0.5 (distances rounded to 6 decimals), then the lower one.
    A class without positive labels keeps 0.5.
    """
    truth = np.asarray(y_true)
    prob = np.asarray(y_prob, dtype=float)
    candidates = _grid(grid)
    if truth.size == 0 or prob.size == 0:
        raise ValueError("y_true / y_prob: expected at least one record")
    shape = (len(truth), len(SUPERCLASSES))
    if truth.shape != shape or prob.shape != shape:
        raise ValueError(f"y_true / y_prob: expected matching (records, {len(SUPERCLASSES)}) arrays")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("y_true: expected binary labels")
    truth = truth.astype(bool)
    thresholds = {}
    for index, cls in enumerate(SUPERCLASSES):
        column = truth[:, index]
        if not column.any():
            thresholds[cls] = NO_POSITIVES_THRESHOLD
            continue
        thresholds[cls] = min(
            candidates,
            key=lambda t, column=column, index=index: (
                -_f1(column, prob[:, index] >= t), round(abs(t - 0.5), 6), t),
        )
    return thresholds


def _thresholds(values: object, key: str) -> dict[str, float]:
    """Validate a per-class mapping and return it in SUPERCLASSES order."""
    if not isinstance(values, dict):
        raise ValueError(f"{key}: expected a mapping of class to threshold")
    missing = [cls for cls in SUPERCLASSES if cls not in values]
    if missing:
        raise ValueError(f"{key}: missing classes {missing}")
    unknown = sorted(set(values) - set(SUPERCLASSES))
    if unknown:
        raise ValueError(f"{key}: unknown classes {unknown}")
    for cls in SUPERCLASSES:
        value = values[cls]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key}.{cls}: expected a threshold from 0 to 1")
    return {cls: float(values[cls]) for cls in SUPERCLASSES}


def _checkpoint_sha256(value: object) -> str:
    """Validate the SHA256 of the checkpoint the thresholds were selected for."""
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise ValueError("checkpoint_sha256: expected 64 lowercase hexadecimal characters")
    return value


def write_thresholds(
    path: str | Path, thresholds: dict[str, float], grid: Sequence[float], *, checkpoint_sha256: str,
) -> None:
    """Atomically publish thresholds selected on the validation split for one checkpoint."""
    document = {
        "source_split": SOURCE_SPLIT,
        "grid": list(_grid(grid)),
        "checkpoint_sha256": _checkpoint_sha256(checkpoint_sha256),
        "thresholds": _thresholds({cls: float(t) for cls, t in thresholds.items()}, "thresholds"),
    }
    atomic_write_json(path, document)


def read_thresholds(path: str | Path, *, checkpoint_sha256: str) -> dict[str, float]:
    """Read validation-selected thresholds in SUPERCLASSES order, rejecting incomplete or stale files.

    ``checkpoint_sha256`` is the SHA256 of the current best checkpoint; a file selected for another
    checkpoint is rejected.
    """
    name = Path(path).name
    document = read_json(Path(path))
    if not isinstance(document, dict):
        raise ValueError(f"{name}: expected a thresholds mapping")
    if set(document) != set(THRESHOLDS_KEYS):
        raise ValueError(f"{name}: expected keys {', '.join(THRESHOLDS_KEYS)}; rerun stage 06 (evaluate)")
    if document["source_split"] != SOURCE_SPLIT:
        raise ValueError(f"source_split: expected {SOURCE_SPLIT!r}")
    _grid(document["grid"] if isinstance(document["grid"], list) else ())
    if document["checkpoint_sha256"] != checkpoint_sha256:
        raise ValueError(f"{name} checkpoint_sha256: {document['checkpoint_sha256']!r} does not match the "
                         f"current checkpoint ({checkpoint_sha256!r}); rerun stage 06 (evaluate)")
    return _thresholds(document["thresholds"], "thresholds")
