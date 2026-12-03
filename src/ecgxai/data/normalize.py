"""Fit and apply per-lead normalization without loading the full dataset."""

import numpy as np

from ecgxai.config import DataConfig

VARIANTS = ("raw", "filt")
BLOCK_RECORDS = 64


def fit_stats(array: np.ndarray, cfg: DataConfig) -> dict:
    """Fit population mean and standard deviation on (train records, leads, samples)."""
    shape = (len(cfg.leads), cfg.n_samples)
    if array.ndim != 3 or array.shape[1:] != shape or len(array) == 0:
        raise ValueError(f"normalization.fit_split: expected a non-empty array with trailing shape {shape}")
    n_samples = len(array) * cfg.n_samples
    total = np.zeros(len(cfg.leads), dtype=np.float64)
    for start in range(0, len(array), BLOCK_RECORDS):
        total += array[start:start + BLOCK_RECORDS].sum(axis=(0, 2), dtype=np.float64)
    mean = total / n_samples

    squared = np.zeros_like(total)
    for start in range(0, len(array), BLOCK_RECORDS):
        centered = array[start:start + BLOCK_RECORDS] - mean[None, :, None]
        squared += np.einsum("nlt,nlt->l", centered, centered)
    std = np.maximum(np.sqrt(squared / n_samples), cfg.normalization["std_floor"])
    return {
        "leads": list(cfg.leads),
        "fit_split": cfg.normalization["fit_split"],
        "n_records": len(array),
        "n_samples_per_lead": n_samples,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }


def apply_stats(x: np.ndarray, stats: dict) -> np.ndarray:
    """Apply saved lead-wise z-scores to (leads, samples), returning a float32 copy."""
    mean = np.asarray(stats["mean"], dtype=np.float64)[:, None]
    std = np.asarray(stats["std"], dtype=np.float64)[:, None]
    return ((x - mean) / std).astype(np.float32)


def invert_stats(x: np.ndarray, stats: dict) -> np.ndarray:
    """Map lead-wise z-scores (leads, samples) back to the stored signal units as a float32 copy."""
    mean = np.asarray(stats["mean"], dtype=np.float64)[:, None]
    std = np.asarray(stats["std"], dtype=np.float64)[:, None]
    return (np.asarray(x, dtype=np.float64) * std + mean).astype(np.float32)
