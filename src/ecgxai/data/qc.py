"""Record-level quality flags for unmodified physical signals."""

import numpy as np

from ecgxai.config import DataConfig

QC_LEAD_COLUMNS = ("flat_leads", "extreme_leads", "plateau_leads", "high_var_leads")
QC_COLUMNS = (*QC_LEAD_COLUMNS, "max_abs_mv", "any_qc_flag")


def _has_plateau(lead: np.ndarray, minimum: int) -> bool:
    """Find an uninterrupted run at either extreme of a single lead."""
    boundaries = np.flatnonzero(np.r_[True, lead[1:] != lead[:-1], True])
    values = lead[boundaries[:-1]]
    extreme = (values == lead.min()) | (values == lead.max())
    return bool(np.any(extreme & (np.diff(boundaries) >= minimum)))


def qc_flags(signal: np.ndarray, cfg: DataConfig) -> dict[str, str | float | bool]:
    """Return diagnostic flags for a (leads, samples) signal without changing its values."""
    settings = cfg.qc
    std = signal.std(axis=-1, dtype=np.float64)
    non_flat = std >= settings["flat_std_mv"]
    max_abs = np.abs(signal).max(axis=-1)
    high_var = non_flat.copy()
    if non_flat.any():
        high_var = std > settings["high_var_factor"] * np.median(std[non_flat])
    flags = {
        "flat_leads": ~non_flat,
        "extreme_leads": max_abs > settings["extreme_abs_mv"],
        "plateau_leads": [_has_plateau(lead, int(settings["plateau_min_samples"])) for lead in signal],
        "high_var_leads": high_var,
    }
    names = {
        key: ";".join(name for name, flagged in zip(cfg.leads, mask, strict=True) if flagged)
        for key, mask in flags.items()
    }
    return {**names, "max_abs_mv": float(max_abs.max()), "any_qc_flag": any(names.values())}
