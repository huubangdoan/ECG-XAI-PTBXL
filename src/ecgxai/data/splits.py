"""Split ECGs by configured stratification folds and check patient isolation."""

from collections.abc import Mapping

import pandas as pd

from ecgxai.config import DataConfig
from ecgxai.data.labels import QUALITY_FLAG_COLUMNS
from ecgxai.data.normalize import VARIANTS
from ecgxai.data.qc import QC_COLUMNS


def split_artifact_names(split: str) -> dict[str, str]:
    """Return the file names used for a split's signals, labels and metadata."""
    return {**{variant: f"{split}_X_{variant}.npy" for variant in VARIANTS},
            "y": f"{split}_y.npy", "meta": f"{split}_meta.csv"}


def split_meta_columns(cfg: DataConfig) -> tuple[str, ...]:
    """Return the metadata export column order other than the array row index."""
    quality = tuple(f"has_{name}" for name in (*QUALITY_FLAG_COLUMNS, "quality_annotation"))
    return ("ecg_id", "patient_id", "strat_fold", "age", "age_over_89", "sex",
            *cfg.superclasses, *quality, *QC_COLUMNS)


def assign_splits(meta: pd.DataFrame, cfg: DataConfig) -> pd.Series:
    """Map each metadata row's strat_fold to a split, preserving its index."""
    by_fold = {fold: split for split, folds in cfg.folds.items() for fold in folds}
    splits = meta["strat_fold"].map(by_fold)
    invalid = splits.isna()
    if invalid.any():
        ids = meta["ecg_id"] if "ecg_id" in meta.columns else meta.index.to_series()
        raise ValueError(f"strat_fold: unknown or missing fold for ecg_id(s) {ids[invalid].tolist()[:5]}")
    return splits


def assert_patient_disjoint(frames: Mapping[str, pd.DataFrame]) -> None:
    """Reject a missing patient ID or a patient present in two different splits."""
    owners = {}
    for split, frame in frames.items():
        if frame["patient_id"].isna().any():
            raise ValueError(f"patient_id: missing identifier in {split}")
        for patient in frame["patient_id"].unique():
            previous_split = owners.setdefault(patient, split)
            if previous_split != split:
                raise ValueError(f"patient_id {patient} appears in both {previous_split} and {split}")
