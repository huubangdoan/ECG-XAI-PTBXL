"""Map PTB-XL diagnostic codes and annotations into the master table."""

import ast
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from ecgxai.config import SUPERCLASSES

QUALITY_FLAG_COLUMNS = (
    "baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "extra_beats", "pacemaker",
)
AGE_PRIVACY_CODE = 300


def load_scp_statements(scp_statements_path: str | Path | BinaryIO) -> pd.DataFrame:
    """Load SCP statements with the SCP code as a unique string index."""
    df = pd.read_csv(scp_statements_path, index_col=0)
    df.index = df.index.astype(str)
    if df.index.has_duplicates:
        raise ValueError("scp_statements.csv: duplicate SCP codes")
    return df


def get_diagnostic_mappings(scp_df: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    """Return code-to-superclass and code-to-subclass mappings for diagnostic codes."""
    diagnostic = scp_df.loc[scp_df["diagnostic"].eq(1)]
    return (
        diagnostic["diagnostic_class"].dropna().to_dict(),
        diagnostic["diagnostic_subclass"].dropna().to_dict(),
    )


def parse_scp_codes(raw_val: object) -> dict[str, float]:
    """Parse a dict or its literal CSV representation. A missing cell has no codes."""
    if isinstance(raw_val, dict):
        return raw_val
    if isinstance(raw_val, str):
        if not raw_val.strip():
            return {}
        try:
            parsed = ast.literal_eval(raw_val.strip())
        except (SyntaxError, ValueError) as exc:
            raise ValueError("scp_codes must be a dictionary literal") from exc
        if isinstance(parsed, dict):
            return parsed
    elif pd.api.types.is_scalar(raw_val) and pd.isna(raw_val):
        return {}
    raise ValueError("scp_codes must be a dictionary")


def aggregate_diagnostic_superclasses(
    scp_codes: Mapping[str, float],
    code_to_super: Mapping[str, str],
    min_likelihood: float = 0,
    target_classes: Sequence[str] = SUPERCLASSES,
) -> list[str]:
    """Return unique diagnostic superclasses in canonical order, with optional report filtering."""
    found = {
        code_to_super[code]
        for code, likelihood in scp_codes.items()
        if code in code_to_super and (min_likelihood == 0 or float(likelihood) >= min_likelihood)
    }
    return [name for name in target_classes if name in found]


def encode_multilabel_vector(
    superclasses: Sequence[str], target_classes: Sequence[str] = SUPERCLASSES,
) -> np.ndarray:
    """Encode classes as a binary vector of shape (num_classes,)."""
    return np.array([int(name in superclasses) for name in target_classes], dtype=np.int8)


def _classify(
    raw: object, ecg_id: object, mapping: dict[str, str], threshold: float, classes: Sequence[str],
) -> list[str]:
    try:
        return aggregate_diagnostic_superclasses(parse_scp_codes(raw), mapping, threshold, classes)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"ecg_id {ecg_id}: invalid scp_codes ({exc})") from exc


def _assign_splits(df: pd.DataFrame, folds: Mapping[str, Sequence[int]]) -> pd.Series:
    by_fold = {fold: split for split, split_folds in folds.items() for fold in split_folds}
    split = df["strat_fold"].map(by_fold)
    if split.isna().any():
        rows = split.index[split.isna()].tolist()[:5]
        raise ValueError(f"strat_fold: unknown or missing fold for ecg_id(s) {rows}")
    if df["patient_id"].isna().any():
        raise ValueError("patient_id: missing identifier")
    split_counts = split.groupby(df["patient_id"]).nunique()
    overlapping = split_counts.index[split_counts > 1].tolist()
    if overlapping:
        raise ValueError(f"patient_id: appears in multiple splits: {overlapping[:5]}")
    return split


def build_master_table(
    database_df: pd.DataFrame,
    scp_statements_path: str | Path | pd.DataFrame,
    min_likelihood: float = 0,
    target_classes: Sequence[str] = SUPERCLASSES,
    *,
    folds: Mapping[str, Sequence[int]],
) -> pd.DataFrame:
    """Return one sorted row per ECG, with split, quality annotations and multi-label targets."""
    df = database_df.set_index("ecg_id") if "ecg_id" in database_df else database_df.copy()
    if df.index.name != "ecg_id" or df.index.has_duplicates or df.index.hasnans:
        raise ValueError("ecg_id: expected a unique, non-missing index")
    df = df.sort_index()
    df["split"] = _assign_splits(df, folds)
    statements = scp_statements_path
    if not isinstance(statements, pd.DataFrame):
        statements = load_scp_statements(statements)
    mapping, _ = get_diagnostic_mappings(statements)
    labels = [
        _classify(raw, ecg_id, mapping, min_likelihood, target_classes)
        for ecg_id, raw in df["scp_codes"].items()
    ]
    df["diagnostic_superclasses"] = labels
    for name in target_classes:
        df[name] = np.fromiter((name in row for row in labels), dtype=np.int8, count=len(df))
    df["n_superclasses"] = df[list(target_classes)].sum(axis=1)
    df["is_multilabel"] = df["n_superclasses"] > 1
    df["included"] = df["n_superclasses"] > 0
    df["exclusion_reason"] = np.where(df["included"], "", "no_superclass")
    df["age_over_89"] = df["age"].eq(AGE_PRIVACY_CODE).fillna(False).astype(bool)

    for name in QUALITY_FLAG_COLUMNS:
        if name in df:
            df[f"has_{name}"] = df[name].astype("string").str.strip().ne("").fillna(False).astype(bool)
        else:
            df[f"has_{name}"] = False
    df["has_quality_annotation"] = df[[f"has_{name}" for name in QUALITY_FLAG_COLUMNS]].any(axis=1)
    return df
