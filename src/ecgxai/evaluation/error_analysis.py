"""Stage 09: join stage 06 predictions with split metadata and tabulate errors by class and subgroup."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from ecgxai.artifacts import open_run
from ecgxai.config import SPLITS, SUPERCLASSES, DataConfig
from ecgxai.data.qc import QC_LEAD_COLUMNS
from ecgxai.data.splits import split_artifact_names
from ecgxai.evaluation.evaluate import prediction_columns, resolve_data_config
from ecgxai.evaluation.thresholds import read_thresholds
from ecgxai.io_utils import atomic_write_csv, atomic_write_json, sha256_file

META_COLUMNS = ("ecg_id", "age", "age_over_89", "sex", *SUPERCLASSES, "any_qc_flag", *QC_LEAD_COLUMNS)
ERROR_COLUMNS = ("ecg_id", "class", "error_type", "prob", "threshold", "age", "age_over_89", "sex",
                 "any_qc_flag", *QC_LEAD_COLUMNS)
SUBGROUP_COLUMNS = ("class", "subgroup", "value", "n", "n_pos", "auroc", "f1", "precision", "recall")
REVIEW_COLUMNS = ("ecg_id", "class", "case_type", "prob", "threshold", "rank")
AGE_BANDS = ("<40", "40-59", "60-79", ">=80", "unknown")
UNKNOWN = "unknown"


def _flags(values: pd.Series, key: str) -> pd.Series:
    """Parse a boolean metadata column, rejecting missing or non-boolean values."""
    mapped = values.map({True: True, False: False, "True": True, "False": False})
    if mapped.isna().any():
        raise ValueError(f"{key}: expected boolean values")
    return mapped.astype(bool)


def _join(predictions: pd.DataFrame, meta: pd.DataFrame, split: str) -> pd.DataFrame:
    """Join predictions and metadata one-to-one on ecg_id and require their labels to agree."""
    for name, table, columns in ((f"predictions/{split}.csv", predictions, prediction_columns()),
                                 (f"{split}_meta.csv", meta, META_COLUMNS)):
        missing = [column for column in columns if column not in table]
        if missing:
            raise ValueError(f"{name}: missing columns {missing}")
        if table["ecg_id"].isna().any() or table["ecg_id"].duplicated().any():
            raise ValueError(f"{name}: missing or duplicate ecg_id")
    predicted_ids, meta_ids = set(predictions["ecg_id"]), set(meta["ecg_id"])
    if predicted_ids != meta_ids:
        raise ValueError(f"ecg_id: {len(predicted_ids - meta_ids)} predicted IDs lack metadata and "
                         f"{len(meta_ids - predicted_ids)} metadata IDs lack predictions")
    frame = predictions.merge(meta[list(META_COLUMNS)], on="ecg_id", how="inner", validate="one_to_one")
    for cls in SUPERCLASSES:
        if not frame[f"true_{cls}"].eq(frame[cls]).all():
            raise ValueError(f"true_{cls}: prediction labels disagree with {split}_meta.csv")
    frame["age_over_89"] = _flags(frame["age_over_89"], "age_over_89")
    frame["any_qc_flag"] = _flags(frame["any_qc_flag"], "any_qc_flag")
    for column in QC_LEAD_COLUMNS:
        frame[column] = frame[column].astype("string").fillna("").astype(str)
    return frame.sort_values("ecg_id", kind="stable").reset_index(drop=True)


def _decisions(frame: pd.DataFrame, thresholds: dict[str, float], split: str) -> pd.DataFrame:
    """Recompute predictions from thresholds.json and reject a table published with other thresholds."""
    for cls in SUPERCLASSES:
        predicted = (frame[f"prob_{cls}"] >= thresholds[cls]).astype(int)
        if not predicted.eq(frame[f"pred_{cls}"]).all():
            raise ValueError(f"pred_{cls}: predictions/{split}.csv disagrees with thresholds.json")
    return frame


def _age_band(row: pd.Series) -> str:
    """Bucket an age, treating the privacy flag as the oldest band."""
    if row["age_over_89"]:
        return ">=80"
    age = row["age"]
    if pd.isna(age):
        return UNKNOWN
    if age < 40:
        return "<40"
    if age < 60:
        return "40-59"
    return "60-79" if age < 80 else ">=80"


def _errors(frame: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    """List every false positive and false negative per class."""
    rows = []
    for cls in SUPERCLASSES:
        wrong = frame.loc[frame[f"pred_{cls}"] != frame[f"true_{cls}"]]
        for values in wrong.to_dict("records"):
            rows.append({
                "ecg_id": values["ecg_id"], "class": cls,
                "error_type": "FP" if values[f"pred_{cls}"] == 1 else "FN",
                "prob": values[f"prob_{cls}"], "threshold": thresholds[cls],
                **{key: values[key] for key in ERROR_COLUMNS[5:]},
            })
    return pd.DataFrame(rows, columns=list(ERROR_COLUMNS))


def _group_metrics(truth: np.ndarray, prob: np.ndarray, predicted: np.ndarray) -> dict:
    """Compute one subgroup's metrics; AUROC is undefined for a single label."""
    auroc = float(roc_auc_score(truth, prob)) if len(np.unique(truth)) == 2 else float("nan")
    return {
        "auroc": auroc,
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
    }


def _subgroups(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute per-class metrics within sex, age band and QC flag groups."""
    groups = {
        "sex": frame["sex"].map(lambda value: UNKNOWN if pd.isna(value) else str(int(value))),
        "age_band": frame.apply(_age_band, axis=1) if len(frame) else pd.Series(dtype=str),
        "any_qc_flag": frame["any_qc_flag"].map(str),
    }
    rows = []
    for cls in SUPERCLASSES:
        for subgroup, labels in groups.items():
            values = sorted(labels.unique(), key=lambda v: (
                AGE_BANDS.index(v) if subgroup == "age_band" else 0, v))
            for value in values:
                part = frame.loc[labels == value]
                truth = part[f"true_{cls}"].to_numpy()
                rows.append({
                    "class": cls, "subgroup": subgroup, "value": value, "n": len(part),
                    "n_pos": int(truth.sum()),
                    **_group_metrics(truth, part[f"prob_{cls}"].to_numpy(), part[f"pred_{cls}"].to_numpy()),
                })
    return pd.DataFrame(rows, columns=list(SUBGROUP_COLUMNS))


def _review_cases(frame: pd.DataFrame, thresholds: dict[str, float], top_k: int) -> pd.DataFrame:
    """Rank the most confident FPs, least confident FNs and most confident TPs per class."""
    rows = []
    for cls in SUPERCLASSES:
        truth, predicted = frame[f"true_{cls}"], frame[f"pred_{cls}"]
        cases = (
            ("FP", (predicted == 1) & (truth == 0), False),
            ("FN", (predicted == 0) & (truth == 1), True),
            ("TP", (predicted == 1) & (truth == 1), False),
        )
        for case_type, mask, ascending in cases:
            chosen = frame.loc[mask, ["ecg_id", f"prob_{cls}"]].sort_values(
                [f"prob_{cls}", "ecg_id"], ascending=[ascending, True], kind="stable").head(top_k)
            for rank, (ecg_id, value) in enumerate(chosen.itertuples(index=False), start=1):
                rows.append({"ecg_id": ecg_id, "class": cls, "case_type": case_type, "prob": value,
                             "threshold": thresholds[cls], "rank": rank})
    return pd.DataFrame(rows, columns=list(REVIEW_COLUMNS))


def _summary(frame: pd.DataFrame, errors: pd.DataFrame, thresholds: dict[str, float], split: str) -> dict:
    """Count errors per class and error rates per QC flag group."""
    counts = errors.groupby(["class", "error_type"]).size()
    per_class = {cls: {kind: int(counts.get((cls, kind), 0)) for kind in ("FP", "FN")}
                 for cls in SUPERCLASSES}
    flagged = frame.set_index("ecg_id")["any_qc_flag"]
    error_flags = errors["ecg_id"].map(flagged)
    by_flag = {}
    for flag in (False, True):
        n_ecgs = int((flagged == flag).sum())
        decision_count = n_ecgs * len(SUPERCLASSES)
        error_count = int((error_flags == flag).sum())
        by_flag[str(flag).lower()] = {
            "n_ecgs": n_ecgs, "error_count": error_count, "decision_count": decision_count,
            "error_rate": error_count / decision_count if decision_count else None,
        }
    return {"split": split, "n_ecgs": len(frame), "thresholds": dict(thresholds),
            "errors_per_class": per_class, "by_any_qc_flag": by_flag}


def analyze_run(
    run_dir: str | Path, data_cfg: str | Path | DataConfig, *, split: str = "test", top_k: int = 10,
) -> dict:
    """Write the error, subgroup, review-case and summary reports for one evaluated split."""
    if split not in SPLITS:
        raise ValueError(f"split: expected one of {SPLITS}")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k: expected a positive integer")
    paths = open_run(run_dir)
    cfg = resolve_data_config(data_cfg)
    thresholds = read_thresholds(paths.thresholds, checkpoint_sha256=sha256_file(paths.best_checkpoint))
    predictions = pd.read_csv(paths.predictions(split))
    meta = pd.read_csv(cfg.processed_dir / split_artifact_names(split)["meta"])
    frame = _decisions(_join(predictions, meta, split), thresholds, split)
    errors = _errors(frame, thresholds)
    summary = _summary(frame, errors, thresholds, split)
    atomic_write_csv(paths.error_analysis(split, "errors"), errors)
    atomic_write_csv(paths.error_analysis(split, "subgroups"), _subgroups(frame))
    atomic_write_csv(paths.error_analysis(split, "review_cases"), _review_cases(frame, thresholds, top_k))
    atomic_write_json(paths.error_analysis(split, "summary"), summary)
    return summary
