from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_names: list[str],
    threshold: float | Sequence[float] = 0.5
) -> dict[str, float]:
    """
    Compute Macro AUROC, Macro AUPRC, Macro F1, Hamming Loss, and per-class metrics.

    Args:
        y_true: ground truth binary matrix (N, num_classes)
        y_prob: predicted probabilities matrix (N, num_classes)
        target_names: list of class names
        threshold: one binarization threshold for every class (default 0.5),
            or one threshold per class in target_names order
    """
    thresholds = np.asarray(threshold, dtype=float)
    if thresholds.ndim > 1 or (thresholds.ndim == 1 and len(thresholds) != len(target_names)):
        raise ValueError(f"threshold: expected a float or {len(target_names)} per-class values")
    y_pred = (y_prob >= thresholds).astype(int)
    metrics = {}

    # Macro and Micro AUROC
    try:
        metrics["macro_auroc"] = float(roc_auc_score(y_true, y_prob, average="macro"))
    except ValueError:
        metrics["macro_auroc"] = float("nan")

    # Macro and Micro AUPRC
    try:
        metrics["macro_auprc"] = float(average_precision_score(y_true, y_prob, average="macro"))
    except ValueError:
        metrics["macro_auprc"] = float("nan")

    # Global F1 and Hamming Loss
    metrics["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["hamming_loss"] = float(hamming_loss(y_true, y_pred))

    # Per-class metrics
    for idx, cname in enumerate(target_names):
        try:
            metrics[f"auroc_{cname}"] = float(roc_auc_score(y_true[:, idx], y_prob[:, idx]))
        except ValueError:
            metrics[f"auroc_{cname}"] = float("nan")
        try:
            metrics[f"auprc_{cname}"] = float(average_precision_score(y_true[:, idx], y_prob[:, idx]))
        except ValueError:
            metrics[f"auprc_{cname}"] = float("nan")
        metrics[f"f1_{cname}"] = float(f1_score(y_true[:, idx], y_pred[:, idx], zero_division=0))
        metrics[f"precision_{cname}"] = float(
            precision_score(y_true[:, idx], y_pred[:, idx], zero_division=0)
        )
        metrics[f"recall_{cname}"] = float(recall_score(y_true[:, idx], y_pred[:, idx], zero_division=0))

    return metrics
