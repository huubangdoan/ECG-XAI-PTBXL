"""Read model inputs and published cohort evidence for the ECG viewer."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from torch import nn

from ecgxai.artifacts import RunPaths, open_run
from ecgxai.config import LEADS, SUPERCLASSES, DataConfig, load_config
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.data.normalize import apply_stats
from ecgxai.data.splits import split_artifact_names
from ecgxai.evaluation.evaluate import prediction_columns
from ecgxai.evaluation.predict import check_data_identity, load_checkpoint
from ecgxai.evaluation.thresholds import read_thresholds
from ecgxai.explainability.config import (
    DEFAULT_EXPLAIN_CONFIG,
    TARGET_SPLITS,
    ExplainConfig,
    load_explain_config,
)
from ecgxai.explainability.explain import read_attribution_index, split_records
from ecgxai.explainability.integrated_gradients import compute_attributions
from ecgxai.explainability.phases import WINDOW_MS
from ecgxai.explainability.window_occlusion import FILLS
from ecgxai.io_utils import read_json, sha256_file


@dataclass
class Split:
    signals_mv: PTBXLDataset
    positions: pd.Series
    predictions: pd.DataFrame
    indexed: set[tuple[int, str]]
    live_ig: ExplainConfig


@dataclass
class ViewerRun:
    paths: RunPaths
    data: DataConfig
    explain: ExplainConfig
    model: nn.Module
    stats: dict
    splits: dict[str, Split]


def _predictions(paths, split, records, data, thresholds):
    frame = pd.read_csv(paths.predictions(split), usecols=prediction_columns()).set_index("ecg_id")
    if not frame.index.sort_values().equals(records.index):
        raise ValueError(f"{split}: stage 06 and the processed data have different ECG IDs")
    frame = frame.reindex(records.index)
    labels = np.load(data.processed_dir / split_artifact_names(split)["y"], mmap_mode="r")[records["row"]]
    tables = []
    for i, cls in enumerate(SUPERCLASSES):
        label, prob, pred = (frame[f"{name}_{cls}"] for name in ("true", "prob", "pred"))
        threshold = thresholds[cls]
        if not (label.isin([0, 1]) & label.eq(labels[:, i]) & prob.between(0, 1)
                & pred.eq(prob.ge(threshold))).all():
            raise ValueError(f"{split} {cls}: check stage 06 labels, probabilities and thresholds")
        status = np.where(pred == 1, np.where(label == 1, "TP", "FP"), np.where(label == 1, "FN", "TN"))
        table = pd.DataFrame({"patient_id": records.patient_id, "class": cls, "prob": prob,
                              "threshold": threshold, "predicted": pred, "label": label, "status": status})
        tables.append(table)
    return pd.concat(tables).sort_index(kind="stable").reset_index()


def load_run(run_dir: str | Path, data_config: str | Path, device: str = "cpu") -> ViewerRun:
    """Open one immutable checkpoint on the requested device. Waveforms stay memory-mapped."""
    paths = open_run(run_dir)
    data = load_config(data_config)
    model, checkpoint = load_checkpoint(paths.best_checkpoint, device)
    check_data_identity(checkpoint, data)
    digest = sha256_file(paths.best_checkpoint)
    thresholds = read_thresholds(paths.thresholds, checkpoint_sha256=digest)
    variant = checkpoint["signal_variant"]
    stats = read_json(data.processed_dir / f"norm_stats_{variant}.json")
    explain_path = Path(data_config).with_name("explain.yaml")
    explain = load_explain_config(explain_path if explain_path.is_file() else DEFAULT_EXPLAIN_CONFIG)
    splits = {}
    for split in TARGET_SPLITS:
        if not paths.predictions(split).is_file():
            continue
        records = split_records(data, split).set_index("ecg_id")
        dataset = PTBXLDataset(data.processed_dir, split, variant, normalize=False)
        predictions = _predictions(paths, split, records, data, thresholds)
        indexed = set()
        live_ig = explain
        if paths.attribution_index(split).is_file():
            index, identity = read_attribution_index(paths, split, checkpoint, digest)
            indexed = set(zip(index["ecg_id"], index["class"], strict=True))
            live_ig = replace(explain, baseline=identity["baseline"], n_steps=identity["n_steps"],
                              seed=identity["seed"])
        splits[split] = Split(dataset, records["row"], predictions, indexed, live_ig)
    return ViewerRun(paths, data, explain, model, stats, splits)


def ecg_table(run: ViewerRun, split: str) -> pd.DataFrame:
    """Return one prediction decision for each ECG and class in the selected split."""
    if split not in run.splits:
        raise ValueError(f"{run.paths.predictions(split)} is missing. Run stage 06 for {split}.")
    return run.splits[split].predictions


def signal_mv(run: ViewerRun, split: str, ecg_id: int) -> np.ndarray:
    """Return the selected variant in stored millivolts before model normalization."""
    part = run.splits[split]
    signal, _ = part.signals_mv[int(part.positions.at[ecg_id])]
    return signal.numpy()


def attribution(run: ViewerRun, split: str, ecg_id: int, cls: str) -> np.ndarray:
    """Use the published stage 07 map for indexed pairs, and compute IG for the rest."""
    if (ecg_id, cls) in run.splits[split].indexed:
        result = np.load(run.paths.attribution(split, int(ecg_id), cls), allow_pickle=False)
    else:
        x = apply_stats(signal_mv(run, split, ecg_id), run.stats)
        cfg = run.splits[split].live_ig
        batch, _ = compute_attributions(run.model, x[None], SUPERCLASSES.index(cls), [ecg_id],
                                        baseline=cfg.baseline, n_steps=cfg.n_steps,
                                        internal_batch_size=cfg.internal_batch_size, seed=cfg.seed)
        result = batch[0]
    if result.shape != (len(LEADS), run.data.n_samples) or not np.isfinite(result).all():
        raise ValueError(f"{split} ECG {ecg_id}, {cls}: expected a finite lead-by-sample IG map")
    return result


def _groups(path):
    return read_json(path).get("groups", {}) if path.is_file() else {}


def _window_shares(path):
    """Sum the patient-weighted stage 10 lead shares for each class and window."""
    cells = pd.read_csv(path)
    eligible = cells.loc[cells.cohort.eq("true_positive") & cells.n_patients.gt(0)]
    grid = eligible.pivot(index=["class", "window"], columns="lead", values="mean_share")
    return grid.reindex(columns=LEADS).sum(axis=1, min_count=len(LEADS)).dropna().to_dict()


def evidence_card(run: ViewerRun, split: str, cls: str) -> list[dict]:
    """Read split-specific completion markers. Only both stage 11 fills can confirm a window."""
    atlas = _groups(run.paths.atlas(split, "summary")).get("true_positive", {})
    cells = run.paths.atlas(split, "cells")
    shares = _window_shares(cells) if atlas and cells.is_file() else {}
    windows = _groups(run.paths.faithfulness(split, "window_summary")).get(cls, {}).get("windows", {})
    references = _groups(run.paths.faithfulness(split, "sanity_summary")).get(cls, {}).get("references", {})
    stem = references.get("stem", {}).get("enrichment", {})
    rows = []
    for window in WINDOW_MS:
        reasons = []
        estimate = atlas.get(cls, {}).get("enrichment", {}).get(window, {})
        share, norm = shares.get((cls, window)), shares.get(("NORM", window))
        ratio = share / norm if share is not None and norm is not None and norm > 0 else None
        row = dict(window=window.removesuffix("_win"), enrichment=estimate.get("mean"),
                   ci_low=estimate.get("ci_low"), ci_high=estimate.get("ci_high"), share_ratio=ratio)
        if not atlas:
            reasons.append(f"Stage 10 has no published true-positive results for {split}.")
        else:
            if row["enrichment"] is None:
                reasons.append("Stage 10 has no enrichment estimate for this window.")
            elif None in (row["ci_low"], row["ci_high"]):
                reasons.append("Stage 10 did not report a confidence interval for this estimate.")
            if ratio is None:
                reasons.append("Stage 10 needs complete class and NORM shares and a positive NORM share.")
        confirmed = True
        for fill in FILLS:
            cell = windows.get(window, {}).get(fill, {})
            excess, p = cell.get("mean_excess_logit"), cell.get("p_holm")
            significant = p < 0.05 if p is not None else None
            row[f"{fill}_excess"], row[f"{fill}_holm"] = excess, significant
            confirmed = confirmed and excess is not None and excess > 0 and significant is True
            if windows and (excess is None or p is None):
                reasons.append(f"Stage 11 has no excess or Holm test for {fill} fill.")
        if not windows:
            reasons.append(f"Stage 11 has no published window results for {cls} on {split}.")
        row["status"] = "confirmed by occlusion" if confirmed else "not confirmed"
        row["stem_enrichment"] = stem.get(window, {}).get("mean")
        if row["stem_enrichment"] is None:
            reasons.append("Stage 12 has no stem enrichment for this window.")
        row["reason"] = " ".join(reasons) or None
        rows.append(row)
    return rows
