"""Stage 07: Integrated Gradients attributions and heatmap figures for one split of a stage 05 run."""

import re
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ecgxai.artifacts import RunPaths, open_run
from ecgxai.config import SPLITS, SUPERCLASSES, DataConfig
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.data.normalize import invert_stats
from ecgxai.data.splits import split_artifact_names
from ecgxai.evaluation.evaluate import resolve_data_config
from ecgxai.evaluation.predict import check_data_identity, load_checkpoint
from ecgxai.explainability.config import ExplainConfig, resolve_explain_config
from ecgxai.explainability.integrated_gradients import compute_attributions
from ecgxai.io_utils import atomic_write_bytes, atomic_write_csv, atomic_write_json, read_json, sha256_file
from ecgxai.training.config import resolve_device
from ecgxai.visualization.heatmap import plot_ecg_attribution

BATCH_SIZE = 64
TARGET = "logit"
INDEX_COLUMNS = ("ecg_id", "class", "prob", "convergence_delta", "path")
IDENTITY_KEYS = ("checkpoint_sha256", "data_config_hash", "signal_variant", "target", "baseline", "n_steps",
                 "seed", "ecg_ids")


def attribution_sidecar(paths: RunPaths, split: str) -> Path:
    """Return the identity sidecar ``index.json`` stored next to a split's attribution index."""
    return paths.attribution_index(split).with_suffix(".json")


def split_records(cfg: DataConfig, split: str) -> pd.DataFrame:
    """Return a split's ecg_id, patient_id and array row, sorted by ecg_id."""
    if split not in SPLITS:
        raise ValueError(f"split: expected one of {SPLITS}")
    meta = pd.read_csv(cfg.processed_dir / split_artifact_names(split)["meta"],
                       usecols=["ecg_id", "patient_id"])
    if meta["ecg_id"].isna().any() or meta["ecg_id"].duplicated().any():
        raise ValueError(f"{split}_meta.csv: missing or duplicate ecg_id")
    meta["row"] = np.arange(len(meta))
    return meta.sort_values("ecg_id", kind="stable").reset_index(drop=True)


def load_signals(dataset: PTBXLDataset, records: pd.DataFrame) -> np.ndarray:
    """Stack the z-scored float32 ECGs of ``records`` and check each row's ECG ID."""
    signals = []
    for row, ecg_id in zip(records["row"], records["ecg_id"], strict=True):
        x, _, found = dataset[int(row)]
        if found != int(ecg_id):
            raise ValueError(f"ecg_id: array row {row} holds {found}, expected {ecg_id}")
        signals.append(x.numpy())
    return np.stack(signals).astype(np.float32)


def _probabilities(model: nn.Module, dataset: PTBXLDataset, records: pd.DataFrame, device: str) -> np.ndarray:
    """Return sigmoid probabilities (records, classes) in ``records`` order."""
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(records), BATCH_SIZE):
            x = torch.from_numpy(load_signals(dataset, records.iloc[start:start + BATCH_SIZE])).to(device)
            probabilities.append(model(x).sigmoid().double().cpu().numpy())
    return np.concatenate(probabilities)


def _figure_targets(ids: list[int], probabilities: np.ndarray, per_class: int) -> set[tuple[int, str]]:
    """Pick each class's highest-probability ECGs, breaking ties by the lower ecg_id."""
    targets = set()
    for index, cls in enumerate(SUPERCLASSES):
        ranked = sorted(zip(ids, probabilities[:, index], strict=True), key=lambda item: (-item[1], item[0]))
        targets.update((ecg_id, cls) for ecg_id, _ in ranked[:per_class])
    return targets


def _save_array(path: Path, array: np.ndarray) -> None:
    """Atomically publish a float32 NumPy array."""
    stream = BytesIO()
    np.save(stream, np.ascontiguousarray(array, dtype=np.float32), allow_pickle=False)
    atomic_write_bytes(path, stream.getvalue())


def _remove_split_figures(paths: RunPaths, split: str) -> None:
    """Delete the split's stage 07 heatmaps (``<split>_<5-digit ecg_id>_<class>.png``); keep other files."""
    pattern = re.compile(rf"{re.escape(split)}_\d{{5}}_[a-z]+\.png")
    directory = paths.figure(split).parent
    if directory.is_dir():
        for path in directory.iterdir():
            if pattern.fullmatch(path.name):
                path.unlink(missing_ok=True)


def _save_figure(path: Path, signal_mv: np.ndarray, attribution: np.ndarray, *, cfg: DataConfig,
                 title: str, percentile: float) -> None:
    """Render one attribution heatmap and atomically publish it as PNG."""
    figure = plot_ecg_attribution(signal_mv, attribution, fs=cfg.sampling_rate, leads=cfg.leads,
                                  title=title, percentile=percentile)
    stream = BytesIO()
    figure.savefig(stream, format="png", dpi=100)
    atomic_write_bytes(path, stream.getvalue())


def read_attribution_index(
    paths: RunPaths, split: str, checkpoint: dict, checkpoint_sha256: str,
) -> tuple[pd.DataFrame, dict]:
    """Read a split's published attribution index after checking it belongs to the current checkpoint.

    Only the rows of the latest index are returned; attribution files it does not list are never used.
    """
    index_path, sidecar = paths.attribution_index(split), attribution_sidecar(paths, split)
    if not index_path.is_file() or not sidecar.is_file():
        raise ValueError(f"{index_path}: attribution index missing; run stage 07 (explain) for split {split}")
    identity = read_json(sidecar)
    if not isinstance(identity, dict) or set(identity) != set(IDENTITY_KEYS):
        raise ValueError(f"{sidecar}: expected keys {IDENTITY_KEYS}; rerun stage 07 (explain)")
    expected = {"checkpoint_sha256": checkpoint_sha256, "data_config_hash": checkpoint["data_config_hash"],
                "signal_variant": checkpoint["signal_variant"], "target": TARGET}
    for key, value in expected.items():
        if identity[key] != value:
            raise ValueError(f"{sidecar.name} {key}: {identity[key]!r} does not match the current checkpoint "
                             f"({value!r}); rerun stage 07 (explain) for split {split}")
    frame = pd.read_csv(index_path)
    if tuple(frame) != INDEX_COLUMNS:
        raise ValueError(f"{index_path.name}: expected columns {INDEX_COLUMNS}; rerun stage 07 (explain)")
    ids = sorted(frame["ecg_id"].unique().tolist())
    if ids != identity["ecg_ids"] or len(frame) != len(ids) * len(SUPERCLASSES) or frame.duplicated(
            ["ecg_id", "class"]).any() or not frame["class"].isin(SUPERCLASSES).all():
        raise ValueError(f"{index_path.name}: rows do not cover every class of the ECGs in {sidecar.name}; "
                         "rerun stage 07 (explain)")
    for ecg_id, cls, path in zip(frame["ecg_id"], frame["class"], frame["path"], strict=True):
        if path != paths.attribution(split, int(ecg_id), cls).relative_to(paths.root).as_posix():
            raise ValueError(f"{index_path.name}: unexpected path {path!r}; rerun stage 07 (explain)")
    return frame, identity


def explain_run(
    run_dir: str | Path, data_cfg: str | Path | DataConfig, explain_cfg: str | Path | ExplainConfig, *,
    device: str = "cpu",
) -> dict:
    """Write per-class attributions, heatmaps and, last, the attribution index for ``target_split``.

    The previous index, the split's stage 08 report and summary and the split's heatmaps are removed
    first, so an interrupted run leaves no index rather than a stale one.
    """
    paths = open_run(run_dir)
    cfg = resolve_data_config(data_cfg)
    xai = resolve_explain_config(explain_cfg)
    device = resolve_device(device)
    model, checkpoint = load_checkpoint(paths.best_checkpoint, device)
    check_data_identity(checkpoint, cfg)
    split, variant = xai.target_split, checkpoint["signal_variant"]
    records = split_records(cfg, split)
    if xai.max_ecgs is not None:
        records = records.head(xai.max_ecgs)
    if records.empty:
        raise ValueError(f"{split}: no ECGs to explain")
    ids = [int(ecg_id) for ecg_id in records["ecg_id"]]
    identity = {
        "checkpoint_sha256": sha256_file(paths.best_checkpoint),
        "data_config_hash": checkpoint["data_config_hash"], "signal_variant": variant, "target": TARGET,
        "baseline": xai.baseline, "n_steps": xai.n_steps, "seed": xai.seed, "ecg_ids": ids,
    }
    index_path, sidecar = paths.attribution_index(split), attribution_sidecar(paths, split)
    paths.atlas(split, "summary").unlink(missing_ok=True)
    paths.faithfulness(split, "window_summary").unlink(missing_ok=True)
    paths.faithfulness(split, "sanity_summary").unlink(missing_ok=True)
    index_path.unlink(missing_ok=True)
    sidecar.unlink(missing_ok=True)
    paths.occlusion_summary(split).unlink(missing_ok=True)
    paths.occlusion_report(split).unlink(missing_ok=True)
    _remove_split_figures(paths, split)

    dataset = PTBXLDataset(cfg.processed_dir, split, variant=variant, return_ids=True)
    stats = read_json(cfg.processed_dir / f"norm_stats_{variant}.json")
    probabilities = _probabilities(model, dataset, records, device)
    figures = _figure_targets(ids, probabilities, xai.n_figures_per_class)
    rows = []
    for start in range(0, len(records), BATCH_SIZE):
        part = records.iloc[start:start + BATCH_SIZE]
        part_ids = ids[start:start + BATCH_SIZE]
        x = load_signals(dataset, part)
        for class_index, cls in enumerate(SUPERCLASSES):
            attributions, deltas = compute_attributions(
                model, x, class_index, part_ids, baseline=xai.baseline, n_steps=xai.n_steps,
                internal_batch_size=xai.internal_batch_size, seed=xai.seed)
            for offset, ecg_id in enumerate(part_ids):
                path = paths.attribution(split, ecg_id, cls)
                _save_array(path, attributions[offset])
                prob = float(probabilities[start + offset, class_index])
                rows.append({"ecg_id": ecg_id, "class": cls, "prob": prob,
                             "convergence_delta": float(deltas[offset]),
                             "path": path.relative_to(paths.root).as_posix()})
                if (ecg_id, cls) in figures:
                    _save_figure(
                        paths.figure(f"{split}_{ecg_id:05d}_{cls.lower()}"),
                        invert_stats(x[offset], stats), attributions[offset], cfg=cfg,
                        title=f"{split} ECG {ecg_id} | {cls} p={prob:.3f} | IG logit, "
                              f"{xai.baseline} baseline, {xai.n_steps} steps",
                        percentile=xai.color_percentile)
    order = {cls: index for index, cls in enumerate(SUPERCLASSES)}
    index = pd.DataFrame(rows, columns=list(INDEX_COLUMNS))
    index = index.sort_values(["ecg_id", "class"], key=lambda column: column.map(order)
                              if column.name == "class" else column, kind="stable").reset_index(drop=True)
    atomic_write_json(sidecar, identity)
    atomic_write_csv(index_path, index)
    return {"run_dir": str(paths.root), "split": split, "n_ecgs": len(ids), "n_attributions": len(index),
            "n_figures": len(figures), "index": str(index_path)}
