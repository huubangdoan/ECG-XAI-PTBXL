"""Build deterministic, memory-mapped model inputs from audited PTB-XL records."""

import logging
import os
import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy
import wfdb

from ecgxai import __version__
from ecgxai.config import SPLITS, DataConfig
from ecgxai.data.audit import AUDIT_NAME, DEFAULT_WORKERS, MASTER_NAME, read_audit_report
from ecgxai.data.filters import bandpass
from ecgxai.data.metadata import DATABASE_NAME, STATEMENTS_NAME
from ecgxai.data.normalize import VARIANTS, fit_stats
from ecgxai.data.signals import read_record
from ecgxai.data.splits import (
    assert_patient_disjoint,
    assign_splits,
    split_artifact_names,
    split_meta_columns,
)
from ecgxai.io_utils import atomic_write_csv, atomic_write_json, data_config_hash, read_json, sha256_file

LOGGER = logging.getLogger(__name__)


def _inputs(cfg: DataConfig, workers: int) -> dict:
    """Fingerprint the loaded configuration, raw CSVs and upstream tables."""
    return {
        "config_hash": data_config_hash(cfg, workers),
        "raw_csv_sha256": {
            name: sha256_file(cfg.raw_dir / name) for name in (DATABASE_NAME, STATEMENTS_NAME)},
        "upstream_sha256": {
            name: sha256_file(cfg.processed_dir / name) for name in (MASTER_NAME, AUDIT_NAME)},
    }


def _selection(cfg: DataConfig) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Require a complete audit and select rows with labels and readable signals."""
    master = pd.read_csv(cfg.processed_dir / MASTER_NAME)
    audit = read_audit_report(cfg.processed_dir / AUDIT_NAME)
    for name, table in ((MASTER_NAME, master), (AUDIT_NAME, audit)):
        if table["ecg_id"].isna().any() or table["ecg_id"].duplicated().any():
            raise ValueError(f"{name}: missing or duplicate ecg_id")
    if set(master["ecg_id"]) != set(audit["ecg_id"]):
        raise ValueError(f"{AUDIT_NAME}: ecg_id coverage differs from {MASTER_NAME}")
    if not audit["status"].isin(("ok", "excluded")).all():
        raise ValueError(f"{AUDIT_NAME}: status must be ok or excluded")
    if not master["included"].isin((True, False)).all():
        raise ValueError(f"{MASTER_NAME}: included must be boolean")

    rows = master.merge(audit, on="ecg_id", validate="one_to_one").sort_values("ecg_id")
    labeled = rows["included"].eq(True)
    signal_ok = rows["status"].eq("ok")
    selected = rows.loc[labeled & signal_ok]
    split_names = assign_splits(selected, cfg)
    frames = {split: selected.loc[split_names.eq(split)] for split in SPLITS}
    assert_patient_disjoint(frames)
    # Count each record once when both the label and signal rules exclude it.
    exclusions = Counter(rows.loc[~labeled, "exclusion_reason"])
    exclusions.update(reason.partition(":")[0] for reason in rows.loc[labeled & ~signal_ok, "reason"])
    return frames, dict(sorted(exclusions.items()))


def _write_signals(directory: Path, names: dict[str, str], rows: pd.DataFrame, cfg: DataConfig) -> None:
    """Fill (records, leads, samples) memmaps one WFDB record at a time."""
    maps = {}
    shape = (len(rows), len(cfg.leads), cfg.n_samples)
    try:
        for variant in VARIANTS:
            maps[variant] = np.lib.format.open_memmap(
                directory / names[variant], mode="w+", dtype=np.float32, shape=shape,
            )
        for index, (ecg_id, filename) in enumerate(rows[["ecg_id", "filename_lr"]].itertuples(index=False)):
            try:
                raw = read_record(cfg.raw_dir, filename, cfg)
                filtered = bandpass(raw, cfg)
                if not np.isfinite(filtered).all():
                    raise ValueError("bandpass produced NaN/inf")
            except ValueError as exc:
                raise ValueError(f"ecg_id {ecg_id}: {exc}") from exc
            maps["raw"][index] = raw
            maps["filt"][index] = filtered
        for variant in VARIANTS:
            maps.pop(variant).flush()
    finally:
        maps.clear()  # Windows requires released mappings before staging files can be removed.


def _file_entry(path: Path, shape: tuple | None, dtype: str | dict | None) -> dict:
    """Describe an artifact and hash the exact published bytes."""
    return {"sha256": sha256_file(path), "shape": None if shape is None else list(shape), "dtype": dtype}


def _write_split(directory: Path, split: str, rows: pd.DataFrame, cfg: DataConfig) -> dict[str, dict]:
    """Stage both signal variants, one (records, classes) label array and row metadata."""
    names = split_artifact_names(split)
    labels = rows[list(cfg.superclasses)]
    if not labels.isin((0, 1)).all().all() or not labels.sum(axis=1).gt(0).all():
        raise ValueError(f"{split}: expected binary labels and at least one positive per ECG")
    labels_path = directory / names["y"]
    labels_map = np.lib.format.open_memmap(labels_path, mode="w+", dtype=np.uint8, shape=labels.shape)
    try:
        labels_map[:] = labels.to_numpy(dtype=np.uint8)
        labels_map.flush()
    finally:
        del labels_map

    meta = rows.loc[:, list(split_meta_columns(cfg))].reset_index(drop=True)
    meta.insert(0, "row_index", meta.index)
    atomic_write_csv(directory / names["meta"], meta)
    _write_signals(directory, names, rows, cfg)
    shape = (len(rows), len(cfg.leads), cfg.n_samples)
    return {
        **{names[variant]: _file_entry(directory / names[variant], shape, "float32") for variant in VARIANTS},
        names["y"]: _file_entry(labels_path, labels.shape, "uint8"),
        names["meta"]: _file_entry(directory / names["meta"], meta.shape, meta.dtypes.astype(str).to_dict()),
    }


def _write_stats(directory: Path, files: dict, cfg: DataConfig) -> None:
    """Fit each variant exclusively on the configured train split."""
    train = split_artifact_names(str(cfg.normalization["fit_split"]))
    for variant in VARIANTS:
        source = train[variant]
        signals = np.load(directory / source, mmap_mode="r")
        try:
            stats = fit_stats(signals, cfg)
        finally:
            del signals
        stats.update(variant=variant, source_sha256={source: files[source]["sha256"]})
        path = directory / f"norm_stats_{variant}.json"
        atomic_write_json(path, stats)
        files[path.name] = _file_entry(path, None, None)


def _git_commit() -> str | None:
    """Read the checkout's commit when Git is available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3],
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _manifest(frames: dict, exclusions: dict, inputs: dict, files: dict, cfg: DataConfig) -> dict:
    """Record source identity, reproducibility metadata and counts."""
    return {
        **inputs,
        "dataset_version": cfg.dataset_version,
        "git_commit": _git_commit(),
        "package_version": __version__,
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "wfdb": wfdb.__version__,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": files,
        "splits": {
            split: {
                "n_records": len(rows),
                "class_positives": {name: int(rows[name].sum()) for name in cfg.superclasses},
            }
            for split, rows in frames.items()
        },
        "exclusions": exclusions,
    }


def _cache_is_current(path: Path, inputs: dict) -> bool:
    """Refuse changed source/config and reuse only a complete checksum-validated generation."""
    try:
        manifest = read_json(path)
    except FileNotFoundError:
        return False
    except ValueError as exc:
        raise ValueError("manifest.json: unreadable manifest, rebuild with --force") from exc
    for key in ("config_hash", "raw_csv_sha256"):
        if not isinstance(manifest, dict) or manifest.get(key) != inputs[key]:
            raise ValueError(f"manifest.json: stale cache ({key} changed), rebuild with --force")
    if manifest.get("upstream_sha256") != inputs["upstream_sha256"]:
        return False
    names = {name for split in SPLITS for name in split_artifact_names(split).values()}
    names.update(f"norm_stats_{variant}.json" for variant in VARIANTS)
    try:
        files = manifest["files"]
        return files.keys() == names and all(
            sha256_file(path.parent / name) == files[name]["sha256"] for name in names)
    except (KeyError, TypeError, AttributeError, OSError):
        return False


def build_arrays(cfg: DataConfig, *, force: bool = False, audit_workers: int = DEFAULT_WORKERS) -> dict:
    """Stage a complete generation, then replace split artifacts and publish its manifest last."""
    root = cfg.processed_dir
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".arrays-build"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError(
            f"arrays: build lock exists at {lock}. Check for an active or interrupted build.") from exc
    try:
        inputs = _inputs(cfg, audit_workers)
        manifest_path = root / "manifest.json"
        if not force and _cache_is_current(manifest_path, inputs):
            LOGGER.info("arrays: up to date")
            return read_json(manifest_path)

        frames, exclusions = _selection(cfg)
        if frames["train"].empty:
            raise ValueError("normalization.fit_split: no included training records")
        with TemporaryDirectory(prefix=".arrays-", dir=root) as temporary:
            staging = Path(temporary)
            files = {}
            for split, rows in frames.items():
                files.update(_write_split(staging, split, rows, cfg))
            _write_stats(staging, files, cfg)
            manifest = _manifest(frames, exclusions, inputs, files, cfg)
            if _inputs(cfg, audit_workers) != inputs:
                raise ValueError("arrays: upstream tables or raw CSVs changed during the build")
            atomic_write_json(staging / manifest_path.name, manifest)
            for name in (*files, manifest_path.name):
                os.replace(staging / name, root / name)
        LOGGER.info("arrays: %s", {split: len(rows) for split, rows in frames.items()})
        return manifest
    finally:
        lock.rmdir()
