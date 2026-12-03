"""Run directory and artifact paths shared by stages 05 through 13."""

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ecgxai.config import SPLITS, SUPERCLASSES

_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
# Windows maps these base names to devices in every directory, with or without an extension.
_RESERVED = frozenset({"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                       *(f"lpt{i}" for i in range(1, 10))})


def _name(value: str, key: str) -> str:
    """Validate one path component for a run or figure."""
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError(f"{key}: expected a name matching {_NAME.pattern}")
    if value.endswith("."):
        raise ValueError(f"{key}: must not end with '.' (Windows drops trailing dots)")
    if value.split(".", 1)[0] in _RESERVED:
        raise ValueError(f"{key}: {value!r} is a reserved Windows device name")
    return value


def _split(value: str) -> str:
    """Return a dataset split suitable for an artifact path."""
    if value not in SPLITS:
        raise ValueError(f"split: expected one of {SPLITS}")
    return value


def new_run_name(model_name: str, now: datetime) -> str:
    """Format a timestamp and model name as one validated run name."""
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("model_name: expected a non-empty name")
    return _name(f"{now:%Y%m%d-%H%M%S}_{model_name.lower()}", "run_name")


@dataclass(frozen=True)
class RunPaths:
    """Paths for one run. Accessors can be used before any artifacts are written."""

    root: Path

    @property
    def resolved_config(self) -> Path:
        """Return the training configuration saved with the run."""
        return self.root / "config.yaml"

    @property
    def best_checkpoint(self) -> Path:
        """Return the checkpoint selected by the validation metric."""
        return self.root / "checkpoints/best.pt"

    @property
    def last_checkpoint(self) -> Path:
        """Return the latest training checkpoint."""
        return self.root / "checkpoints/last.pt"

    @property
    def history(self) -> Path:
        """Return the per-epoch training history."""
        return self.root / "history.csv"

    @property
    def thresholds(self) -> Path:
        """Return the per-class decision thresholds."""
        return self.root / "thresholds.json"

    def predictions(self, split: str) -> Path:
        """Return the prediction table for a split."""
        return self.root / "predictions" / f"{_split(split)}.csv"

    def metrics(self, split: str) -> Path:
        """Return the evaluation metrics for a split."""
        return self.root / "metrics" / f"{_split(split)}.json"

    def attribution(self, split: str, ecg_id: int, cls: str) -> Path:
        """Return the attribution array for one ECG and diagnostic superclass."""
        if type(ecg_id) is not int or ecg_id <= 0:
            raise ValueError("ecg_id: expected a positive integer")
        if cls not in SUPERCLASSES:
            raise ValueError(f"cls: expected one of {SUPERCLASSES}")
        return self.root / "attributions" / _split(split) / f"{ecg_id:05d}_{cls}.npy"

    def attribution_index(self, split: str) -> Path:
        """Return the index of attributions for a split."""
        return self.root / "attributions" / _split(split) / "index.csv"

    def figure(self, name: str) -> Path:
        """Return the PNG for a named figure."""
        return self.root / "figures" / f"{_name(name, 'name')}.png"

    def occlusion_report(self, split: str) -> Path:
        """Return the per-sample occlusion verification report."""
        return self.root / "xai_verification" / f"{_split(split)}_occlusion.csv"

    def occlusion_summary(self, split: str) -> Path:
        """Return aggregate occlusion verification results."""
        return self.root / "xai_verification" / f"{_split(split)}_summary.json"

    def error_analysis(self, split: str, kind: str) -> Path:
        """Return the error table or JSON summary for a split."""
        if kind not in ("errors", "subgroups", "review_cases", "summary"):
            raise ValueError("kind: expected errors, subgroups, review_cases or summary")
        suffix = "json" if kind == "summary" else "csv"
        return self.root / "error_analysis" / f"{_split(split)}_{kind}.{suffix}"

    def atlas(self, split: str, kind: str) -> Path:
        """Return a stage 10 table, summary or figure path for a split."""
        suffixes = {"pairs": "csv", "cells": "csv", "beat_profile": "csv", "summary": "json",
                    "atlas": "png", "beat": "png"}
        if kind not in suffixes:
            raise ValueError(f"kind: expected one of {tuple(suffixes)}")
        return self.root / "xai_atlas" / f"{_split(split)}_{kind}.{suffixes[kind]}"

    def faithfulness(self, split: str, kind: str) -> Path:
        """Return a stage 11 or 12 table, summary or figure path for a split."""
        suffixes = {"window_pairs": "csv", "window_summary": "json", "window": "png",
                    "sanity_pairs": "csv", "sanity_summary": "json", "sanity": "png"}
        if kind not in suffixes:
            raise ValueError(f"kind: expected one of {tuple(suffixes)}")
        return self.root / "xai_faithfulness" / f"{_split(split)}_{kind}.{suffixes[kind]}"

    def robustness(self, split: str, kind: str) -> Path:
        """Return a stage 13 table, figure or completion marker."""
        suffixes = {"conditions": "csv", "quality": "csv", "attribution_pairs": "csv",
                    "robustness": "png", "examples": "png", "summary": "json"}
        if kind not in suffixes:
            raise ValueError(f"kind: expected one of {tuple(suffixes)}")
        return self.root / "robustness" / f"{_split(split)}_{kind}.{suffixes[kind]}"

    def make_dirs(self) -> None:
        """Create the artifact directories for writers in each stage."""
        for directory in (
            "checkpoints", "predictions", "metrics", "figures", "xai_verification", "error_analysis",
            "xai_atlas", "xai_faithfulness", "robustness",
        ):
            (self.root / directory).mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            self.attribution_index(split).parent.mkdir(parents=True, exist_ok=True)


def create_run(output_dir: str | Path, run_name: str) -> RunPaths:
    """Reserve a fresh run root exclusively before preparing its artifact directories."""
    root = Path(output_dir).resolve() / _name(run_name, "run_name")
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"run directory already exists: {root}") from exc
    paths = RunPaths(root)
    paths.make_dirs()
    return paths


def open_run(run_dir: str | Path) -> RunPaths:
    """Open an existing stage 05 run for subsequent stages."""
    root = Path(run_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"stage 05 run directory missing: {root}")
    _name(root.name, "run_name")
    return RunPaths(root)
