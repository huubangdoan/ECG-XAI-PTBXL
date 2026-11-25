"""Configuration schema for the PTB-XL data pipeline."""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import yaml

LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class DownloadConfig:
    """Ordered source URLs, manifest pin and transfer limits."""

    base_urls: tuple[str, ...]
    checksums_sha256: str
    workers: int
    attempts: int


@dataclass(frozen=True)
class DataConfig:
    """Validated dataset settings with paths resolved from the repository root."""

    dataset_version: str
    raw_dir: Path
    processed_dir: Path
    sampling_rate: int
    n_samples: int
    leads: tuple[str, ...]
    superclasses: tuple[str, ...]
    folds: dict[str, tuple[int, ...]]
    min_likelihood: int
    report_likelihood_thresholds: tuple[int | float, ...]
    download: DownloadConfig
    qc: dict[str, int | float]
    filter: dict[str, str | bool | int | float]
    normalization: dict[str, str | int | float]


def _read(node: dict, key: str, *, prefix: str = "", check, expected: str):
    value = node.get(key)
    if not check(value):
        raise ValueError(f"{prefix}{key}: expected {expected}")
    return value


def _mapping(value: object) -> bool:
    return isinstance(value, dict)


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _positive(value: object) -> bool:
    return _number(value) and value > 0


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _https_url(value: object) -> bool:
    if not _text(value):
        return False
    try:
        url = urlsplit(value)
    except ValueError:
        return False
    return url.scheme == "https" and bool(url.hostname) and not (url.query or url.fragment)


def _folds(node: dict) -> dict[str, tuple[int, ...]]:
    folds = _read(node, "folds", check=_mapping, expected="a train/val/test mapping")
    if set(folds) != set(SPLITS):
        raise ValueError("folds: expected exactly train, val and test")
    parsed = {}
    for split in SPLITS:
        parsed[split] = tuple(_read(
            folds, split, prefix="folds.",
            check=lambda xs: isinstance(xs, list) and xs and all(_positive_int(x) for x in xs),
            expected="a non-empty list of integer folds",
        ))
    all_folds = [fold for split_folds in parsed.values() for fold in split_folds]
    if len(all_folds) != len(set(all_folds)):
        raise ValueError("folds: overlapping or repeated folds")
    if set(all_folds) != set(range(1, 11)):
        raise ValueError("folds: must cover PTB-XL folds 1 to 10")
    return parsed


def _download(node: dict) -> DownloadConfig:
    values = _read(node, "download", check=_mapping, expected="a mapping")
    urls = _read(
        values, "base_urls", prefix="download.",
        check=lambda xs: isinstance(xs, list) and xs and all(_https_url(x) for x in xs),
        expected="an ordered list of HTTPS base URLs",
    )
    digest = _read(
        values, "checksums_sha256", prefix="download.",
        check=lambda x: isinstance(x, str) and bool(re.fullmatch(r"[0-9a-fA-F]{64}", x)),
        expected="a 64-character SHA256 digest",
    )
    workers = _read(values, "workers", prefix="download.", check=_positive_int, expected="a positive integer")
    attempts = _read(
        values, "attempts", prefix="download.", check=_positive_int, expected="a positive integer")
    return DownloadConfig(tuple(url.rstrip("/") + "/" for url in urls), digest.lower(), workers, attempts)


def _signal_settings(node: dict, sampling_rate: int) -> dict[str, dict]:
    schema = {
        "qc": {
            "flat_std_mv": (_positive, "a positive number"),
            "extreme_abs_mv": (_positive, "a positive number"),
            "high_var_factor": (_positive, "a positive number"),
            "plateau_min_samples": (_positive_int, "a positive integer"),
        },
        "filter": {
            "type": (lambda x: x == "bandpass", "bandpass"),
            "low_hz": (_positive, "a positive number"),
            "high_hz": (_positive, "a positive number"),
            "order": (_positive_int, "a positive integer"),
            "zero_phase": (lambda x: x is True, "true"),
        },
        "normalization": {
            "scope": (lambda x: x == "per_lead", "per_lead"),
            "fit_split": (lambda x: x == "train", "train"),
            "std_floor": (_positive, "a positive number"),
        },
    }
    parsed = {}
    for section, fields in schema.items():
        values = _read(node, section, check=_mapping, expected="a mapping")
        parsed[section] = {
            key: _read(values, key, prefix=f"{section}.", check=check, expected=expected)
            for key, (check, expected) in fields.items()
        }
    bandpass = parsed["filter"]
    if not bandpass["low_hz"] < bandpass["high_hz"] < sampling_rate / 2:
        raise ValueError("filter.low_hz / filter.high_hz: expected low < high < sampling_rate / 2")
    return parsed


def load_config(path: str | Path) -> DataConfig:
    """Load and validate YAML, naming the invalid key in each configuration error."""
    config_path = Path(path).resolve()
    try:
        node = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{config_path.name}: invalid YAML: {exc}") from exc
    if not _mapping(node):
        raise ValueError(f"{config_path.name}: expected a configuration mapping")

    root = config_path.parent.parent
    version = _read(node, "dataset_version", check=_text, expected="a non-empty version string")
    raw_dir = root / _read(node, "raw_dir", check=_text, expected="a non-empty path")
    processed_dir = root / _read(node, "processed_dir", check=_text, expected="a non-empty path")
    fs = _read(node, "sampling_rate", check=_positive_int, expected="a positive integer")
    n_samples = _read(node, "n_samples", check=_positive_int, expected="a positive integer")
    leads = _read(node, "leads", check=lambda x: x == list(LEADS), expected="12 PTB-XL leads in order")
    classes = _read(
        node, "superclasses", check=lambda x: x == list(SUPERCLASSES), expected=", ".join(SUPERCLASSES),
    )
    min_likelihood = _read(
        node, "min_likelihood", check=lambda x: _number(x) and x == 0, expected="0 for PTB-XL labels",
    )
    thresholds = _read(
        node, "report_likelihood_thresholds",
        check=lambda xs: isinstance(xs, list) and all(_number(x) and 0 <= x <= 100 for x in xs),
        expected="a list of likelihood thresholds from 0 to 100",
    )
    if len(thresholds) != len(set(thresholds)):
        raise ValueError("report_likelihood_thresholds: repeated thresholds")
    return DataConfig(
        dataset_version=version, raw_dir=raw_dir.resolve(), processed_dir=processed_dir.resolve(),
        sampling_rate=fs, n_samples=n_samples, leads=tuple(leads), superclasses=tuple(classes),
        folds=_folds(node), min_likelihood=int(min_likelihood),
        report_likelihood_thresholds=tuple(thresholds),
        download=_download(node), **_signal_settings(node, fs),
    )
