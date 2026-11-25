"""Independently verify the published dataset without accessing waveform files."""

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path

import numpy as np
import pandas as pd

from ecgxai.config import SPLITS, DataConfig
from ecgxai.data.audit import AUDIT_NAME, DEFAULT_WORKERS, MASTER_NAME, read_audit_report
from ecgxai.data.dataset_card import write_dataset_card
from ecgxai.data.download import CHECKSUMS_NAME, parse_checksums, verify_checksums_file
from ecgxai.data.labels import build_master_table
from ecgxai.data.metadata import DATABASE_NAME, STATEMENTS_NAME
from ecgxai.data.normalize import VARIANTS
from ecgxai.data.qc import QC_LEAD_COLUMNS
from ecgxai.data.splits import assert_patient_disjoint, split_artifact_names, split_meta_columns
from ecgxai.io_utils import atomic_write_json, data_config_hash, read_json, sha256_file

LOGGER = logging.getLogger(__name__)
CHECK_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError,
                IndexError, EOFError, AssertionError)


def _require(condition: bool, detail: str) -> None:
    """Raise a failed check with a description of the violated contract."""
    if not condition:
        raise ValueError(detail)


def _compare_rows(exported: pd.DataFrame, expected: pd.DataFrame, name: str) -> None:
    """Compare CSV rows, allowing the floating-point parsing precision of different Pandas versions."""
    pd.testing.assert_frame_equal(exported, expected, check_dtype=False, check_exact=False,
                                  rtol=1e-12, atol=1e-12, obj=name)


@dataclass
class _Dataset:
    """Lazily read verification inputs so one missing file produces a check result."""

    cfg: DataConfig

    @property
    def root(self) -> Path:
        """Return the processed dataset directory."""
        return self.cfg.processed_dir

    @cached_property
    def manifest(self) -> dict:
        """Read the provenance and integrity manifest."""
        return read_json(self.root / "manifest.json")

    @cached_property
    def master(self) -> pd.DataFrame:
        """Read step 01's master rows."""
        return pd.read_csv(self.root / MASTER_NAME)

    @cached_property
    def audit(self) -> pd.DataFrame:
        """Read step 02's full audit."""
        return read_audit_report(self.root / AUDIT_NAME)

    @cached_property
    def frames(self) -> dict[str, pd.DataFrame]:
        """Read the split metadata in stored array order."""
        return {
            split: pd.read_csv(
                self.root / split_artifact_names(split)["meta"],
                dtype=dict.fromkeys(QC_LEAD_COLUMNS, "string"),
            )
            for split in SPLITS
        }

    @cached_property
    def included(self) -> pd.DataFrame:
        """Select labeled master rows whose audited waveform is ok."""
        ok_ids = self.audit.loc[self.audit["status"].eq("ok"), "ecg_id"]
        return self.master.loc[self.master["included"].eq(True) & self.master["ecg_id"].isin(ok_ids)]

    def array(self, split: str, key: str) -> np.ndarray:
        """Open an array read-only via NumPy's on-disk header."""
        return np.load(self.root / split_artifact_names(split)[key], mmap_mode="r")


def _shapes_and_dtypes(data: _Dataset) -> str:
    """Check the waveform and label tensor contracts."""
    for split, frame in data.frames.items():
        for key, name in split_artifact_names(split).items():
            if key == "meta":
                _require(list(frame.shape) == data.manifest["files"][name]["shape"],
                         f"{name}: manifest shape differs")
                continue
            array = data.array(split, key)
            trailing = (len(data.cfg.superclasses),) if key == "y" else (
                len(data.cfg.leads), data.cfg.n_samples
            )
            dtype = np.dtype("uint8" if key == "y" else "float32")
            _require(array.shape == (len(frame), *trailing) and array.dtype == dtype,
                     f"{name}: expected {(len(frame), *trailing)} {dtype}, got {array.shape} {array.dtype}")
            entry = data.manifest["files"][name]
            _require(entry["shape"] == list(array.shape) and entry["dtype"] == str(dtype),
                     f"{name}: manifest shape or dtype differs")
    return "Waveform and label shapes and dtypes match all three split contracts"


def _positive_labels(data: _Dataset) -> str:
    """Require one or more positive labels in every binary label row."""
    for split in SPLITS:
        labels = data.array(split, "y")
        _require(bool(np.isin(labels, (0, 1)).all()), f"{split}: non-binary labels")
        _require(bool(np.any(labels, axis=1).all()), f"{split}: row with zero positive labels")
    return "All label vectors are binary with at least one positive"


def _metadata_alignment(data: _Dataset) -> str:
    """Check row indices, source fields, labels and recorded QC in array order."""
    classes = list(data.cfg.superclasses)
    columns = list(split_meta_columns(data.cfg))
    expected = data.master.merge(data.audit, on="ecg_id", validate="one_to_one").set_index(
        "ecg_id", drop=False)
    for split, frame in data.frames.items():
        _require(list(frame.columns) == ["row_index", *columns], f"{split}: incorrect metadata columns")
        ids = frame["ecg_id"]
        _require(bool(ids.notna().all() and ids.is_unique and ids.is_monotonic_increasing),
                 f"{split}: ecg_id must be non-missing, unique and sorted")
        _require(np.array_equal(frame["row_index"], np.arange(len(frame))),
                 f"{split}: incorrect row_index order")
        _require(np.array_equal(frame[classes].to_numpy(), data.array(split, "y")),
                 f"{split}: metadata labels are not aligned with y")
        actual_fields = frame[columns].copy()
        source_fields = expected.loc[ids, columns].reset_index(drop=True)
        for name in QC_LEAD_COLUMNS:
            actual_fields[name] = actual_fields[name].fillna("")
        _compare_rows(actual_fields, source_fields, f"{split} metadata")
    return "Sorted ECG IDs, row indices, labels and metadata agree with the upstream rows"


def _configured_folds(data: _Dataset) -> str:
    """Check each published split contains only its configured folds."""
    for split, frame in data.frames.items():
        _require(bool(frame["strat_fold"].isin(data.cfg.folds[split]).all()),
                 f"{split}: unexpected strat_fold")
    return "All stratification folds match the configuration"


def _patient_overlap(data: _Dataset) -> str:
    """Assert cross-split patient isolation."""
    assert_patient_disjoint(data.frames)
    return "No patient appears in more than one split"


def _file_hashes(data: _Dataset) -> str:
    """Check every required output and upstream table against the manifest."""
    entries = data.manifest["files"]
    names = {name for split in SPLITS for name in split_artifact_names(split).values()}
    names.update(f"norm_stats_{variant}.json" for variant in VARIANTS)
    upstream = data.manifest["upstream_sha256"]
    _require(entries.keys() == names, "manifest.json: incorrect set of output filenames")
    _require(upstream.keys() == {MASTER_NAME, AUDIT_NAME},
             "manifest.json: incorrect set of upstream filenames")
    expected = {**{name: entries[name]["sha256"] for name in names}, **upstream}
    mismatched = [name for name, sha in sorted(expected.items()) if sha256_file(data.root / name) != sha]
    _require(not mismatched, f"SHA256 mismatch: {', '.join(mismatched)}")
    return f"SHA256 matches for {len(expected)} output and upstream files"


def _config_hash(data: _Dataset, workers: int) -> str:
    """Compare the manifest to current configuration and dataset version."""
    _require(data.manifest["config_hash"] == data_config_hash(data.cfg, workers),
             "manifest config hash mismatch")
    _require(data.manifest["dataset_version"] == data.cfg.dataset_version,
             "manifest dataset_version mismatch")
    return "Manifest configuration hash and dataset version match"


def _check_stats(data: _Dataset, variant: str) -> None:
    """Recompute train-only statistics from per-record moments."""
    array = data.array("train", variant)
    name = f"norm_stats_{variant}.json"
    stats = read_json(data.root / name)
    source = split_artifact_names("train")[variant]
    expected = {
        "fit_split": "train", "variant": variant, "leads": list(data.cfg.leads),
        "n_records": len(array), "n_samples_per_lead": len(array) * data.cfg.n_samples,
        "source_sha256": {source: data.manifest["files"][source]["sha256"]},
    }
    for key, value in expected.items():
        _require(stats[key] == value, f"{name}: incorrect {key}")
    _require(len(array) > 0, "train: no records to verify normalization")
    means = np.stack([record.mean(axis=-1, dtype=np.float64) for record in array])
    variances = np.stack([record.var(axis=-1, dtype=np.float64) for record in array])
    mean = means.mean(axis=0)
    variance = (variances + (means - mean) ** 2).mean(axis=0)
    std = np.maximum(np.sqrt(variance), data.cfg.normalization["std_floor"])
    for key, expected_values in (("mean", mean), ("std", std)):
        values = np.asarray(stats[key], dtype=np.float64)
        _require(values.shape == expected_values.shape and
                 np.allclose(values, expected_values, atol=1e-4, rtol=0),
                 f"{name}: {key} differs from recomputed train statistics")


def _normalization(data: _Dataset) -> str:
    """Check train source, record count and numeric statistics for both variants."""
    for variant in VARIANTS:
        _check_stats(data, variant)
    return "Both variants use matching train-only statistics within 1e-4"


def _master_and_audit(data: _Dataset) -> str:
    """Check source rows and confirm that the audit covers every source ECG."""
    cfg = data.cfg
    raw = pd.read_csv(cfg.raw_dir / DATABASE_NAME)
    expected = build_master_table(raw, cfg.raw_dir / STATEMENTS_NAME, cfg.min_likelihood,
                                  cfg.superclasses, folds=cfg.folds).reset_index()
    columns = ["ecg_id", "filename_lr", "included", "exclusion_reason",
               *[name for name in split_meta_columns(cfg) if name in expected and name != "ecg_id"]]
    actual = data.master[columns].copy()
    actual["exclusion_reason"] = actual["exclusion_reason"].astype("string").fillna("")
    _compare_rows(actual, expected[columns], "master metadata vs. the raw database")
    _require(data.audit["ecg_id"].tolist() == expected["ecg_id"].tolist(),
             "audit coverage or ECG ID order mismatch")
    _require(bool(data.audit["status"].isin(("ok", "excluded")).all()), "audit status must be ok or excluded")
    _require(data.audit["reason"].eq("").equals(data.audit["status"].eq("ok")),
             "audit status/reason mismatch")
    return f"Master metadata and audit cover all {len(expected)} source ECGs"


def _exclusion_counts(data: _Dataset) -> dict[str, int]:
    """Count each excluded ECG once, giving the missing label reason precedence."""
    labels = data.master.loc[~data.master["included"].eq(True)]
    bad = data.audit.loc[data.audit["status"].eq("excluded") & ~data.audit["ecg_id"].isin(labels["ecg_id"])]
    counts = Counter(labels["exclusion_reason"])
    counts.update(reason.partition(":")[0] for reason in bad["reason"])
    return dict(sorted(counts.items()))


def _excluded_records(data: _Dataset) -> str:
    """Check that no record excluded by the master table or audit appears."""
    allowed = set(data.included["ecg_id"])
    for split, rows in data.frames.items():
        excluded = set(rows["ecg_id"]) - allowed
        _require(not excluded, f"{split}: excluded or unknown ecg_id(s) {sorted(excluded)[:5]}")
    _require(_exclusion_counts(data) == data.manifest["exclusions"], "manifest exclusion counts differ")
    return "No excluded ECGs appear in the split files"


def _split_counts(data: _Dataset) -> dict[str, dict]:
    """Compute counts and class positives from the arrays and exported rows."""
    summaries = {}
    for split, frame in data.frames.items():
        totals = data.array(split, "y").sum(axis=0, dtype=np.int64)
        positives = {name: int(count) for name, count in zip(data.cfg.superclasses, totals, strict=True)}
        summaries[split] = {"n_records": len(frame), "class_positives": positives}
    return summaries


def _included_counts(data: _Dataset) -> str:
    """Compare included ECG IDs and counts per split to the master table and audit."""
    for split, rows in data.frames.items():
        expected = data.included.loc[data.included["strat_fold"].isin(data.cfg.folds[split]), "ecg_id"]
        _require(rows["ecg_id"].tolist() == expected.sort_values().tolist(),
                 f"{split}: IDs/count differ from the audited, labeled source rows")
    _require(_split_counts(data) == data.manifest["splits"],
             "manifest split counts or class positives differ")
    return f"All {len(data.included)} labeled ECGs that passed the audit are included exactly once"


def _raw_hashes(data: _Dataset) -> str:
    """Verify both raw CSVs against the pinned checksum file and manifest."""
    raw = data.cfg.raw_dir
    checksums = raw / CHECKSUMS_NAME
    verify_checksums_file(checksums, data.cfg.download.checksums_sha256)
    expected = parse_checksums(checksums)
    for name in (DATABASE_NAME, STATEMENTS_NAME):
        actual = sha256_file(raw / name)
        _require(actual == expected[name], f"{name}: SHA256 differs from {CHECKSUMS_NAME}")
        _require(actual == data.manifest["raw_csv_sha256"][name],
                 f"{name}: SHA256 differs from manifest.json")
    return "Raw CSV hashes match the pinned SHA256SUMS.txt and the manifest"


def _run_check(name: str, function: Callable[[], str]) -> dict:
    """Record a check's independent result and diagnostic."""
    try:
        return {"name": name, "passed": True, "detail": function()}
    except CHECK_ERRORS as exc:
        detail = str(exc) or type(exc).__name__
        LOGGER.error("verify %s: %s", name, detail)
        return {"name": name, "passed": False, "detail": detail}


def verify_dataset(cfg: DataConfig, *, audit_workers: int = DEFAULT_WORKERS) -> dict:
    """Run independent checks and publish the report and Vietnamese dataset card."""
    data = _Dataset(cfg)
    checks = (
        ("shapes_and_dtypes", _shapes_and_dtypes), ("binary_positive_labels", _positive_labels),
        ("metadata_alignment", _metadata_alignment), ("configured_folds", _configured_folds),
        ("patient_disjoint", _patient_overlap), ("file_sha256", _file_hashes),
        ("manifest_config_hash", lambda data: _config_hash(data, audit_workers)),
        ("train_normalization", _normalization), ("master_and_audit_coverage", _master_and_audit),
        ("excluded_records", _excluded_records), ("included_counts", _included_counts),
        ("raw_csv_sha256", _raw_hashes),
    )
    results = [_run_check(name, partial(function, data)) for name, function in checks]
    failed = sum(not entry["passed"] for entry in results)
    report = {"checks": results, "n_failed": failed}
    atomic_write_json(data.root / "verify_report.json", report)
    passed = {entry["name"] for entry in results if entry["passed"]}
    splits = _split_counts(data) if "included_counts" in passed else {}
    exclusions = _exclusion_counts(data) if "excluded_records" in passed else {}
    write_dataset_card(cfg, splits, exclusions, passed=failed == 0)
    LOGGER.info("verify: %d/%d checks passed", len(results) - failed, len(results))
    return report
