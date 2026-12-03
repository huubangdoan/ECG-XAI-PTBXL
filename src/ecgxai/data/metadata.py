"""Build the label table and report from verified PTB-XL metadata bytes."""

import hashlib
import io
import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ecgxai.config import DataConfig
from ecgxai.data.download import CHECKSUMS_NAME, parse_checksums, verify_checksums_file
from ecgxai.data.labels import (
    aggregate_diagnostic_superclasses,
    build_master_table,
    get_diagnostic_mappings,
    load_scp_statements,
    parse_scp_codes,
)
from ecgxai.io_utils import atomic_write_csv, atomic_write_json

LOGGER = logging.getLogger(__name__)
DATABASE_NAME = "ptbxl_database.csv"
STATEMENTS_NAME = "scp_statements.csv"


def _verified_csv(root: Path, name: str, checksums: dict[str, str]) -> io.BytesIO:
    if name not in checksums:
        raise ValueError(f"{CHECKSUMS_NAME}: missing entry for {name}")
    payload = (root / name).read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != checksums[name]:
        raise ValueError(f"{name}: SHA256 mismatch (expected {checksums[name]}, got {actual})")
    return io.BytesIO(payload)


def _positives(frame: pd.DataFrame, classes: Sequence[str]) -> dict[str, int]:
    return {name: int(frame[name].sum()) for name in classes}


def _report(table: pd.DataFrame, statements: pd.DataFrame, cfg: DataConfig) -> dict:
    classes = cfg.superclasses
    by_split = {name: table.loc[table["split"].eq(name)] for name in cfg.folds}
    mapping, _ = get_diagnostic_mappings(statements)
    codes = table["scp_codes"].map(parse_scp_codes)
    thresholds = {}
    for threshold in cfg.report_likelihood_thresholds:
        positives = Counter(
            name
            for row in codes
            for name in aggregate_diagnostic_superclasses(row, mapping, threshold, classes)
        )
        thresholds[f"{threshold:g}"] = {name: positives[name] for name in classes}

    combinations = Counter(map(tuple, table["diagnostic_superclasses"]))
    ranked = sorted(combinations.items(), key=lambda pair: (-pair[1], tuple(map(classes.index, pair[0]))))
    return {
        "n_records": len(table),
        "n_patients": int(table["patient_id"].nunique()),
        "n_no_superclass": int((~table["included"]).sum()),
        "n_multilabel": int(table["is_multilabel"].sum()),
        "min_likelihood": cfg.min_likelihood,
        "positives_per_class": _positives(table, classes),
        "positives_per_split": {name: _positives(rows, classes) for name, rows in by_split.items()},
        "positives_at_thresholds": thresholds,
        "label_combinations": [{"labels": list(labels), "count": count} for labels, count in ranked[:20]],
        "records_per_split": {name: len(rows) for name, rows in by_split.items()},
    }


def build_metadata(cfg: DataConfig) -> dict:
    """Verify the raw manifest and CSVs, then publish the master table and label report."""
    manifest = cfg.raw_dir / CHECKSUMS_NAME
    verify_checksums_file(manifest, cfg.download.checksums_sha256)
    checksums = parse_checksums(manifest)
    database = _verified_csv(cfg.raw_dir, DATABASE_NAME, checksums)
    scp_statements = _verified_csv(cfg.raw_dir, STATEMENTS_NAME, checksums)

    table_input = pd.read_csv(database, index_col="ecg_id")
    statements = load_scp_statements(scp_statements)
    table = build_master_table(table_input, statements, cfg.min_likelihood, cfg.superclasses, folds=cfg.folds)
    report = _report(table, statements, cfg)
    atomic_write_csv(cfg.processed_dir / "master_metadata.csv", table, index=True)
    atomic_write_json(cfg.processed_dir / "label_report.json", report)
    LOGGER.info(
        "metadata: records=%d patients=%d no_superclass=%d multilabel=%d",
        report["n_records"], report["n_patients"], report["n_no_superclass"], report["n_multilabel"],
    )
    return report
