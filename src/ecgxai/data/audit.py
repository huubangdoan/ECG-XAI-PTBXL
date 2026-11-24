"""Audit every waveform from the master metadata table in stable ECG ID order."""

import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from ecgxai.config import DataConfig
from ecgxai.data.qc import QC_COLUMNS, qc_flags
from ecgxai.data.signals import read_record
from ecgxai.io_utils import atomic_write_csv

DEFAULT_WORKERS = 8
AUDIT_NAME = "qc_report.csv"
MASTER_NAME = "master_metadata.csv"
LOGGER = logging.getLogger(__name__)


def read_audit_report(path: Path) -> pd.DataFrame:
    """Preserve empty flag strings and parse the two non-text QC fields."""
    return pd.read_csv(
        path, keep_default_na=False, na_values={"max_abs_mv": [""], "any_qc_flag": [""]},
        dtype={"max_abs_mv": "float64", "any_qc_flag": "boolean"},
    )


def _audit_row(record: tuple[int, str], cfg: DataConfig) -> dict:
    """Collect flags or the failure message for one waveform."""
    ecg_id, path = record
    try:
        signal = read_record(cfg.raw_dir, path, cfg)
        return {"ecg_id": ecg_id, "status": "ok", "reason": "", **qc_flags(signal, cfg)}
    except Exception as exc:  # noqa: BLE001 - one failed record must still get an audit row.
        return {"ecg_id": ecg_id, "status": "excluded", "reason": str(exc) or type(exc).__name__}


def audit_signals(cfg: DataConfig, *, workers: int = DEFAULT_WORKERS) -> dict[str, int]:
    """Audit all ECGs, including those without labels, and publish a single report."""
    if type(workers) is not int or workers < 1:
        raise ValueError("audit.workers: expected a positive integer")
    master = pd.read_csv(cfg.processed_dir / MASTER_NAME).sort_values("ecg_id")
    records = master[["ecg_id", "filename_lr"]].itertuples(index=False, name=None)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(partial(_audit_row, cfg=cfg), records))
    report = pd.DataFrame(rows, columns=("ecg_id", "status", "reason", *QC_COLUMNS))
    excluded = int(report["status"].eq("excluded").sum())
    atomic_write_csv(cfg.processed_dir / AUDIT_NAME, report)
    LOGGER.info("audit: total=%d ok=%d excluded=%d", len(report), len(report) - excluded, excluded)
    return {"n_records": len(report), "n_excluded": excluded}
