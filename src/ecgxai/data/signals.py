"""Read the official low-resolution PTB-XL waveform in physical units."""

import re
from pathlib import Path

import numpy as np
import wfdb

from ecgxai.config import DataConfig


class SignalContractError(ValueError):
    """A waveform failed the path, header or physical signal contract."""

    def __init__(self, reason: str) -> None:
        """Keep the rejection reason available for the audit report."""
        super().__init__(reason)
        self.reason = reason


def _record_path(raw_dir: Path, rel_path: str) -> Path:
    """Resolve a PTB-XL records100 path without permitting filesystem escapes."""
    if not isinstance(rel_path, str) or not re.fullmatch(r"records100/[0-9]{5}/[0-9]{5}_lr", rel_path):
        raise SignalContractError(f"header_contract: invalid filename_lr {rel_path!r}")
    root = raw_dir.resolve()
    path = root / rel_path
    if not path.resolve().is_relative_to(root) or not path.with_suffix(".hea").resolve().is_relative_to(root):
        raise SignalContractError(f"header_contract: filename_lr resolves outside raw_dir: {rel_path}")
    return path


def _check_header(header: wfdb.Record, path: Path, raw_dir: Path, cfg: DataConfig) -> None:
    """Check header fields before opening the waveform files."""
    checks = {
        "fs": (header.fs, cfg.sampling_rate),
        "sig_len": (header.sig_len, cfg.n_samples),
        "n_sig": (header.n_sig, len(cfg.leads)),
        "sig_name": (tuple(name.upper() for name in (header.sig_name or ())), cfg.leads),
        "units": (header.units, ["mV"] * len(cfg.leads)),
    }
    for field, (actual, expected) in checks.items():
        if actual != expected:
            raise SignalContractError(f"header_contract: {field} expected {expected}, got {actual}")
    root = raw_dir.resolve()
    for filename in set(header.file_name or ()):
        if not (path.parent / filename).resolve().is_relative_to(root):
            raise SignalContractError(f"header_contract: WFDB data file resolves outside raw_dir: {filename}")


def read_record(raw_dir: str | Path, rel_path: str, cfg: DataConfig) -> np.ndarray:
    """Decode one waveform as float32 mV with shape (leads, samples)."""
    raw_dir = Path(raw_dir)
    try:
        path = _record_path(raw_dir, rel_path)
        header = wfdb.rdheader(str(path))
        _check_header(header, path, raw_dir, cfg)
        physical = wfdb.rdrecord(str(path), physical=True).p_signal
        if physical is None or physical.shape != (cfg.n_samples, len(cfg.leads)):
            shape = None if physical is None else physical.shape
            raise SignalContractError(f"header_contract: unexpected physical signal shape {shape}")
        with np.errstate(over="ignore", invalid="ignore"):
            signal = physical.T.astype(np.float32)
    except SignalContractError:
        raise
    except Exception as exc:
        raise SignalContractError(f"unreadable: {rel_path}: {exc or type(exc).__name__}") from exc
    if not np.isfinite(signal).all():
        raise SignalContractError(f"non_finite: NaN/inf in physical signal: {rel_path}")
    return signal
