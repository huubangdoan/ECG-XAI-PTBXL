"""Hashing and atomic publication helpers for dataset files and reports."""

import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from ecgxai.config import DataConfig

CHUNK_SIZE = 1024 * 1024
REPLACE_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.4)


def sha256_file(path: str | Path) -> str:
    """Return the SHA256 of a file's exact bytes, reading in bounded chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace(temporary: Path, path: Path) -> None:
    """Replace path, retrying only PermissionError (e.g. a Windows reader holding the file)."""
    for delay in REPLACE_RETRY_DELAYS:
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(temporary, path)


def atomic_write_bytes(path: str | Path, content: bytes) -> None:
    """Write, sync and atomically replace a file using a same-directory temporary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    stream = temporary.open("xb")
    try:
        with stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        _replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: str | Path, value: Any) -> None:
    """Atomically publish UTF-8 JSON with stable layout and no non-finite values."""
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_write_bytes(path, (text + "\n").encode("utf-8"))


def atomic_write_csv(path: str | Path, frame: pd.DataFrame, *, index: bool = False) -> None:
    """Atomically publish a UTF-8 DataFrame CSV with LF line endings."""
    atomic_write_bytes(path, frame.to_csv(index=index, lineterminator="\n").encode("utf-8"))


def canonical_json_hash(value: Any) -> str:
    """Return the SHA256 of compact, key-sorted, UTF-8 JSON."""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON artifact."""
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def data_config_hash(cfg: DataConfig, audit_workers: int) -> str:
    """Hash validated pipeline settings, including resolved paths and audit settings."""
    settings = asdict(cfg)
    settings["raw_dir"] = cfg.raw_dir.as_posix()
    settings["processed_dir"] = cfg.processed_dir.as_posix()
    settings["audit"] = {"workers": audit_workers}
    return canonical_json_hash(settings)
