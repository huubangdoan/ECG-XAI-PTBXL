"""Acquire the pinned PTB-XL manifest and verified source files."""

import logging
import os
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from typing import BinaryIO, Literal, TypedDict
from urllib import request
from urllib.parse import quote

from ecgxai.config import DataConfig, DownloadConfig
from ecgxai.io_utils import CHUNK_SIZE, sha256_file

LOGGER = logging.getLogger(__name__)
CHECKSUMS_NAME = "SHA256SUMS.txt"
METADATA_FILES = ("ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt",
                  "RECORDS", "example_physionet.py")
Opener = Callable[..., BinaryIO]
Outcome = Literal["downloaded", "skipped_ok", "failed"]


class DownloadSummary(TypedDict):
    """Selected file counts and relative paths of failed transfers."""

    n_total: int
    n_downloaded: int
    n_skipped_ok: int
    n_failed: int
    failed: list[str]


def verify_checksums_file(path: str | Path, expected_sha: str) -> None:
    """Raise ValueError when the manifest digest differs from its trusted pin."""
    actual = sha256_file(path)
    if actual != expected_sha.lower():
        raise ValueError(f"{Path(path).name}: SHA256 mismatch (expected {expected_sha}, got {actual})")


def parse_checksums(path: str | Path) -> dict[str, str]:
    """Parse the manifest into safe POSIX relative paths and SHA256 digests."""
    checksums = {}
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            match = re.fullmatch(r"([0-9a-fA-F]{64})[ \t]+\*?(.+)", line.rstrip("\r\n"))
            if match is None:
                raise ValueError(f"{Path(path).name}: invalid checksum line {number}")
            digest, name = match.groups()
            if "\\" in name or ":" in name or any(part in {"", ".", ".."} for part in name.split("/")):
                raise ValueError(f"{Path(path).name}: unsafe relative path {name!r} on line {number}")
            if name.casefold() in seen:
                raise ValueError(f"{Path(path).name}: repeated path {name!r} on line {number}")
            seen.add(name.casefold())
            checksums[name] = digest.lower()
    return checksums


def select_files(checksums: dict[str, str], sampling_rate: int) -> dict[str, str]:
    """Select metadata and waveform files for the requested sampling rate."""
    prefix = f"records{sampling_rate}/"
    return {name: sha for name, sha in checksums.items() if name in METADATA_FILES or name.startswith(prefix)}


def _matches(path: Path, digest: str) -> bool:
    try:
        return sha256_file(path) == digest
    except FileNotFoundError:
        return False


def _resolved_path(path: Path) -> Path:
    # Win32 resolution can switch to extended-length syntax while a parent is being created.
    resolved = str(path.resolve())
    if resolved.upper().startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + resolved[8:])
    if re.match(r"^\\\\\?\\[A-Za-z]:", resolved):
        return Path(resolved[4:])
    return Path(resolved)


def _copy_verified(source: BinaryIO, destination: Path, digest: str) -> None:
    # Each transfer owns its partial, so a concurrent retry cannot publish someone else's bytes.
    partial = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".part", delete=False,
        ) as temporary:
            partial = Path(temporary.name)
            shutil.copyfileobj(source, temporary, length=CHUNK_SIZE)
            temporary.flush()
            os.fsync(temporary.fileno())
        if not _matches(partial, digest):
            raise ValueError(f"{destination.name}: SHA256 mismatch")
        os.replace(partial, destination)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def _acquire_file(
    root: Path, name: str, digest: str, settings: DownloadConfig, opener: Opener, source_dir: Path | None,
) -> Outcome:
    path = root / name
    try:
        if path.is_symlink() or not _resolved_path(path).is_relative_to(root):
            return "failed"
        if _matches(path, digest):
            return "skipped_ok"
        path.parent.mkdir(parents=True, exist_ok=True)
        urls = () if source_dir is not None else settings.base_urls * settings.attempts
        if source_dir is not None:
            with (source_dir / name).open("rb") as stream:
                _copy_verified(stream, path, digest)
            return "downloaded"
        for base in urls:
            try:
                target = request.Request(
                    base + quote(name, safe="/"), headers={"Accept-Encoding": "identity"})
                with opener(target, timeout=60) as stream:
                    _copy_verified(stream, path, digest)
                return "downloaded"
            except (OSError, ValueError, HTTPException):
                continue
    except (OSError, ValueError):
        pass

    try:
        # Another process may have finished publishing while this transfer retried.
        if _matches(path, digest):
            return "skipped_ok"
        path.unlink(missing_ok=True)
    except OSError:
        pass  # The caller still receives a failed path when the target cannot be removed.
    return "failed"


def _summary(results: list[tuple[str, Outcome]]) -> DownloadSummary:
    counts = Counter(outcome for _, outcome in results)
    failures = [name for name, outcome in results if outcome == "failed"]
    LOGGER.info(
        "download: total=%d downloaded=%d skipped_ok=%d failed=%d%s",
        len(results), counts["downloaded"], counts["skipped_ok"], len(failures),
        f" ({', '.join(failures[:5])})" if failures else "",
    )
    return {
        "n_total": len(results), "n_downloaded": counts["downloaded"], "n_skipped_ok": counts["skipped_ok"],
        "n_failed": len(failures), "failed": failures,
    }


def download_dataset(
    cfg: DataConfig, *, opener: Opener | None = None, source_dir: str | Path | None = None,
) -> DownloadSummary:
    """Acquire selected files by hash. A local source disables network access."""
    local = Path(source_dir).resolve(strict=True) if source_dir is not None else None
    if local is not None and not local.is_dir():
        raise ValueError(f"source_dir: expected a directory, got {local}")
    root = _resolved_path(cfg.raw_dir)
    settings = cfg.download
    open_url = request.urlopen if opener is None else opener
    manifest_status = _acquire_file(
        root, CHECKSUMS_NAME, settings.checksums_sha256, settings, open_url, local)
    if manifest_status == "failed":
        return _summary([(CHECKSUMS_NAME, manifest_status)])

    checksums_path = root / CHECKSUMS_NAME
    verify_checksums_file(checksums_path, settings.checksums_sha256)
    files = select_files(parse_checksums(checksums_path), cfg.sampling_rate)
    missing = set(METADATA_FILES) - files.keys()
    if missing:
        raise ValueError(f"{CHECKSUMS_NAME}: missing entries for {', '.join(sorted(missing))}")
    if len(files) == len(METADATA_FILES):
        raise ValueError(f"{CHECKSUMS_NAME}: no records{cfg.sampling_rate}/ entries")

    def fetch(item: tuple[str, str]) -> tuple[str, Outcome]:
        name, digest = item
        return name, _acquire_file(root, name, digest, settings, open_url, local)

    with ThreadPoolExecutor(max_workers=settings.workers) as pool:
        return _summary(list(pool.map(fetch, files.items())))
