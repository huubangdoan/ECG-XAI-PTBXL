import io
import subprocess
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from ecgxai.config import load_config
from ecgxai.data.download import download_dataset, parse_checksums, select_files, verify_checksums_file
from ecgxai.io_utils import sha256_file

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
TARGET = "records100/00000/00010_lr.dat"


def test_manifest_pin_mismatch(ptbxl_source):
    with pytest.raises(ValueError, match="SHA256SUMS.txt"):
        verify_checksums_file(ptbxl_source / "SHA256SUMS.txt", "0" * 64)


def test_manifest_failure_stops_before_dataset_transfers(config_path):
    cfg = load_config(config_path)
    calls = []

    def opener(request, *, timeout):
        calls.append(urlsplit(request.full_url).path)
        return io.BytesIO(b"wrong manifest")

    summary = download_dataset(cfg, opener=opener)
    assert summary["n_failed"] == 1
    assert summary["failed"] == ["SHA256SUMS.txt"]
    assert calls == ["/SHA256SUMS.txt"] * (cfg.download.attempts * len(cfg.download.base_urls))
    assert not list(cfg.raw_dir.iterdir())


@pytest.mark.parametrize("name", ["../other", "records100/../other", r"records100\other", "C:/other"])
def test_manifest_rejects_unsafe_paths(tmp_path, name):
    path = tmp_path / "SHA256SUMS.txt"
    path.write_text(f"{'a' * 64} {name}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="path"):
        parse_checksums(path)


def test_select_only_100_hz_and_metadata(ptbxl_source):
    checksums = parse_checksums(ptbxl_source / "SHA256SUMS.txt")
    files = select_files(checksums, 100)
    assert len(files) == 21
    assert not any(name.startswith("records500/") for name in files)
    assert all(checksums[name] == files[name] for name in files)
    assert {name for name in files if "/" not in name} == {
        "ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt", "RECORDS", "example_physionet.py",
    }


@pytest.mark.parametrize("bad_attempts", [0, 1, 6])
def test_download_verifies_retries_and_cleans_up(config_path, ptbxl_source, bad_attempts):
    cfg = load_config(config_path)
    calls = Counter()
    target_hosts = []

    def opener(request, *, timeout):
        url = urlsplit(request.full_url)
        name = url.path.lstrip("/")
        calls[name] += 1
        if name == TARGET:
            target_hosts.append(url.hostname)
            if calls[name] <= bad_attempts:
                return io.BytesIO(b"corrupt")
        return (ptbxl_source / name).open("rb")

    if bad_attempts:
        damaged = cfg.raw_dir / TARGET
        damaged.parent.mkdir(parents=True)
        damaged.write_bytes(b"previous corrupt target")

    summary = download_dataset(cfg, opener=opener)
    assert summary["n_total"] == 21
    assert summary["n_skipped_ok"] == 0
    assert not list(cfg.raw_dir.rglob("*.part"))
    if bad_attempts == 6:
        assert calls[TARGET] == 6
        assert summary["n_downloaded"] == 20
        assert summary["n_failed"] == 1
        assert summary["failed"] == [TARGET]
        assert not (cfg.raw_dir / TARGET).exists()
    else:
        assert calls[TARGET] == bad_attempts + 1
        assert summary["n_downloaded"] == 21
        assert summary["n_failed"] == 0
        assert sha256_file(cfg.raw_dir / TARGET) == sha256_file(ptbxl_source / TARGET)
        before = calls.copy()
        assert download_dataset(cfg, opener=opener)["n_skipped_ok"] == 21
        assert calls == before
    assert target_hosts[0] == "primary.example"
    if bad_attempts:
        assert target_hosts[1] == "fallback.example"


@pytest.mark.parametrize("corrupt", [False, True])
def test_source_dir_copy_and_exit_code(config_path, ptbxl_source, tmp_path, corrupt):
    if corrupt:
        (ptbxl_source / TARGET).write_bytes(b"corrupt")
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "00_download_data.py"), "--config", str(config_path),
         "--source-dir", str(ptbxl_source)],
        check=False, cwd=tmp_path, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == int(corrupt), result.stderr
    target = load_config(config_path).raw_dir / TARGET
    if corrupt:
        assert TARGET in result.stderr
        assert not target.exists()
    else:
        assert target.read_bytes() == (ptbxl_source / TARGET).read_bytes()
