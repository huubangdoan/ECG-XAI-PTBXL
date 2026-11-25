"""Atomic publication retries a replace that Windows briefly refuses."""

import os

import pytest

from ecgxai import io_utils
from ecgxai.io_utils import REPLACE_RETRY_DELAYS, atomic_write_bytes


@pytest.fixture
def sleeps(monkeypatch):
    """Record retry delays instead of waiting."""
    delays = []
    monkeypatch.setattr(io_utils.time, "sleep", delays.append)
    return delays


def test_replace_retries_permission_error(tmp_path, monkeypatch, sleeps):
    """Two refused replaces are retried with backoff and the third publishes the file."""
    real_replace = os.replace
    calls = []

    def flaky(source, target):
        calls.append((source, target))
        if len(calls) <= 2:
            raise PermissionError("file in use")
        real_replace(source, target)

    monkeypatch.setattr(io_utils.os, "replace", flaky)
    path = tmp_path / "out.bin"
    atomic_write_bytes(path, b"payload")
    assert path.read_bytes() == b"payload"
    assert len(calls) == 3 and sleeps == [0.05, 0.1]
    assert not list(tmp_path.glob("*.tmp-*"))


def test_replace_gives_up_after_five_attempts(tmp_path, monkeypatch, sleeps):
    """A persistent PermissionError is re-raised and the temporary is removed."""
    calls = []

    def refused(source, target):
        calls.append(source)
        raise PermissionError(f"attempt {len(calls)}")

    monkeypatch.setattr(io_utils.os, "replace", refused)
    path = tmp_path / "out.bin"
    with pytest.raises(PermissionError, match="^attempt 5$"):
        atomic_write_bytes(path, b"payload")
    assert len(calls) == 5 and sleeps == list(REPLACE_RETRY_DELAYS) == [0.05, 0.1, 0.2, 0.4]
    assert not path.exists() and not list(tmp_path.glob("*.tmp-*"))


def test_other_os_errors_are_not_retried(tmp_path, monkeypatch, sleeps):
    """Only PermissionError is retried; other failures surface at once and clean up."""
    calls = []

    def broken(source, target):
        calls.append(source)
        raise OSError("disk gone")

    monkeypatch.setattr(io_utils.os, "replace", broken)
    with pytest.raises(OSError, match="^disk gone$"):
        atomic_write_bytes(tmp_path / "out.bin", b"payload")
    assert len(calls) == 1 and sleeps == []
    assert not list(tmp_path.glob("*.tmp-*"))
