import numpy as np
import pytest
import wfdb

from ecgxai.config import load_config
from ecgxai.data.signals import SignalContractError, read_record


@pytest.mark.parametrize(("number", "reason"), [(18, "fs"), (19, "NaN/inf"), (99, "unreadable")])
def test_signal_rejection(pipeline_config_path, signal_source, number, reason):
    cfg = load_config(pipeline_config_path)
    with pytest.raises(SignalContractError, match=reason) as rejected:
        read_record(signal_source, f"records100/00000/{number:05d}_lr", cfg)
    assert reason in rejected.value.reason


@pytest.mark.parametrize("path", ["../00010_lr", "records500/00000/00010_hr", r"records100\00000\00010_lr"])
def test_bad_record_path(pipeline_config_path, signal_source, path):
    with pytest.raises(SignalContractError, match="filename_lr"):
        read_record(signal_source, path, load_config(pipeline_config_path))


@pytest.mark.parametrize(("field", "value"), [
    ("sig_len", 999), ("n_sig", 11), ("sig_name", ["V1"] * 12), ("units", ["uV"] * 12)
])
def test_header_fields(pipeline_config_path, signal_source, monkeypatch, field, value):
    path = "records100/00000/00010_lr"
    header = wfdb.rdheader(str(signal_source / path))
    setattr(header, field, value)
    monkeypatch.setattr(wfdb, "rdheader", lambda _: header)
    with pytest.raises(SignalContractError, match=field):
        read_record(signal_source, path, load_config(pipeline_config_path))


def test_wfdb_physical_gain_and_lead_order(pipeline_config_path, signal_source):
    path = "records100/00000/00022_lr"
    cfg = load_config(pipeline_config_path)
    actual = read_record(signal_source, path, cfg)
    expected = wfdb.rdrecord(str(signal_source / path), physical=True).p_signal.T.astype(np.float32)
    assert actual.shape == (12, 1000)
    assert actual.dtype == np.float32
    assert actual.tobytes() == expected.tobytes()
