"""Reusable, offline PTB-XL source and configuration fixtures."""

import hashlib
from pathlib import Path
from urllib.request import Request

import numpy as np
import pandas as pd
import pytest
import wfdb
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    """Fail before any accidental request leaves the test process."""
    def blocked(request: Request, **kwargs):
        pytest.fail(f"Offline test attempted a network request: {request.full_url}")

    monkeypatch.setattr("urllib.request.urlopen", blocked)


@pytest.fixture
def config_values():
    """Read the real configuration so the fixture tracks its input contract."""
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def write_record(source, row, config, *, signal_case=None):
    """Write a non-flat 12-lead fixture waveform at the configured rate."""
    record = source / row["filename_lr"]
    record.parent.mkdir(parents=True, exist_ok=True)
    leads = config["leads"]
    time = np.arange(config["n_samples"]) / config["sampling_rate"]
    signal = np.sin(2 * np.pi * time[:, None] + np.arange(len(leads))) / 2
    if signal_case == "nan":
        signal[42, 0] = np.nan
    elif signal_case == "flat":
        signal[:, 0] = 0.125
    elif signal_case == "plateau":
        signal[40:60, 1] = 0.75
    elif signal_case == "high_var":
        signal[:, 2] *= 24
    gain, baseline = (800.0, 100) if signal_case else (1000.0, 0)
    wfdb.wrsamp(
        record.name, fs=500 if signal_case == "fs" else config["sampling_rate"],
        units=["mV"] * len(leads), sig_name=leads, p_signal=signal, fmt=["16"] * len(leads),
        adc_gain=[gain] * len(leads), baseline=[baseline] * len(leads), write_dir=str(record.parent),
    )


def _build_source(source, config_values, signal_cases):
    """Build a small source dataset with real WFDB headers and waveform bytes."""
    source.mkdir()
    cases = [
        (10, 9, 1, {"N": 100, "INF": 0}),
        (11, 2, 2, {"ND": 100}),
        (12, 8, 3, {"INF": 30, "INF2": 10}),
        (13, 4, 3, {"ST": 29}),
        (14, 10, 4, {"H": 40, "C": 100}),
        (15, 10, 4, {"N": 100}),
        (16, 3, 5, {"N": 20}),
        (17, 1, 6, {"INF": 0}),
    ]
    cases.extend((ecg_id, 3, 5, {"N": 100}) for ecg_id in signal_cases)
    rows = []
    for ecg_id, fold, patient, codes in reversed(cases):
        row = {
            "ecg_id": ecg_id, "patient_id": patient, "age": 300 if ecg_id == 10 else 52,
            "sex": ecg_id % 2, "strat_fold": fold, "scp_codes": repr(codes),
            "filename_lr": f"records100/00000/{ecg_id:05d}_lr",
            "filename_hr": f"records500/00000/{ecg_id:05d}_hr",
            "baseline_drift": "some drift" if ecg_id == 10 else " ",
            "static_noise": "", "burst_noise": None, "electrodes_problems": "",
            "extra_beats": "1" if ecg_id == 12 else "", "pacemaker": "",
        }
        if ecg_id == 22:
            row["age"] = np.nan
        rows.append(row)
        write_record(source, row, config_values, signal_case=signal_cases.get(ecg_id))

    pd.DataFrame(rows).to_csv(source / "ptbxl_database.csv", index=False)
    statements = [
        ("N", 1, "NORM", "NORM"), ("INF", 1, "MI", "IMI"), ("INF2", 1, "MI", "AMI"),
        ("ST", 1, "STTC", "STTC"), ("C", 1, "CD", "CD"), ("H", 1, "HYP", "HYP"),
        ("ND", 0, "MI", "IMI"),
    ]
    columns = ["code", "diagnostic", "diagnostic_class", "diagnostic_subclass"]
    pd.DataFrame(statements, columns=columns).set_index("code").to_csv(source / "scp_statements.csv")
    for name in ("LICENSE.txt", "RECORDS", "example_physionet.py", "records500/00000/00010_hr.dat"):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())

    files = sorted(path for path in source.rglob("*") if path.is_file())
    manifest = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()} {path.relative_to(source).as_posix()}\n"
        for path in files
    )
    (source / "SHA256SUMS.txt").write_bytes(manifest.encode())
    return source


def _write_config(tmp_path, config_values, source):
    """Write fixture config with a SHA256 pin of its own manifest."""
    path = tmp_path / "configs" / "data.yaml"
    path.parent.mkdir()
    config_values["download"]["checksums_sha256"] = hashlib.sha256(
        (source / "SHA256SUMS.txt").read_bytes()
    ).hexdigest()
    config_values["download"]["base_urls"] = ["https://primary.example/", "https://fallback.example/"]
    path.write_text(yaml.safe_dump(config_values), encoding="utf-8")
    return path


@pytest.fixture
def ptbxl_source(tmp_path, config_values):
    return _build_source(tmp_path / "source", config_values, {})


@pytest.fixture
def config_path(tmp_path, config_values, ptbxl_source):
    return _write_config(tmp_path, config_values, ptbxl_source)


@pytest.fixture
def signal_source(tmp_path, config_values):
    cases = {18: "fs", 19: "nan", 20: "flat", 21: "plateau", 22: "high_var"}
    return _build_source(tmp_path / "source", config_values, cases)


@pytest.fixture
def pipeline_config_path(tmp_path, config_values, signal_source):
    path = _write_config(tmp_path, config_values, signal_source)
    train_config = CONFIG_PATH.with_name("train.yaml").read_text(encoding="utf-8")
    path.with_name("train.yaml").write_text(train_config, encoding="utf-8")
    return path


@pytest.fixture
def prepared_data(pipeline_config_path, signal_source):
    from ecgxai.config import load_config
    from ecgxai.data.prepare import main

    assert main(["--config", str(pipeline_config_path), "--source-dir", str(signal_source)]) == 0
    return load_config(pipeline_config_path)
