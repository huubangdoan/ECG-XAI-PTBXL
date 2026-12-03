import json
import logging
import subprocess
import sys

import numpy as np
import pandas as pd
import wfdb
import yaml

from ecgxai.data.prepare import main


def test_pipeline_outputs_and_signal_audit(prepared_data):
    cfg = prepared_data
    root = cfg.processed_dir
    checks = json.loads((root / "verify_report.json").read_text(encoding="utf-8"))["checks"]
    assert checks and all(check["passed"] for check in checks)
    audit = pd.read_csv(root / "qc_report.csv", keep_default_na=False).set_index("ecg_id")
    assert audit.index.tolist() == list(range(10, 23))
    assert audit.loc[11, "status"] == "ok"  # No superclass, but still audited.
    assert audit.loc[18, "status"] == audit.loc[19, "status"] == "excluded"
    assert "fs" in audit.loc[18, "reason"]
    assert "NaN/inf" in audit.loc[19, "reason"]
    train = pd.read_csv(root / "train_meta.csv").set_index("ecg_id")
    assert train.index.tolist() == [12, 13, 16, 17, 20, 21, 22]
    raw = np.load(root / "train_X_raw.npy", mmap_mode="r")
    for ecg_id, flag, lead in [(20, "flat_leads", "I"), (21, "plateau_leads", "II"),
                               (22, "high_var_leads", "III")]:
        assert audit.loc[ecg_id, flag] == lead
        assert train.loc[ecg_id, flag] == lead
        path = cfg.raw_dir / f"records100/00000/{ecg_id:05d}_lr"
        original = wfdb.rdrecord(str(path), physical=True).p_signal.T.astype(np.float32)
        assert raw[train.loc[ecg_id, "row_index"]].tobytes() == original.tobytes()
    card = (root / "DATASET_CARD.md").read_text(encoding="utf-8")
    assert "CC BY 4.0" in card and "PTBXLDataset" in card and "no_superclass" in card
    assert card.isascii()
    headings = ["## One ECG sample", "## Excluded records", "## Splits and positive labels",
                "## Variants and normalization", "## How to load", "## Limitations"]
    positions = [card.find(heading) for heading in headings]
    assert -1 not in positions and positions == sorted(positions)


def test_cache_history_and_force(prepared_data, pipeline_config_path, caplog):
    root = prepared_data.processed_dir
    args = ["--config", str(pipeline_config_path), "--steps", "arrays"]
    before = (root / "manifest.json").read_bytes()
    with caplog.at_level(logging.INFO):
        assert main(args) == 0
    assert "up to date" in caplog.text
    assert (root / "manifest.json").read_bytes() == before
    config = yaml.safe_load(pipeline_config_path.read_text(encoding="utf-8"))
    config["normalization"]["std_floor"] *= 2
    pipeline_config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(args) == 1
    assert "--force" in caplog.text
    assert (root / "manifest.json").read_bytes() == before
    assert main([*args, "--force"]) == 0
    assert (root / "manifest.json").read_bytes() != before
    assert main(["--config", str(pipeline_config_path), "--steps", "verify"]) == 0


def test_verify_rejects_tampering(prepared_data, pipeline_config_path):
    root = prepared_data.processed_dir
    with (root / "test_X_raw.npy").open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))
    assert main(["--config", str(pipeline_config_path), "--steps", "verify"]) == 1
    checks = json.loads((root / "verify_report.json").read_text(encoding="utf-8"))["checks"]
    assert any(not check["passed"] and "sha256" in check["name"] for check in checks)
    assert main(["--config", str(pipeline_config_path), "--steps", "arrays,verify"]) == 0


def test_raw_csv_changed_refuses_cache_and_fails_verify(prepared_data, pipeline_config_path, caplog):
    with (prepared_data.raw_dir / "ptbxl_database.csv").open("ab") as stream:
        stream.write(b"\n")
    args = ["--config", str(pipeline_config_path)]
    assert main([*args, "--steps", "arrays"]) == 1
    assert "raw_csv_sha256 changed" in caplog.text
    assert main([*args, "--steps", "verify"]) == 1
    report = json.loads((prepared_data.processed_dir / "verify_report.json").read_text(encoding="utf-8"))
    raw_check = next(check for check in report["checks"] if check["name"] == "raw_csv_sha256")
    assert not raw_check["passed"]
    assert "SHA256SUMS.txt" in raw_check["detail"]


def test_audit_config_and_upstream_change_rebuild_empty_split(
    prepared_data, pipeline_config_path, monkeypatch,
):
    from ecgxai.data import audit
    from ecgxai.data.signals import SignalContractError

    observed_workers = []
    executor = audit.ThreadPoolExecutor
    read = audit.read_record

    def pool(max_workers):
        observed_workers.append(max_workers)
        return executor(max_workers=max_workers)

    def unreadable(raw_dir, path, cfg):
        if path.endswith("00010_lr"):
            raise SignalContractError("unreadable: fixture rejects the only validation ECG")
        return read(raw_dir, path, cfg)

    monkeypatch.setattr(audit, "ThreadPoolExecutor", pool)
    monkeypatch.setattr(audit, "read_record", unreadable)
    config = yaml.safe_load(pipeline_config_path.read_text(encoding="utf-8"))
    config["audit"]["workers"] = 2
    pipeline_config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    args = ["--config", str(pipeline_config_path)]
    assert main([*args, "--steps", "audit"]) == 0
    assert observed_workers == [2]
    config["audit"]["workers"] = 8  # Match the original manifest so this tests upstream invalidation.
    pipeline_config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main([*args, "--steps", "arrays,verify"]) == 0
    assert np.load(prepared_data.processed_dir / "val_X_raw.npy").shape == (0, 12, 1000)


def test_held_out_values_do_not_affect_stats(prepared_data, pipeline_config_path, monkeypatch):
    from ecgxai.data import arrays

    cfg = prepared_data
    root = cfg.processed_dir
    names = ["norm_stats_raw.json", "norm_stats_filt.json"]
    before = [(root / name).read_bytes() for name in names]
    read = arrays.read_record

    def shifted(raw_dir, path, cfg):
        signal = read(raw_dir, path, cfg)
        return signal * 2 + 8 if path.endswith(("00010_lr", "00014_lr", "00015_lr")) else signal

    monkeypatch.setattr(arrays, "read_record", shifted)
    assert main(["--config", str(pipeline_config_path), "--steps", "arrays", "--force"]) == 0
    assert [(root / name).read_bytes() for name in names] == before


def test_default_cli_stops_on_failed_step(pipeline_config_path, signal_source):
    checksum = signal_source / "SHA256SUMS.txt"
    checksum.write_bytes(b"corrupt")
    result = subprocess.run(
        [sys.executable, "-m", "ecgxai.data.prepare", "--config", str(pipeline_config_path),
         "--source-dir", str(signal_source)],
        check=False, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode != 0
    assert "failed=1" in result.stderr
    assert "metadata:" not in result.stderr
