import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from ecgxai.config import load_config
from ecgxai.data.download import download_dataset
from ecgxai.data.metadata import build_metadata


def test_metadata_outputs_include_report_only_thresholds(config_path, ptbxl_source):
    cfg = load_config(config_path)
    download_dataset(cfg, source_dir=ptbxl_source)
    report = build_metadata(cfg)
    saved = json.loads((cfg.processed_dir / "label_report.json").read_text(encoding="utf-8"))
    assert saved == report
    assert saved["n_records"] == 8
    assert saved["n_patients"] == 6
    assert saved["n_no_superclass"] == 1
    assert saved["n_multilabel"] == 2
    assert saved["records_per_split"] == {"train": 5, "val": 1, "test": 2}
    assert saved["positives_per_class"] == {"NORM": 3, "MI": 3, "STTC": 1, "CD": 1, "HYP": 1}
    assert saved["positives_per_split"]["val"] == {"NORM": 1, "MI": 1, "STTC": 0, "CD": 0, "HYP": 0}
    assert saved["positives_at_thresholds"]["30"] == {"NORM": 2, "MI": 1, "STTC": 0, "CD": 1, "HYP": 1}
    assert saved["label_combinations"][0] == {"labels": ["NORM"], "count": 2}
    table = pd.read_csv(cfg.processed_dir / "master_metadata.csv", index_col="ecg_id")
    assert list(table.index) == list(range(10, 18))
    assert table.loc[10, "MI"] == 1
    assert list(cfg.processed_dir.glob("*.tmp-*")) == []


@pytest.mark.parametrize("name", ["ptbxl_database.csv", "scp_statements.csv", "SHA256SUMS.txt"])
def test_metadata_refuses_inputs_with_wrong_hash(config_path, ptbxl_source, name):
    cfg = load_config(config_path)
    download_dataset(cfg, source_dir=ptbxl_source)
    with (cfg.raw_dir / name).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        build_metadata(cfg)
    assert not cfg.processed_dir.exists()


def test_ordered_runner_uses_both_steps(config_path, ptbxl_source, tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "ecgxai.data.prepare", "--config", str(config_path),
         "--steps", "download,metadata", "--source-dir", str(ptbxl_source)],
        check=False, cwd=tmp_path, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    table = load_config(config_path).processed_dir / "master_metadata.csv"
    before = table.read_bytes()
    script = Path(__file__).resolve().parents[1] / "scripts" / "01_build_metadata.py"
    result = subprocess.run(
        [sys.executable, str(script), "--config", str(config_path)],
        check=False, cwd=tmp_path, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert table.read_bytes() == before
