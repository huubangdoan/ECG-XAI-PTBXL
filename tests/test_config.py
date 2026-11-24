from pathlib import Path

import pytest
import yaml

from ecgxai.config import load_config


def test_resolves_paths_from_config_location(config_path, monkeypatch):
    monkeypatch.chdir(config_path.parent)
    cfg = load_config(config_path)
    assert cfg.raw_dir == config_path.parent.parent / "data/raw/ptb-xl-1.0.3"
    assert cfg.processed_dir == config_path.parent.parent / "data/processed/ptbxl_100hz_v1"
    assert cfg.dataset_version == "1.0.3"
    assert cfg.report_likelihood_thresholds == (30,)


@pytest.mark.parametrize(("keys", "value"), [
    (("folds", "val"), [8]),
    (("leads",), ["I", "II"]),
    (("superclasses",), ["NORM", "MI", "STTC", "CD", "UNKNOWN"]),
    (("min_likelihood",), 30),
    (("download", "checksums_sha256"), "bad"),
    (("download", "workers"), True),
    (("filter", "high_hz"), 55),
    (("normalization", "fit_split"), "val"),
])
def test_validation_names_bad_key(tmp_path, config_values, keys, value):
    node = config_values
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    path = Path(tmp_path / "data.yaml")
    path.write_text(yaml.safe_dump(config_values), encoding="utf-8")
    with pytest.raises(ValueError, match=keys[0]):
        load_config(path)
