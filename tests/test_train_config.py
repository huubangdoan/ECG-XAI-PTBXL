from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from ecgxai.io_utils import atomic_write_bytes
from ecgxai.training.config import load_train_config, validate_seed

TRAIN_PATH = Path(__file__).resolve().parents[1] / "configs/train.yaml"


def test_train_config_preserves_source_and_resolves_output(tmp_path, monkeypatch):
    path = tmp_path / "configs/train.yaml"
    source = TRAIN_PATH.read_bytes()
    atomic_write_bytes(path, source)
    monkeypatch.chdir(path.parent)
    cfg = load_train_config("train.yaml")
    model = yaml.safe_load(source)["model"]
    assert cfg.source_path == path
    assert cfg.source_text == source.decode("utf-8")
    assert cfg.model_name == model.pop("name")
    assert cfg.model_params == model
    assert cfg.output_dir == tmp_path / "artifacts/runs"
    assert (cfg.seed, cfg.batch_size, cfg.epochs, cfg.num_workers) == (42, 64, 50, 0)
    assert (cfg.learning_rate, cfg.weight_decay) == (0.001, 0.0001)
    assert (cfg.loss, cfg.device, cfg.signal_variant) == ("BCEWithLogitsLoss", "auto", "raw")
    assert model["blocks_per_stage"] == [2, 2, 2, 2]
    assert (cfg.lr_scheduler.name, cfg.lr_scheduler.factor, cfg.lr_scheduler.patience) == (
        "reduce_on_plateau", 0.5, 3)
    assert (cfg.monitor, cfg.early_stopping_patience) == ("val_macro_auroc", 10)
    with pytest.raises(FrozenInstanceError):
        cfg.epochs = 1


@pytest.mark.parametrize(("section", "key", "value"), [
    ("training", "seed", True), ("training", "loss", "MSELoss"),
    ("training", "monitor", "val_loss"), ("training", "signal_variant", []),
    ("training", "device", "gpu"), ("model", "in_channels", 1), ("model", "num_classes", 5.0),
    ("training", "batch_size", 0), ("training", "epochs", True), ("training", "learning_rate", 0),
    ("training", "weight_decay", -1), ("training", "num_workers", -1), ("training", "output_dir", ""),
    ("training", "early_stopping_patience", -1), ("model", "name", None),
    ("model", "blocks_per_stage", [1, 1, 1]), ("model", "blocks_per_stage", [1, 0, 1, 1]),
    ("model", "blocks_per_stage", [1, 1, True, 1]), ("training", "lr_scheduler", None),
    ("model", "base_filters", 0), ("model", "stride", -1), ("model", "kernel_size", 0),
    ("model", "dropout", 1.5),
])
def test_train_config_names_invalid_key(tmp_path, section, key, value):
    node = yaml.safe_load(TRAIN_PATH.read_text(encoding="utf-8"))
    node[section][key] = value
    path = tmp_path / "train.yaml"
    atomic_write_bytes(path, yaml.safe_dump(node).encode())
    with pytest.raises(ValueError, match=rf"{section}\.{key}"):
        load_train_config(path)


@pytest.mark.parametrize(("key", "value"), [
    ("name", "other"), ("factor", 1), ("factor", -0.5), ("factor", False), ("patience", -1),
])
def test_scheduler_names_invalid_key(tmp_path, key, value):
    """Invalid plateau settings identify their nested YAML key."""
    node = yaml.safe_load(TRAIN_PATH.read_text(encoding="utf-8"))
    node["training"]["lr_scheduler"][key] = value
    path = tmp_path / "train.yaml"
    atomic_write_bytes(path, yaml.safe_dump(node).encode())
    with pytest.raises(ValueError, match=rf"training\.lr_scheduler\.{key}"):
        load_train_config(path)


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_seed_bounds(seed):
    assert validate_seed(seed, "training.seed") == seed


@pytest.mark.parametrize("seed", [-1, 2**32, False, 1.5, "0", None])
def test_invalid_seed_names_caller_key(seed):
    with pytest.raises(ValueError, match="example_key"):
        validate_seed(seed, "example_key")
