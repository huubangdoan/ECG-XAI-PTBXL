"""Configuration shared by stage 05 training and its data loaders."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import yaml

from ecgxai.config import LEADS, SUPERCLASSES, _mapping, _number, _positive, _positive_int, _read, _text
from ecgxai.data.normalize import VARIANTS


@dataclass(frozen=True)
class SchedulerConfig:
    """Validated settings for reducing the learning rate on a validation plateau."""

    name: str
    factor: float
    patience: int


@dataclass(frozen=True)
class TrainConfig:
    """Validated stage 05 settings and the YAML source used to reproduce a run."""

    source_path: Path
    source_text: str
    seed: int
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    loss: str
    device: str
    num_workers: int
    signal_variant: str
    output_dir: Path
    monitor: str
    early_stopping_patience: int
    lr_scheduler: SchedulerConfig
    model_name: str
    model_params: dict


def validate_seed(value: object, key: str) -> int:
    """Accept integers in NumPy's seed range and identify invalid settings by key."""
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f"{key}: expected an integer from 0 to {2**32 - 1}")
    return value


def resolve_device(device: str) -> str:
    """Resolve the configured device at training start and reject unavailable CUDA."""
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("training.device: CUDA was requested but is unavailable")
    return device


def load_train_config(path: str | Path) -> TrainConfig:
    """Load a training config and resolve its output directory from the repository root."""
    source_path = Path(path).resolve()
    source_text = source_path.read_bytes().decode("utf-8")
    try:
        node = yaml.safe_load(source_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{source_path.name}: invalid YAML: {exc}") from exc
    if not _mapping(node):
        raise ValueError(f"{source_path.name}: expected a configuration mapping")

    training = _read(node, "training", check=_mapping, expected="a mapping")
    model = _read(node, "model", check=_mapping, expected="a mapping")
    read = partial(_read, training, prefix="training.")
    model_name = _read(model, "name", prefix="model.", check=_text, expected="a non-empty name")
    for key, size in (("in_channels", len(LEADS)), ("num_classes", len(SUPERCLASSES))):
        if type(model.get(key)) is not int or model[key] != size:
            raise ValueError(f"model.{key}: expected {size}")
    for key in ("base_filters", "kernel_size", "stride"):
        _read(model, key, prefix="model.", check=_positive_int, expected="a positive integer")
    _read(model, "dropout", prefix="model.", check=lambda x: _number(x) and 0 <= x <= 1,
          expected="a probability from 0 to 1")
    _read(model, "blocks_per_stage", prefix="model.",
          check=lambda xs: isinstance(xs, list) and len(xs) == 4 and all(_positive_int(x) for x in xs),
          expected="four positive integers")
    scheduler = read("lr_scheduler", check=_mapping, expected="a mapping")
    read_scheduler = partial(_read, scheduler, prefix="training.lr_scheduler.")
    output_dir = read("output_dir", check=_text, expected="a non-empty path")
    return TrainConfig(
        source_path=source_path,
        source_text=source_text,
        seed=validate_seed(training.get("seed"), "training.seed"),
        batch_size=read("batch_size", check=_positive_int, expected="a positive integer"),
        epochs=read("epochs", check=_positive_int, expected="a positive integer"),
        learning_rate=read("learning_rate", check=_positive, expected="a positive number"),
        weight_decay=read("weight_decay", check=lambda x: _number(x) and x >= 0,
                          expected="a nonnegative number"),
        loss=read("loss", check=lambda x: x == "BCEWithLogitsLoss", expected="BCEWithLogitsLoss"),
        device=read("device", check=lambda x: x in ("auto", "cuda", "cpu"), expected="auto, cuda or cpu"),
        num_workers=read("num_workers", check=lambda x: type(x) is int and x >= 0,
                         expected="a nonnegative integer"),
        signal_variant=read("signal_variant", check=lambda x: x in VARIANTS, expected=f"one of {VARIANTS}"),
        output_dir=(source_path.parent.parent / output_dir).resolve(),
        monitor=read("monitor", check=lambda x: x == "val_macro_auroc", expected="val_macro_auroc"),
        early_stopping_patience=read("early_stopping_patience", check=_positive_int,
                                     expected="a positive integer"),
        lr_scheduler=SchedulerConfig(
            name=read_scheduler("name", check=lambda x: x == "reduce_on_plateau",
                                expected="reduce_on_plateau"),
            factor=read_scheduler("factor", check=lambda x: _number(x) and 0 < x < 1,
                                  expected="a factor strictly between 0 and 1"),
            patience=read_scheduler("patience", check=lambda x: type(x) is int and x >= 0,
                                    expected="a nonnegative integer"),
        ),
        model_name=model_name,
        model_params={key: value for key, value in model.items() if key != "name"},
    )
