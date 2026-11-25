"""Configuration schema for stage 07 attributions and stage 08 occlusion checks."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import yaml

from ecgxai.config import _mapping, _number, _positive_int, _read
from ecgxai.training.config import validate_seed

DEFAULT_EXPLAIN_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "explain.yaml"
METHODS = ("IntegratedGradients",)
BASELINES = ("zeros", "gaussian")
TARGET_SPLITS = ("val", "test")


@dataclass(frozen=True)
class OcclusionConfig:
    """Window settings and sample count for the stage 08 occlusion check."""

    window_size: int
    step_size: int
    n_verification_samples: int


@dataclass(frozen=True)
class ExplainConfig:
    """Validated stage 07 and 08 settings and the YAML file they came from."""

    source_path: Path
    method: str
    baseline: str
    n_steps: int
    internal_batch_size: int | None
    target_split: str
    max_ecgs: int | None
    n_figures_per_class: int
    color_percentile: float
    seed: int
    occlusion: OcclusionConfig


def _optional_positive_int(value: object) -> bool:
    return value is None or _positive_int(value)


def load_explain_config(path: str | Path) -> ExplainConfig:
    """Load the root ``xai`` mapping, naming the invalid key in each configuration error.

    ``occlusion.window_size <= n_samples`` depends on the data configuration and is checked by stage 08.
    """
    source_path = Path(path).resolve()
    try:
        node = yaml.safe_load(source_path.read_bytes().decode("utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{source_path.name}: invalid YAML: {exc}") from exc
    if not _mapping(node):
        raise ValueError(f"{source_path.name}: expected a configuration mapping")

    xai = _read(node, "xai", check=_mapping, expected="a mapping")
    read = partial(_read, xai, prefix="xai.")
    occlusion = read("occlusion", check=_mapping, expected="a mapping")
    read_occlusion = partial(_read, occlusion, prefix="xai.occlusion.", check=_positive_int,
                             expected="a positive integer")
    return ExplainConfig(
        source_path=source_path,
        method=read("method", check=lambda x: x in METHODS, expected=" or ".join(METHODS)),
        baseline=read("baseline", check=lambda x: x in BASELINES, expected=f"one of {BASELINES}"),
        n_steps=read("n_steps", check=_positive_int, expected="a positive integer"),
        internal_batch_size=read("internal_batch_size", check=_optional_positive_int,
                                 expected="a positive integer or null"),
        target_split=read("target_split", check=lambda x: x in TARGET_SPLITS,
                          expected=f"one of {TARGET_SPLITS}"),
        max_ecgs=read("max_ecgs", check=_optional_positive_int, expected="a positive integer or null"),
        n_figures_per_class=read("n_figures_per_class", check=lambda x: type(x) is int and x >= 0,
                                 expected="a nonnegative integer"),
        color_percentile=float(read("color_percentile", check=lambda x: _number(x) and 0 < x <= 100,
                                    expected="a percentile in (0, 100]")),
        seed=validate_seed(xai.get("seed"), "xai.seed"),
        occlusion=OcclusionConfig(
            window_size=read_occlusion("window_size"),
            step_size=read_occlusion("step_size"),
            n_verification_samples=read_occlusion("n_verification_samples"),
        ),
    )


def resolve_explain_config(explain_cfg: str | Path | ExplainConfig) -> ExplainConfig:
    """Accept a loaded explanation configuration or the path of its YAML file."""
    return explain_cfg if isinstance(explain_cfg, ExplainConfig) else load_explain_config(explain_cfg)
