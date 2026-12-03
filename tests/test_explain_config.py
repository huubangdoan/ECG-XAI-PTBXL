"""Stage 07 and 08 configuration loading and key-naming errors."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from ecgxai.explainability.config import DEFAULT_EXPLAIN_CONFIG, load_explain_config

EXPLAIN_PATH = Path(__file__).resolve().parents[1] / "configs/explain.yaml"


def _write(tmp_path: Path, node: dict) -> Path:
    path = tmp_path / "explain.yaml"
    path.write_text(yaml.safe_dump(node), encoding="utf-8")
    return path


def test_default_explain_config():
    cfg = load_explain_config(EXPLAIN_PATH)
    assert DEFAULT_EXPLAIN_CONFIG == EXPLAIN_PATH
    assert cfg.source_path == EXPLAIN_PATH
    assert (cfg.method, cfg.baseline, cfg.n_steps, cfg.target_split) == (
        "IntegratedGradients", "zeros", 50, "val")
    assert (cfg.seed, cfg.internal_batch_size, cfg.max_ecgs) == (42, 64, None)
    assert (cfg.n_figures_per_class, cfg.color_percentile) == (5, 99.0)
    occlusion = cfg.occlusion
    assert (occlusion.window_size, occlusion.step_size, occlusion.n_verification_samples) == (50, 25, 100)
    with pytest.raises(FrozenInstanceError):
        cfg.n_steps = 1


def test_nullable_and_gaussian_settings(tmp_path):
    node = yaml.safe_load(EXPLAIN_PATH.read_text(encoding="utf-8"))
    node["xai"].update(baseline="gaussian", internal_batch_size=None, max_ecgs=3, target_split="test",
                       color_percentile=100, n_figures_per_class=0)
    cfg = load_explain_config(_write(tmp_path, node))
    assert (cfg.baseline, cfg.internal_batch_size, cfg.max_ecgs, cfg.target_split) == (
        "gaussian", None, 3, "test")
    assert (cfg.color_percentile, cfg.n_figures_per_class) == (100.0, 0)


@pytest.mark.parametrize(("key", "value"), [
    ("method", "Saliency"), ("baseline", "uniform"), ("n_steps", 0), ("n_steps", True),
    ("internal_batch_size", 0), ("internal_batch_size", 2.0), ("target_split", "train"),
    ("max_ecgs", 0), ("max_ecgs", "all"), ("n_figures_per_class", -1), ("n_figures_per_class", 1.5),
    ("color_percentile", 0), ("color_percentile", 100.5), ("color_percentile", "99"), ("seed", -1),
    ("seed", 1.5), ("seed", None), ("occlusion", None),
])
def test_invalid_key_is_named(tmp_path, key, value):
    node = yaml.safe_load(EXPLAIN_PATH.read_text(encoding="utf-8"))
    node["xai"][key] = value
    with pytest.raises(ValueError, match=rf"xai\.{key}"):
        load_explain_config(_write(tmp_path, node))


@pytest.mark.parametrize(("key", "value"), [
    ("window_size", 0), ("step_size", True), ("step_size", -25), ("n_verification_samples", 0),
    ("n_verification_samples", None),
])
def test_invalid_occlusion_key_is_named(tmp_path, key, value):
    node = yaml.safe_load(EXPLAIN_PATH.read_text(encoding="utf-8"))
    node["xai"]["occlusion"][key] = value
    with pytest.raises(ValueError, match=rf"xai\.occlusion\.{key}"):
        load_explain_config(_write(tmp_path, node))


def test_missing_root_and_invalid_yaml(tmp_path):
    with pytest.raises(ValueError, match="xai"):
        load_explain_config(_write(tmp_path, {"other": {}}))
    path = tmp_path / "broken.yaml"
    path.write_text("xai: [", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.yaml: invalid YAML"):
        load_explain_config(path)
