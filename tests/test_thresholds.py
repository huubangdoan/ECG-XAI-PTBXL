"""Validation threshold selection and the thresholds.json contract."""

import json

import numpy as np
import pytest
from sklearn.metrics import f1_score

from ecgxai.config import SUPERCLASSES
from ecgxai.evaluation.thresholds import DEFAULT_GRID, read_thresholds, select_thresholds, write_thresholds


def _arrays(truth: list[int], prob: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Place one class's labels in NORM and give the other classes a clean, separable signal."""
    n = len(truth)
    y_true = np.zeros((n, len(SUPERCLASSES)), dtype=int)
    y_prob = np.full((n, len(SUPERCLASSES)), 0.01)
    y_true[:, 0], y_prob[:, 0] = truth, prob
    return y_true, y_prob


def test_default_grid():
    assert DEFAULT_GRID == tuple(np.round(np.arange(1, 20) * 0.05, 2))
    assert DEFAULT_GRID[0] == 0.05 and DEFAULT_GRID[-1] == 0.95 and len(DEFAULT_GRID) == 19


def test_unique_maximum():
    y_true, y_prob = _arrays([1, 1, 0, 0], [.9, .4, .35, .1])
    thresholds = select_thresholds(y_true, y_prob)
    assert list(thresholds) == list(SUPERCLASSES)
    assert thresholds["NORM"] == 0.4


def test_several_maxima_prefer_half():
    y_true, y_prob = _arrays([1, 0], [.8, .2])
    assert select_thresholds(y_true, y_prob)["NORM"] == 0.5


def test_equal_distance_prefers_lower_threshold():
    y_true, y_prob = _arrays([1, 0], [.8, .2])
    assert select_thresholds(y_true, y_prob, grid=[0.45, 0.55])["NORM"] == 0.45
    assert select_thresholds(y_true, y_prob, grid=[0.55, 0.45])["NORM"] == 0.45


def test_no_positives_and_empty_input():
    y_true, y_prob = _arrays([0, 0, 0], [.9, .6, .1])
    assert select_thresholds(y_true, y_prob) == dict.fromkeys(SUPERCLASSES, 0.5)
    with pytest.raises(ValueError, match="at least one record"):
        select_thresholds(np.zeros((0, 5)), np.zeros((0, 5)))
    with pytest.raises(ValueError, match="grid"):
        select_thresholds(*_arrays([1, 0], [.8, .2]), grid=[])


def test_selected_f1_matches_sklearn():
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 2, size=(60, len(SUPERCLASSES)))
    y_prob = np.clip(y_true * 0.3 + rng.random((60, len(SUPERCLASSES))) * 0.7, 0, 1)
    thresholds = select_thresholds(y_true, y_prob)
    for index, cls in enumerate(SUPERCLASSES):
        scores = [f1_score(y_true[:, index], y_prob[:, index] >= t, zero_division=0) for t in DEFAULT_GRID]
        chosen = f1_score(y_true[:, index], y_prob[:, index] >= thresholds[cls], zero_division=0)
        assert chosen == pytest.approx(max(scores))


SHA_A, SHA_B = "a" * 64, "0123456789abcdef" * 4


def test_thresholds_file_round_trip(tmp_path):
    path = tmp_path / "thresholds.json"
    values = dict(zip(SUPERCLASSES, (0.4, 0.5, 0.55, 0.3, 0.65), strict=True))
    write_thresholds(path, values, DEFAULT_GRID, checkpoint_sha256=SHA_A)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document == {"source_split": "val", "grid": list(DEFAULT_GRID), "checkpoint_sha256": SHA_A,
                        "thresholds": values}
    assert list(document) == ["source_split", "grid", "checkpoint_sha256", "thresholds"]
    assert list(document["thresholds"]) == list(SUPERCLASSES)
    assert read_thresholds(path, checkpoint_sha256=SHA_A) == values
    del document["thresholds"]["HYP"]
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing classes \['HYP'\]"):
        read_thresholds(path, checkpoint_sha256=SHA_A)
    document["thresholds"]["HYP"] = 0.5
    document["source_split"] = "test"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="source_split"):
        read_thresholds(path, checkpoint_sha256=SHA_A)
    with pytest.raises(ValueError, match="missing classes"):
        write_thresholds(path, {"NORM": 0.5}, DEFAULT_GRID, checkpoint_sha256=SHA_A)


def test_thresholds_belong_to_one_checkpoint(tmp_path):
    """A file selected for checkpoint A is rejected for checkpoint B and for a pre-provenance layout."""
    path = tmp_path / "thresholds.json"
    values = dict.fromkeys(SUPERCLASSES, 0.5)
    write_thresholds(path, values, DEFAULT_GRID, checkpoint_sha256=SHA_A)
    with pytest.raises(ValueError, match=r"thresholds\.json checkpoint_sha256.*rerun stage 06 \(evaluate\)"):
        read_thresholds(path, checkpoint_sha256=SHA_B)
    document = json.loads(path.read_text(encoding="utf-8"))
    for broken in ({key: document[key] for key in ("source_split", "grid", "thresholds")},
                   {**document, "extra": 1}):
        path.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(ValueError, match=r"checkpoint_sha256.*rerun stage 06"):
            read_thresholds(path, checkpoint_sha256=SHA_A)
    for bad in ("A" * 64, "a" * 63, "g" * 64, None, 64):
        with pytest.raises(ValueError, match="checkpoint_sha256"):
            write_thresholds(path, values, DEFAULT_GRID, checkpoint_sha256=bad)
