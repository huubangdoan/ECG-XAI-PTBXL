"""Stage 06 and stage 09 run end to end on the pipeline-built synthetic splits."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from test_occlusion import publish_toy_run

from ecgxai.config import SUPERCLASSES, load_config
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.data.splits import split_artifact_names
from ecgxai.evaluation import evaluate as evaluate_module
from ecgxai.evaluation.cli import main
from ecgxai.evaluation.error_analysis import (
    ERROR_COLUMNS,
    REVIEW_COLUMNS,
    SUBGROUP_COLUMNS,
    analyze_run,
)
from ecgxai.evaluation.evaluate import evaluate_run, prediction_columns
from ecgxai.evaluation.predict import check_data_identity, load_checkpoint, predict, prediction_loader
from ecgxai.evaluation.thresholds import DEFAULT_GRID, read_thresholds
from ecgxai.training.trainer import train

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def trained_run(training_data, small_config):
    """Train a tiny model on the synthetic splits."""
    return train(small_config, training_data, run_name="eval", max_batches=2)


def _split_size(training_data: Path, split: str) -> int:
    return len(PTBXLDataset(load_config(training_data).processed_dir, split))


def test_evaluate_and_analyze_end_to_end(training_data, trained_run):
    """Every documented artifact is written with its columns and one row per ECG."""
    # A short run can leave last.pt byte-equal to best.pt; make them differ so the stored hash names best.pt.
    last = torch.load(trained_run.last_checkpoint, map_location="cpu", weights_only=True)
    torch.save({**last, "marker": "last differs from best"}, trained_run.last_checkpoint)
    assert trained_run.last_checkpoint.read_bytes() != trained_run.best_checkpoint.read_bytes()
    result = evaluate_run(trained_run.root, training_data)
    checkpoint_sha256 = hashlib.sha256(trained_run.best_checkpoint.read_bytes()).hexdigest()
    thresholds = read_thresholds(trained_run.thresholds, checkpoint_sha256=checkpoint_sha256)
    assert result["thresholds"] == thresholds
    document = json.loads(trained_run.thresholds.read_text(encoding="utf-8"))
    assert document["source_split"] == "val" and document["grid"] == list(DEFAULT_GRID)
    assert document["checkpoint_sha256"] == checkpoint_sha256
    for split in ("val", "test"):
        predictions = pd.read_csv(trained_run.predictions(split))
        assert list(predictions) == prediction_columns()
        assert len(predictions) == _split_size(training_data, split)
        assert predictions["ecg_id"].is_monotonic_increasing and predictions["ecg_id"].is_unique
        for cls in SUPERCLASSES:
            expected = (predictions[f"prob_{cls}"] >= thresholds[cls]).astype(int)
            assert predictions[f"pred_{cls}"].tolist() == expected.tolist()
        metrics = json.loads(trained_run.metrics(split).read_text(encoding="utf-8"))
        assert metrics["n_records"] == len(predictions)
        assert metrics["thresholds"] == thresholds
        for cls in SUPERCLASSES:
            assert metrics[f"support_{cls}"] == int(predictions[f"true_{cls}"].sum())
            for prefix in ("auroc", "auprc", "f1", "precision", "recall"):
                assert f"{prefix}_{cls}" in metrics
        assert {"macro_auroc", "macro_auprc", "macro_f1", "hamming_loss"} <= set(metrics)

    summary = analyze_run(trained_run.root, training_data, split="test", top_k=3)
    predictions = pd.read_csv(trained_run.predictions("test"))
    errors = pd.read_csv(trained_run.error_analysis("test", "errors"))
    subgroups = pd.read_csv(trained_run.error_analysis("test", "subgroups"))
    review = pd.read_csv(trained_run.error_analysis("test", "review_cases"))
    assert tuple(errors) == ERROR_COLUMNS
    assert tuple(subgroups) == SUBGROUP_COLUMNS
    assert tuple(review) == REVIEW_COLUMNS
    mismatches = sum(int((predictions[f"pred_{c}"] != predictions[f"true_{c}"]).sum()) for c in SUPERCLASSES)
    assert len(errors) == mismatches
    assert json.loads(trained_run.error_analysis("test", "summary").read_text(encoding="utf-8")) == summary
    assert summary["n_ecgs"] == len(predictions) == _split_size(training_data, "test")
    for subgroup in ("sex", "age_band", "any_qc_flag"):
        for cls in SUPERCLASSES:
            part = subgroups[(subgroups["class"] == cls) & (subgroups["subgroup"] == subgroup)]
            assert part["n"].sum() == len(predictions)
    assert review.groupby(["class", "case_type"]).size().max() <= 3
    groups = summary["by_any_qc_flag"]
    assert sum(group["n_ecgs"] for group in groups.values()) == len(predictions)
    assert sum(group["error_count"] for group in groups.values()) == mismatches

    script = subprocess.run(
        [sys.executable, str(SCRIPTS / "06_evaluate.py"), "--data-config", str(training_data),
         "--run-dir", str(trained_run.root), "--splits", "test"],
        capture_output=True, text=True, check=False)
    assert script.returncode == 0, script.stderr
    script = subprocess.run(
        [sys.executable, str(SCRIPTS / "09_error_analysis.py"), "--data-config", str(training_data),
         "--run-dir", str(trained_run.root), "--split", "test", "--top-k", "2"],
        capture_output=True, text=True, check=False)
    assert script.returncode == 0, script.stderr
    assert pd.read_csv(trained_run.error_analysis("test", "review_cases")).groupby(
        ["class", "case_type"]).size().max() <= 2

    # Thresholds fitted for this checkpoint do not apply once best.pt holds other bytes.
    trained_run.best_checkpoint.write_bytes(trained_run.best_checkpoint.read_bytes() + b"other")
    with pytest.raises(ValueError, match=r"thresholds\.json checkpoint_sha256.*stage 06"):
        analyze_run(trained_run.root, training_data, split="test")


def test_prediction_rows_match_their_ecg_ids(training_data, trained_run):
    """Each published row holds its own record's labels and an independent forward pass."""
    evaluate_run(trained_run.root, training_data)
    data = load_config(training_data)
    model, checkpoint = load_checkpoint(trained_run.best_checkpoint, "cpu")
    prob_columns = [f"prob_{cls}" for cls in SUPERCLASSES]
    true_columns = [f"true_{cls}" for cls in SUPERCLASSES]
    for split in ("val", "test"):
        predictions = pd.read_csv(trained_run.predictions(split))
        assert not predictions.duplicated(prob_columns).any(), predictions[prob_columns]
        meta = pd.read_csv(data.processed_dir / f"{split}_meta.csv")
        dataset = PTBXLDataset(data.processed_dir, split, variant=checkpoint["signal_variant"])
        row_of = {ecg_id: row for row, ecg_id in enumerate(meta["ecg_id"])}
        rows = [row_of[ecg_id] for ecg_id in predictions["ecg_id"]]
        with torch.no_grad():
            expected = torch.cat([model(dataset[row][0][None]).sigmoid() for row in rows]).numpy()
        np.testing.assert_allclose(predictions[prob_columns].to_numpy(), expected, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(predictions[true_columns].to_numpy(),
                                      meta.loc[rows, list(SUPERCLASSES)].to_numpy())


def test_prediction_frame_keeps_rows_together():
    """Sorting by ecg_id moves each row's labels, probabilities and predictions with its ID."""
    ids = np.array([30, 10, 20])
    y_true = np.array([[1, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 1, 0]])
    y_prob = np.array([[0.9, 0.1, 0.2, 0.3, 0.8], [0.2, 0.7, 0.1, 0.4, 0.3], [0.4, 0.3, 0.6, 0.5, 0.1]])
    thresholds = dict.fromkeys(SUPERCLASSES, 0.5)
    frame = evaluate_module._prediction_frame(ids, y_true, y_prob, thresholds)
    assert frame["ecg_id"].tolist() == [10, 20, 30]
    assert frame["prob_NORM"].iloc[-1] == 0.9
    order = [1, 2, 0]
    np.testing.assert_array_equal(frame[[f"true_{cls}" for cls in SUPERCLASSES]].to_numpy(), y_true[order])
    np.testing.assert_array_equal(frame[[f"prob_{cls}" for cls in SUPERCLASSES]].to_numpy(), y_prob[order])
    np.testing.assert_array_equal(frame[[f"pred_{cls}" for cls in SUPERCLASSES]].to_numpy(),
                                  (y_prob[order] >= 0.5).astype(int))


def test_metrics_apply_each_class_threshold_with_greater_or_equal():
    """Oracle: hand counts. Class 0 at threshold 0.30 predicts [1, 1, 1, 0] for truth [1, 1, 0, 0]: TP 2,
    FP 1, FN 0, so F1 0.8 (a 0.5 cutoff or a strict > gives 2/3). Other classes are all-negative at 0.5."""
    first = SUPERCLASSES[0]
    y_true = np.zeros((4, len(SUPERCLASSES)), dtype=np.float64)
    y_prob = np.full((4, len(SUPERCLASSES)), 0.1, dtype=np.float64)
    y_true[:, 0] = [1, 1, 0, 0]
    y_prob[:, 0] = [0.30, 0.70, 0.30, 0.10]
    thresholds = {cls: 0.30 if cls == first else 0.5 for cls in SUPERCLASSES}
    metrics = evaluate_module._metrics(y_true, y_prob, thresholds)
    assert metrics[f"f1_{first}"] == pytest.approx(0.8, abs=1e-12)
    assert metrics["macro_f1"] == pytest.approx(0.8 / len(SUPERCLASSES), abs=1e-12)
    if f"precision_{first}" in metrics:
        assert metrics[f"precision_{first}"] == pytest.approx(2 / 3, abs=1e-12)
    if f"recall_{first}" in metrics:
        assert metrics[f"recall_{first}"] == pytest.approx(1.0, abs=1e-12)
    for cls in SUPERCLASSES[1:]:
        assert metrics[f"auroc_{cls}"] is None
        assert metrics[f"f1_{cls}"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["thresholds"] == thresholds and metrics["n_records"] == 4


def _hand_f1(truth: np.ndarray, prob: np.ndarray, threshold: float) -> float:
    """F1 = 2 TP / (2 TP + FP + FN) with predictions prob >= threshold, and 0 when nothing is positive."""
    predicted = prob >= threshold
    positive = truth == 1
    tp, fp, fn = int((predicted & positive).sum()), int((predicted & ~positive).sum()), int(
        (~predicted & positive).sum())
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def test_split_metrics_recompute_from_their_own_predictions(training_data, trained_run):
    """Oracle: numpy F1 from each split's predictions CSV and thresholds.json; val and test must differ."""
    evaluate_run(trained_run.root, training_data)
    thresholds = json.loads(trained_run.thresholds.read_text(encoding="utf-8"))["thresholds"]
    hand = {}
    for split in ("val", "test"):
        predictions = pd.read_csv(trained_run.predictions(split))
        metrics = json.loads(trained_run.metrics(split).read_text(encoding="utf-8"))
        hand[split] = {}
        for cls in SUPERCLASSES:
            hand[split][cls] = _hand_f1(predictions[f"true_{cls}"].to_numpy(),
                                        predictions[f"prob_{cls}"].to_numpy(), thresholds[cls])
            assert metrics[f"f1_{cls}"] == pytest.approx(hand[split][cls], abs=1e-9), (split, cls)
    assert any(abs(hand["val"][cls] - hand["test"][cls]) > 1e-9 for cls in SUPERCLASSES), hand


def _normalized(processed_dir: Path, split: str, variant: str) -> dict[int, np.ndarray]:
    """Map each ecg_id to its stored mV row z-scored with norm_stats_<variant>.json, computed in numpy."""
    stats = json.loads((processed_dir / f"norm_stats_{variant}.json").read_text(encoding="utf-8"))
    mean = np.asarray(stats["mean"], dtype=np.float64)[:, None]
    std = np.asarray(stats["std"], dtype=np.float64)[:, None]
    signals = np.load(processed_dir / split_artifact_names(split)[variant])
    meta = pd.read_csv(processed_dir / split_artifact_names(split)["meta"], usecols=["ecg_id"])
    return {int(ecg_id): ((signals[row] - mean) / std).astype(np.float32)
            for row, ecg_id in enumerate(meta["ecg_id"])}


def test_filt_checkpoint_predicts_from_filt_signals(training_data, tmp_path):
    """Oracle: sigmoid(model(x)), x = the filt mV row z-scored by norm_stats_filt.json; raw input differs."""
    run = publish_toy_run(training_data, tmp_path, variant="filt")
    evaluate_run(run.root, training_data)
    processed = load_config(training_data).processed_dir
    model, checkpoint = load_checkpoint(run.best_checkpoint, "cpu")
    assert checkpoint["signal_variant"] == "filt"
    prob_columns = [f"prob_{cls}" for cls in SUPERCLASSES]
    gaps = []
    for split in ("val", "test"):
        predictions = pd.read_csv(run.predictions(split))
        filt, raw = _normalized(processed, split, "filt"), _normalized(processed, split, "raw")
        ids = predictions["ecg_id"].tolist()
        with torch.inference_mode():
            expected = model(torch.from_numpy(np.stack([filt[i] for i in ids]))).sigmoid().double().numpy()
            wrong = model(torch.from_numpy(np.stack([raw[i] for i in ids]))).sigmoid().double().numpy()
        np.testing.assert_allclose(predictions[prob_columns].to_numpy(), expected, rtol=0, atol=1e-6)
        gaps.append(np.abs(wrong - expected).max())
    assert max(gaps) > 1e-6, gaps


def test_thresholds_are_fitted_on_val_only(training_data, trained_run, monkeypatch):
    """Requesting only test still fits thresholds on the val predictions."""
    data = load_config(training_data)
    model, checkpoint = load_checkpoint(trained_run.best_checkpoint, "cpu")
    _, val_true, val_prob = predict(model, prediction_loader(data.processed_dir, "val", checkpoint, 4), "cpu")
    _, _, test_prob = predict(model, prediction_loader(data.processed_dir, "test", checkpoint, 4), "cpu")
    calls = []
    original = evaluate_module.select_thresholds

    def spy(y_true, y_prob, grid=None):
        calls.append((np.array(y_true), np.array(y_prob)))
        return original(y_true, y_prob, grid)

    monkeypatch.setattr(evaluate_module, "select_thresholds", spy)
    evaluate_run(trained_run.root, training_data, splits=("test",))
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], val_true)
    np.testing.assert_allclose(calls[0][1], val_prob)
    assert calls[0][1].shape != test_prob.shape or not np.allclose(calls[0][1], test_prob)
    assert trained_run.thresholds.exists() and trained_run.predictions("test").exists()
    assert not trained_run.predictions("val").exists() and not trained_run.metrics("val").exists()


def test_identity_checks(training_data, trained_run, tmp_path):
    """A different processed manifest or a checkpoint for other classes or leads is rejected."""
    data = load_config(training_data)
    other = data.processed_dir.with_name(data.processed_dir.name + "_other")
    shutil.copytree(data.processed_dir, other)
    manifest = json.loads((other / "manifest.json").read_text(encoding="utf-8"))
    manifest["config_hash"] = "0" * 64
    (other / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    values = yaml.safe_load(training_data.read_text(encoding="utf-8"))
    values["processed_dir"] = other.relative_to(training_data.parent.parent).as_posix()
    other_config = training_data.with_name("other.yaml")
    other_config.write_text(yaml.safe_dump(values), encoding="utf-8")
    _, checkpoint = load_checkpoint(trained_run.best_checkpoint, "cpu")
    with pytest.raises(ValueError, match="data_config_hash"):
        check_data_identity(checkpoint, load_config(other_config))
    with pytest.raises(ValueError, match="data_config_hash"):
        evaluate_run(trained_run.root, other_config)
    assert not trained_run.thresholds.exists()

    saved = torch.load(trained_run.best_checkpoint, map_location="cpu", weights_only=True)
    for key, value in (("classes", SUPERCLASSES[::-1]), ("leads", ("I",))):
        path = tmp_path / f"bad_{key}.pt"
        torch.save({**saved, key: value}, path)
        with pytest.raises(ValueError, match=f"checkpoint {key}"):
            load_checkpoint(path, "cpu")


def test_cli_errors_exit_one(tmp_path, caplog):
    """Missing runs and malformed arguments are logged and return status one."""
    assert main(["evaluate", "--run-dir", str(tmp_path / "missing")]) == 1
    assert "missing" in caplog.text
    assert main(["errors", "--run-dir", str(tmp_path / "missing"), "--top-k", "many"]) == 1
    assert "--top-k" in caplog.text
    assert main([]) == 1
