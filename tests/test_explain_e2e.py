"""Stages 05 to 08 end to end on the pipeline-built synthetic splits."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ecgxai.config import LEADS, SUPERCLASSES, load_config
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.data.normalize import invert_stats
from ecgxai.evaluation.evaluate import evaluate_run
from ecgxai.evaluation.predict import load_checkpoint
from ecgxai.evaluation.thresholds import read_thresholds
from ecgxai.explainability.cli import main
from ecgxai.explainability.explain import IDENTITY_KEYS, INDEX_COLUMNS, attribution_sidecar
from ecgxai.explainability.integrated_gradients import compute_attributions
from ecgxai.explainability.occlusion import REPORT_COLUMNS, SUMMARY_KEYS
from ecgxai.io_utils import atomic_write_bytes, read_json, sha256_file
from ecgxai.training.trainer import train
from ecgxai.visualization.heatmap import plot_ecg_attribution

ROOT = Path(__file__).resolve().parents[1]
FIGURES_PER_CLASS = 2  # with 3 ECGs, every class draws at least one ECG other than the first


def _run(script: str, *args: str) -> None:
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def _signals(processed_dir: Path, split: str, variant: str) -> dict[int, np.ndarray]:
    """Map each ecg_id to its z-scored signal, read at its own row of ``<split>_meta.csv``."""
    meta = pd.read_csv(processed_dir / f"{split}_meta.csv", usecols=["ecg_id"])
    dataset = PTBXLDataset(processed_dir, split, variant=variant)
    return {int(ecg_id): dataset[row][0].numpy() for row, ecg_id in enumerate(meta.ecg_id)}


def _spy_figures(monkeypatch) -> list[dict]:
    """Record each heatmap's plot arguments and the PNG path stage 07 publishes it to."""
    calls = []

    def plot(signal_mv, attribution=None, **kwargs):
        calls.append({"signal": np.array(signal_mv), "attribution": np.array(attribution), **kwargs})
        return plot_ecg_attribution(signal_mv, attribution, **kwargs)

    def write(path, content):
        if Path(path).suffix == ".png":
            assert calls and "path" not in calls[-1], "a PNG was written without its own plot call"
            calls[-1]["path"] = Path(path)
        atomic_write_bytes(path, content)

    monkeypatch.setattr("ecgxai.explainability.explain.plot_ecg_attribution", plot)
    monkeypatch.setattr("ecgxai.explainability.explain.atomic_write_bytes", write)
    return calls


def test_train_evaluate_explain_verify(training_data, small_config, tmp_path, monkeypatch):
    run = train(small_config, training_data, run_name="xai", max_batches=2)
    evaluate_run(run.root, training_data)
    node = yaml.safe_load((ROOT / "configs/explain.yaml").read_text(encoding="utf-8"))
    node["xai"].update(max_ecgs=3, n_steps=4, n_figures_per_class=FIGURES_PER_CLASS)
    explain_config = tmp_path / "explain.yaml"
    explain_config.write_text(yaml.safe_dump(node), encoding="utf-8")
    common = ["--data-config", str(training_data), "--explain-config", str(explain_config),
              "--run-dir", str(run.root)]
    calls = _spy_figures(monkeypatch)
    # Stage 07 runs its script in this process so the spy sees every heatmap it draws.
    monkeypatch.setattr(sys, "argv", ["07_explain.py", *common])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(ROOT / "scripts" / "07_explain.py"), run_name="__main__")
    assert stop.value.code == 0
    _run("08_verify_explanations.py", *common)

    data = load_config(training_data)
    meta = pd.read_csv(data.processed_dir / "val_meta.csv")
    ids = sorted(meta.ecg_id)[:3]
    index = pd.read_csv(run.attribution_index("val"))
    assert tuple(index) == INDEX_COLUMNS and len(index) == 3 * len(SUPERCLASSES)
    assert index.ecg_id.tolist() == [ecg_id for ecg_id in ids for _ in SUPERCLASSES]
    assert index["class"].tolist() == list(SUPERCLASSES) * 3
    assert index.prob.between(0, 1).all() and np.isfinite(index.convergence_delta).all()
    predictions = pd.read_csv(run.predictions("val")).set_index("ecg_id")
    for row in index.itertuples(index=False):
        assert abs(row.prob - predictions.loc[row.ecg_id, f"prob_{row[1]}"]) < 1e-5
        array = np.load(run.root / row.path)
        assert array.dtype == np.float32 and array.shape == (len(LEADS), data.n_samples)
    identity = read_json(attribution_sidecar(run, "val"))
    assert tuple(identity) == IDENTITY_KEYS
    assert identity["checkpoint_sha256"] == sha256_file(run.best_checkpoint)
    assert (identity["target"], identity["baseline"], identity["n_steps"], identity["seed"]) == (
        "logit", "zeros", 4, 42)
    assert identity["ecg_ids"] == ids and identity["signal_variant"] == small_config.signal_variant

    # Every saved attribution is the IG of its own class logit on its own ECG, recomputed alone.
    model, checkpoint = load_checkpoint(run.best_checkpoint, "cpu")
    signals = _signals(data.processed_dir, "val", checkpoint["signal_variant"])
    saved = {}
    for row in index.itertuples(index=False):
        ecg_id, cls = int(row.ecg_id), row[1]
        assert run.root / row.path == run.attribution("val", ecg_id, cls)
        saved[ecg_id, cls] = np.load(run.root / row.path)
        expected, _ = compute_attributions(
            model, signals[ecg_id][None], SUPERCLASSES.index(cls), [ecg_id], baseline=identity["baseline"],
            n_steps=identity["n_steps"], internal_batch_size=None, seed=identity["seed"])
        np.testing.assert_allclose(saved[ecg_id, cls], expected[0], rtol=1e-5, atol=1e-6,
                                   err_msg=f"ecg_id {ecg_id}, class {cls}")
    keys = list(saved)
    for position, first in enumerate(keys):
        for second in keys[position + 1:]:
            gap = np.abs(saved[first] - saved[second]) > 1e-6 + 1e-5 * np.abs(saved[second])
            assert gap.any(), f"{first} and {second} agree within the recompute tolerance"

    # Each heatmap is drawn from its own ECG (in mV) and attribution and published under its own name.
    stats = read_json(data.processed_dir / f"norm_stats_{checkpoint['signal_variant']}.json")
    targets = {(int(ecg_id), cls) for cls in SUPERCLASSES for ecg_id in index[index["class"] == cls]
               .sort_values(["prob", "ecg_id"], ascending=[False, True]).ecg_id[:FIGURES_PER_CLASS]}
    names = {f"val_{ecg_id:05d}_{cls.lower()}.png": (ecg_id, cls) for ecg_id, cls in targets}
    assert sorted(path.name for path in (run.root / "figures").glob("val_*.png")) == sorted(names)
    assert sorted(call["path"].name for call in calls) == sorted(names)
    assert {ecg_id for ecg_id, _ in targets} - {ids[0]}
    probs = {(int(row.ecg_id), row[1]): row.prob for row in index.itertuples(index=False)}
    for call in calls:
        ecg_id, cls = names[call["path"].name]
        assert call["path"] == run.figure(call["path"].stem)
        assert call["title"] == (f"val ECG {ecg_id} | {cls} p={probs[ecg_id, cls]:.3f} | IG logit, "
                                 f"{node['xai']['baseline']} baseline, {node['xai']['n_steps']} steps")
        assert (call["leads"], call["fs"]) == (tuple(LEADS), data.sampling_rate)
        assert call["percentile"] == node["xai"]["color_percentile"]
        np.testing.assert_array_equal(call["attribution"], saved[ecg_id, cls])
        np.testing.assert_allclose(call["signal"], invert_stats(signals[ecg_id], stats), rtol=1e-6, atol=1e-6)

    thresholds = read_thresholds(run.thresholds, checkpoint_sha256=sha256_file(run.best_checkpoint))
    report = pd.read_csv(run.occlusion_report("val"))
    assert tuple(report) == REPORT_COLUMNS
    expected = sum(int((index.prob[index["class"] == cls] >= thresholds[cls]).sum()) for cls in SUPERCLASSES)
    assert len(report) == min(expected, 100)
    summary = json.loads(run.occlusion_summary("val").read_text(encoding="utf-8"))
    assert tuple(summary) == SUMMARY_KEYS and summary["n_pairs"] == len(report)
    assert summary["checkpoint_sha256"] == identity["checkpoint_sha256"] == sha256_file(run.best_checkpoint)


def test_cli_errors_exit_one(tmp_path, caplog):
    assert main(["explain", "--run-dir", str(tmp_path / "missing")]) == 1
    assert "missing" in caplog.text
    assert main(["verify", "--run-dir", str(tmp_path / "missing"), "--split", "train"]) == 1
    assert "--split" in caplog.text
    assert main([]) == 1
