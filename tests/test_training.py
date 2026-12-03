"""Offline stage 05 integration tests using real prepared waveform arrays."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from ecgxai.artifacts import RunPaths
from ecgxai.config import LEADS, SUPERCLASSES, load_config
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.evaluation.metrics import compute_multilabel_metrics
from ecgxai.evaluation.predict import load_checkpoint
from ecgxai.io_utils import read_json
from ecgxai.models import build_model
from ecgxai.training.cli import main
from ecgxai.training.config import resolve_device
from ecgxai.training.trainer import train

TRAIN_PATH = Path(__file__).resolve().parents[1] / "configs/train.yaml"
CHECKPOINT_KEYS = {
    "model_state", "optimizer_state", "epoch", "monitor", "monitor_value", "model_name",
    "model_params", "classes", "leads", "signal_variant", "data_config_hash",
}


def test_run_artifacts_reproducibility_and_collision(training_data, small_config):
    """Read the published artifacts, replay the monitor and protect a completed run."""
    cfg = small_config
    run = train(cfg, training_data, run_name="first", max_batches=2)
    history = pd.read_csv(run.history)
    assert list(history) == ["epoch", "train_loss", "val_loss", "val_macro_auroc", "val_macro_auprc",
                             "lr", "seconds"]
    assert history.epoch.tolist() == [1, 2]
    assert np.isfinite(history).all().all()
    # A constant prediction row ties every record and gives exactly 0.5; per-record waveforms must not.
    assert np.isfinite(history.val_macro_auroc).all() and (history.val_macro_auroc != 0.5).all()
    assert (history[["train_loss", "val_loss", "seconds"]] > 0).all().all()
    data = load_config(training_data)
    config_hash = read_json(data.processed_dir / "manifest.json")["config_hash"]
    saved = yaml.safe_load(run.resolved_config.read_bytes())
    assert saved["source_path"] == str(cfg.source_path)
    assert saved["source_text"] == cfg.source_text
    assert saved["data_config_path"] == str(training_data)
    assert saved["data_config_hash"] == config_hash
    effective = saved["effective"]
    assert effective["model"] == {"name": cfg.model_name, **cfg.model_params}
    assert effective["training"]["seed"] == cfg.seed
    assert effective["training"]["epochs"] == 2
    assert effective["training"]["device"] == "cpu"
    assert effective["max_batches"] == 2
    best = torch.load(run.best_checkpoint, map_location="cpu", weights_only=True)
    last = torch.load(run.last_checkpoint, map_location="cpu", weights_only=True)
    assert set(best) == set(last) == CHECKPOINT_KEYS
    assert last["epoch"] == 2 and best["epoch"] == history.val_macro_auroc.idxmax() + 1
    assert best["monitor_value"] == pytest.approx(history.val_macro_auroc.max())
    assert best["monitor"] == cfg.monitor and best["model_name"] == cfg.model_name
    assert best["model_params"] == cfg.model_params and best["signal_variant"] == cfg.signal_variant
    assert tuple(best["classes"]) == SUPERCLASSES and tuple(best["leads"]) == LEADS
    assert best["data_config_hash"] == config_hash
    assert last["optimizer_state"]["state"]
    assert all(int(state["step"]) == 4 for state in last["optimizer_state"]["state"].values())
    for path in (run.best_checkpoint, run.last_checkpoint):
        assert load_checkpoint(path, "cpu")[1]["epoch"] == torch.load(path, weights_only=True)["epoch"]
    assert not list(run.best_checkpoint.parent.glob("*.tmp-*"))
    model = build_model(last["model_name"], last["model_params"]).eval()
    model.load_state_dict(last["model_state"])
    val = PTBXLDataset(data.processed_dir, "val", cfg.signal_variant)
    with torch.no_grad():
        outputs, targets = [], []
        for x, y in torch.utils.data.DataLoader(val, batch_size=cfg.batch_size):
            outputs.append(model(x))
            targets.append(y)
        logits, labels = torch.cat(outputs), torch.cat(targets)
        metrics = compute_multilabel_metrics(labels.numpy(), logits.sigmoid().numpy(), list(SUPERCLASSES))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        assert history.val_loss.iloc[-1] == pytest.approx(loss.item())
    assert history.val_macro_auroc.iloc[-1] == pytest.approx(metrics["macro_auroc"])
    assert history.val_macro_auprc.iloc[-1] == pytest.approx(metrics["macro_auprc"])

    cli_config = training_data.with_name("cli_train.yaml")
    cli_config.write_text(yaml.safe_dump(effective), encoding="utf-8")
    script = TRAIN_PATH.parent.parent / "scripts/05_train.py"
    result = subprocess.run([sys.executable, str(script), "--train-config", str(cli_config),
                             "--data-config", str(training_data), "--run-name", "second",
                             "--max-batches", "2"], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    replay = RunPaths(cfg.output_dir / "second")
    assert pd.read_csv(replay.history).train_loss.iloc[0] == history.train_loss.iloc[0]
    before = {path: path.read_bytes() for path in run.root.rglob("*") if path.is_file()}
    with pytest.raises(FileExistsError):
        train(cfg, training_data, run_name="first", max_batches=2)
    assert before == {path: path.read_bytes() for path in run.root.rglob("*") if path.is_file()}


def test_signal_variant_selects_the_training_signals(training_data, small_config):
    """Oracle: two runs with the same seed differ only in signal_variant, so their learned tensors must
    differ, and the filt checkpoint records signal_variant filt."""
    # One epoch each, so best-epoch selection on val cannot make the weights differ by itself.
    raw = train(replace(small_config, signal_variant="raw", epochs=1), training_data, run_name="raw",
                max_batches=2)
    filt = train(replace(small_config, signal_variant="filt", epochs=1), training_data, run_name="filt",
                 max_batches=2)
    raw_state = torch.load(raw.best_checkpoint, map_location="cpu", weights_only=True)["model_state"]
    filt_checkpoint = torch.load(filt.best_checkpoint, map_location="cpu", weights_only=True)
    assert filt_checkpoint["signal_variant"] == "filt"
    filt_state = filt_checkpoint["model_state"]
    assert set(raw_state) == set(filt_state)
    # Trainable parameters only: BatchNorm running statistics follow the input data even without learning.
    model, _ = load_checkpoint(filt.best_checkpoint, "cpu")
    learned = [name for name, _ in model.named_parameters()]
    assert learned and set(learned) <= set(raw_state)
    assert any(not torch.equal(raw_state[name], filt_state[name]) for name in learned)


def test_plateau_and_early_stop(training_data, small_config, monkeypatch):
    """A new best resets patience, then two ties trigger a reduction and early stopping."""
    cfg = replace(small_config, epochs=6, early_stopping_patience=2,
                  lr_scheduler=replace(small_config.lr_scheduler, patience=0))
    scores = iter([0.5, 0.6, 0.6, 0.6])
    monkeypatch.setattr("ecgxai.training.trainer.compute_multilabel_metrics",
                        lambda *args: {"macro_auroc": next(scores), "macro_auprc": 0.4})
    run = train(cfg, training_data, run_name="plateau", max_batches=2)
    history = pd.read_csv(run.history)
    assert history.epoch.tolist() == [1, 2, 3, 4]
    assert history.lr.tolist() == pytest.approx([cfg.learning_rate] * 3 +
                                                [cfg.learning_rate * cfg.lr_scheduler.factor])
    assert torch.load(run.best_checkpoint, weights_only=True)["epoch"] == 2
    assert torch.load(run.last_checkpoint, weights_only=True)["epoch"] == 4


def test_invalid_monitor(prepared_data, pipeline_config_path, small_config):
    """A single validation ECG cannot produce a best checkpoint."""
    assert len(PTBXLDataset(prepared_data.processed_dir, "val")) == 1
    run = RunPaths(small_config.output_dir / "invalid")
    with pytest.raises(ValueError, match="^validation monitor val_macro_auroc is not finite: "
                                         "val needs positives and negatives for every class$"):
        train(small_config, pipeline_config_path, run_name=run.root.name, max_batches=2)
    assert not run.best_checkpoint.exists()


def test_invalid_max_batches_leaves_no_run(training_data, small_config):
    """Arguments are checked before the run directory is reserved, so the name stays usable."""
    cfg = replace(small_config, epochs=1)
    run = RunPaths(cfg.output_dir / "retry")
    with pytest.raises(ValueError, match="^max_batches: expected a positive integer$"):
        train(cfg, training_data, run_name=run.root.name, max_batches=0)
    assert not run.root.exists()
    assert train(cfg, training_data, run_name=run.root.name, max_batches=2).root == run.root.resolve()
    assert run.best_checkpoint.exists()


def test_failure_after_argument_checks_leaves_no_run(config_path, small_config):
    """A data config whose processed manifest is missing fails before the run directory is reserved."""
    run = RunPaths(small_config.output_dir / "nodata")
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        train(small_config, config_path, run_name=run.root.name, max_batches=2)
    assert not run.root.exists()


class _NaNModel(torch.nn.Module):
    """Return NaN logits for every class while still exposing a trainable parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((len(x), len(SUPERCLASSES)), float("nan")) * self.scale


def test_divergence_is_not_reported_as_missing_positives(training_data, small_config, monkeypatch):
    """Non-finite validation outputs name divergence, not the val label coverage."""
    monkeypatch.setattr("ecgxai.training.trainer.build_model", lambda *args: _NaNModel())
    run = RunPaths(small_config.output_dir / "diverged")
    with pytest.raises(ValueError, match=r"^training diverged: non-finite model outputs") as error:
        train(small_config, training_data, run_name=run.root.name, max_batches=2)
    assert "val needs positives" not in str(error.value)
    assert not run.best_checkpoint.exists()


def test_device_selection_and_cli_error(small_config, monkeypatch, tmp_path, caplog):
    """Check explicit CUDA before data access and propagate a logged CLI failure."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    missing = tmp_path / "missing.yaml"
    with pytest.raises(ValueError, match=r"training\.device.*CUDA"):
        train(replace(small_config, device="cuda"), missing)
    assert main(["--train-config", str(missing), "--data-config", str(missing),
                 "--run-name", "cli", "--max-batches", "2"]) == 1
    assert "missing.yaml" in caplog.text


def test_invalid_cli_argument_is_logged(caplog):
    """Malformed commands report an error through the stage 05 exit convention."""
    assert main(["--max-batches", "many"]) == 1
    assert "--max-batches" in caplog.text
