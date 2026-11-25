"""Train a stage 05 model and publish the artifacts for subsequent stages."""

import io
import math
from dataclasses import asdict
from datetime import datetime
from itertools import islice
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from ecgxai.artifacts import RunPaths, create_run, new_run_name
from ecgxai.config import LEADS, SUPERCLASSES, load_config
from ecgxai.data.dataset import build_dataloaders
from ecgxai.evaluation.metrics import compute_multilabel_metrics
from ecgxai.io_utils import atomic_write_bytes, atomic_write_csv, read_json
from ecgxai.models import build_model
from ecgxai.training.config import TrainConfig, resolve_device
from ecgxai.utils.seed import set_seed

_INVALID_MONITOR = ("validation monitor val_macro_auroc is not finite: "
                    "val needs positives and negatives for every class")
_DIVERGED = "training diverged: non-finite model outputs (validation probabilities or loss)"


def _save_config(
    paths: RunPaths, cfg: TrainConfig, data_path: Path, config_hash: str,
    device: str, max_batches: int | None,
) -> None:
    """Record the original training YAML alongside the effective settings used by this run."""
    settings = asdict(cfg)
    source_path = settings.pop("source_path")
    source_text = settings.pop("source_text")
    model = {"name": settings.pop("model_name"), **settings.pop("model_params")}
    settings.update(device=device, output_dir=str(cfg.output_dir))
    provenance = {
        "source_path": str(source_path), "source_text": source_text,
        "effective": {"model": model, "training": settings, "max_batches": max_batches},
        "data_config_path": str(data_path), "data_config_hash": config_hash,
    }
    atomic_write_bytes(paths.resolved_config, yaml.safe_dump(provenance, sort_keys=False).encode("utf-8"))


def _save_checkpoint(path: Path, checkpoint: dict) -> None:
    """Serialize the state in memory, then publish it with a synced atomic replace."""
    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    atomic_write_bytes(path, buffer.getvalue())


def _train_epoch(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, optimizer: AdamW,
    device: str, max_batches: int | None,
) -> float:
    """Optimize over the selected batches and return mean loss per ECG."""
    model.train()
    total_loss = 0.0
    count = 0
    for signals, labels in islice(loader, max_batches):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(signals.to(device)), labels.to(device))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        count += len(labels)
    return total_loss / count


@torch.no_grad()
def _validate(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: str, max_batches: int | None,
) -> tuple[float, dict]:
    """Aggregate validation targets and probabilities before computing macro metrics."""
    model.eval()
    targets, probabilities = [], []
    total_loss = 0.0
    for signals, labels in islice(loader, max_batches):
        logits = model(signals.to(device))
        total_loss += loss_fn(logits, labels.to(device)).item() * len(labels)
        targets.append(labels)
        probabilities.append(logits.sigmoid().cpu())
    if not targets:
        raise ValueError(_INVALID_MONITOR)
    labels = torch.cat(targets)
    scores = torch.cat(probabilities)
    if not (math.isfinite(total_loss) and torch.isfinite(scores).all()):
        raise ValueError(_DIVERGED)
    metrics = compute_multilabel_metrics(labels.numpy(), scores.numpy(), list(SUPERCLASSES))
    if not math.isfinite(metrics["macro_auroc"]):
        raise ValueError(_INVALID_MONITOR)
    return total_loss / len(labels), metrics


def train(
    train_cfg: TrainConfig, data_cfg: str | Path, *, run_name: str | None = None,
    max_batches: int | None = None,
) -> RunPaths:
    """Train from a validated training config and the data YAML path recorded in provenance."""
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError("max_batches: expected a positive integer")
    set_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)
    data_path = Path(data_cfg).resolve()
    data = load_config(data_path)
    config_hash = read_json(data.processed_dir / "manifest.json")["config_hash"]
    train_loader, val_loader, _ = build_dataloaders(
        data, train_cfg.batch_size, train_cfg.num_workers, train_cfg.signal_variant, seed=train_cfg.seed)
    model = build_model(train_cfg.model_name, train_cfg.model_params).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=train_cfg.lr_scheduler.factor,
                                  patience=train_cfg.lr_scheduler.patience)
    paths = create_run(train_cfg.output_dir, run_name or new_run_name(train_cfg.model_name, datetime.now()))
    _save_config(paths, train_cfg, data_path, config_hash, device, max_batches)
    best = -math.inf
    stale_epochs = 0
    history = []
    for epoch in range(1, train_cfg.epochs + 1):
        started = perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss = _train_epoch(model, train_loader, loss_fn, optimizer, device, max_batches)
        val_loss, metrics = _validate(model, val_loader, loss_fn, device, max_batches)
        monitor = metrics["macro_auroc"]
        scheduler.step(monitor)
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            train_cfg.monitor: monitor, "val_macro_auprc": metrics["macro_auprc"],
            "lr": lr, "seconds": perf_counter() - started,
        })
        checkpoint = {
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "epoch": epoch, "monitor": train_cfg.monitor, "monitor_value": monitor,
            "model_name": train_cfg.model_name, "model_params": train_cfg.model_params,
            "classes": SUPERCLASSES, "leads": LEADS, "signal_variant": train_cfg.signal_variant,
            "data_config_hash": config_hash,
        }
        _save_checkpoint(paths.last_checkpoint, checkpoint)
        if monitor > best:
            _save_checkpoint(paths.best_checkpoint, checkpoint)
            best = monitor
            stale_epochs = 0
        else:
            stale_epochs += 1
        atomic_write_csv(paths.history, pd.DataFrame(history))
        if stale_epochs >= train_cfg.early_stopping_patience:
            break
    return paths
