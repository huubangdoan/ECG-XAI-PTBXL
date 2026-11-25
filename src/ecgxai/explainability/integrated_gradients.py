"""Integrated Gradients for one class logit of a multi-label ECG model."""

from collections.abc import Sequence

import numpy as np
import torch
from captum.attr import IntegratedGradients
from torch import nn

from ecgxai.config import SUPERCLASSES
from ecgxai.explainability.config import BASELINES

GAUSSIAN_STD = 0.1


def baseline_signal(kind: str, ecg_id: int, shape: tuple[int, ...], seed: int) -> np.ndarray:
    """Return one ECG's float32 baseline in z-score space.

    ``zeros`` is the per-lead train mean. ``gaussian`` draws N(0, 0.1) from a generator keyed by
    ``[seed, ecg_id]``, so an ECG gets the same baseline whether it is explained alone or in a batch.
    """
    if kind not in BASELINES:
        raise ValueError(f"baseline: expected one of {BASELINES}")
    if kind == "zeros":
        return np.zeros(shape, dtype=np.float32)
    if type(ecg_id) is not int or ecg_id < 0:
        raise ValueError("ecg_id: expected a nonnegative integer for the gaussian baseline")
    return np.random.default_rng([seed, ecg_id]).normal(0.0, GAUSSIAN_STD, size=shape).astype(np.float32)


def _device(model: nn.Module) -> torch.device:
    """Return the device of the model's parameters, or CPU for a parameter-free model."""
    parameter = next(model.parameters(), None)
    return parameter.device if parameter is not None else torch.device("cpu")


def compute_attributions(
    model: nn.Module, x: torch.Tensor | np.ndarray, class_index: int, ecg_ids: Sequence[int], *,
    baseline: str, n_steps: int, internal_batch_size: int | None, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Explain the pre-sigmoid logit of ``class_index`` for z-scored ECGs (N, leads, samples).

    Inputs are split into outer batches of at most ``internal_batch_size`` ECGs so captum never has to
    enlarge its internal batch. Returns CPU float32 attributions (N, leads, samples) and convergence
    deltas (N,).
    """
    inputs = torch.as_tensor(x, dtype=torch.float32)
    if inputs.ndim != 3 or len(inputs) == 0:
        raise ValueError("x: expected a non-empty (records, leads, samples) array")
    ids = [int(ecg_id) for ecg_id in ecg_ids]
    if len(ids) != len(inputs):
        raise ValueError("ecg_ids: expected one ECG ID per record")
    if type(class_index) is not int or not 0 <= class_index < len(SUPERCLASSES):
        raise ValueError(f"class_index: expected an integer from 0 to {len(SUPERCLASSES) - 1}")
    if type(n_steps) is not int or n_steps < 1:
        raise ValueError("n_steps: expected a positive integer")
    if internal_batch_size is not None and (type(internal_batch_size) is not int or internal_batch_size < 1):
        raise ValueError("internal_batch_size: expected a positive integer or None")
    model.eval()
    device = _device(model)
    explainer = IntegratedGradients(model)
    batch = internal_batch_size or len(inputs)
    attributions, deltas = [], []
    for start in range(0, len(inputs), batch):
        chunk = inputs[start:start + batch].to(device)
        baselines = torch.from_numpy(np.stack([
            baseline_signal(baseline, ecg_id, tuple(chunk.shape[1:]), seed)
            for ecg_id in ids[start:start + batch]
        ])).to(device)
        attribution, delta = explainer.attribute(
            chunk, baselines=baselines, target=class_index, n_steps=n_steps,
            internal_batch_size=internal_batch_size, return_convergence_delta=True,
        )
        attributions.append(attribution.detach().cpu().to(torch.float32).numpy())
        deltas.append(delta.detach().cpu().to(torch.float32).reshape(-1).numpy())
    return np.concatenate(attributions), np.concatenate(deltas)
