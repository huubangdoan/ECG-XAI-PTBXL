"""Stage 05 model and gradient contracts on synthetic waveforms."""

import pytest
import torch
from torch import nn

from ecgxai.models import ResNet1D, build_model


def test_logits_gradient_and_distinct_activations():
    """Every activation runs once and all five logits connect to the input."""
    params = dict(in_channels=12, num_classes=5, base_filters=8, kernel_size=7, stride=2,
                  dropout=0.2, blocks_per_stage=[1, 1, 1, 1])
    model = build_model("ResNet1D", params)
    assert isinstance(model, ResNet1D)
    activations = [layer for layer in model.modules() if isinstance(layer, nn.ReLU)]
    assert len(activations) == 9 and all(not layer.inplace for layer in activations)
    calls = []
    for layer in activations:
        layer.register_forward_hook(lambda module, inputs, output: calls.append(module))
    x = torch.randn(4, 12, 1000, requires_grad=True)
    logits = model(x)
    assert logits.shape == (4, 5)
    assert len(calls) == len(set(calls)) == len(activations)
    logits.sum().backward()
    assert x.grad is not None and x.grad.isfinite().all() and x.grad.abs().sum() > 0


def test_unknown_model():
    """Report the configuration field that controls the registry lookup."""
    with pytest.raises(ValueError, match=r"model\.name"):
        build_model("unknown", {})
