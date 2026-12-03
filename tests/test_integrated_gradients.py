"""Integrated Gradients on toy models whose attributions are known in closed form."""

import numpy as np
import pytest
import torch
from torch import nn

from ecgxai.config import LEADS, SUPERCLASSES
from ecgxai.explainability.integrated_gradients import GAUSSIAN_STD, baseline_signal, compute_attributions

N_LEADS, N_SAMPLES = len(LEADS), 1000


class LinearToy(nn.Module):
    """Logit c = sum(w_c * x), so IG attribution is exactly w_c * (x - baseline)."""

    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(5)
        self.weight = nn.Parameter(
            torch.randn(len(SUPERCLASSES), N_LEADS, N_SAMPLES, generator=generator) / 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x[:, None] * self.weight).sum(dim=(2, 3))


class ConvToy(nn.Module):
    """A small nonlinear model with a batch-independent forward pass."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(11)
        self.conv = nn.Conv1d(N_LEADS, 4, 7, padding=3)
        self.head = nn.Linear(4, len(SUPERCLASSES))
        self.sizes = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.sizes.append(len(x))
        return self.head(torch.tanh(self.conv(x)).mean(dim=-1))


def _signals(n: int) -> np.ndarray:
    return np.random.default_rng(3).normal(size=(n, N_LEADS, N_SAMPLES)).astype(np.float32)


@pytest.mark.parametrize("baseline", ["zeros", "gaussian"])
def test_linear_toy_matches_closed_form(baseline):
    model = LinearToy()
    x = _signals(2)
    ids = [101, 7]
    attr, delta = compute_attributions(model, x, 2, ids, baseline=baseline, n_steps=16,
                                       internal_batch_size=None, seed=42)
    reference = np.stack([baseline_signal(baseline, ecg_id, (N_LEADS, N_SAMPLES), 42) for ecg_id in ids])
    expected = model.weight[2].detach().numpy() * (x - reference)
    assert attr.dtype == np.float32 and attr.shape == (2, N_LEADS, N_SAMPLES)
    assert delta.dtype == np.float32 and delta.shape == (2,)
    np.testing.assert_allclose(attr, expected, atol=1e-4)
    assert np.abs(delta).max() < 1e-3


@pytest.mark.parametrize("baseline", ["zeros", "gaussian"])
def test_batch_equals_single_calls(baseline):
    model = ConvToy()
    x = _signals(3)
    ids = [12, 40, 9]
    batch, batch_delta = compute_attributions(model, x, 1, ids, baseline=baseline, n_steps=8,
                                              internal_batch_size=None, seed=4)
    for index, ecg_id in enumerate(ids):
        single, single_delta = compute_attributions(model, x[index:index + 1], 1, [ecg_id], baseline=baseline,
                                                    n_steps=8, internal_batch_size=None, seed=4)
        np.testing.assert_allclose(single[0], batch[index], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(single_delta[0], batch_delta[index], rtol=1e-4, atol=1e-6)


def test_outer_batches_respect_internal_batch_size():
    model = ConvToy()
    x = torch.from_numpy(_signals(5))
    unbatched, _ = compute_attributions(model, x, 0, range(5), baseline="zeros", n_steps=4,
                                        internal_batch_size=None, seed=0)
    model.sizes.clear()
    batched, _ = compute_attributions(model, x, 0, range(5), baseline="zeros", n_steps=4,
                                      internal_batch_size=2, seed=0)
    assert model.sizes and max(model.sizes) <= 2
    np.testing.assert_allclose(batched, unbatched, rtol=1e-5, atol=1e-6)
    assert not model.training


def test_gaussian_outer_chunks_equal_single_calls():
    """With internal_batch_size 2, five ECGs run as chunks of 2, 2 and 1; each chunk keys its own IDs."""
    model = ConvToy()
    x = _signals(5)
    ids = [12, 40, 9, 77, 3]
    batched, batched_delta = compute_attributions(model, x, 3, ids, baseline="gaussian", n_steps=4,
                                                  internal_batch_size=2, seed=6)
    singles = [compute_attributions(model, x[index:index + 1], 3, [ecg_id], baseline="gaussian", n_steps=4,
                                    internal_batch_size=None, seed=6) for index, ecg_id in enumerate(ids)]
    np.testing.assert_allclose(batched, np.concatenate([single for single, _ in singles]), rtol=1e-5,
                               atol=1e-6)
    np.testing.assert_allclose(batched_delta, np.concatenate([delta for _, delta in singles]), rtol=1e-4,
                               atol=1e-6)


def test_gaussian_baseline_is_normal_with_std_one_tenth():
    """The contract is N(0, 0.1) keyed by [seed, ecg_id]; the oracle uses the literal 0.1."""
    shape = (N_LEADS, N_SAMPLES)
    expected = np.random.default_rng([42, 905]).normal(0.0, 0.1, size=shape).astype(np.float32)
    np.testing.assert_array_equal(baseline_signal("gaussian", 905, shape, 42), expected)
    assert float(np.std(expected)) == pytest.approx(0.1, abs=0.005)
    # IG of the linear toy is w * (x - baseline), so the attribution itself uses that baseline.
    model = LinearToy()
    x = _signals(1)
    attr, _ = compute_attributions(model, x, 1, [905], baseline="gaussian", n_steps=16,
                                   internal_batch_size=None, seed=42)
    np.testing.assert_allclose(attr[0], model.weight[1].detach().numpy() * (x[0] - expected), atol=1e-4)


def test_gaussian_baseline_is_keyed_by_seed_and_ecg():
    shape = (N_LEADS, N_SAMPLES)
    value = baseline_signal("gaussian", 7, shape, 42)
    expected = np.random.default_rng([42, 7]).normal(0.0, GAUSSIAN_STD, size=shape).astype(np.float32)
    np.testing.assert_array_equal(value, expected)
    assert value.dtype == np.float32
    assert not np.array_equal(value, baseline_signal("gaussian", 8, shape, 42))
    assert not np.array_equal(value, baseline_signal("gaussian", 7, shape, 43))
    assert not baseline_signal("zeros", 7, shape, 42).any()
    with pytest.raises(ValueError, match="baseline"):
        baseline_signal("uniform", 7, shape, 42)


class SeventhPowerToy(nn.Module):
    """Every class logit is x[:, 0, 0] ** 7, so only lead 0 sample 0 receives attribution."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, 0, :1].pow(7).repeat(1, len(SUPERCLASSES))


def _gauss_legendre_ig(n_steps: int, x: float = 1.0, b: float = 0.0) -> float:
    """IG of f(t) = t**7 from b to x with n-point Gauss-Legendre on [0, 1]: nodes, w = leggauss(n);
    alphas = (nodes + 1) / 2; steps = w / 2; IG = (x - b) * sum(steps * f'(b + alphas * (x - b)))."""
    nodes, weights = np.polynomial.legendre.leggauss(n_steps)
    alphas, steps = 0.5 * (nodes + 1), 0.5 * weights
    return float((x - b) * np.sum(steps * 7 * (b + alphas * (x - b)) ** 6))


def test_n_steps_sets_the_quadrature():
    """Oracle: numpy Gauss-Legendre IG of t**7. Three nodes are not exact for the degree-6 integrand, so
    n_steps 3 and 50 give measurably different attributions."""
    x = np.zeros((1, N_LEADS, N_SAMPLES), dtype=np.float32)
    x[0, 0, 0] = 1.0
    attr, _ = compute_attributions(SeventhPowerToy(), x, 0, [1], baseline="zeros", n_steps=3,
                                   internal_batch_size=None, seed=0)
    expected = np.zeros_like(x)
    expected[0, 0, 0] = _gauss_legendre_ig(3)
    np.testing.assert_allclose(attr, expected, rtol=1e-5, atol=1e-6)
    assert abs(_gauss_legendre_ig(3) - _gauss_legendre_ig(50)) > 1e-4


def test_invalid_arguments():
    model = LinearToy()
    x = _signals(2)
    common = {"baseline": "zeros", "n_steps": 4, "internal_batch_size": None, "seed": 0}
    with pytest.raises(ValueError, match="ecg_ids"):
        compute_attributions(model, x, 0, [1], **common)
    with pytest.raises(ValueError, match="class_index"):
        compute_attributions(model, x, len(SUPERCLASSES), [1, 2], **common)
    with pytest.raises(ValueError, match="x:"):
        compute_attributions(model, x[0], 0, [1], **common)
    with pytest.raises(ValueError, match="n_steps"):
        compute_attributions(model, x, 0, [1, 2], **{**common, "n_steps": 0})
    with pytest.raises(ValueError, match="internal_batch_size"):
        compute_attributions(model, x, 0, [1, 2], **{**common, "internal_batch_size": 0})
