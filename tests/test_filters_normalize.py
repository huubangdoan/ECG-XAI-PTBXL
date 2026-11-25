import numpy as np

from ecgxai.config import load_config
from ecgxai.data.filters import bandpass
from ecgxai.data.normalize import apply_stats, fit_stats, invert_stats


def test_bandpass_removes_drift_and_preserves_10_hz(config_path):
    cfg = load_config(config_path)
    time = np.arange(cfg.n_samples) / cfg.sampling_rate
    drift = np.sin(2 * np.pi * 0.1 * time)
    tone = np.sin(2 * np.pi * 10 * time)
    signal = np.tile(tone + drift, (len(cfg.leads), 1)).astype(np.float32)
    filtered = bandpass(signal, cfg)
    assert filtered.shape == signal.shape
    assert filtered.dtype == np.float32
    drift_ratio = (filtered[0] @ drift / (drift @ drift)) ** 2
    tone_ratio = (filtered[0] @ tone / (tone @ tone)) ** 2
    assert drift_ratio < 0.1
    assert abs(tone_ratio - 1) < 0.1


def test_float64_per_lead_stats_and_floor(config_path):
    cfg = load_config(config_path)
    signals = np.random.default_rng(34).normal(size=(70, len(cfg.leads), cfg.n_samples)).astype(np.float32)
    signals[:, 0] = 8
    stats = fit_stats(signals, cfg)
    expected_std = signals.std(axis=(0, 2), dtype=np.float64)
    np.testing.assert_allclose(stats["mean"], signals.mean(axis=(0, 2), dtype=np.float64), atol=1e-12)
    np.testing.assert_allclose(stats["std"], np.maximum(expected_std, cfg.normalization["std_floor"]))
    assert stats["n_records"] == len(signals)
    assert stats["n_samples_per_lead"] == len(signals) * cfg.n_samples
    assert stats["fit_split"] == "train"
    x = apply_stats(signals[0], stats)
    assert x.dtype == np.float32
    np.testing.assert_allclose(x[1], (signals[0, 1] - stats["mean"][1]) / stats["std"][1], atol=1e-6)


def test_invert_stats_round_trips_apply_stats():
    rng = np.random.default_rng(8)
    signal = rng.normal(0.3, 0.8, size=(12, 1000)).astype(np.float32)
    stats = {"mean": rng.normal(size=12).tolist(), "std": rng.uniform(0.2, 2.0, size=12).tolist()}
    restored = invert_stats(apply_stats(signal, stats), stats)
    assert restored.dtype == np.float32 and restored.shape == signal.shape
    np.testing.assert_allclose(restored, signal, atol=1e-5)
    np.testing.assert_allclose(apply_stats(restored, stats), apply_stats(signal, stats), atol=1e-5)
