"""Power, waveform and reproducibility checks on synthetic ECGs in mV."""

import zlib

import numpy as np
import pytest

from ecgxai.data.noise import ADDITIVE_KINDS, NOISE_KINDS, add_noise, noise_rng


@pytest.fixture
def ecg():
    t = np.arange(1000) / 100
    lead = np.arange(12)[:, None]
    x = 0.1 * lead + (0.2 + 0.03 * lead) * np.sin(2 * np.pi * t + 0.1 * lead)
    x[:, 35::83] += 1.2
    return x.astype(np.float32)


def simulate(x, kind, level, seed=17, ecg_id=301, fs=100):
    original = x.tobytes()
    try:
        return add_noise(x, kind, level, noise_rng(seed, kind, ecg_id), fs)
    finally:
        assert x.tobytes() == original


def test_kinds():
    assert NOISE_KINDS == ("baseline_wander", "static", "burst", "lead_dropout")
    assert ADDITIVE_KINDS == NOISE_KINDS[:3]


@pytest.mark.parametrize("kind", ADDITIVE_KINDS)
@pytest.mark.parametrize("level", [-6, 0, 6, 24])
def test_measured_snr(ecg, kind, level):
    result = simulate(ecg, kind, level)
    assert result.x.dtype == np.float64 and result.x.shape == ecg.shape
    assert result.active.dtype == np.bool_ and result.active.shape == (ecg.shape[1],)
    assert result.dropped == ()
    noise = result.x - ecg
    power = ecg.astype(np.float64).var(axis=1).mean()
    active_snr = 10 * np.log10(power / np.mean(noise[:, result.active] ** 2))
    record_snr = 10 * np.log10(power / np.mean(noise**2))
    assert active_snr == pytest.approx(level, abs=1e-9)
    assert result.duty == result.active.mean()
    assert result.snr_record_db == pytest.approx(record_snr, abs=1e-9)
    assert record_snr == pytest.approx(level - 10 * np.log10(result.duty), abs=1e-9)
    if kind == "burst":
        assert 20 <= result.active.sum() <= 300
        assert (noise[:, ~result.active] == 0).all()
        assert (noise[:, result.active] != 0).all()
    else:
        assert result.active.all()


def test_static_worked_example(ecg):
    x = ecg.astype(np.float64)
    x *= np.sqrt(0.04 / x.var(axis=1).mean())
    assert x.var(axis=1).mean() == pytest.approx(0.04, rel=1e-12)
    result = simulate(x, "static", 10)
    measured = np.mean((result.x - x) ** 2)
    assert measured == pytest.approx(0.004, rel=1e-12)
    assert 10 * np.log10(0.04 / measured) == pytest.approx(10.0, abs=1e-9)


@pytest.mark.parametrize("kind", ADDITIVE_KINDS)
def test_paired_levels(ecg, kind):
    low = simulate(ecg, kind, 6)
    high = simulate(ecg, kind, 24)
    np.testing.assert_array_equal(low.active, high.active)
    np.testing.assert_allclose(low.x - ecg, (high.x - ecg) * 10 ** ((24 - 6) / 20), atol=1e-14)


def test_wander_is_slow_and_shared_by_leads(ecg):
    window = np.hanning(ecg.shape[1])
    frequencies = np.fft.rfftfreq(window.size, d=1 / 100)
    for seed in range(20):
        noise = simulate(ecg, "baseline_wander", 6, seed=seed).x - ecg
        power = np.abs(np.fft.rfft(noise[0] * window)) ** 2
        power[1:-1] *= 2  # One-sided periodogram for this even-length record.
        assert power[frequencies < 1].sum() >= 0.95 * power.sum()
        peak = np.argmax(np.abs(noise[0]))
        gains = noise[:, peak] / noise[0, peak]
        np.testing.assert_allclose(noise, gains[:, None] * noise[0], atol=1e-14)


def test_static_has_low_autocorrelation(ecg):
    noise = simulate(ecg, "static", 0).x - ecg
    lag_one = [np.corrcoef(lead[:-1], lead[1:])[0, 1] for lead in noise]
    assert np.mean(np.abs(lag_one)) < 0.1
    cross_lead = np.corrcoef(noise)[np.triu_indices(12, k=1)]
    assert np.mean(np.abs(cross_lead)) < 0.1


def test_dropout_uses_nested_permutation(ecg):
    previous = set()
    order = noise_rng(17, "lead_dropout", 301).permutation(12)
    for k in range(1, 12):
        result = simulate(ecg, "lead_dropout", float(k))
        assert result.x.dtype == np.float64
        assert result.dropped == tuple(sorted(order[:k]))
        assert previous < set(result.dropped)
        previous = set(result.dropped)
        keep = order[k:]
        assert np.array_equal(np.flatnonzero((result.x == 0).all(axis=1)), result.dropped)
        assert np.array_equal(result.x[keep], ecg[keep])
        assert not result.active.any() and result.duty == 0
        assert np.isnan(result.snr_record_db)


def test_rng_key():
    def draw(seed, kind, ecg_id):
        return noise_rng(seed, kind, ecg_id).random(16)

    reference = draw(17, "static", 301)
    expected = np.random.default_rng([17, zlib.crc32(b"static"), 301]).random(16)
    np.testing.assert_array_equal(reference, expected)
    np.testing.assert_array_equal(reference, draw(17, "static", 301))
    for key in [(18, "static", 301), (17, "burst", 301), (17, "static", 302)]:
        assert not np.array_equal(reference, draw(*key))


@pytest.mark.parametrize("kind", NOISE_KINDS)
def test_batch_order(ecg, kind):
    def batch(ids):
        return {i: simulate(ecg, kind, 3, ecg_id=i).x for i in ids}

    forward = batch([103, 104, 105])
    regrouped = batch([105, 103]) | batch([104])
    for i in forward:
        np.testing.assert_array_equal(forward[i], regrouped[i])


@pytest.mark.parametrize("kind,level,fs,argument", [
    ("unknown", 1, 100, "kind"),
    ("static", np.nan, 100, "level"), ("burst", np.inf, 100, "level"),
    ("static", 10000, 100, "level"), ("baseline_wander", -10000, 100, "level"),
    ("static", 1, np.nan, "fs"), ("burst", 1, np.inf, "fs"),
    ("static", 1, 0, "fs"), ("lead_dropout", 1, -1, "fs"),
    *(("lead_dropout", k, 100, "level") for k in [0, 12, 2.5, np.nan]),
])
def test_invalid_parameters(ecg, kind, level, fs, argument):
    with pytest.raises(ValueError, match=argument):
        simulate(ecg, kind, level, fs=fs)


@pytest.mark.parametrize("shape", [(12,), (1000, 12), (12, 2, 2), (12, 0), (12, 1)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError, match="x_mv"):
        simulate(np.ones(shape), "static", 6)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_signal(ecg, value):
    ecg[3, 7] = value
    with pytest.raises(ValueError, match="x_mv"):
        simulate(ecg, "static", 6)


@pytest.mark.parametrize("kind", NOISE_KINDS)
def test_zero_within_lead_variance(kind):
    x = np.broadcast_to(np.arange(12)[:, None], (12, 1000))
    with pytest.raises(ValueError, match="x_mv"):
        simulate(x, kind, 1)


def test_burst_minimum_length_depends_on_fs(ecg):
    for samples in (50, 99):
        with pytest.raises(ValueError, match="x_mv"):
            simulate(ecg[:, :samples], "burst", 6, fs=100)
    for fs in (50, 100):
        result = simulate(ecg[:, :fs], "burst", 6, fs=fs)
        assert round(0.2 * fs) <= result.active.sum() <= fs
