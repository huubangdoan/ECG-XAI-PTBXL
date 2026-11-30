"""Synthetic ECG stress tests in mV, applied before z-scoring.

SNR uses one signal power per record, the mean of the per-lead population variances.
Burst SNR uses only burst samples for noise power. The record-level SNR is also reported.
Powerline noise is omitted because 50 Hz equals the Nyquist frequency at 100 Hz.

These perturbations are synthetic stress tests, not models of the PTB-XL quality flags.
Lead dropout simulates channel loss with a flat 0 mV lead. Derived limb leads are not recomputed.
"""

import zlib
from dataclasses import dataclass

import numpy as np

NOISE_KINDS = ("baseline_wander", "static", "burst", "lead_dropout")
ADDITIVE_KINDS = NOISE_KINDS[:3]
N_LEADS = 12
N_SINUSOIDS = 3
WANDER_FREQ_HZ = (0.05, 0.5)
WANDER_AMPLITUDE = (0.5, 1.0)
WANDER_GAIN = (0.5, 1.5)
N_BURSTS = 3
BURST_MIN_S = 0.2
BURST_MAX_S = 1.0


@dataclass(frozen=True)
class NoiseResult:
    """Perturbed record, additive time mask, lost leads, active fraction and whole-record SNR."""

    x: np.ndarray
    active: np.ndarray
    dropped: tuple[int, ...]
    duty: float
    snr_record_db: float


def noise_rng(seed: int, kind: str, ecg_id: int) -> np.random.Generator:
    """Create a record-specific stream. Recreate it at each level to pair the realizations."""
    return np.random.default_rng([seed, zlib.crc32(kind.encode()), ecg_id])


def _wander(samples: int, fs: float, rng: np.random.Generator) -> np.ndarray:
    frequency = rng.uniform(*WANDER_FREQ_HZ, size=N_SINUSOIDS)
    phase = rng.uniform(0, 2 * np.pi, size=N_SINUSOIDS)
    amplitude = rng.uniform(*WANDER_AMPLITUDE, size=N_SINUSOIDS)
    # Whole cycles per sample have no effect on the sampled sinusoid.
    cycles_per_sample = (frequency % fs) / fs
    angle = (2 * np.pi * cycles_per_sample[:, None]) * np.arange(samples) + phase[:, None]
    wave = (amplitude[:, None] * np.sin(angle)).sum(axis=0)
    gains = rng.uniform(*WANDER_GAIN, size=N_LEADS) * rng.choice([-1, 1], size=N_LEADS)
    return gains[:, None] * wave


def _burst_mask(samples: int, fs: float, rng: np.random.Generator) -> np.ndarray:
    active = np.zeros(samples, dtype=bool)
    for _ in range(N_BURSTS):
        duration = max(1, round(rng.uniform(BURST_MIN_S, BURST_MAX_S) * fs))
        start = rng.integers(samples - duration + 1)
        active[start:start + duration] = True
    return active


def add_noise(
    x_mv: np.ndarray, kind: str, level: float, rng: np.random.Generator, fs: float
) -> NoiseResult:
    """Apply one SNR in dB (additive noise) or one lost-lead count to a raw 12-lead ECG."""
    x = np.asarray(x_mv, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != N_LEADS:
        raise ValueError(f"x_mv: expected ({N_LEADS}, samples), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("x_mv: all samples must be finite")
    if kind not in NOISE_KINDS:
        raise ValueError(f"kind: expected one of {NOISE_KINDS}, got {kind!r}")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs: expected a finite, positive sampling rate")
    if not np.isfinite(level):
        raise ValueError("level: expected a finite value")
    samples = x.shape[1]
    minimum = max(1, round(BURST_MAX_S * fs)) if kind == "burst" else 2
    if samples < minimum:
        raise ValueError(f"x_mv: {kind} needs at least {minimum} samples at fs={fs}")

    # Removing the first sample's offset keeps constant leads at exactly zero variance.
    with np.errstate(over="ignore", invalid="ignore"):
        power = (x - x[:, :1]).var(axis=1).mean()
    if not np.isfinite(power) or power <= 0:
        raise ValueError("x_mv: signal power must be finite and positive")

    if kind == "lead_dropout":
        if not float(level).is_integer() or not 1 <= level < N_LEADS:
            raise ValueError(f"level: lead_dropout needs an integer from 1 to {N_LEADS - 1}")
        leads = rng.permutation(N_LEADS)[:int(level)]
        dropped = tuple(sorted(int(lead) for lead in leads))
        out = x.copy()
        out[leads] = 0.0
        return NoiseResult(out, np.zeros(samples, dtype=bool), dropped, 0.0, float("nan"))

    # Work in log space so an intermediate SNR ratio cannot overflow a representable target.
    with np.errstate(over="ignore", under="ignore"):
        target = np.power(10.0, np.log10(power) - level / 10)
    if not np.isfinite(target) or target <= 0:
        raise ValueError("level: target noise power must be finite and positive")

    if kind == "burst":
        active = _burst_mask(samples, fs, rng)
        draws = rng.standard_normal((N_LEADS, active.sum()))
    else:
        active = np.ones(samples, dtype=bool)
        draws = _wander(samples, fs, rng) if kind == "baseline_wander" else rng.standard_normal(x.shape)

    scale = np.sqrt(target) / np.sqrt(np.mean(draws**2))
    out = x.copy()
    out[:, active] += scale * draws
    duty = float(active.mean())
    # Whole-record noise power equals active-sample power times the active fraction.
    return NoiseResult(out, active, (), duty, float(level - 10 * np.log10(duty)))
