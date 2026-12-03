"""Zero-phase Butterworth filtering for the comparison variant."""

from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ecgxai.config import DataConfig


@lru_cache(maxsize=8)
def _bandpass_sos(order: int, low_hz: float, high_hz: float, sampling_rate: int) -> np.ndarray:
    """Reuse filter coefficients for records with the same configuration."""
    return butter(order, [low_hz, high_hz], btype="bandpass", fs=sampling_rate, output="sos")


def bandpass(signal: np.ndarray, cfg: DataConfig) -> np.ndarray:
    """Filter along time and return a (leads, samples) float32 signal in mV."""
    settings = cfg.filter
    sos = _bandpass_sos(int(settings["order"]), float(settings["low_hz"]), float(settings["high_hz"]),
                       cfg.sampling_rate)
    return sosfiltfilt(sos, signal, axis=-1).astype(np.float32)
