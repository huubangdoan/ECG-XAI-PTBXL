"""Fixed R-relative windows approximate the clinical waves. They are not a wave delineation."""

import numpy as np
from scipy.signal import find_peaks

WINDOWS = ("P_win", "PR_win", "QRS_win", "ST_win", "T_win", "other")
WINDOW_MS = {"P_win": (-250, -120), "PR_win": (-120, -50), "QRS_win": (-50, 60),
             "ST_win": (60, 180), "T_win": (180, 400)}


def detect_r_peaks(x: np.ndarray, fs: float) -> np.ndarray:
    """Find prominent peaks of the summed absolute, per-lead median-centered signal."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"x: expected (leads, samples), got shape {x.shape}")
    if not x.shape[1]:
        return np.empty(0, dtype=np.int64)
    envelope = np.abs(x - np.median(x, axis=1, keepdims=True)).sum(axis=0)
    median = np.median(envelope)
    base = np.percentile(envelope, 99) - median
    if base == 0:
        base = envelope.max() - median
    if base == 0:
        return np.empty(0, dtype=np.int64)
    peaks, _ = find_peaks(envelope, distance=max(1, round(0.3 * fs)), prominence=0.35 * base)
    return peaks.astype(np.int64, copy=False)


def window_labels(peaks: np.ndarray, n_samples: int, fs: float) -> np.ndarray:
    """Assign half-open R-relative intervals in priority order across all beats."""
    other = WINDOWS.index("other")
    labels = np.full(n_samples, other, dtype=np.int64)
    for window in ("QRS_win", "ST_win", "PR_win", "T_win", "P_win"):
        start_ms, stop_ms = WINDOW_MS[window]
        start = round(start_ms * fs / 1000)
        stop = round(stop_ms * fs / 1000)
        label = WINDOWS.index(window)
        for peak in peaks:
            left = max(0, peak + start)
            right = min(n_samples, peak + stop)
            if left < right:
                interval = labels[left:right]
                interval[interval == other] = label
    return labels


def rr_quality(peaks: np.ndarray, fs: float) -> dict:
    """Return beat count, heart rate from mean RR, and the population RR coefficient of variation."""
    n_beats = len(peaks)
    if n_beats < 2:
        return {"n_beats": n_beats, "mean_hr_bpm": None, "rr_cv": None}
    intervals = np.diff(peaks)
    mean_rr = intervals.mean()
    return {"n_beats": n_beats, "mean_hr_bpm": float(60 * fs / mean_rr),
            "rr_cv": float(intervals.std(ddof=0) / mean_rr)}
