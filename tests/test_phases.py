"""Synthetic R-peak, window and RR oracles for the attribution atlas."""

import numpy as np
import pytest

from ecgxai.explainability.phases import WINDOW_MS, WINDOWS, detect_r_peaks, rr_quality, window_labels


def test_window_definitions():
    """Integer labels and half-open millisecond endpoints follow the stage 10 contract."""
    assert WINDOWS == ("P_win", "PR_win", "QRS_win", "ST_win", "T_win", "other")
    assert WINDOW_MS == {"P_win": (-250, -120), "PR_win": (-120, -50), "QRS_win": (-50, 60),
                         "ST_win": (60, 180), "T_win": (180, 400)}


def test_separated_windows():
    """Two isolated beats occupy 26, 14, 22, 24 and 44 samples, leaving 70 other."""
    labels = window_labels([40, 120], 200, 100)
    expected = np.full(200, 5)
    for offset in (0, 80):
        for label, (start, stop) in enumerate([(15, 28), (28, 35), (35, 46), (46, 58), (58, 80)]):
            expected[start + offset:stop + offset] = label
    assert np.issubdtype(labels.dtype, np.integer)
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(np.bincount(labels), [26, 14, 22, 24, 44, 70])


def test_overlapping_windows():
    """Global priority assigns samples 55, 60 and 65 to ST, T and PR and removes the second P."""
    labels = window_labels([40, 75], 200, 100)
    np.testing.assert_array_equal(labels[[55, 60, 65]], [3, 4, 1])
    assert (labels == 0).sum() == 13
    np.testing.assert_array_equal(labels, window_labels([75, 40], 200, 100))


def test_clipped_windows():
    """The first and last QRS reach the edges and out-of-range intervals claim no samples."""
    expected = np.full(200, 5)
    for start, stop, label in [(0, 11, 2), (11, 23, 3), (23, 45, 4), (170, 183, 0),
                               (183, 190, 1), (190, 200, 2)]:
        expected[start:stop] = label
    np.testing.assert_array_equal(window_labels([5, 195], 200, 100), expected)


def test_window_rounding():
    """At 50 Hz, offsets -12.5 and -2.5 round to -12 and -2 samples."""
    expected = np.repeat([5, 0, 1, 2, 3, 4], [18, 6, 4, 5, 6, 11])
    np.testing.assert_array_equal(window_labels([30], 50, 50), expected)


def test_regular_spikes():
    """Twelve synchronous spikes spaced 80 samples apart are all detected."""
    positions = np.arange(40, 921, 80)
    x = np.zeros((12, 1000))
    x[:, positions] = 5
    peaks = detect_r_peaks(x, 100)
    assert peaks.dtype == np.int64
    np.testing.assert_array_equal(peaks, positions)


def test_sparse_spikes():
    """The maximum-based threshold of 21 excludes the middle spike of envelope height 12."""
    x = np.zeros((12, 1000))
    x[:, 40:681:80] = 5
    x[:, 360] = 1
    np.testing.assert_array_equal(detect_r_peaks(x, 100), [40, 120, 200, 280, 440, 520, 600, 680])


def test_peak_envelope_and_distance():
    """Opposite polarities add after centering and a stronger nearby peak wins at 200 Hz."""
    x = np.tile([[9.0], [-7.0]], (1, 300))
    x[:, [30, 80, 170, 250]] += [[-5, 6, -4, 0], [5, -6, 4, 3]]
    np.testing.assert_array_equal(detect_r_peaks(x, 200), [80, 170, 250])


@pytest.mark.parametrize("n_samples", [1000, 0])
def test_flat_or_empty_signal(n_samples):
    """A flat or zero-length ECG yields an empty int64 vector."""
    peaks = detect_r_peaks(np.zeros((12, n_samples)), 100)
    assert peaks.shape == (0,)
    assert peaks.dtype == np.int64


@pytest.mark.parametrize("peaks, hr, cv", [
    ([], None, None), ([40], None, None), ([40, 120, 200], 75.0, 0.0),
    ([40, 120, 220], 200 / 3, 1 / 9),
])
def test_rr_quality(peaks, hr, cv):
    """Zero or one beat has no RR statistics, while two intervals determine HR and population CV."""
    expected = {"n_beats": len(peaks), "mean_hr_bpm": hr, "rr_cv": cv}
    assert rr_quality(peaks, 100) == pytest.approx(expected, abs=1e-9)
