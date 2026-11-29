"""Positive attribution, beat alignment and patient bootstrap oracles for the atlas."""

import numpy as np
import pytest

from ecgxai.config import LEADS
from ecgxai.explainability.atlas import beat_profile, enrichment, pair_shares, patient_ratio
from ecgxai.explainability.phases import WINDOWS, window_labels


def test_v1_qrs_shares():
    """All positive IG lies in V1/QRS, across 132 of the 1,000 samples."""
    peaks = np.arange(40, 921, 80)
    labels = window_labels(peaks, 1000, 100)
    attribution = np.zeros((12, 1000))
    for peak in peaks:
        attribution[6, peak - 5:peak + 6] = 1
    result = pair_shares(attribution, labels)
    expected_cell = np.zeros((12, 6))
    expected_cell[6, 2] = 1
    np.testing.assert_array_equal(result["cell"], expected_cell)
    for lead in LEADS:
        assert result[f"share_{lead}"] == int(lead == "V1")
    for window in WINDOWS:
        assert result[f"share_{window}"] == int(window == "QRS_win")
    assert result["time_QRS_win"] == pytest.approx(0.132, abs=1e-9)


def test_signed_shares():
    """Only the positive sample contributes mass, while both samples contribute time."""
    attribution = np.zeros((12, 2))
    attribution[0, 0], attribution[1, 1] = -5, 1
    result = pair_shares(attribution, [0, 2])
    assert (result["share_I"], result["share_P_win"]) == (0, 0)
    assert (result["share_II"], result["share_QRS_win"]) == (1, 1)
    assert (result["time_P_win"], result["time_QRS_win"]) == (0.5, 0.5)
    assert pair_shares(-np.abs(attribution), [0, 2]) is None


@pytest.mark.parametrize("seed", range(8))
def test_share_marginals(seed):
    """Random nonnegative mass sums to one and its cell marginals match both axes."""
    rng = np.random.default_rng(seed)
    attribution = rng.random((12, 157))
    labels = rng.integers(6, size=157)
    result = pair_shares(attribution, labels)
    leads = [result[f"share_{lead}"] for lead in LEADS]
    windows = [result[f"share_{window}"] for window in WINDOWS]
    assert sum(windows) == pytest.approx(1, abs=1e-9)
    assert result["cell"].sum(axis=0) == pytest.approx(windows, abs=1e-9)
    assert result["cell"].sum(axis=1) == pytest.approx(leads, abs=1e-9)
    total = attribution.sum()
    assert leads == pytest.approx(attribution.sum(axis=1) / total, abs=1e-9)
    for index, window in enumerate(WINDOWS):
        mask = labels == index
        assert windows[index] == pytest.approx(attribution[:, mask].sum() / total, abs=1e-9)
        assert result[f"time_{window}"] == pytest.approx(np.count_nonzero(mask) / 157, abs=1e-9)


def test_profile_complete_windows():
    """Only R=100 has a complete window, with its impulse at index 30 of 80."""
    attribution = np.zeros((12, 1000))
    attribution[0, [10, 100, 990]] = 1
    expected = np.zeros(80)
    expected[30] = 1
    np.testing.assert_array_equal(beat_profile(attribution, [10, 100, 990], 100), expected)
    assert beat_profile(attribution, [10, 990], 100) is None
    attribution.fill(0)
    attribution[0, 500] = 1
    assert beat_profile(attribution, [10, 100, 990], 100) is None


def test_profile_relative_mass():
    """Two beats with positive masses 1 and 3 give 0.25 at R and 0.75 ten samples later."""
    attribution = np.zeros((12, 1000))
    attribution[0, 100], attribution[1, 310], attribution[2, 100] = 1, 3, -5
    expected = np.zeros(80)
    expected[[30, 40]] = [0.25, 0.75]
    np.testing.assert_array_equal(beat_profile(attribution, [100, 300], 100), expected)


def test_profile_overlap():
    """A sample shared by two complete windows contributes once at each aligned offset."""
    attribution = np.ones((1, 100))
    attribution[:, :50] = 0
    attribution[:, 51:] = 0
    expected = np.zeros(80)
    expected[[30, 50]] = 0.5
    np.testing.assert_array_equal(beat_profile(attribution, [30, 50], 100), expected)


def test_patient_ratio_resampling():
    """A,A,B contributes A twice, giving 1.75, and zero sampled time gives no ratio."""
    assert patient_ratio([0.3, 0.1], [0.1, 0.2], [0, 0, 1]) == pytest.approx(1.75, abs=1e-9)
    assert patient_ratio([0.3, 0.1], [0, 0.2], [0, 0]) is None


def test_uniform_enrichment():
    """Uniform IG yields enrichment one in each occupied window, including other."""
    results = [pair_shares(np.ones((12, 200)), window_labels(peaks, 200, 100))
               for peaks in ([40, 120], [5, 195])]
    for window in WINDOWS:
        shares = [result[f"share_{window}"] for result in results]
        times = [result[f"time_{window}"] for result in results]
        result = enrichment(shares, times, [1, 2], rng=np.random.default_rng(7))
        assert result["mean"] == pytest.approx(1, abs=1e-9)


def test_ratio_of_patient_means():
    """Two patients with equal shares and unequal times give 20/21."""
    result = enrichment([0.1, 0.1], [0.01, 0.20], ["A", "B"], rng=np.random.default_rng(7))
    assert result["mean"] == pytest.approx(20 / 21, abs=1e-9)


def test_equal_patient_weight():
    """Patient A's two ECGs carry the same total weight as patient B's one, yielding 2."""
    result = enrichment([0.2, 0.1, 0.4], [0.1] * 3, ["A", "B", "A"], rng=np.random.default_rng(7))
    assert result == {"mean": pytest.approx(2, abs=1e-9), "n_pairs": 3, "n_patients": 2,
                      "ci_low": None, "ci_high": None}


@pytest.mark.parametrize("count, time, mean", [(0, 1, None), (1, 1, 0.5), (10, 0, None)])
def test_empty_single_and_zero_time(count, time, mean):
    """No pairs or all-zero time gives no estimate, and a single patient has no CI."""
    result = enrichment([0.5] * count, [time] * count, np.arange(count), rng=np.random.default_rng(7))
    assert result == {"mean": mean, "ci_low": None, "ci_high": None, "n_pairs": count, "n_patients": count}


def test_bootstrap_zero_time_draws():
    """Seed 7 draws BB, BB, BB, BA, AA; finite ratios 2, 2, 2, 4 have upper percentile 3.85."""
    result = enrichment([0.2, 0.2], [0, 0.1], ["A", "B"], rng=np.random.default_rng(7),
                        n_boot=5, min_patients=2)
    assert result == {"mean": 4, "ci_low": 2, "ci_high": pytest.approx(3.85, abs=1e-9),
                      "n_pairs": 2, "n_patients": 2}


def test_seeded_patient_ci():
    """Twelve distinct patient shares and times yield a reproducible finite CI around the mean."""
    shares = np.arange(1, 13) / 20
    times = np.arange(12, 0, -1) / 20
    patients = np.arange(12)
    first = enrichment(shares, times, patients, rng=np.random.default_rng(7))
    assert first == enrichment(shares, times, patients, rng=np.random.default_rng(7))
    assert first["mean"] == pytest.approx(1, abs=1e-9)
    assert np.isfinite([first["ci_low"], first["ci_high"]]).all()
    assert first["ci_low"] < first["mean"] < first["ci_high"]
