"""Stage 10 oracles for detection, eligibility and patient-weighted cohort estimates."""

from collections import Counter
from itertools import product

import numpy as np
import pandas as pd
import pytest

from ecgxai.config import LEADS, SUPERCLASSES
from ecgxai.explainability.atlas import PAIR_COLUMNS, atlas_tables, enrichment
from ecgxai.explainability.phases import WINDOWS, window_labels

INPUT = ("ecg_id", "patient_id", "class", "prob", "is_true_positive")
COHORTS = ("predicted", "true_positive")
PEAKS = np.arange(40, 921, 80)


def signal(peaks):
    x = np.zeros((12, 1000))
    x[:, peaks] = 5.0
    return x


def impulses(lead, samples):
    a = np.zeros((12, 1000))
    a[lead, samples] = 1.0
    return a


def qrs_a(lead=0):
    return impulses(lead, PEAKS[:, None] + np.arange(-5, 6))


@pytest.fixture
def inputs():
    pairs = pd.DataFrame([
        (1, "P1", "NORM", 0.91, True), (2, "P1", "NORM", 0.82, True),
        (3, "P2", "NORM", 0.73, False), (4, "P3", "MI", 0.64, True),
        (1, "P1", "CD", 0.55, False), (2, "P1", "HYP", 0.46, True),
    ], columns=INPUT)
    signals = {i: signal(PEAKS if i != 4 else [100, 500]) for i in range(1, 6)}
    attrs = {(1, "NORM"): qrs_a(), (2, "NORM"): qrs_a(), (3, "NORM"): impulses(1, PEAKS),
             (4, "MI"): impulses(0, 100), (1, "CD"): -np.ones((12, 1000)), (2, "HYP"): impulses(0, 5)}
    return pairs, signals, attrs


def run(pairs, signals, attrs, *, ids=None, seed=7):
    return atlas_tables(pairs, list(signals) if ids is None else ids, signals.__getitem__,
                        lambda i, cls: attrs[i, cls], fs=100, seed=seed)


@pytest.fixture
def atlas(inputs):
    return run(*inputs)


def test_detection_and_loader_counts(inputs):
    """Four of five indexed ECGs have 12 beats, including one ECG without a pair."""
    pairs, signals, attrs = inputs
    x_calls, a_calls = Counter(), Counter()

    def load_x(i):
        x_calls[i] += 1
        return signals[i]

    def load_a(i, cls):
        a_calls[i, cls] += 1
        return attrs[i, cls]

    result = atlas_tables(pairs, list(signals), load_x, load_a, fs=100, seed=7)
    assert result.detection == {"n_indexed_ecgs": 5, "share_ge3_beats": 0.8, "median_hr_bpm": 75.0}
    assert x_calls == dict.fromkeys(signals, 1)
    assert a_calls == dict.fromkeys(attrs, 1)


def test_pair_table(atlas):
    """Six input predictions retain their probabilities in ECG then superclass order."""
    pairs = atlas.pairs
    shares = [f"share_{key}" for key in (*LEADS, *WINDOWS)]
    times = [f"time_{w}" for w in WINDOWS]
    assert list(pairs) == [*INPUT, "n_beats", "mean_hr_bpm", "rr_cv", *shares, *times]
    assert list(pairs[["ecg_id", "class"]].itertuples(index=False, name=None)) == [
        (1, "NORM"), (1, "CD"), (2, "NORM"), (2, "HYP"), (3, "NORM"), (4, "MI")]
    assert pairs["prob"].tolist() == [0.91, 0.55, 0.82, 0.46, 0.73, 0.64]
    assert pairs["n_beats"].tolist() == [12, 12, 12, 12, 12, 2]
    assert pairs["mean_hr_bpm"].tolist() == [75, 75, 75, 75, 75, 15]
    assert (pairs["rr_cv"] == 0).all()
    assert pairs.loc[1, shares + times].isna().all()
    assert pairs.loc[3, ["share_I", "share_other"]].tolist() == [1.0, 1.0]


def test_norm_shares_and_enrichment(atlas):
    """P1 and P2 each carry half the mass, entirely within 132 QRS samples."""
    norm = atlas.groups["predicted"]["NORM"]
    assert (norm["n_pairs"], norm["n_patients"]) == (3, 2)
    lead = norm["lead"]
    assert lead["n_pairs"] == 3 and lead["n_patients"] == 2
    assert lead["top3"] == ["I", "II", "III"]
    assert lead["share"] == {name: 0.5 if name in ("I", "II") else 0.0 for name in LEADS}
    tp = atlas.groups["true_positive"]["NORM"]["lead"]
    assert (tp["share"]["I"], tp["n_pairs"], tp["n_patients"]) == (1.0, 2, 1)
    cells = atlas.cells.loc[(atlas.cells["cohort"] == "predicted") & (atlas.cells["class"] == "NORM")]
    expected = [0.5 if w == "QRS_win" and lead in ("I", "II") else 0.0
                for lead, w in product(LEADS, WINDOWS)]
    assert cells["mean_share"].tolist() == expected
    assert (cells["n_pairs"] == 3).all() and (cells["n_patients"] == 2).all()
    assert norm["enrichment"]["QRS_win"] == {
        "mean": pytest.approx(1 / 0.132, abs=1e-9), "ci_low": None, "ci_high": None,
        "n_pairs": 3, "n_patients": 2}


@pytest.mark.parametrize("ids", [[1, "P2"], [True, False], [1j, 2j]])
def test_invalid_patient_id_types(inputs, ids):
    pairs, signals, attrs = inputs
    pairs = pairs.iloc[:2].assign(patient_id=pd.Series(ids, dtype=object))
    with pytest.raises(ValueError, match="^pairs: patient_id must be all numbers or all strings$"):
        run(pairs, signals, attrs)


@pytest.mark.parametrize("ids", [[2**53, 1], [2**53 + 1, 0.5], [-(2**53), 1]])
def test_patient_id_beyond_float_precision(inputs, ids):
    """IDs at or above 2**53 in magnitude could merge or round in the float key, so they are rejected."""
    pairs, signals, attrs = inputs
    pairs = pairs.iloc[:2].assign(patient_id=pd.Series(ids, dtype=object))
    with pytest.raises(ValueError, match="smaller than 2\\*\\*53"):
        run(pairs, signals, attrs)


def test_equivalent_numeric_patient_ids(inputs):
    pairs, signals, attrs = inputs
    pairs = pairs.iloc[:3].assign(patient_id=pd.Series([1, 1.0, 2], dtype=object), is_true_positive=True)
    attrs[3, "NORM"] = qrs_a(1)
    atlas = run(pairs, signals, attrs)
    assert atlas.pairs["patient_id"].tolist() == [1, 1.0, 2]
    for cohort in COHORTS:
        norm = atlas.groups[cohort]["NORM"]
        assert norm["lead"]["n_patients"] == 2
        assert norm["lead"]["share"]["I"] == norm["lead"]["share"]["II"] == 0.5
        assert norm["enrichment"]["QRS_win"]["n_patients"] == 2


def test_string_patient_ids_match_numeric_ids(inputs):
    pairs, signals, attrs = inputs
    pairs = pairs.iloc[:2]
    attrs[2, "NORM"] = qrs_a(1)
    strings = run(pairs.assign(patient_id=["b", "a"]), signals, attrs)
    numbers = run(pairs.assign(patient_id=[2, 1]), signals, attrs)
    assert strings.pairs["patient_id"].tolist() == ["b", "a"]
    assert numbers.pairs["patient_id"].tolist() == [2, 1]
    pd.testing.assert_frame_equal(strings.pairs.drop(columns="patient_id"),
                                  numbers.pairs.drop(columns="patient_id"))
    pd.testing.assert_frame_equal(strings.cells, numbers.cells)
    pd.testing.assert_frame_equal(strings.beat_profile, numbers.beat_profile)
    assert strings.groups == numbers.groups
    assert strings.detection == numbers.detection


def test_norm_profiles(atlas):
    """The predicted R bin gets 6/11 and each neighboring QRS bin gets 1/22."""
    for cohort, n_pairs, n_patients in [("predicted", 3, 2), ("true_positive", 2, 1)]:
        rows = atlas.beat_profile.loc[(atlas.beat_profile["class"] == "NORM")
                                      & (atlas.beat_profile["cohort"] == cohort)]
        expected = np.zeros(80)
        if cohort == "predicted":
            expected[25:36] = 1 / 22
            expected[30] = 6 / 11
        else:
            expected[25:36] = 1 / 11
        assert rows["mean_share"].to_numpy() == pytest.approx(expected, abs=1e-9)
        assert rows["offset_ms"].tolist() == list(range(-300, 500, 10))
        assert (rows["n_pairs"] == n_pairs).all() and (rows["n_patients"] == n_patients).all()
        assert atlas.groups[cohort]["NORM"]["profile"] == {"n_pairs": n_pairs, "n_patients": n_patients}


def test_independent_eligibility(atlas):
    """MI retains its R impulse, CD has no positive mass, HYP lies outside complete beats."""
    for cohort in COHORTS:
        mi = atlas.groups[cohort]["MI"]
        assert mi["n_few_beats"] == 1 and mi["lead"]["n_pairs"] == 1
        assert mi["window"] == {"n_pairs": 0, "n_patients": 0}
        assert mi["profile"] == {"n_pairs": 1, "n_patients": 1}
        assert all(mi["enrichment"][w]["mean"] is None for w in WINDOWS)
        profile = atlas.beat_profile
        rows = profile.loc[(profile["class"] == "MI") & (profile["cohort"] == cohort)]
        assert rows["mean_share"].tolist() == [float(ms == 0) for ms in range(-300, 500, 10)]
        hyp = atlas.groups[cohort]["HYP"]
        assert hyp["n_no_profile"] == 1 and hyp["lead"]["share"]["I"] == 1.0
        assert hyp["window"] == {"n_pairs": 1, "n_patients": 1}
    cd = atlas.groups["predicted"]["CD"]
    assert cd["n_zero_mass"] == cd["n_no_profile"] == 1
    assert cd["lead"] == {"n_pairs": 0, "n_patients": 0, "share": dict.fromkeys(LEADS), "top3": []}
    assert atlas.groups["true_positive"]["CD"]["n_pairs"] == 0
    assert all(atlas.groups[c]["STTC"]["n_pairs"] == 0 for c in COHORTS)


def test_dense_tables_and_empty_groups(atlas):
    """All 720 cells and 800 offsets exist, including MI's 144 ineligible cells."""
    assert len(atlas.cells) == 720
    assert len(atlas.beat_profile) == 800
    for table, dims, axes, empty in [
        (atlas.cells, ["lead", "window"], (LEADS, WINDOWS), ["CD", "STTC", "MI"]),
        (atlas.beat_profile, ["offset_ms"], (range(-300, 500, 10),), ["CD", "STTC", "HYP"]),
    ]:
        keys = ["cohort", "class", *dims]
        assert list(table) == [*keys, "mean_share", "n_pairs", "n_patients"]
        assert list(table[keys].itertuples(index=False, name=None)) == list(product(
            COHORTS, SUPERCLASSES, *axes))
        rows = table.loc[table["class"].isin(empty)]
        assert rows["mean_share"].isna().all()
        assert (rows[["n_pairs", "n_patients"]] == 0).all().all()


@pytest.mark.parametrize("n_pairs", [0, 1])
def test_pair_dtypes_with_empty_cohort(inputs, n_pairs):
    """Boolean TP flags and float metrics keep their types even with zero predicted or TP pairs."""
    pairs, signals, attrs = inputs
    pairs = pairs.iloc[:n_pairs].assign(is_true_positive=False)
    result = run(pairs, signals, attrs).pairs
    assert tuple(result.columns) == PAIR_COLUMNS
    assert len(result) == n_pairs
    assert result["is_true_positive"].dtype == bool
    metrics = result.drop(columns=["ecg_id", "patient_id", "class", "is_true_positive"])
    assert all(pd.api.types.is_float_dtype(dtype) for dtype in metrics.dtypes)
    if n_pairs:
        assert pd.api.types.is_integer_dtype(result["ecg_id"])


def test_detection_without_pairs(inputs):
    """The two-beat ECG gives 15 bpm and the flat ECG gives no defined HR."""
    pairs = inputs[0].iloc[:0]
    flat = np.zeros((12, 1000))
    result = run(pairs, {"a": signal([100, 500]), "b": flat}, {})
    assert result.pairs.empty
    assert result.detection == {"n_indexed_ecgs": 2, "share_ge3_beats": 0.0, "median_hr_bpm": 15.0}
    assert result.cells["mean_share"].isna().all() and result.beat_profile["mean_share"].isna().all()
    assert run(pairs, {"b": flat}, {}).detection["median_hr_bpm"] is None


@pytest.mark.parametrize("case", ["empty_ids", "duplicate_ids", "unknown_ecg", "duplicate_pair",
                                  "unknown_class", "missing_patient", "conflicting_patients"])
def test_invalid_membership(case, inputs):
    """Each malformed index or pair membership raises ValueError."""
    pairs, signals, attrs = inputs
    ids = list(signals)
    if case == "empty_ids":
        ids = []
    elif case == "duplicate_ids":
        ids.append(5)
    elif case == "unknown_ecg":
        ids.remove(1)
    elif case == "duplicate_pair":
        pairs = pd.concat([pairs, pairs.iloc[[0]]])
    elif case == "unknown_class":
        pairs.loc[0, "class"] = "X"
    elif case == "missing_patient":
        pairs.loc[0, "patient_id"] = None
    else:
        pairs.loc[0, "patient_id"] = "P9"
    with pytest.raises(ValueError):
        run(pairs, signals, attrs, ids=ids)


@pytest.mark.parametrize("case", ["mismatch", "signal_shape", "signal_nan", "attribution_nan"])
def test_invalid_arrays(case, inputs):
    """Invalid arrays identify ECG 5 for signals and the pair (2, HYP) for IG."""
    pairs, signals, attrs = inputs
    if case == "mismatch":
        attrs[2, "HYP"] = np.zeros((12, 999))
    elif case == "signal_shape":
        signals[5] = np.zeros((11, 1000))
    elif case == "signal_nan":
        signals[5][0, 0] = np.nan
    else:
        attrs[2, "HYP"][0, 0] = np.nan
    with pytest.raises(ValueError, match="5" if case.startswith("signal") else r"(?=.*2)(?=.*HYP)"):
        run(pairs, signals, attrs)


def test_complex_attribution_rejected(inputs):
    pairs, signals, attrs = inputs
    attribution = attrs[2, "HYP"].astype(complex)
    attribution.imag[0, 0] = np.nan
    attrs[2, "HYP"] = attribution
    with pytest.raises(ValueError, match="attribution for ECG 2, HYP"):
        run(pairs, signals, attrs)


@pytest.mark.parametrize("dtype", [bool, object, str])
def test_non_numeric_signal_dtype_rejected(inputs, dtype):
    pairs, signals, attrs = inputs
    signals[5] = signals[5].astype(dtype)
    with pytest.raises(ValueError, match="signal for ECG 5"):
        run(pairs, signals, attrs)


@pytest.fixture
def bootstrap_inputs():
    ids = range(12)
    other = window_labels(PEAKS, 1000, 100) == WINDOWS.index("other")
    attrs = {}
    for k in ids:
        a = qrs_a()
        a[0, other] = (k + 1) / 10
        attrs[k, "NORM"] = a
    pairs = pd.DataFrame([(k, k, "NORM", 0.91, True) for k in ids], columns=INPUT)
    return pairs, dict.fromkeys(ids, signal(PEAKS)), attrs


def test_seeded_enrichment(bootstrap_inputs):
    """Twelve patient means give the A1 interval from stream [seed, 0, 0, 2]."""
    result = run(*bootstrap_inputs, seed=7)
    pairs = result.pairs
    actual = result.groups["predicted"]["NORM"]["enrichment"]["QRS_win"]
    assert actual == enrichment(pairs["share_QRS_win"], pairs["time_QRS_win"], pairs["patient_id"],
                                rng=np.random.default_rng([7, 0, 0, 2]))
    assert np.isfinite([actual["ci_low"], actual["ci_high"]]).all() and actual["ci_low"] < actual["ci_high"]
    changed = run(*bootstrap_inputs, seed=8).groups["predicted"]["NORM"]["enrichment"]["QRS_win"]
    assert (actual["ci_low"], actual["ci_high"]) != (changed["ci_low"], changed["ci_high"])


def test_patient_bootstrap_is_row_order_independent(bootstrap_inputs):
    """Reversing or shuffling pairs preserves every estimate and the A1 interval for the original IDs."""
    pairs, signals, attrs = bootstrap_inputs
    baseline = run(*bootstrap_inputs, seed=7)
    expected = enrichment(
        baseline.pairs["share_QRS_win"], baseline.pairs["time_QRS_win"], pairs["patient_id"],
        rng=np.random.default_rng([7, 0, 0, 2]))
    for reordered in (pairs.iloc[::-1], pairs.iloc[np.random.default_rng(0).permutation(len(pairs))]):
        result = run(reordered, signals, attrs, seed=7)
        assert result.groups["predicted"]["NORM"]["enrichment"]["QRS_win"] == expected
        assert result.groups == baseline.groups
        for name in ("pairs", "cells", "beat_profile"):
            pd.testing.assert_frame_equal(getattr(result, name), getattr(baseline, name), check_exact=True)


def test_repeatability(bootstrap_inputs):
    """Fixed inputs and seed reproduce all three frames and both dictionaries."""
    first, second = run(*bootstrap_inputs), run(*bootstrap_inputs)
    for name in ("pairs", "cells", "beat_profile"):
        pd.testing.assert_frame_equal(getattr(first, name), getattr(second, name))
    assert first.groups == second.groups and first.detection == second.detection
