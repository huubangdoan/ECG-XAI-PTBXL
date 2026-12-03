"""Contract tests for stage 11 perturbations and patient-weighted statistics."""

import json
import warnings
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import wilcoxon

from ecgxai.config import LEADS, SUPERCLASSES
from ecgxai.explainability import window_occlusion as core
from ecgxai.explainability.occlusion import MIN_PATIENTS
from ecgxai.explainability.phases import WINDOWS


def test_constants_and_columns():
    assert core.FILLS == ("zero", "interp")
    assert (core.N_CONTROLS, core.N_BOOT) == (5, 1000)
    assert core.PAIR_ROW_COLUMNS == (
        "ecg_id", "patient_id", "class", "kind", "target", "fill", "n_masked", "time_fraction",
        "logit0", "prob0", "drop_logit", "drop_prob", "control_drop_logit", "control_drop_prob",
        "control_overlap", "ig_share",
    )


@pytest.mark.parametrize(("row", "mask", "zero", "interp"), [
    ([1, 9, 9, 4], [False, True, True, False], [1, 0, 0, 4], [1, 2, 3, 4]),
    ([9, 9, 5, 7], [True, True, False, False], [0, 0, 5, 7], [5, 5, 5, 7]),
    ([1, 2, 9, 9], [False, False, True, True], [1, 2, 0, 0], [1, 2, 2, 2]),
    ([1, 2], [True, True], [0, 0], [0, 0]),
    ([1, 2], [False, False], [1, 2], [1, 2]),
])
def test_fill_masked(row, mask, zero, interp):
    signal = np.outer([1., 3.], row)
    for fill, expected in zip(core.FILLS, (zero, interp), strict=True):
        actual = core.fill_masked(signal, np.array(mask), fill)
        assert actual.dtype == np.float32 and not np.shares_memory(actual, signal)
        np.testing.assert_array_equal(actual, np.outer([1., 3.], expected))
        np.testing.assert_array_equal(signal, np.outer([1., 3.], row))
    with pytest.raises(ValueError):
        core.fill_masked(signal, np.array(mask), "unknown")


def test_control_masks_shifts_and_overlap():
    mask = np.array([True, True, False, False, False])
    rng = Mock()
    rng.integers.return_value = np.array([2, 1])
    controls, overlap = core.control_masks(mask, rng, n=2)
    rng.integers.assert_called_once_with(1, 5, size=2)
    np.testing.assert_array_equal(controls, [[0, 0, 1, 1, 0], [0, 1, 1, 0, 0]])
    assert controls.dtype == np.bool_
    np.testing.assert_array_equal(overlap, [0., .5])


@pytest.mark.parametrize("mask", [[], [True], [False, False]])
def test_control_masks_reject_ineligible_masks(mask):
    with pytest.raises(ValueError):
        core.control_masks(np.array(mask, dtype=bool), np.random.default_rng(7))


def test_perturbation_batch_order_values_and_determinism():
    labels = np.tile(np.arange(len(WINDOWS)), 3)
    t = len(labels)
    x = np.arange(1, len(LEADS) * t + 1, dtype=float).reshape(len(LEADS), t) ** 2
    batch, specs = core.perturbation_batch(x, labels, ecg_id=42, seed=13)
    repeat, repeat_specs = core.perturbation_batch(x, labels, ecg_id=42, seed=13)
    assert batch.shape == (85, 12, t) and batch.dtype == np.float32
    np.testing.assert_array_equal(batch, repeat)
    assert specs == repeat_specs
    assert len(specs) == 85
    assert specs[0] == dict(kind="original", target=None, fill=None, control=None, n_masked=0,
                            n_samples=t, overlap=None)
    np.testing.assert_array_equal(batch[0], x)
    pos = 1
    for fill in core.FILLS:
        for i, window in enumerate(WINDOWS):
            mask = labels == i
            shifts = np.random.default_rng([13, 42, i]).integers(1, t, size=5)
            for k, shift in enumerate([0, *shifts]):
                selected = np.roll(mask, shift)
                assert specs[pos] == dict(kind="control" if k else "window", target=window, fill=fill,
                                          control=k - 1 if k else None, n_masked=3, n_samples=t,
                                          overlap=(selected & mask).sum() / 3 if k else None)
                np.testing.assert_array_equal(batch[pos], core.fill_masked(x, selected, fill))
                pos += 1
    for i, lead in enumerate(LEADS):
        assert specs[pos] == dict(kind="lead", target=lead, fill="zero", control=None,
                                  n_masked=t, n_samples=t, overlap=None)
        expected = x.copy()
        expected[i] = 0
        np.testing.assert_array_equal(batch[pos], expected)
        pos += 1


def pair_inputs(labels):
    x = np.ones((len(LEADS), len(labels)))
    _, specs = core.perturbation_batch(x, np.array(labels), ecg_id=8, seed=3)
    logits = np.ones((len(specs), len(SUPERCLASSES)))
    logits[:, SUPERCLASSES.index("MI")] = np.linspace(2., -2., len(specs))
    shares = {f"share_{target}": (i + 1) / 200 for i, target in enumerate((*WINDOWS, *LEADS))}
    return specs, logits, dict(ecg_id=8, patient_id="A", cls="MI", ig_shares=shares)


@pytest.mark.parametrize("labels", [range(6), [2, 2]])
def test_pair_rows_drops_controls_and_coverage(labels):
    specs, logits, kwargs = pair_inputs(labels)
    rows = core.pair_rows(specs, logits, **kwargs)
    assert [(r["kind"], r["target"], r["fill"]) for r in rows] == [
        *(("window", w, f) for f in core.FILLS for w in WINDOWS), *(("lead", lead, "zero") for lead in LEADS)]
    values = logits[:, SUPERCLASSES.index("MI")]
    probs = expit(values)
    for r in rows:
        assert tuple(r) == core.PAIR_ROW_COLUMNS
        assert (r["ecg_id"], r["patient_id"], r["class"]) == (8, "A", "MI")
        assert r["logit0"] == values[0] and r["prob0"] == pytest.approx(probs[0])
        assert r["ig_share"] == kwargs["ig_shares"][f"share_{r['target']}"]
        matching = [i for i, s in enumerate(specs) if (s["fill"], s["target"]) == (r["fill"], r["target"])]
        if matching:
            i, *controls = matching
            assert r["n_masked"] == specs[i]["n_masked"]
            assert r["drop_logit"] == pytest.approx(values[0] - values[i])
            assert r["drop_prob"] == pytest.approx(probs[0] - probs[i])
        else:
            assert r["n_masked"] == 0
            assert np.isnan(r["drop_logit"]) and np.isnan(r["drop_prob"])
            controls = []
        assert r["time_fraction"] == r["n_masked"] / len(labels)
        if controls:
            assert r["control_drop_logit"] == pytest.approx(values[0] - values[controls].mean())
            assert r["control_drop_prob"] == pytest.approx(probs[0] - probs[controls].mean())
            assert r["control_overlap"] == pytest.approx(np.mean([specs[i]["overlap"] for i in controls]))
        else:
            assert all(np.isnan(r[k]) for k in ("control_drop_logit", "control_drop_prob", "control_overlap"))
    if len(set(labels)) == 1:
        assert [s["kind"] for s in specs] == ["original", "window", "window", *(["lead"] * 12)]


def test_pair_rows_validates_all_logits_and_shares():
    specs, logits, kwargs = pair_inputs([2, 2])
    for key, value in [("share_other", None), ("share_V6", np.nan), ("share_P_win", np.inf),
                       ("share_AVR", "missing")]:
        shares = kwargs["ig_shares"].copy()
        if value is None:
            del shares[key]
        else:
            shares[key] = value
        with pytest.raises(ValueError):
            core.pair_rows(specs, logits, **{**kwargs, "ig_shares": shares})
    for invalid in (np.nan, np.inf, -np.inf):
        logits[-1, -1] = invalid
        with pytest.raises(ValueError):
            core.pair_rows(specs, logits, **kwargs)


@pytest.mark.parametrize("t", [0, 1])
def test_reject_short_signal(t):
    x = np.zeros((len(LEADS), t))
    with pytest.raises(ValueError):
        core.fill_masked(x, np.zeros(t, dtype=bool), "zero")
    with pytest.raises(ValueError):
        core.perturbation_batch(x, np.zeros(t, dtype=int), ecg_id=8, seed=3)
    specs, logits, kwargs = pair_inputs([2, 2])
    for spec in specs:
        spec["n_samples"] = t
    with pytest.raises(ValueError):
        core.pair_rows(specs, logits, **kwargs)


def test_holm_step_down():
    assert core.holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])
    assert core.holm([.9, .8]) == [1., 1.]
    assert core.holm([]) == []


def test_rank_rho_filters_and_guards_constants():
    ig = np.arange(1, 7) / 10
    assert core.rank_rho(ig, range(1, 7)) == pytest.approx(1.)
    assert core.rank_rho([0, np.nan, 2, 1, 7], [3, 0, 1, 2, np.inf]) == pytest.approx(-1.)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(core.rank_rho(ig, np.ones(6)))
        assert np.isnan(core.rank_rho(np.ones(6), ig))
        assert np.isnan(core.rank_rho([1, 2, 3], [1, np.nan, 3]))


def measurement(ecg, patient, target, drop, *, control=0., time=.25, ig=0., fill="zero", cls="MI"):
    return {"ecg_id": ecg, "patient_id": patient, "class": cls,
            "kind": "lead" if target in LEADS else "window", "target": target, "fill": fill,
            "drop_logit": drop, "control_drop_logit": control, "time_fraction": time,
            "drop_prob": drop / 10, "control_drop_prob": control / 10, "ig_share": ig}


def test_summary_patient_means_eligibility_and_top_window():
    rows = [measurement(1, "A", WINDOWS[0], 3, control=2, time=.5),
            measurement(2, "A", WINDOWS[0], 4, control=1, time=.25),
            measurement(3, "B", WINDOWS[0], 0, time=.25),
            measurement(4, "C", WINDOWS[0], 100, control=np.inf),
            measurement(5, "D", WINDOWS[0], np.nan)]
    rows += [{**r, "target": WINDOWS[1]} for r in rows]
    rows += [measurement(1, "A", WINDOWS[2], 2, time=1.)]
    summary = core.summarize_window_occlusion(pd.DataFrame(rows), seed=7)
    json.dumps(summary, allow_nan=False)
    assert tuple(summary) == SUPERCLASSES
    group = summary["MI"]
    assert (group["n_pairs"], group["n_patients"]) == (5, 4)
    cell = group["windows"][WINDOWS[0]]["zero"]
    assert cell == pytest.approx(dict(n_pairs=3, n_patients=2, mean_time_fraction=.3125,
                                     mean_drop_logit=1.75, mean_control_drop_logit=.75,
                                     mean_excess_logit=1., mean_excess_per_time=3.5,
                                     mean_drop_prob=.175, mean_control_drop_prob=.075, frac_excess_gt0=2/3,
                                     ci_low=None, ci_high=None, wilcoxon_statistic=None,
                                     wilcoxon_p=None, p_holm=None))
    assert group["top_window"] == {"zero": WINDOWS[0], "interp": None}
    assert summary["NORM"]["n_pairs"] == summary["NORM"]["n_patients"] == 0
    empty = core.summarize_window_occlusion(pd.DataFrame(columns=core.PAIR_ROW_COLUMNS), seed=7)
    assert empty["MI"] == summary["NORM"]
    json.dumps(empty, allow_nan=False)


def test_summary_rank_agreement_worked_example():
    rows = []
    # With five finite positions these permutations give rho 0.5, 0.7 and -0.2.
    for ecg, patient, ranks in [(1, "A", [1, 3, 5, 2, 4]), (2, "A", [1, 2, 4, 5, 3]),
                                (3, "B", [2, 5, 4, 1, 3]), (4, "C", [1] * 5)]:
        for targets, fill in [(WINDOWS, "zero"), (WINDOWS, "interp"), (LEADS, "zero")]:
            for i, target in enumerate(targets):
                drop = ranks[i] if i < 5 else np.nan
                rows.append(measurement(ecg, patient, target, -drop if fill == "interp" else drop,
                                        control=np.nan, ig=i, fill=fill))
    ranks = core.summarize_window_occlusion(pd.DataFrame(rows), seed=7)["MI"]["rank_agreement"]
    for actual in (ranks["window"]["zero"], ranks["lead"]):
        assert actual == pytest.approx(dict(n_pairs=3, n_patients=2, median_rho=.5, mean_rho=.2,
                                            frac_rho_gt0=2/3, wilcoxon_statistic=None, wilcoxon_p=None))
    assert ranks["window"]["interp"]["mean_rho"] == pytest.approx(-.2)


def test_summary_bootstrap_wilcoxon_global_holm_and_determinism():
    rows = []
    values = np.arange(1., MIN_PATIENTS + 1)
    values[0] = -2.5
    for i, excess in enumerate(values):
        for cls, fill in [("MI", "zero"), ("NORM", "interp")]:
            rows.append(measurement(i, i, WINDOWS[1], excess, cls=cls, fill=fill))
            rows.append(measurement(i, i, WINDOWS[0], 0., cls=cls, fill=fill))
            for j, target in enumerate(LEADS):
                rows.append(measurement(i, i, target, j, ig=j, cls=cls, control=np.nan))
    # A second ECG for this patient must not add a second bootstrap or signed-rank observation.
    rows.append(measurement(100, 0, WINDOWS[1], values[0]))
    for j, target in enumerate(LEADS):
        rows.append(measurement(100, 0, target, -j, ig=j, control=np.nan))
    frame = pd.DataFrame(rows)
    summary = core.summarize_window_occlusion(frame, seed=11)
    assert summary == core.summarize_window_occlusion(frame, seed=11)
    stat, p = wilcoxon(values, alternative="greater")
    for cls, fill in [("MI", "zero"), ("NORM", "interp")]:
        cell = summary[cls]["windows"][WINDOWS[1]][fill]
        rng = np.random.default_rng([11, SUPERCLASSES.index(cls), 1, core.FILLS.index(fill)])
        draws = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(core.N_BOOT)]
        assert [cell["ci_low"], cell["ci_high"]] == pytest.approx(np.percentile(draws, [2.5, 97.5]))
        assert (cell["wilcoxon_statistic"], cell["wilcoxon_p"], cell["p_holm"]) == pytest.approx(
            [stat, p, 2 * p])
        zero = summary[cls]["windows"][WINDOWS[0]][fill]
        assert zero["ci_low"] == zero["ci_high"] == 0.
        assert zero["wilcoxon_statistic"] is zero["wilcoxon_p"] is zero["p_holm"] is None
        rank = summary[cls]["rank_agreement"]["lead"]
        patient_rhos = np.ones(MIN_PATIENTS)
        if cls == "MI":
            patient_rhos[0] = 0.
        assert [rank["wilcoxon_statistic"], rank["wilcoxon_p"]] == pytest.approx(
            wilcoxon(patient_rhos, alternative="greater"))
    json.dumps(summary, allow_nan=False)


def test_summary_threshold_counts_eligible_patients_and_skips_zero_rhos():
    rows = []
    for patient in range(MIN_PATIENTS):
        for i, (window, drop) in enumerate(zip(WINDOWS[:4], (2., 4., 1., 3.), strict=True)):
            # All pairs have rho zero. One patient has raw drops but lacks eligible controls.
            control = .5 if patient else np.nan
            rows.append(measurement(patient, patient, window, drop, control=control, ig=i))
    summary = core.summarize_window_occlusion(pd.DataFrame(rows), seed=1)["MI"]
    rank = summary["rank_agreement"]["window"]["zero"]
    assert rank["n_pairs"] == rank["n_patients"] == MIN_PATIENTS
    assert rank["mean_rho"] == rank["frac_rho_gt0"] == 0.
    assert rank["wilcoxon_statistic"] is rank["wilcoxon_p"] is None
    for window in WINDOWS[:4]:
        cell = summary["windows"][window]["zero"]
        assert cell["n_pairs"] == cell["n_patients"] == MIN_PATIENTS - 1
        assert cell["ci_low"] is cell["ci_high"] is cell["wilcoxon_p"] is cell["p_holm"] is None
