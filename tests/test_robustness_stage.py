"""Stage 13 contracts on generated ECGs and hand-checkable patient draws."""

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from sklearn.metrics import roc_auc_score
from test_occlusion import config_file, publish_toy_run

from ecgxai.config import SUPERCLASSES, load_config
from ecgxai.evaluation import robustness as stage
from ecgxai.evaluation.evaluate import evaluate_run
from ecgxai.evaluation.thresholds import DEFAULT_GRID, write_thresholds
from ecgxai.explainability import cli
from ecgxai.io_utils import atomic_write_csv, atomic_write_json, read_json, sha256_file


@pytest.mark.parametrize(("key", "bad"), [
    ("typo", 1), ("split", "val"), ("additive_kinds", ["static", "static"]),
    ("additive_kinds", ["lead_dropout"]), ("snr_db", [6, 6.0]), ("snr_db", [np.inf]),
    ("dropout_leads", [3.0]), ("dropout_leads", [12]), ("dropout_leads", [3, 3]),
    ("n_bootstrap", 0), ("attribution_pairs_per_class", False), ("seed", -1), ("batch_size", 1.5),
])
def test_config_errors(tmp_path, key, bad):
    node = yaml.safe_load(stage.DEFAULT_CONFIG.read_text())
    node["robustness"][key] = bad
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(node))
    with pytest.raises(ValueError, match=key):
        stage.load_config(path)


def test_conditions_and_flips():
    cfg = stage.load_config(stage.DEFAULT_CONFIG)
    assert stage.conditions(cfg) == [("clean", None),
                                     *((k, s) for k in ("baseline_wander", "static", "burst")
                                       for s in (24, 18, 12, 6, 0)),
                                     *(("lead_dropout", k) for k in (1, 3, 6))]
    clean = np.array([[.9, .2], [.4, .6], [.7, .1]])
    noisy = np.array([[.3, .2], [.6, .6], [.7, .4]])
    flips, delta = stage.stability(clean, noisy, np.array([.5, .5]))
    assert flips.mean() == pytest.approx(2 / 6)
    assert flips.mean(axis=0) == pytest.approx([2 / 3, 0])
    assert delta.mean() == pytest.approx(1.1 / 6)


def test_shared_patient_bootstrap():
    patients = np.array([11, 11, 12, 13, 11, 12, 13, 13])
    y = np.tile([[0], [1], [1], [0]], (2, 5))
    p = np.tile(np.array([.1, .3, .2, .9, .2, .6, .4, .5])[:, None], (1, 5))
    first = np.arange(8) < 4
    estimates = []
    rng = np.random.default_rng(3)
    repeated = False
    for _ in range(32):
        draw = rng.choice([11, 12, 13], 3)
        repeated |= len(set(draw)) < 3
        scores = []
        for mask in (first, ~first):
            rows = np.concatenate([np.flatnonzero(mask & (patients == i)) for i in draw])
            if len(np.unique(y[rows, 0])) == 2:
                scores.append(roc_auc_score(y[rows, 0], p[rows, 0]))
        if len(scores) == 2:
            estimates.append(scores[1] - scores[0])
    assert repeated and 16 <= len(estimates) < 32
    result = stage.paired_bootstrap(y, p, p, patients, np.full(5, .5), first, ~first,
                                    n_draws=32, seed=3, auc_only=True)
    assert result["valid_draws"] == len(estimates)
    assert result["delta_macro_auroc_ci"] == pytest.approx(np.percentile(estimates, [2.5, 97.5]))


def test_weighted_metrics_match_explicit_repeats_with_ties():
    rng = np.random.default_rng(8)
    y = rng.integers(2, size=(20, 5))
    clean = rng.integers(3, size=y.shape) / 2
    noisy = rng.integers(3, size=y.shape) / 2
    cutoffs = np.array([0, .2, .4, .8, 1])
    w = rng.integers(4, size=len(y))
    rows = np.repeat(np.arange(len(y)), w)
    expected = stage._point_metrics(y[rows], clean[rows], noisy[rows], cutoffs)
    actual = stage._BootstrapArm(y, noisy, clean, cutoffs, False).score(w)
    assert actual == pytest.approx(expected)


def test_quality_groups_and_sparse_draws():
    # Thirty patients each contribute one clean and one flagged record.
    patients = np.tile(np.arange(30), 2)
    flagged = np.arange(60) >= 30
    meta = pd.DataFrame({f: (flagged if f == stage.FLAGS[0] else False) for f in stage.FLAGS})
    masks = stage.quality_masks(meta)
    y = np.tile((patients % 2)[:, None], (1, 5))
    prob = np.where(flagged[:, None], 1 - y, y).astype(float)
    table = stage._quality_table(y, prob, patients, np.full(5, .5), masks,
                                 {"n_bootstrap": 16, "seed": 17}).set_index("group")
    for group in ("any", stage.FLAGS[0]):
        row = table.loc[group]
        assert row.n_ecgs == row.n_patients == row.patients_shared_with_none == 30
        assert row.valid_draws == 16 and row.macro_auroc == 0 and row.support_NORM == 15
        assert row.delta_macro_auroc == row.delta_macro_auroc_ci_low == row.delta_macro_auroc_ci_high == -1
    assert table.at["none", "delta_macro_auroc"] == 0
    small = np.arange(60) < 2
    # Seed 0 draws the same patient twice. Neither class value can be recovered by weighting.
    boot = stage.paired_bootstrap(y, prob, prob, patients, np.full(5, .5), small, small,
                                  n_draws=1, seed=0, auc_only=True)
    assert boot["valid_draws"] == 0 and boot["macro_auroc_ci"] == [None, None]


@pytest.mark.parametrize("value", [1, 0, "true", "FALSE", "1", None])
def test_strict_flags(value):
    meta = pd.DataFrame({col: [True, "False", value] for col in stage.FLAGS})
    with pytest.raises(ValueError, match=stage.FLAGS[0]):
        stage.quality_masks(meta)


@pytest.fixture
def toy(training_data, tmp_path):
    paths = publish_toy_run(training_data, tmp_path)
    evaluate_run(paths.root, training_data, splits=["test"])
    write_thresholds(paths.thresholds, dict.fromkeys(SUPERCLASSES, 0.0), DEFAULT_GRID,
                     checkpoint_sha256=sha256_file(paths.best_checkpoint))
    path = tmp_path / "robustness.yaml"
    node = yaml.safe_load(stage.DEFAULT_CONFIG.read_text())
    node["robustness"].update(n_bootstrap=8, snr_db=[6], dropout_leads=[3], attribution_pairs_per_class=1)
    path.write_text(yaml.safe_dump(node))
    return paths, training_data, config_file(tmp_path), path


KINDS = ("conditions", "quality", "attribution_pairs", "robustness", "examples", "summary")


def test_cli_publication_and_repeatability(toy, monkeypatch):
    paths, data, explain, config = toy
    files = [paths.robustness("test", k) for k in KINDS]
    files[-1].parent.rmdir()  # Existing runs predate the stage 13 directory.
    writes = []

    def observe(writer):
        def wrapped(path, value):
            assert not files[-1].exists()
            writes.append(path)
            writer(path, value)
        return wrapped

    for name in ("atomic_write_csv", "atomic_write_bytes", "atomic_write_json"):
        monkeypatch.setattr(stage, name, observe(getattr(stage, name)))
    args = ["noise-robustness", "--data-config", str(data), "--explain-config", str(explain),
            "--robustness-config", str(config), "--run-dir", str(paths.root), "--device", "cpu"]
    assert cli.main(args) == 0
    tables = [p.read_bytes() for p in files[:3]]
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert cli.main(args) == 0
    assert tables == [p.read_bytes() for p in files[:3]]
    assert writes == files * 2
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in files[3:5])
    summary = read_json(files[-1])
    assert summary["tf32"] is False and summary["max_abs_prob_diff"] <= 1e-3
    assert len(summary["per_condition_seconds"]) == 5
    cond, quality, pairs = (pd.read_csv(p) for p in files[:3])
    assert cond.kind.tolist() == ["clean", "baseline_wander", "static", "burst", "lead_dropout"]
    assert cond.iloc[0].flip_rate == cond.iloc[0].mean_abs_delta_p == 0
    assert len(quality) == 6 and quality.reason.notna().all()
    assert len(pairs) == 5 * len(SUPERCLASSES)
    np.testing.assert_allclose(pairs.loc[pairs.kind == "clean", "rho_abs"], 1)
    assert pairs.loc[pairs.kind == "burst", "burst_noisy_enrichment"].notna().all()
    assert pairs.loc[pairs.kind != "burst", "burst_noisy_enrichment"].isna().all()


@pytest.mark.parametrize("fault", ["label", "signal_variant", "prob", "hash", "ecg_id", "flag", "snr"])
def test_prechecks_preserve_every_output(toy, fault):
    paths, data, explain, config = toy
    files = [paths.robustness("test", k) for k in KINDS]
    for path in files:
        path.write_bytes(path.name.encode())
    root = load_config(data).processed_dir
    message = fault
    if fault == "signal_variant":
        ckpt = torch.load(paths.best_checkpoint, weights_only=True)
        torch.save({**ckpt, "signal_variant": "filt"}, paths.best_checkpoint)
    elif fault == "hash":
        with (root / "test_y.npy").open("ab") as stream:
            stream.write(b"changed")
        message = "test_y.npy"
    elif fault == "snr":
        node = yaml.safe_load(config.read_text())
        node["robustness"]["snr_db"] = [4000]
        config.write_text(yaml.safe_dump(node))
        message = "target noise power"
    elif fault == "flag":
        path = root / "test_meta.csv"
        frame = pd.read_csv(path, dtype={k: str for k in stage.FLAGS})
        frame[stage.FLAGS[0]] = "false"
        atomic_write_csv(path, frame)
        manifest = read_json(root / "manifest.json")
        manifest["files"][path.name]["sha256"] = sha256_file(path)
        atomic_write_json(root / "manifest.json", manifest)
        message = stage.FLAGS[0]
    else:
        path = paths.predictions("test")
        frame = pd.read_csv(path)
        if fault == "ecg_id":
            frame.loc[len(frame)] = frame.iloc[0]
            frame.loc[len(frame) - 1, "ecg_id"] += 100000
        elif fault == "label":
            frame.loc[0, "true_MI"] = 1 - frame.loc[0, "true_MI"]
        else:
            frame.loc[0, "prob_MI"] = float(frame.loc[0, "prob_MI"] < .5)
        atomic_write_csv(path, frame)
    with pytest.raises(ValueError, match=message):
        stage.robustness_run(paths.root, data, explain, config)
    assert all(p.read_bytes() == p.name.encode() for p in files)


def test_failure_invalidates_summary(toy, monkeypatch):
    paths, data, explain, config = toy
    marker = paths.robustness("test", "summary")
    marker.write_bytes(b"old")

    def fail(*args, **kwargs):
        raise RuntimeError("IG failed")

    monkeypatch.setattr(stage, "compute_attributions", fail)
    with pytest.raises(RuntimeError, match="IG failed"):
        stage.robustness_run(paths.root, data, explain, config)
    assert not marker.exists()


def test_no_clean_true_positives(toy):
    paths, data, explain, config = toy
    write_thresholds(paths.thresholds, dict.fromkeys(SUPERCLASSES, 1.), DEFAULT_GRID,
                     checkpoint_sha256=sha256_file(paths.best_checkpoint))
    summary = stage.robustness_run(paths.root, data, explain, config)
    assert summary["n_clean_tp_pairs_selected"] == 0
    assert pd.read_csv(paths.robustness("test", "attribution_pairs")).empty
    for group in summary["attribution"]["clean"].values():
        assert group["n_pairs"] == 0 and group["rho_abs"]["median"] is None


def test_ig_uses_clean_windows_and_fixed_baseline(toy, monkeypatch):
    paths, data, explain, config = toy
    node = yaml.safe_load(explain.read_text())
    node["xai"]["baseline"] = "gaussian"
    explain.write_text(yaml.safe_dump(node))
    calls = []

    def peaks(x, fs):
        calls.append(x.copy())
        return np.array([10, 100])

    def ig(model, x, class_index, ids, **settings):
        assert settings["baseline"] == "zeros" and settings["n_steps"] == node["xai"]["n_steps"]
        assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
        return np.ones_like(x), np.zeros(len(x))

    monkeypatch.setattr(stage, "detect_r_peaks", peaks)
    monkeypatch.setattr(stage, "compute_attributions", ig)
    summary = stage.robustness_run(paths.root, data, explain, config)
    pairs = pd.read_csv(paths.robustness("test", "attribution_pairs"))
    assert len(calls) == pairs.ecg_id.nunique() > 0
    ranks_and_windows = ["rho_abs", "rho_signed", "rho_cell", "delta_share_QRS", "delta_share_ST"]
    assert pairs[ranks_and_windows].isna().all().all()
    for metric in ("burst_clean_enrichment", "burst_noisy_enrichment"):
        np.testing.assert_allclose(pairs.loc[pairs.kind == "burst", metric], 1.)
    for cls in SUPERCLASSES:
        assert summary["attribution"]["burst_6"][cls]["n_constant_map_pairs"] == 1


def test_constant_map_excluded_from_three_beat_window_quartiles(monkeypatch):
    varied = np.arange(1, 12 * 128 + 1, dtype=np.float32).reshape(12, 128)
    constant = np.ones_like(varied)
    clean = np.stack([constant, varied, varied])
    noisy = np.stack([varied, constant, varied[:, ::-1]])
    ids = np.array([11, 12, 13])
    cls = SUPERCLASSES[0]
    selected = {c: np.arange(3) if c == cls else [] for c in SUPERCLASSES}
    peaks = np.array([25, 65, 105])
    windows = dict.fromkeys(range(3), (len(peaks), stage.window_labels(peaks, 128, 100)))
    clean_maps = {}
    monkeypatch.setattr(stage, "compute_attributions", lambda model, x, j, ids: (x, np.zeros(len(x))))

    def score(x, kind):
        signals = stage._Signals(x=x, active=None, mean_duty=None, mean_snr_record_db=None,
                                 example_mv=None, dropped=())
        return stage._attribute(None, ids, ids, signals, selected, windows, clean_maps, {"kind": kind},
                                {}, "cpu", 3)

    score(clean, "clean")
    pairs = score(noisy, "static").set_index("ecg_id")
    metrics = ["rho_cell", "delta_share_QRS", "delta_share_ST"]
    assert pairs.loc[[11, 12], metrics].isna().all().all()
    summary = stage._attr_summary(pairs)[cls]
    assert summary["n_constant_map_pairs"] == 2
    for metric in metrics:
        control = pairs.at[13, metric]
        assert np.isfinite(control)
        assert summary[metric] == {"n_finite": 1, "q25": control, "median": control, "q75": control}
