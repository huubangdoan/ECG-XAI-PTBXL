"""Stage 11 provenance, inference and publication on a synthetic split."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from test_atlas_stage import _predictions, config_file, publish_toy_run

from ecgxai.artifacts import RunPaths
from ecgxai.config import LEADS, SUPERCLASSES, load_config
from ecgxai.explainability import atlas, cli
from ecgxai.explainability import window_occlusion as stage
from ecgxai.explainability.explain import explain_run
from ecgxai.explainability.phases import WINDOWS
from ecgxai.io_utils import atomic_write_csv, atomic_write_json, read_json, sha256_file


@pytest.fixture
def published(training_data, tmp_path, request):
    data = load_config(training_data)
    paths = publish_toy_run(data, tmp_path)
    config = config_file(tmp_path, 3)
    explain_run(paths.root, data, config)
    _predictions(paths, data, dict.fromkeys(SUPERCLASSES, getattr(request, "param", 0.0)))
    atlas.atlas_run(paths.root, data, config)
    return paths, data, config


def _eligible(pairs):
    shares = [f"share_{target}" for target in (*WINDOWS, *LEADS)]
    return pairs.loc[pairs.is_true_positive.eq(True) & pairs.n_beats.ge(3)
                     & np.isfinite(pairs[shares]).all(axis=1)]


def _args(published, data_path):
    paths, _, config = published
    return ["--run-dir", str(paths.root), "--data-config", str(data_path),
            "--explain-config", str(config), "--device", "cpu"]


def test_cli_existing_run(training_data, published, caplog):
    paths, _, _ = published
    directory = paths.root / "xai_faithfulness"
    directory.rmdir()
    pairs = pd.read_csv(paths.atlas("val", "pairs"))
    eligible = _eligible(pairs)
    assert len(eligible) > 0
    with caplog.at_level("INFO"):
        assert cli.main(["window-occlusion", *_args(published, training_data), "--split", "val"]) == 0
    assert f"Window occlusion of {len(eligible)} pairs written to {directory}" in caplog.text
    rows = pd.read_csv(directory / "val_window_pairs.csv")
    assert tuple(rows.columns) == stage.PAIR_ROW_COLUMNS
    counts = rows.groupby(["ecg_id", "class"]).size()
    assert set(counts.index) == set(zip(eligible.ecg_id, eligible["class"], strict=True))
    assert counts.eq(24).all()
    assert rows.ecg_id.is_monotonic_increasing
    assert (directory / "val_window.png").read_bytes().startswith(b"\x89PNG")
    summary = read_json(directory / "val_window_summary.json")
    n_tp = int(pairs.is_true_positive.sum())
    assert summary["coverage"] == {
        "n_atlas_true_positive_pairs": n_tp, "n_eligible_pairs": len(eligible),
        "n_excluded_pairs": n_tp - len(eligible), "n_ecgs": eligible.ecg_id.nunique(),
        "n_patients": eligible.patient_id.nunique(),
    }
    marker = read_json(paths.atlas("val", "summary"))
    assert summary["atlas"] == {
        f"{k}_sha256": sha256_file(paths.atlas("val", k)) for k in ("pairs", "summary")}
    assert all(summary[k] == marker[k] for k in ("provenance", "fs", "n_samples", "window_ms"))
    assert (summary["fills"], summary["n_controls"], summary["device"]) == (list(stage.FILLS), 5, "cpu")
    assert list(summary["groups"]) == list(SUPERCLASSES)
    assert summary["max_abs_prob_diff"] <= 1e-4
    for cls in SUPERCLASSES:
        enrichment = marker["groups"]["true_positive"][cls]["enrichment"]
        means = {w: enrichment[w]["mean"] for w in WINDOWS if enrichment[w]["mean"] is not None}
        assert summary["groups"][cls]["ig_top_window"] == max(means, key=means.get, default=None)


def test_script_wrapper(training_data, published, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "11_window_occlusion.py"
    monkeypatch.setattr(sys, "argv", [str(script), *_args(published, training_data)])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(script), run_name="__main__")
    assert stop.value.code == 0


def _old_outputs(paths):
    files = [paths.faithfulness("val", k) for k in ("window_pairs", "window", "window_summary")]
    for path in files:
        path.write_bytes(path.name.encode())
    return files


def _publish_pairs(paths, pairs):
    """Keep a test's edited pairs bound to the atlas marker to exercise later checks."""
    path = paths.atlas("val", "pairs")
    atomic_write_csv(path, pairs)
    marker = paths.atlas("val", "summary")
    summary = read_json(marker)
    summary["outputs"]["pairs_sha256"] = sha256_file(path)
    atomic_write_json(marker, summary)


def test_prechecks_preserve_outputs(published):
    paths, data, config = published
    files = _old_outputs(paths)
    marker = paths.atlas("val", "summary")
    original = marker.read_bytes()

    def reject(message):
        with pytest.raises(ValueError, match=message):
            stage.window_occlusion_run(paths.root, data, config)
        assert all(p.read_bytes() == p.name.encode() for p in files)

    marker.unlink()
    reject("run stage 10")
    mean_key = ("groups", "true_positive", SUPERCLASSES[0], "enrichment", WINDOWS[0], "mean")
    for keys in (("provenance", "checkpoint_sha256"), ("provenance", "seed"), ("outputs", "pairs_sha256"),
                 ("fingerprints", "index_csv"), ("fingerprints", "index_json"), ("fingerprints", "processed"),
                 ("fingerprints", "predictions"), ("fingerprints", "thresholds"), ("window_ms",), ("fs",),
                 ("n_samples",), mean_key):
        marker.write_bytes(original)
        summary = read_json(marker)
        node = summary
        for key in keys[:-1]:
            node = node[key]
        del node[keys[-1]]
        atomic_write_json(marker, summary)
        reject("rerun stage 10")
    marker.write_bytes(original)
    summary = read_json(marker)
    summary["provenance"]["checkpoint_sha256"] = "wrong"
    atomic_write_json(marker, summary)
    reject("rerun stage 10")
    marker.write_bytes(original)
    path = paths.atlas("val", "pairs")
    path.write_bytes(path.read_bytes() + b"\n")
    reject("rerun stage 10")
    pairs = pd.read_csv(path)
    _publish_pairs(paths, pairs.drop(columns=[f"share_{LEADS[-1]}"]))
    reject("missing columns.*rerun stage 10")
    _publish_pairs(paths, pd.concat([pairs, pairs.iloc[:1]]))
    reject("duplicate.*rerun stage 10")
    _publish_pairs(paths, pairs)
    waveform = data.processed_dir / "val_X_filt.npy"
    with waveform.open("ab") as stream:
        stream.write(b"changed")
    reject("val_X_filt.npy.*rerun data preparation")


def test_data_identity_checked_before_atlas(published, monkeypatch):
    paths, data, config = published
    paths.atlas("val", "summary").unlink()

    def mismatch(checkpoint, cfg):
        raise ValueError("data_config_hash: mismatch")

    monkeypatch.setattr(stage, "check_data_identity", mismatch)
    with pytest.raises(ValueError, match="data_config_hash"):
        stage.window_occlusion_run(paths.root, data, config)


@pytest.mark.parametrize("fault", ["probability", "batch", "beats", "time"])
def test_failure_removes_summary_and_png(published, monkeypatch, fault):
    paths, data, config = published
    _, png, marker = _old_outputs(paths)
    path = paths.atlas("val", "pairs")
    pairs = pd.read_csv(path)
    pair = _eligible(pairs).iloc[0]
    if fault == "probability":
        load = stage.load_checkpoint

        def shifted(*args):
            model, checkpoint = load(*args)
            model.register_forward_hook(lambda module, inputs, output: output + 3.0)
            return model, checkpoint

        monkeypatch.setattr(stage, "load_checkpoint", shifted)
        message = f"ecg_id {pair.ecg_id}.*{pair['class']}.*rerun stages 06-10"
    elif fault == "batch":
        def fail(*args, **kwargs):
            raise ValueError("batch failed")

        monkeypatch.setattr(stage, "perturbation_batch", fail)
        message = "batch failed"
    else:
        column = "n_beats" if fault == "beats" else f"time_{WINDOWS[0]}"
        pairs.loc[pair.name, column] += 1
        _publish_pairs(paths, pairs)
        message = "rerun stage 10"
    with pytest.raises(ValueError, match=message):
        stage.window_occlusion_run(paths.root, data, config)
    assert not marker.exists()
    assert not png.exists()


def test_eligibility_and_probability_boundary(published):
    paths, data, config = published
    pairs = pd.read_csv(paths.atlas("val", "pairs"))
    eligible = _eligible(pairs)
    few, bad_window, bad_lead, compared = eligible.index[:4]
    pairs.loc[few, "n_beats"] = 2
    pairs.loc[bad_window, f"share_{WINDOWS[-1]}"] = np.nan
    pairs.loc[bad_lead, f"share_{LEADS[-1]}"] = np.inf
    _publish_pairs(paths, pairs)
    summary = stage.window_occlusion_run(paths.root, data, config)
    assert summary["coverage"]["n_eligible_pairs"] == len(eligible) - 3
    table = pd.read_csv(paths.faithfulness("val", "window_pairs"))
    ecg_id, cls = pairs.loc[compared, ["ecg_id", "class"]]
    prob = table.loc[(table.ecg_id == ecg_id) & (table["class"] == cls), "prob0"].iloc[0]
    tol, sign = stage.PROB_TOLERANCE, (-1 if prob > 0.5 else 1)
    pairs.loc[compared, "prob"] = prob + sign * tol
    _publish_pairs(paths, pairs)
    summary = stage.window_occlusion_run(paths.root, data, config)
    assert (summary["max_abs_prob_diff"], summary["prob_tolerance"], summary["tf32"]) == (tol, tol, False)
    for invalid in (prob + sign * (tol + 1e-9), np.nan, 1.1):
        pairs.loc[compared, "prob"] = invalid
        _publish_pairs(paths, pairs)
        with pytest.raises(ValueError, match=f"ecg_id {ecg_id}.*{cls}.*rerun stages 06-10"):
            stage.window_occlusion_run(paths.root, data, config)


def test_full_precision_restores_tf32_flags():
    backends = (torch.backends.cudnn, torch.backends.cuda.matmul)
    before = [b.allow_tf32 for b in backends]
    for b in backends:
        b.allow_tf32 = True
    try:
        with pytest.raises(RuntimeError), stage._full_precision():
            assert [b.allow_tf32 for b in backends] == [False, False]
            raise RuntimeError
        assert [b.allow_tf32 for b in backends] == [True, True]
    finally:
        for b, value in zip(backends, before, strict=True):
            b.allow_tf32 = value


def test_write_order_and_repeatability(published, monkeypatch):
    paths, data, config = published
    csv, png, marker = _old_outputs(paths)
    writes = []

    def record(writer):
        def observed(path, content):
            assert not marker.exists()
            writes.append(path)
            writer(path, content)
        return observed

    for name in ("atomic_write_csv", "atomic_write_bytes", "atomic_write_json"):
        monkeypatch.setattr(stage, name, record(getattr(stage, name)))
    first = stage.window_occlusion_run(paths.root, data, config)
    table = csv.read_bytes()
    assert stage.window_occlusion_run(paths.root, data, config) == first
    assert csv.read_bytes() == table
    assert writes == [csv, png, marker] * 2


def test_upstream_invalidates_summary(published):
    paths, data, config = published
    marker = paths.faithfulness("val", "window_summary")
    for upstream in (atlas.atlas_run, explain_run):
        marker.write_bytes(b"old")
        upstream(paths.root, data, config)
        assert not marker.exists()


def test_numeric_looking_patient_ids_stay_distinct(published):
    paths, data, config = published
    meta_path = data.processed_dir / "val_meta.csv"
    meta = pd.read_csv(meta_path)
    indexed = pd.read_csv(paths.atlas("val", "pairs")).ecg_id.unique()
    patient_ids = dict(zip(indexed, ("01", "1", "001"), strict=True))
    meta["patient_id"] = meta.ecg_id.map(patient_ids).fillna("unindexed")
    atomic_write_csv(meta_path, meta)
    manifest_path = data.processed_dir / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["files"][meta_path.name]["sha256"] = sha256_file(meta_path)
    atomic_write_json(manifest_path, manifest)
    atlas.atlas_run(paths.root, data, config)
    summary = stage.window_occlusion_run(paths.root, data, config)
    assert summary["coverage"]["n_patients"] == 3


@pytest.mark.parametrize("published", [1.0], indirect=True)
def test_empty_pairs(published):
    paths, data, config = published
    assert pd.read_csv(paths.atlas("val", "pairs")).empty
    summary = stage.window_occlusion_run(paths.root, data, config)
    csv = pd.read_csv(paths.faithfulness("val", "window_pairs"))
    assert csv.empty and tuple(csv.columns) == stage.PAIR_ROW_COLUMNS
    assert summary["max_abs_prob_diff"] is None
    assert not any(summary["coverage"].values())
    assert all(summary["groups"][cls]["n_pairs"] == 0 for cls in SUPERCLASSES)
    assert paths.faithfulness("val", "window").read_bytes().startswith(b"\x89PNG")


def test_window_figure():
    groups = {}
    for cls in SUPERCLASSES:
        cells = {w: {fill: dict.fromkeys(("mean_excess_logit", "ci_low", "ci_high"))
                     for fill in stage.FILLS} for w in WINDOWS}
        groups[cls] = {"n_patients": 0, "windows": cells}
    group = groups[SUPERCLASSES[0]]
    group["n_patients"] = 12
    group["windows"][WINDOWS[0]]["zero"]["mean_excess_logit"] = 0.0
    group["windows"][WINDOWS[2]]["interp"].update(mean_excess_logit=0.2, ci_low=0.6, ci_high=0.9)
    figure = stage.window_figure(groups, "val: 12 pairs from 12 ECGs")
    ax, *empty = figure.axes
    assert len(figure.axes) == len(SUPERCLASSES)
    assert [a.get_title() for a in figure.axes] == [f"{c} (n={groups[c]['n_patients']} patients)"
                                                    for c in SUPERCLASSES]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == list(WINDOWS)
    assert ax.get_ylabel() == "excess logit drop"
    bars = sorted(ax.patches, key=lambda bar: bar.get_height())
    assert [bar.get_height() for bar in bars] == [0.0, 0.2]
    centre = bars[1].get_x() + bars[1].get_width() / 2
    segment, = [s for collection in ax.collections for s in collection.get_segments()]
    np.testing.assert_allclose(segment, [[centre, 0.6], [centre, 0.9]])
    assert all("no data" in [t.get_text() for t in axis.texts] for axis in empty)
    legends = [*figure.legends, *(a.get_legend() for a in figure.axes if a.get_legend())]
    assert {t.get_text() for legend in legends for t in legend.get_texts()} == set(stage.FILLS)
    assert ("true-positive cohort, logit drop when a window is occluded in every beat, minus time-matched "
            "control\nval: 12 pairs from 12 ECGs") in figure.get_suptitle()


def test_faithfulness_paths(tmp_path):
    paths = RunPaths(tmp_path)
    paths.make_dirs()
    directory = tmp_path / "xai_faithfulness"
    assert directory.is_dir()
    for kind, ext in (("window_pairs", "csv"), ("window", "png"), ("window_summary", "json")):
        assert paths.faithfulness("test", kind) == directory / f"test_{kind}.{ext}"
    with pytest.raises(ValueError, match="kind"):
        paths.faithfulness("val", "other")
    with pytest.raises(ValueError, match="split"):
        paths.faithfulness("other", "window")
