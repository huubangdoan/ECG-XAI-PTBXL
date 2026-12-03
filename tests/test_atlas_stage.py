"""Stage 10 input identity, cohort selection and publication on synthetic PTB-XL splits."""

import hashlib
import runpy
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from ecgxai.artifacts import RunPaths, create_run
from ecgxai.config import LEADS, SUPERCLASSES, load_config
from ecgxai.evaluation.evaluate import prediction_columns
from ecgxai.evaluation.thresholds import DEFAULT_GRID, write_thresholds
from ecgxai.explainability import atlas, cli
from ecgxai.explainability.config import DEFAULT_EXPLAIN_CONFIG, load_explain_config
from ecgxai.explainability.explain import attribution_sidecar, explain_run
from ecgxai.explainability.phases import WINDOW_MS, WINDOWS
from ecgxai.io_utils import atomic_write_bytes, atomic_write_csv, atomic_write_json, read_json, sha256_file
from ecgxai.models import build_model


def publish_toy_run(data, tmp_path):
    paths = create_run(tmp_path / "runs", "toy")
    params = {"in_channels": len(LEADS), "num_classes": len(SUPERCLASSES), "base_filters": 8,
              "kernel_size": 7, "stride": 2, "dropout": 0.2, "blocks_per_stage": [1, 1, 1, 1]}
    torch.manual_seed(3)
    model = build_model("ResNet1D", params)
    torch.save({"model_state": model.state_dict(), "model_name": "ResNet1D", "model_params": params,
                "classes": SUPERCLASSES, "leads": LEADS, "signal_variant": "filt",
                "data_config_hash": read_json(data.processed_dir / "manifest.json")["config_hash"]},
               paths.best_checkpoint)
    return paths


def config_file(tmp_path, max_ecgs):
    node = yaml.safe_load(DEFAULT_EXPLAIN_CONFIG.read_text(encoding="utf-8"))
    node["xai"].update(target_split="val", n_steps=4, internal_batch_size=4, n_figures_per_class=0,
                       max_ecgs=max_ecgs)
    path = tmp_path / "explain.yaml"
    path.write_text(yaml.safe_dump(node), encoding="utf-8")
    return path


def _predictions(paths, data, thresholds):
    write_thresholds(paths.thresholds, thresholds, DEFAULT_GRID, checkpoint_sha256=sha256_file(
        paths.best_checkpoint))
    index = pd.read_csv(paths.attribution_index("val")).pivot(index="ecg_id", columns="class", values="prob")
    labels = pd.read_csv(data.processed_dir / "val_meta.csv").set_index("ecg_id").loc[index.index]
    frame = pd.DataFrame(index=index.index)
    for cls in SUPERCLASSES:
        frame[f"true_{cls}"] = labels[cls]
        frame[f"prob_{cls}"] = index[cls]
        frame[f"pred_{cls}"] = (index[cls] >= thresholds[cls]).astype(int)
    atomic_write_csv(paths.predictions("val"), frame.iloc[::-1].reset_index()[prediction_columns()])


@pytest.fixture
def explained(training_data, tmp_path, request):
    data = load_config(training_data)
    paths = publish_toy_run(data, tmp_path)
    config = config_file(tmp_path, getattr(request, "param", 3))
    explain_run(paths.root, data, config)
    _predictions(paths, data, dict.fromkeys(SUPERCLASSES, 0.0))
    return paths, data, config


def test_atlas_publication_and_explain_invalidation(explained):
    paths, data, config = explained
    summary = atlas.atlas_run(paths.root, data, config)
    directory = paths.root / "xai_atlas"
    assert read_json(directory / "val_summary.json") == summary
    pairs = pd.read_csv(directory / "val_pairs.csv")
    assert len(pairs) == 15
    assert len(pd.read_csv(directory / "val_cells.csv")) == 720
    assert len(pd.read_csv(directory / "val_beat_profile.csv")) == 800
    assert set(summary) == {"provenance", "fs", "n_samples", "window_ms", "fingerprints",
                            "max_abs_prob_diff", "coverage", "detection", "groups", "outputs"}
    assert summary["outputs"] == {"pairs_sha256": sha256_file(directory / "val_pairs.csv")}
    sidecar = attribution_sidecar(paths, "val")
    identity = read_json(sidecar)
    keys = ("checkpoint_sha256", "data_config_hash", "signal_variant", "baseline", "n_steps", "seed")
    assert summary["provenance"] == {key: identity[key] for key in keys}
    assert (summary["fs"], summary["n_samples"]) == (data.sampling_rate, data.n_samples)
    assert summary["window_ms"] == {w: list(bounds) for w, bounds in WINDOW_MS.items()}
    meta = pd.read_csv(data.processed_dir / "val_meta.csv").set_index("ecg_id")
    assert summary["coverage"] == {"n_split_ecgs": len(meta), "n_indexed_ecgs": 3, "full_coverage": False}
    assert summary["max_abs_prob_diff"] == pytest.approx(0, abs=1e-14)
    expected = [(i, cls) for i in sorted(identity["ecg_ids"]) for cls in SUPERCLASSES]
    assert list(zip(pairs.ecg_id, pairs["class"], strict=True)) == expected
    assert pairs.patient_id.tolist() == [meta.at[i, "patient_id"] for i, _ in expected]
    assert pairs.is_true_positive.tolist() == [meta.at[i, cls] == 1 for i, cls in expected]
    hashes = summary["fingerprints"]
    for key, path in (("index_csv", paths.attribution_index("val")), ("index_json", sidecar),
                      ("thresholds", paths.thresholds), ("predictions", paths.predictions("val"))):
        assert hashes[key] == sha256_file(path)
    names = ("val_X_filt.npy", "norm_stats_filt.json", "val_meta.csv")
    assert hashes["processed"] == {name: sha256_file(data.processed_dir / name) for name in names}
    explain_run(paths.root, data, config)
    assert not (directory / "val_summary.json").exists()


def test_threshold_edge_and_attribution_digest(explained):
    paths, data, config = explained
    first, excluded = SUPERCLASSES[:2]
    index_path = paths.attribution_index("val")
    index = pd.read_csv(index_path).iloc[::-1]
    ecg_id = int(index.ecg_id.min())
    index.loc[(index.ecg_id == ecg_id) & (index["class"] == first), "prob"] = 0.50001
    atomic_write_csv(index_path, index)
    thresholds = {**dict.fromkeys(SUPERCLASSES, 0.0), first: 0.5, excluded: 1.0}
    _predictions(paths, data, thresholds)
    pred = pd.read_csv(paths.predictions("val"))
    pred.loc[pred.ecg_id == ecg_id, [f"prob_{first}", f"pred_{first}"]] = [0.49999, 0]
    atomic_write_csv(paths.predictions("val"), pred)
    included = index.loc[index.prob >= index["class"].map(thresholds)]
    selected = sorted(zip(included.ecg_id, included["class"], strict=True),
                      key=lambda pair: (pair[0], SUPERCLASSES.index(pair[1])))

    def check():
        summary = atlas.atlas_run(paths.root, data, config)
        expected = hashlib.sha256()
        for i, cls in selected:
            expected.update(paths.attribution("val", i, cls).read_bytes())
        digest = summary["fingerprints"]["attributions"]
        assert digest == expected.hexdigest()
        return digest, summary

    original, summary = check()
    assert summary["max_abs_prob_diff"] == pytest.approx(0.00002)
    pairs = pd.read_csv(paths.atlas("val", "pairs"))
    assert pairs.loc[(pairs.ecg_id == ecg_id) & (pairs["class"] == first), "prob"].item() == 0.50001
    for cls, should_change in ((excluded, False), (first, True)):
        path = paths.attribution("val", ecg_id, cls)
        values = np.load(path)
        values[0, 0] += 1
        np.save(path, values)
        assert (check()[0] != original) == should_change


@pytest.mark.parametrize("predicted, accepted",
                         [(0.0999, True), (0.0998999999995, False), (0.09989, False)])
def test_probability_tolerance_is_inclusive(explained, predicted, accepted):
    """0.1000 vs 0.0999 differs by exactly 1e-4 and passes; 0.1000 vs 0.09989 exceeds it and fails."""
    paths, data, config = explained
    cls = SUPERCLASSES[0]
    index_path = paths.attribution_index("val")
    index = pd.read_csv(index_path)
    ecg_id = int(index.ecg_id.min())
    index.loc[(index.ecg_id == ecg_id) & (index["class"] == cls), "prob"] = 0.1
    atomic_write_csv(index_path, index)
    _predictions(paths, data, dict.fromkeys(SUPERCLASSES, 0.0))
    pred = pd.read_csv(paths.predictions("val"))
    pred.loc[pred.ecg_id == ecg_id, f"prob_{cls}"] = predicted
    atomic_write_csv(paths.predictions("val"), pred)
    if accepted:
        assert atlas.atlas_run(paths.root, data, config)["max_abs_prob_diff"] == 0.0001
    else:
        with pytest.raises(ValueError, match=f"{ecg_id}.*{cls}"):
            atlas.atlas_run(paths.root, data, config)


@pytest.mark.parametrize("explained", [1000], indirect=True)
def test_full_coverage_without_predicted_pairs(explained):
    paths, data, config = explained
    _predictions(paths, data, dict.fromkeys(SUPERCLASSES, 1.0))
    summary = atlas.atlas_run(paths.root, data, config)
    n_ecgs = len(pd.read_csv(data.processed_dir / "val_meta.csv"))
    assert summary["coverage"] == {"full_coverage": True, "n_split_ecgs": n_ecgs, "n_indexed_ecgs": n_ecgs}
    assert summary["detection"]["n_indexed_ecgs"] == n_ecgs
    assert 0 <= summary["detection"]["share_ge3_beats"] <= 1
    assert summary["fingerprints"]["attributions"] == hashlib.sha256(b"").hexdigest()
    assert read_json(paths.atlas("val", "summary")) == summary
    assert pd.read_csv(paths.atlas("val", "pairs")).empty
    for kind, count in (("cells", 720), ("beat_profile", 800)):
        frame = pd.read_csv(paths.atlas("val", kind))
        assert len(frame) == count and frame.mean_share.isna().all()


@pytest.fixture
def reject(explained):
    """Every precheck failure must leave the previous set of published bytes intact."""
    paths, data, config = explained
    atlas.atlas_run(paths.root, data, config)
    directory = paths.root / "xai_atlas"
    published = {p: p.read_bytes() for p in directory.iterdir()}

    def check(match, xai=config):
        with pytest.raises(ValueError, match=match):
            atlas.atlas_run(paths.root, data, xai)
        assert published == {p: p.read_bytes() for p in directory.iterdir()}

    return check


def test_identity_and_index_prechecks(explained, reject):
    paths, _, config = explained
    xai = load_explain_config(config)
    reject("seed", replace(xai, seed=xai.seed + 1))
    index_path = paths.attribution_index("val")
    sidecar = attribution_sidecar(paths, "val")
    index, identity = pd.read_csv(index_path), read_json(sidecar)
    ecg_id, cls = int(index.ecg_id.iloc[0]), index["class"].iloc[0]

    changed = index.copy()
    changed.loc[(changed.ecg_id == ecg_id) & (changed["class"] == cls), "prob"] = np.nan
    atomic_write_csv(index_path, changed)
    reject(f"{ecg_id}.*{cls}")
    atomic_write_csv(index_path, index.iloc[:0])
    atomic_write_json(sidecar, {**identity, "ecg_ids": []})
    reject("empty|no ECG")

    index.loc[index.ecg_id == ecg_id, "ecg_id"] = 99999
    index["path"] = [paths.attribution("val", i, c).relative_to(paths.root).as_posix()
                     for i, c in zip(index.ecg_id, index["class"], strict=True)]
    atomic_write_csv(index_path, index)
    atomic_write_json(sidecar, {**identity, "ecg_ids": sorted(set(index.ecg_id))})
    reject("ecg_id.*99999")


def test_prediction_prechecks(explained, reject):
    paths, _, _ = explained
    path = paths.predictions("val")
    pred = pd.read_csv(path)
    cls, ecg_id = SUPERCLASSES[0], int(pred.ecg_id.iloc[0])
    for column, value, message in (
        (f"prob_{cls}", 0.0, f"{ecg_id}.*{cls}"),
        (f"prob_{cls}", np.nan, f"{ecg_id}.*{cls}"),
        (f"true_{cls}", 1 - pred.at[0, f"true_{cls}"], f"true_{cls}"),
        (f"pred_{cls}", 0, f"pred_{cls}"),
        ("ecg_id", np.nan, "ecg_id"),
    ):
        changed = pred.copy()
        changed.at[0, column] = value
        atomic_write_csv(path, changed)
        reject(message)
    for changed in (pd.concat([pred, pred.iloc[:1]]), pred.iloc[1:]):
        atomic_write_csv(path, changed)
        reject("ecg_id")
    atomic_write_csv(path, pred.drop(columns=[f"prob_{cls}"]))
    reject(f"prob_{cls}")
    path.unlink()
    reject("stage 06")


def test_processed_hashes_and_patient_prechecks(explained, reject):
    paths, data, _ = explained
    waveform = data.processed_dir / "val_X_filt.npy"
    original = waveform.read_bytes()
    signals = np.load(waveform)
    signals[[0, 1]] = signals[[1, 0]]
    np.save(waveform, signals)
    reject(r"val_X_filt\.npy.*rerun data preparation")
    waveform.write_bytes(original)

    stats = data.processed_dir / "norm_stats_filt.json"
    original = stats.read_bytes()
    stats.write_bytes(original + b" ")
    reject(r"norm_stats_filt\.json.*rerun data preparation")
    stats.write_bytes(original)

    path = data.processed_dir / "val_meta.csv"
    meta = pd.read_csv(path)
    ecg_id = pd.read_csv(paths.attribution_index("val")).ecg_id.iloc[0]
    meta.loc[meta.ecg_id == ecg_id, "patient_id"] = np.nan
    atomic_write_csv(path, meta)
    reject(r"val_meta\.csv.*rerun data preparation")
    manifest_path = data.processed_dir / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["files"][path.name]["sha256"] = sha256_file(path)
    atomic_write_json(manifest_path, manifest)
    reject("patient_id")


def test_oversized_patient_id_preserves_summary(explained, reject, monkeypatch):
    paths, data, _ = explained
    records = atlas.split_records(data, "val")
    ecg_id = pd.read_csv(paths.atlas("val", "pairs")).ecg_id.iloc[0]
    records.loc[records.ecg_id == ecg_id, "patient_id"] = 2**53
    monkeypatch.setattr(atlas, "split_records", lambda cfg, split: records)
    reject(r"patient_id must be smaller than 2\*\*53")


def test_unreadable_manifest_preserves_summary(explained, reject):
    _, data, _ = explained
    manifest = data.processed_dir / "manifest.json"
    message = r"manifest\.json: cannot read; rerun data preparation"
    manifest.unlink()
    reject(message)
    for content in (b"{", b"[]"):
        manifest.write_bytes(content)
        reject(message)


def test_failed_second_csv_leaves_no_summary(explained, monkeypatch):
    paths, data, config = explained
    atlas.atlas_run(paths.root, data, config)
    writes = []

    def fail_second(path, frame):
        assert not paths.atlas("val", "summary").exists()
        writes.append(path.name)
        if len(writes) == 2:
            raise OSError("interrupted write")
        atomic_write_csv(path, frame)

    monkeypatch.setattr(atlas, "atomic_write_csv", fail_second)
    with pytest.raises(OSError, match="interrupted write"):
        atlas.atlas_run(paths.root, data, config)
    assert writes == ["val_pairs.csv", "val_cells.csv"]
    assert not paths.atlas("val", "summary").exists()


def test_atlas_paths(tmp_path):
    paths = RunPaths(tmp_path)
    paths.make_dirs()
    directory = tmp_path / "xai_atlas"
    assert directory.is_dir()
    for name in ("pairs.csv", "cells.csv", "beat_profile.csv", "summary.json", "atlas.png", "beat.png"):
        assert paths.atlas("test", Path(name).stem) == directory / f"test_{name}"
    with pytest.raises(ValueError, match="kind"):
        paths.atlas("val", "unknown")
    with pytest.raises(ValueError, match="split"):
        paths.atlas("unknown", "pairs")


def test_run_rejects_training_split(explained):
    paths, data, config = explained
    with pytest.raises(ValueError, match="split"):
        atlas.atlas_run(paths.root, data, config, split="train")


@pytest.fixture
def cells():
    keys = ("cohort", "class", "lead", "window")
    grid = product(atlas.COHORTS, SUPERCLASSES, LEADS, WINDOWS)
    return pd.DataFrame(grid, columns=keys).assign(mean_share=np.nan, n_pairs=0, n_patients=0)


def test_atlas_figure_worked_example(cells):
    cells = cells.set_index(["cohort", "class", "lead", "window"]).sort_index()
    for cls, share in (("NORM", 0.02), ("MI", 0.10)):
        cells.loc[("true_positive", cls), :] = [share, 2, 2]
    cells.loc[("true_positive", "NORM", "I", "QRS_win"), "mean_share"] = 0.30
    cells.loc[("true_positive", "NORM", "II", "ST_win"), "mean_share"] = 0.0
    cells.loc[("true_positive", "MI", "V1", "T_win"), :] = [0.05, 0, 0]
    cells.loc[("predicted", "NORM", "I", "QRS_win"), :] = [0.90, 2, 2]

    fig = atlas.atlas_figure(cells.reset_index(), "test caption")
    assert len(fig.axes) == 6
    assert fig.axes[-1].get_ylabel() == "mean positive IG share"
    assert [ax.get_title() for ax in fig.axes[:5]] == list(SUPERCLASSES)
    for ax in fig.axes[:2]:
        assert ax.images[0].get_clim() == pytest.approx((0, 0.30))
        assert [tick.get_text() for tick in ax.get_yticklabels()] == list(LEADS)
        assert [tick.get_text() for tick in ax.get_xticklabels()] == list(WINDOWS)
    norm = fig.axes[0].images[0].get_array()
    zero = norm[LEADS.index("II"), WINDOWS.index("ST_win")]
    assert not np.ma.is_masked(zero) and zero == 0.0
    mi = fig.axes[1].images[0].get_array()
    assert np.ma.is_masked(mi[LEADS.index("V1"), WINDOWS.index("T_win")])
    for ax in fig.axes[2:5]:
        assert [t.get_text() for t in ax.texts] == ["no data"]
    title = fig.get_suptitle()
    assert all(note in title for note in ("true-positive cohort, positive IG share",
                                           "pairs with >= 3 beats", "test caption"))


def test_atlas_figure_without_data(cells):
    fig = atlas.atlas_figure(cells, "")
    assert len(fig.axes) == 5
    for ax in fig.axes:
        assert not ax.images
        assert [t.get_text() for t in ax.texts] == ["no data"]


def test_atlas_figure_zero_only():
    cells = pd.DataFrame([("true_positive", "NORM", "I", "P_win", 0.0, 1, 1)], columns=atlas.CELL_COLUMNS)
    fig = atlas.atlas_figure(cells, "")
    fig.canvas.draw()
    assert len(fig.axes) == 6
    assert fig.axes[0].images[0].get_clim() == (0, 0)
    assert fig.axes[0].images[0].get_array()[0, 0] == 0


def test_beat_figure():
    offsets, shares = [-20, 0, 20], [0.0, 0.7, 0.3]
    profile = pd.DataFrame(
        [(cohort, cls, ms, share, 3, 3) for cohort, cls in (("true_positive", "NORM"), ("predicted", "MI"))
         for ms, share in zip(offsets, shares, strict=True)], columns=atlas.PROFILE_COLUMNS)
    fig = atlas.beat_figure(profile, "test caption")
    ax, = fig.axes
    line, = [line for line in ax.lines if line.get_label() == "NORM (n=3 patients)"]
    vline, = [other for other in ax.lines if other is not line]
    np.testing.assert_array_equal(vline.get_xdata(), [0, 0])
    np.testing.assert_array_equal(line.get_xdata(), offsets)
    np.testing.assert_allclose(line.get_ydata(), shares)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["NORM (n=3 patients)"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("offset from R peak (ms)", "mean positive IG share")
    assert "no data: MI, STTC, CD, HYP" in ax.get_title()
    assert "true-positive cohort, beat-averaged positive IG" in fig.get_suptitle()
    assert "test caption" in fig.get_suptitle()
    empty, = atlas.beat_figure(profile.assign(mean_share=np.nan), "").axes
    assert [t.get_text() for t in empty.texts] == ["no data"]
    assert empty.get_legend() is None


def _cli_args(training_data, explained):
    paths, _, config = explained
    return ["--data-config", str(training_data), "--explain-config", str(config),
            "--run-dir", str(paths.root)]


def test_atlas_cli_publishes_six_files(training_data, explained, caplog):
    paths, _, _ = explained
    with caplog.at_level("INFO"):
        assert cli.main(["atlas", *_cli_args(training_data, explained)]) == 0
    assert f"Attribution atlas of 3 indexed ECGs written to {paths.root / 'xai_atlas'}" in caplog.text
    for kind in ("pairs", "cells", "beat_profile", "atlas", "beat", "summary"):
        path = paths.atlas("val", kind)
        assert path.is_file()
        if path.suffix == ".png":
            assert path.read_bytes().startswith(b"\x89PNG")


def test_script_wrapper_runs_atlas(training_data, explained, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "10_attribution_atlas.py"
    monkeypatch.setattr(sys, "argv", [str(script), *_cli_args(training_data, explained)])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(script), run_name="__main__")
    assert stop.value.code == 0


def test_atlas_cli_rejects_device(training_data, explained, caplog):
    assert cli.main(["atlas", *_cli_args(training_data, explained), "--device", "cpu"]) == 1
    assert "unrecognized arguments: --device" in caplog.text


def test_failed_beat_png_leaves_no_summary(explained, monkeypatch):
    paths, data, config = explained
    atlas.atlas_run(paths.root, data, config)
    marker = paths.atlas("val", "summary")
    assert marker.exists()
    writes = []

    def record_csv(path, frame):
        writes.append((path.name, marker.exists()))
        atomic_write_csv(path, frame)

    def fail_beat(path, content):
        writes.append((path.name, marker.exists()))
        if path == paths.atlas("val", "beat"):
            raise OSError("interrupted PNG")
        atomic_write_bytes(path, content)

    monkeypatch.setattr(atlas, "atomic_write_csv", record_csv)
    monkeypatch.setattr(atlas, "atomic_write_bytes", fail_beat)
    with pytest.raises(OSError, match="interrupted PNG"):
        atlas.atlas_run(paths.root, data, config)
    names = ("val_pairs.csv", "val_cells.csv", "val_beat_profile.csv", "val_atlas.png", "val_beat.png")
    assert writes == [(name, False) for name in names]
    assert not marker.exists()


def test_post_unlink_failure_removes_old_figures(explained):
    paths, data, config = explained
    atlas.atlas_run(paths.root, data, config)
    outputs = [paths.atlas("val", kind) for kind in ("summary", "atlas", "beat")]
    assert all(path.is_file() for path in outputs)
    pair = pd.read_csv(paths.atlas("val", "pairs")).iloc[0]
    broken = paths.attribution("val", int(pair.ecg_id), pair["class"])
    broken.write_bytes(b"junk")
    with pytest.raises(ValueError) as error:
        atlas.atlas_run(paths.root, data, config)
    assert broken.name in str(error.value)
    assert not any(path.exists() for path in outputs)


@pytest.mark.parametrize("explained,partial", [(3, True), (1000, False)], indirect=["explained"])
def test_figure_caption_reports_coverage(explained, partial, monkeypatch):
    paths, data, config = explained
    figures = [Mock(wraps=atlas.atlas_figure), Mock(wraps=atlas.beat_figure)]
    for name, spy in zip(("atlas_figure", "beat_figure"), figures, strict=True):
        monkeypatch.setattr(atlas, name, spy)
    coverage = atlas.atlas_run(paths.root, data, config)["coverage"]
    expected = f"val: {coverage['n_indexed_ecgs']} of {coverage['n_split_ecgs']} ECGs indexed"
    for spy in figures:
        spy.assert_called_once()
        assert spy.call_args.args[1] == expected + (" (partial coverage)" if partial else "")
