"""Offline toy run for viewer tests and local Streamlit screenshots."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from test_atlas_stage import config_file

from ecgxai.app import viewer
from ecgxai.artifacts import create_run
from ecgxai.config import LEADS, SUPERCLASSES, load_config
from ecgxai.data.normalize import apply_stats
from ecgxai.evaluation.thresholds import DEFAULT_GRID, write_thresholds
from ecgxai.explainability.config import load_explain_config
from ecgxai.explainability.explain import explain_run
from ecgxai.explainability.integrated_gradients import compute_attributions
from ecgxai.explainability.phases import WINDOW_MS
from ecgxai.io_utils import atomic_write_json, sha256_file
from ecgxai.models import build_model


def build_toy_run(directory: Path) -> tuple[Path, Path]:
    """Create a synthetic run under directory and return the run and data YAML paths."""
    directory = Path(directory).resolve()
    processed = directory / "processed"
    processed.mkdir(parents=True)
    data_path = directory / "data.yaml"
    config = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"
    values = yaml.safe_load(config.read_text(encoding="utf-8"))
    values.update(raw_dir=str(directory / "source"), processed_dir=str(processed))
    data_path.write_text(yaml.safe_dump(values), encoding="utf-8")
    data = load_config(data_path)
    paths = create_run(directory, "toy")
    atomic_write_json(processed / "manifest.json", {"config_hash": "toy-data"})
    params = dict(in_channels=len(LEADS), num_classes=len(SUPERCLASSES), base_filters=4,
                  kernel_size=7, stride=2, dropout=0, blocks_per_stage=[1, 1])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = build_model("ResNet1D", params)
    torch.save(dict(model_state=model.state_dict(), model_name="ResNet1D", model_params=params,
                    classes=SUPERCLASSES, leads=LEADS, signal_variant="raw", data_config_hash="toy-data"),
               paths.best_checkpoint)
    thresholds = dict(zip(SUPERCLASSES, [0.65, 0.4, 0.6, 0.3, 0.7], strict=True))
    write_thresholds(paths.thresholds, thresholds, DEFAULT_GRID, checkpoint_sha256=sha256_file(
        paths.best_checkpoint))
    atomic_write_json(processed / "norm_stats_raw.json", {"mean": [0.1]*12, "std": [0.4]*12})
    labels = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0]], dtype=np.uint8)
    time = np.arange(data.n_samples) / data.sampling_rate
    for split, first in (("val", 101), ("test", 201)):
        ids = [first + 1, first]
        pd.DataFrame({"ecg_id": ids, "patient_id": ids}).to_csv(processed / f"{split}_meta.csv", index=False)
        beats = (time % 0.8) - 0.32
        trace = np.exp(-(beats / 0.023)**2) + 0.2*np.exp(-((beats - 0.18) / 0.06)**2)
        leads = np.linspace(-0.6, 1.2, len(LEADS))[:, None] * trace
        np.save(processed / f"{split}_X_raw.npy", np.stack([leads + 0.1, leads]).astype(np.float32))
        np.save(processed / f"{split}_y.npy", labels[::-1])
        frame = pd.DataFrame({"ecg_id": ids[::-1]})
        for j, cls in enumerate(SUPERCLASSES):
            prob = [0.65, 0.42, 0.55, 0.2, 0.1][j]
            frame[f"true_{cls}"] = labels[:, j]
            frame[f"prob_{cls}"] = [prob, 1 - prob]
            frame[f"pred_{cls}"] = frame[f"prob_{cls}"].ge(thresholds[cls]).astype(int)
        frame.to_csv(paths.predictions(split), index=False)
    explain_run(paths.root, data, config_file(directory, max_ecgs=1))
    _write_evidence(paths)
    return paths.root, data_path


def _write_evidence(paths):
    atlas, occlusion, sanity, cells = {}, {}, {}, []
    for i, cls in enumerate(SUPERCLASSES):
        atlas[cls] = {"enrichment": {}}
        occlusion[cls] = {"windows": {}}
        sanity[cls] = {"references": {"stem": {"enrichment": {}}}}
        for window in WINDOW_MS:
            atlas[cls]["enrichment"][window] = {"mean": 1.2, "ci_low": 1.1, "ci_high": 1.3}
            sanity[cls]["references"]["stem"]["enrichment"][window] = {"mean": 0.9}
            for lead in LEADS:
                cells.append(dict(cohort="true_positive", **{"class": cls}, lead=lead, window=window,
                                  mean_share=0.001*(1+i), n_patients=12))
            zero, interp = (2.25, 2.88) if cls == "NORM" and window == "T_win" else (-0.10, -0.47)
            occlusion[cls]["windows"][window] = {
                "zero": {"mean_excess_logit": zero, "p_holm": 0.01},
                "interp": {"mean_excess_logit": interp, "p_holm": 0.01}}
    occlusion["MI"]["windows"]["P_win"] = {
        "zero": {"mean_excess_logit": 1, "p_holm": 0.001},
        "interp": {"mean_excess_logit": 2, "p_holm": 0.05}}
    atomic_write_json(paths.atlas("val", "summary"), {"groups": {"true_positive": atlas}})
    pd.DataFrame(cells).to_csv(paths.atlas("val", "cells"), index=False)
    atomic_write_json(paths.faithfulness("val", "window_summary"), {"groups": occlusion})
    atomic_write_json(paths.faithfulness("val", "sanity_summary"), {"groups": sanity})


@pytest.fixture
def run(tmp_path):
    return viewer.load_run(*build_toy_run(tmp_path))


def test_table_and_waveform(run):
    frame = viewer.ecg_table(run, "val")
    rows = frame[frame.ecg_id == 101].set_index("class").loc[list(SUPERCLASSES)]
    assert rows.status.tolist() == ["TP", "FP", "FN", "TN", "TN"]
    assert rows.patient_id.tolist() == [101]*5
    assert rows.loc["NORM", ["prob", "threshold", "predicted", "label"]].tolist() == [0.65, 0.65, 1, 1]
    raw = np.load(run.data.processed_dir / "val_X_raw.npy")
    np.testing.assert_array_equal(viewer.signal_mv(run, "val", 101), raw[1])


def test_stored_and_live_ig(run, monkeypatch):
    path = run.paths.attribution("val", 101, "MI")
    expected = np.load(path)
    # An orphan from an older publication must never displace live IG.
    np.save(run.paths.attribution("val", 102, "MI"), np.full_like(expected, np.nan))
    calls = []
    compute = viewer.compute_attributions

    def observe(model, x, class_index, ids, **settings):
        calls.append((class_index, ids, settings))
        return compute(model, x, class_index, ids, **settings)

    monkeypatch.setattr(viewer, "compute_attributions", observe)
    np.testing.assert_array_equal(viewer.attribution(run, "val", 101, "MI"), expected)
    result = viewer.attribution(run, "val", 102, "MI")
    assert calls == [(1, [102], dict(baseline="zeros", n_steps=4, internal_batch_size=4, seed=42))]
    assert result.shape == (len(LEADS), run.data.n_samples) and np.isfinite(result).all()


def test_live_ig_uses_split_settings(tmp_path):
    root, data_config = build_toy_run(tmp_path)
    configured = load_explain_config(data_config.with_name("explain.yaml"))
    published = replace(configured, baseline="gaussian", n_steps=7, seed=123)
    explain_run(root, data_config, published)
    run = viewer.load_run(root, data_config)

    for split, ecg_id, settings in (("val", 102, published), ("test", 202, configured)):
        x = apply_stats(viewer.signal_mv(run, split, ecg_id), run.stats)
        expected, _ = compute_attributions(
            run.model, x[None], SUPERCLASSES.index("MI"), [ecg_id], baseline=settings.baseline,
            n_steps=settings.n_steps, seed=settings.seed, internal_batch_size=configured.internal_batch_size)
        np.testing.assert_allclose(viewer.attribution(run, split, ecg_id, "MI"), expected[0])


def test_evidence_rule(run):
    norm = viewer.evidence_card(run, "val", "NORM")
    assert [r["window"] for r in norm] == ["P", "PR", "QRS", "ST", "T"]
    t = norm[-1]
    assert (t["zero_excess"], t["interp_excess"], t["status"]) == (2.25, 2.88, "confirmed by occlusion")
    assert (t["enrichment"], t["ci_low"], t["ci_high"], t["stem_enrichment"]) == (1.2, 1.1, 1.3, 0.9)
    st = viewer.evidence_card(run, "val", "STTC")[3]
    assert (st["zero_excess"], st["interp_excess"], st["status"]) == (-0.10, -0.47, "not confirmed")
    assert st["share_ratio"] == pytest.approx(3)
    p = viewer.evidence_card(run, "val", "MI")[0]
    assert (p["zero_holm"], p["interp_holm"], p["status"]) == (True, False, "not confirmed")


def test_missing_evidence(run):
    for row in viewer.evidence_card(run, "test", "NORM"):
        assert row["status"] == "not confirmed"
        assert all(row[key] is None for key in ("enrichment", "share_ratio", "zero_excess", "interp_holm",
                                                "stem_enrichment"))
        assert all(f"Stage {n}" in row["reason"] for n in (10, 11, 12))
    # A leftover cells CSV without a completion marker cannot supply a share.
    run.paths.atlas("val", "summary").unlink()
    row = viewer.evidence_card(run, "val", "NORM")[-1]
    assert row["share_ratio"] is None and row["zero_excess"] == 2.25
