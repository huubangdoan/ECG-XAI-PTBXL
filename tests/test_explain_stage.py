"""Stage 07 on a toy checkpoint: recomputed attributions, publish order, rerun safety and identity guards."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from test_occlusion import _config, _signals, config_file, publish_toy_run

from ecgxai.config import SUPERCLASSES, load_config
from ecgxai.data.splits import split_artifact_names
from ecgxai.evaluation.predict import load_checkpoint
from ecgxai.explainability import explain as explain_module
from ecgxai.explainability.cli import main
from ecgxai.explainability.explain import attribution_sidecar, explain_run, read_attribution_index
from ecgxai.explainability.integrated_gradients import compute_attributions
from ecgxai.explainability.occlusion import verify_run
from ecgxai.io_utils import sha256_file


@pytest.fixture
def toy_run(training_data, tmp_path):
    """The stage 08 toy run: an untrained small ResNet1D and thresholds of 0."""
    return publish_toy_run(training_data, tmp_path)


def test_gaussian_attributions_recompute_alone_with_their_seed(training_data, toy_run):
    """Each saved array is IG of its own ECG alone with the gaussian baseline keyed by seed 7 and ecg_id."""
    config = _config(max_ecgs=3, baseline="gaussian", seed=7)
    explain_run(toy_run.root, training_data, config)
    index = pd.read_csv(toy_run.attribution_index("val"))
    assert index.ecg_id.nunique() == 3
    assert json.loads(attribution_sidecar(toy_run, "val").read_text(encoding="utf-8"))["seed"] == 7
    model, checkpoint = load_checkpoint(toy_run.best_checkpoint, "cpu")
    signals = _signals(load_config(training_data).processed_dir, "val", checkpoint["signal_variant"])
    for row in index.itertuples(index=False):
        ecg_id, cls = int(row.ecg_id), row[1]
        saved = np.load(toy_run.root / row.path)
        common = {"baseline": "gaussian", "n_steps": config.n_steps, "internal_batch_size": None}
        expected, _ = compute_attributions(model, signals[ecg_id][None], SUPERCLASSES.index(cls), [ecg_id],
                                           seed=7, **common)
        np.testing.assert_allclose(saved, expected[0], rtol=1e-5, atol=1e-6, err_msg=f"{ecg_id} {cls}")
        other, _ = compute_attributions(model, signals[ecg_id][None], SUPERCLASSES.index(cls), [ecg_id],
                                        seed=8, **common)
        assert not np.allclose(saved, other[0], rtol=1e-5, atol=1e-6), f"{ecg_id} {cls}: seed has no effect"


def test_sidecar_and_index_are_published_last(training_data, toy_run, monkeypatch):
    events = []

    def writer(real):
        def write(path, value):
            events.append(Path(path))
            return real(path, value)
        return write

    for name in ("atomic_write_bytes", "atomic_write_json", "atomic_write_csv"):
        monkeypatch.setattr(explain_module, name, writer(getattr(explain_module, name)))
    explain_run(toy_run.root, training_data, _config(max_ecgs=2, n_figures_per_class=1))
    assert events[-2:] == [attribution_sidecar(toy_run, "val"), toy_run.attribution_index("val")]
    suffixes = [path.suffix for path in events[:-2]]
    assert set(suffixes) == {".npy", ".png"}
    assert suffixes.count(".npy") == 2 * len(SUPERCLASSES)


def test_failed_rerun_leaves_no_index_and_no_stage_08_outputs(training_data, toy_run, monkeypatch):
    config = _config(max_ecgs=2)
    explain_run(toy_run.root, training_data, config)
    verify_run(toy_run.root, training_data, config)
    assert toy_run.occlusion_report("val").exists() and toy_run.occlusion_summary("val").exists()
    calls = []
    real = explain_module._save_array

    def failing(path, array):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        real(path, array)

    monkeypatch.setattr(explain_module, "_save_array", failing)
    with pytest.raises(OSError, match="disk full"):
        explain_run(toy_run.root, training_data, config)
    assert not toy_run.attribution_index("val").exists() and not attribution_sidecar(toy_run, "val").exists()
    assert not toy_run.occlusion_report("val").exists() and not toy_run.occlusion_summary("val").exists()
    with pytest.raises(ValueError, match="stage 07"):
        verify_run(toy_run.root, training_data, config)


def test_successful_rerun_removes_stage_08_outputs_and_stale_figures(training_data, toy_run):
    """A val rerun drops val stage 08 outputs and val heatmaps; test heatmaps and other PNGs stay."""
    explain_run(toy_run.root, training_data, _config(max_ecgs=1))
    verify_run(toy_run.root, training_data, _config())
    figures = toy_run.figure("curve").parent
    for name in ("val_00900_norm.png", "test_00905_mi.png", "curve.png"):
        (figures / name).write_bytes(b"png")
    explain_run(toy_run.root, training_data, _config(max_ecgs=1))
    assert sorted(path.name for path in figures.iterdir()) == ["curve.png", "test_00905_mi.png"]
    assert not toy_run.occlusion_report("val").exists() and not toy_run.occlusion_summary("val").exists()


def test_figure_cleanup_matches_only_heatmap_names(training_data, toy_run):
    """Only ``<split>_<5 digits>_<lower-case class>.png`` is a stage 07 heatmap; other val PNGs stay."""
    figures = toy_run.figure("curve").parent
    figures.mkdir(parents=True, exist_ok=True)
    removed = ("val_00900_norm.png", "val_00905_hyp.png")
    kept = ("val_roc.png", "val_0900_norm.png", "val_009000_norm.png", "val_00900_norm.png.bak",
            "test_00900_norm.png")
    for name in removed + kept:
        (figures / name).write_bytes(b"png")
    explain_run(toy_run.root, training_data, _config(max_ecgs=1))
    assert sorted(path.name for path in figures.iterdir()) == sorted(kept)


def test_multi_batch_rows_hold_their_own_ecg(training_data, toy_run, monkeypatch):
    """With BATCH_SIZE 3 the 7 val ECGs run in batches of 3, 3 and 1 (IG chunks of 2): every index row holds
    its own ECG's probability and the attributions of that ECG explained alone."""
    monkeypatch.setattr(explain_module, "BATCH_SIZE", 3)
    config = _config(baseline="gaussian", internal_batch_size=2, n_steps=3)
    explain_run(toy_run.root, training_data, config)
    index = pd.read_csv(toy_run.attribution_index("val"))
    model, checkpoint = load_checkpoint(toy_run.best_checkpoint, "cpu")
    signals = _signals(load_config(training_data).processed_dir, "val", checkpoint["signal_variant"])
    assert len(signals) == 7 > 2 * explain_module.BATCH_SIZE
    assert sorted(set(int(ecg_id) for ecg_id in index.ecg_id)) == sorted(signals)
    assert len(index) == len(signals) * len(SUPERCLASSES)
    for row in index.itertuples(index=False):
        ecg_id, cls = int(row.ecg_id), row[1]
        k = SUPERCLASSES.index(cls)
        with torch.inference_mode():
            logit = model(torch.from_numpy(signals[ecg_id][None]))[0, k].double().item()
        assert row.prob == pytest.approx(1 / (1 + np.exp(-logit)), rel=0, abs=1e-6), (ecg_id, cls)
        expected, _ = compute_attributions(model, signals[ecg_id][None], k, [ecg_id], baseline="gaussian",
                                           n_steps=3, internal_batch_size=None, seed=config.seed)
        np.testing.assert_allclose(np.load(toy_run.root / row.path), expected[0], rtol=1e-5, atol=1e-6,
                                   err_msg=f"{ecg_id} {cls}")


def test_multi_batch_rows_hold_their_own_convergence_delta(training_data, toy_run, monkeypatch):
    """Oracle: compute_attributions on each ECG alone. With BATCH_SIZE 3 the 7 val ECGs run in batches of 3, 3
    and 1, and every index row's convergence_delta is its own ECG's single-call delta. The baseline is
    gaussian because with zeros every toy delta is below 1e-8, too small to tell the rows apart."""
    monkeypatch.setattr(explain_module, "BATCH_SIZE", 3)
    config = _config(baseline="gaussian", n_steps=3, internal_batch_size=2)
    explain_run(toy_run.root, training_data, config)
    index = pd.read_csv(toy_run.attribution_index("val"))
    model, checkpoint = load_checkpoint(toy_run.best_checkpoint, "cpu")
    signals = _signals(load_config(training_data).processed_dir, "val", checkpoint["signal_variant"])
    ids = sorted(signals)
    assert len(ids) == 7 > 2 * explain_module.BATCH_SIZE
    assert len(index) == len(ids) * len(SUPERCLASSES)
    common = {"baseline": config.baseline, "n_steps": config.n_steps, "internal_batch_size": None,
              "seed": config.seed}
    reference = {}
    for k, cls in enumerate(SUPERCLASSES):
        for ecg_id in ids:
            _, delta = compute_attributions(model, signals[ecg_id][None], k, [ecg_id], **common)
            reference[ecg_id, cls] = float(delta[0])
    for row in index.itertuples(index=False):
        ecg_id, cls = int(row.ecg_id), row[1]
        assert row.convergence_delta == pytest.approx(reference[ecg_id, cls], rel=0, abs=1e-6), (ecg_id, cls)
    size = explain_module.BATCH_SIZE
    batches = [ids[start:start + size] for start in range(0, len(ids), size)]
    assert any(abs(reference[later, cls] - reference[batch[0], cls]) > 1e-5
               for cls in SUPERCLASSES for batch in batches for later in batch[1:])


def test_filt_heatmaps_use_filt_norm_stats(training_data, tmp_path, monkeypatch):
    """Oracle: the stored filt mV row. Each heatmap waveform of a filt run equals it; inverting the filt
    z-score with the raw stats instead would miss it by more than 1e-4."""
    run = publish_toy_run(training_data, tmp_path, variant="filt")
    captured = []

    def capture(path, signal_mv, attribution, **kwargs):
        captured.append((int(path.name.split("_")[1]), np.array(signal_mv, dtype=np.float64)))

    monkeypatch.setattr(explain_module, "_save_figure", capture)
    explain_run(run.root, training_data, _config(max_ecgs=2, n_figures_per_class=1, n_steps=3))
    assert captured
    processed = load_config(training_data).processed_dir
    names = split_artifact_names("val")
    stored = np.load(processed / names["filt"]).astype(np.float64)
    rows = {int(ecg_id): row for row, ecg_id in enumerate(pd.read_csv(processed / names["meta"]).ecg_id)}
    stats = {variant: json.loads((processed / f"norm_stats_{variant}.json").read_text(encoding="utf-8"))
             for variant in ("raw", "filt")}
    mean = {variant: np.asarray(stats[variant]["mean"], dtype=np.float64)[:, None] for variant in stats}
    std = {variant: np.asarray(stats[variant]["std"], dtype=np.float64)[:, None] for variant in stats}
    for ecg_id, signal_mv in captured:
        expected = stored[rows[ecg_id]]
        assert signal_mv.size and signal_mv.shape == expected.shape
        np.testing.assert_allclose(signal_mv, expected, rtol=0, atol=1e-4, err_msg=str(ecg_id))
        z_score = (expected - mean["filt"]) / std["filt"]
        assert np.abs(z_score * std["raw"] + mean["raw"] - expected).max() > 1e-4, ecg_id


class _OtherIdDataset:
    """A dataset whose every row reports ECG 999."""

    def __getitem__(self, row: int):
        return torch.zeros(1, 4), torch.zeros(len(SUPERCLASSES)), 999


def test_load_signals_rejects_a_row_of_another_ecg():
    """A row whose dataset ECG ID differs from the requested ecg_id is rejected."""
    records = pd.DataFrame({"ecg_id": [5], "row": [0]})
    with pytest.raises(ValueError, match="ecg_id"):
        explain_module.load_signals(_OtherIdDataset(), records)


def _published_outputs(toy_run) -> dict[Path, bytes]:
    paths = (toy_run.attribution_index("val"), attribution_sidecar(toy_run, "val"),
             toy_run.occlusion_report("val"), toy_run.occlusion_summary("val"))
    return {path: path.read_bytes() for path in paths}


def test_failure_after_cleanup_leaves_no_index_and_no_stage_08_outputs(training_data, toy_run, monkeypatch):
    """Opening the split's signals happens after the old index and stage 08 outputs are removed."""
    config = _config(max_ecgs=1)
    explain_run(toy_run.root, training_data, config)
    verify_run(toy_run.root, training_data, config)
    old = _published_outputs(toy_run)

    def unreadable(*args, **kwargs):
        raise OSError("val signals unreadable")

    monkeypatch.setattr(explain_module, "PTBXLDataset", unreadable)
    with pytest.raises(OSError, match="val signals unreadable"):
        explain_run(toy_run.root, training_data, config)
    assert [path.name for path in old if path.exists()] == []


def test_no_ecgs_to_explain_keeps_the_published_outputs(training_data, toy_run, monkeypatch):
    """A split without ECGs is rejected before the old index, sidecar and stage 08 outputs are removed."""
    config = _config(max_ecgs=1)
    explain_run(toy_run.root, training_data, config)
    verify_run(toy_run.root, training_data, config)
    old = _published_outputs(toy_run)
    real = explain_module.split_records
    monkeypatch.setattr(explain_module, "split_records", lambda cfg, split: real(cfg, split).iloc[:0])
    with pytest.raises(ValueError, match="no ECGs to explain"):
        explain_run(toy_run.root, training_data, config)
    assert old == _published_outputs(toy_run)


def test_tampered_sidecar_or_index_is_rejected(training_data, toy_run):
    explain_run(toy_run.root, training_data, _config(max_ecgs=2))
    _, checkpoint = load_checkpoint(toy_run.best_checkpoint, "cpu")
    checkpoint_sha256 = sha256_file(toy_run.best_checkpoint)
    sidecar, index_path = attribution_sidecar(toy_run, "val"), toy_run.attribution_index("val")
    identity = json.loads(sidecar.read_text(encoding="utf-8"))
    index = pd.read_csv(index_path)
    read_attribution_index(toy_run, "val", checkpoint, checkpoint_sha256)
    sidecar_cases = {"data_config_hash": "0" * 64, "signal_variant": "other", "target": "prob",
                     "ecg_ids": identity["ecg_ids"][:1]}
    swapped = index.copy()
    swapped.loc[[0, 1], "path"] = index.loc[[1, 0], "path"].to_numpy()
    duplicated = index.copy()
    duplicated.iloc[1] = index.iloc[0]  # same ECG IDs and row count, one (ecg_id, class) twice, own path
    assert int(duplicated.ecg_id[1]) == int(index.ecg_id[1]) and len(duplicated) == len(index)
    index_cases = {"missing row": index.iloc[:-1], "extra column": index.assign(extra=1),
                   "wrong path": swapped, "duplicated row": duplicated}
    cases = [("sidecar " + key, {**identity, key: value}, index) for key, value in sidecar_cases.items()]
    cases += [("index " + name, identity, frame) for name, frame in index_cases.items()]
    for name, tampered_identity, tampered_index in cases:
        sidecar.write_text(json.dumps(tampered_identity), encoding="utf-8")
        tampered_index.to_csv(index_path, index=False)
        with pytest.raises(ValueError, match="stage 07"):
            read_attribution_index(toy_run, "val", checkpoint, checkpoint_sha256)
            pytest.fail(f"{name} was accepted")


def test_other_processed_data_is_rejected(training_data, toy_run):
    """A data config whose manifest hash differs from the checkpoint's stops stage 07 and stage 08."""
    explain_run(toy_run.root, training_data, _config(max_ecgs=1))
    data = load_config(training_data)
    other = data.processed_dir.with_name(data.processed_dir.name + "_other")
    shutil.copytree(data.processed_dir, other)
    manifest = json.loads((other / "manifest.json").read_text(encoding="utf-8"))
    manifest["config_hash"] = "0" * 64
    (other / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    values = yaml.safe_load(training_data.read_text(encoding="utf-8"))
    values["processed_dir"] = other.relative_to(training_data.parent.parent).as_posix()
    other_config = training_data.with_name("other.yaml")
    other_config.write_text(yaml.safe_dump(values), encoding="utf-8")
    index = toy_run.attribution_index("val").read_bytes()
    with pytest.raises(ValueError, match="data_config_hash"):
        explain_run(toy_run.root, other_config, _config(max_ecgs=1))
    assert toy_run.attribution_index("val").read_bytes() == index
    with pytest.raises(ValueError, match="data_config_hash"):
        verify_run(toy_run.root, other_config, _config())
    assert not toy_run.occlusion_report("val").exists()


def test_cli_split_writes_only_that_split(training_data, toy_run, tmp_path):
    """``--split test`` and ``target_split: test`` publish test outputs and no val outputs."""
    common = ["--run-dir", str(toy_run.root), "--data-config", str(training_data)]
    val_config = ["--explain-config", str(config_file(tmp_path, max_ecgs=1))]
    assert main(["explain", "--split", "test", *common, *val_config]) == 0
    assert toy_run.attribution_index("test").exists() and not toy_run.attribution_index("val").exists()
    assert main(["verify", "--split", "test", *common, *val_config]) == 0
    assert toy_run.occlusion_summary("test").exists() and toy_run.occlusion_report("test").exists()
    assert not toy_run.occlusion_summary("val").exists() and not toy_run.occlusion_report("val").exists()

    toy_run.attribution_index("test").unlink()
    test_config = ["--explain-config", str(config_file(tmp_path, max_ecgs=1, target_split="test"))]
    assert main(["explain", *common, *test_config]) == 0
    assert main(["verify", *common, *test_config]) == 0
    assert toy_run.attribution_index("test").exists() and toy_run.occlusion_summary("test").exists()
    assert not toy_run.attribution_index("val").exists() and not toy_run.occlusion_summary("val").exists()
