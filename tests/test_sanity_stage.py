"""Stage 12 cascade, cohort agreement and publication on synthetic ECGs."""

import math
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from test_window_occlusion_stage import _args, _eligible, _publish_pairs

from ecgxai.artifacts import RunPaths
from ecgxai.config import LEADS, SUPERCLASSES
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.explainability import atlas, cli, sanity
from ecgxai.explainability.explain import attribution_sidecar, explain_run, load_signals, split_records
from ecgxai.explainability.phases import WINDOWS, detect_r_peaks, window_labels
from ecgxai.explainability.window_occlusion import window_occlusion_run
from ecgxai.io_utils import atomic_write_json, read_json, sha256_file
from ecgxai.models.resnet1d import ResNet1D

pytest_plugins = ("test_window_occlusion_stage",)
SHARES = [f"share_{name}" for name in (*WINDOWS, *LEADS)]


def test_randomized_models():
    model = ResNet1D(12, 5, 4, 7, 2, 0.2, [1, 2, 1])
    with torch.no_grad():
        for value in model.state_dict().values():
            value.fill_(7)
    names = ["head", *(f"stage{i}" for i in range(len(model.stages), 0, -1)), "stem"]
    assert [name for name, _ in sanity.cascade_levels(model)] == names
    with pytest.raises(ValueError, match="stem|stages|head"):
        sanity.cascade_levels(torch.nn.Linear(2, 3))
    prefixes = ["head.", *(f"stages.{i}." for i in reversed(range(len(model.stages)))), "stem."]

    def snapshot(net):
        return {k: v.clone() for k, v in net.state_dict().items()}

    original = snapshot(model)
    rng = torch.get_rng_state()
    runs = []
    for _ in range(2):
        history = []
        previous_net = None
        before = original
        for i, (name, seed, net) in enumerate(sanity.randomized_models(model, 9)):
            assert (name, seed) == (names[i], 9001 + i)
            if history:
                assert net is previous_net
            previous_net = net
            state = snapshot(net)
            for key, v in state.items():
                block = next(j for j, prefix in enumerate(prefixes) if key.startswith(prefix))
                if block == i:
                    assert not torch.equal(v, original[key]), key
                    if key.endswith(("running_mean", "num_batches_tracked")):
                        assert torch.all(v == 0)
                    if key.endswith("running_var"):
                        assert torch.all(v == 1)
                else:
                    assert torch.equal(v, before[key] if block < i else original[key]), key
            history.append(state)
            before = state
        assert len(history) == len(names)
        assert torch.equal(torch.get_rng_state(), rng)
        assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())
        runs.append(history)
    for left, right in zip(*runs, strict=True):
        assert all(torch.equal(v, right[k]) for k, v in left.items())


def test_reference_row_examples():
    labels = np.repeat(np.arange(len(WINDOWS)), 2)
    trained = np.arange(1., len(LEADS) * len(labels) + 1).reshape(len(LEADS), -1) / 2
    trained[:, 1::2] *= -1
    trained_shares = atlas.pair_shares(trained, labels)
    cells = trained_shares["cell"]
    assert cells.shape == (len(LEADS), len(WINDOWS)) and (cells > 0).all()
    assert np.unique(cells).size == cells.size
    assert np.unique(np.abs(trained)).size == trained.size
    assert (atlas.pair_shares(-trained, labels)["cell"] > 0).all()
    for other, signed in ((2 * trained, 1), (-trained, -1)):
        row = sanity.reference_row(trained, other, labels)
        assert row["rho_abs"] == pytest.approx(1)
        assert row["rho_signed"] == pytest.approx(signed)
        expected = atlas.pair_shares(other, labels)
        assert all(row[k] == pytest.approx(expected[k]) for k in SHARES)
        if signed == 1:
            assert row["rho_cell"] == pytest.approx(1)
            assert all(row[k] == pytest.approx(trained_shares[k]) for k in SHARES)
    for constant in (1, 0, -1):
        row = sanity.reference_row(trained, np.full_like(trained, constant), labels)
        assert all(math.isnan(row[k]) for k in ("rho_abs", "rho_signed", "rho_cell"))
        if constant <= 0:
            assert all(math.isnan(row[k]) for k in SHARES)
    equal = np.ones_like(trained)
    assert math.isnan(sanity.reference_row(equal, equal, labels)["rho_cell"])
    assert math.isnan(sanity.reference_row(-equal, trained, labels)["rho_cell"])
    integer = trained.astype(np.int8)
    integer[0, 0] = np.iinfo(np.int8).min
    assert sanity.reference_row(integer, integer.astype(float), labels)["rho_abs"] == pytest.approx(1)


def _signal(paths, data, ecg_id):
    variant = read_json(attribution_sidecar(paths, "val"))["signal_variant"]
    dataset = PTBXLDataset(data.processed_dir, "val", variant=variant, return_ids=True)
    records = split_records(data, "val")
    x = load_signals(dataset, records.loc[records.ecg_id.eq(ecg_id)])[0]
    return x, window_labels(detect_r_peaks(x, data.sampling_rate), x.shape[1], data.sampling_rate)


def _outputs(paths):
    return [paths.faithfulness("val", k) for k in ("sanity_pairs", "sanity", "sanity_summary")]


def test_cli_existing_run(training_data, published, caplog):
    paths, data, config = published
    csv, png, marker = _outputs(paths)
    csv.parent.rmdir()
    eligible = _eligible(pd.read_csv(paths.atlas("val", "pairs"))).set_index(["ecg_id", "class"])
    assert len(eligible) > 0
    # The published sidecar owns the IG settings. Only the internal batch size comes from this run.
    identity = read_json(attribution_sidecar(paths, "val"))
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings["xai"].update(baseline="gaussian", n_steps=2, internal_batch_size=3)
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with caplog.at_level("INFO"):
        assert cli.main(["sanity-check", *_args(published, training_data), "--split", "val"]) == 0
    assert f"Sanity check of {len(eligible)} pairs written to {csv.parent}" in caplog.text
    rows = pd.read_csv(csv)
    assert tuple(rows.columns) == sanity.SANITY_COLUMNS
    assert png.read_bytes().startswith(b"\x89PNG")
    summary = read_json(marker)
    assert summary["ig"] == {**{k: identity[k] for k in ("baseline", "n_steps", "seed")},
                             "internal_batch_size": 3,
                             "stage07_precision": "as run by stage 07 (TF32 not controlled)",
                             "recomputed_precision": "float32, TF32 off"}
    levels = ["head", "stage4", "stage3", "stage2", "stage1", "stem"]
    refs = ["trained", "trained_recomputed", *levels, "amplitude"]
    assert summary["levels"] == levels and summary["references"] == refs
    assert summary["n_cascades"] == 1 and summary["tf32"] is False
    assert summary["level_seeds"] == {n: 1000 * summary["ig"]["seed"] + i for i, n in enumerate(levels, 1)}
    keys = sorted(eligible.index, key=lambda p: (p[0], SUPERCLASSES.index(p[1])))
    assert list(rows[["ecg_id", "class", "reference"]].itertuples(index=False, name=None)) == [
        (*key, ref) for key in keys for ref in refs]
    trained = rows.loc[rows.reference == "trained"].set_index(["ecg_id", "class"])
    np.testing.assert_allclose(trained[SHARES], eligible.loc[trained.index, SHARES], atol=1e-9, rtol=0)
    assert trained.rho_abs.dropna().tolist() == pytest.approx([1] * trained.rho_abs.count())
    assert rows.loc[rows.reference == "trained_recomputed", "rho_abs"].gt(0.99).all()
    assert rows.ig_delta.isna().equals(rows.reference.isin(["trained", "amplitude"]))
    sample = rows.loc[rows.reference == "amplitude"].iloc[0]
    x, labels = _signal(paths, data, sample.ecg_id)
    amp = atlas.pair_shares(np.abs(x), labels)
    assert all(sample[k] == pytest.approx(amp[k]) for k in SHARES)
    atlas_summary = read_json(paths.atlas("val", "summary"))
    assert summary["provenance"] == atlas_summary["provenance"]
    assert summary["atlas"] == {f"{k}_sha256": sha256_file(paths.atlas("val", k))
                                for k in ("pairs", "summary")}
    assert summary["max_abs_share_diff"] <= 1e-9
    assert summary["max_abs_prob_diff"] <= summary["prob_tolerance"]
    for cls in SUPERCLASSES:
        group = summary["groups"][cls]
        cohort = eligible.xs(cls, level="class")
        assert (group["n_pairs"], group["n_patients"]) == (len(cohort), cohort.patient_id.nunique())
        assert all(group["references"][r]["ig_delta"] is None for r in ("trained", "amplitude"))
        estimates = group["references"]["trained"]["enrichment"]
        expected = atlas_summary["groups"]["true_positive"][cls]["enrichment"]
        for w in WINDOWS:
            assert estimates[w]["mean"] == pytest.approx(expected[w]["mean"])


def test_script_wrapper(training_data, published, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "12_sanity_check.py"
    monkeypatch.setattr(sys, "argv", [str(script), *_args(published, training_data)])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(script), run_name="__main__")
    assert stop.value.code == 0


def test_ig_batches(monkeypatch):
    cls = SUPERCLASSES[1]
    ids = list(range(1, 131))
    pairs = pd.DataFrame({"ecg_id": ids[::-1], "class": cls})
    signals = {i: np.full((len(LEADS), len(WINDOWS)), i, np.float32) for i in ids}
    labels = dict.fromkeys(ids, np.arange(len(WINDOWS)))
    trained = {(i, cls): signals[i] for i in ids}
    settings = {"baseline": "gaussian", "n_steps": 3, "seed": 18, "internal_batch_size": 16}
    calls = []
    cpu_model = torch.nn.Linear(1, 1)

    def observe(model, x, class_i, selected, **kwargs):
        assert torch.is_grad_enabled() and not model.training and model is not cpu_model
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        assert class_i == SUPERCLASSES.index(cls) and kwargs == settings
        np.testing.assert_array_equal(x[:, 0, 0], selected)
        calls.append(selected)
        return x, np.asarray(selected) * -0.5

    monkeypatch.setattr(sanity, "compute_attributions", observe)
    with torch.no_grad():
        rows = sanity._recompute("head", cpu_model, "cpu", pairs, signals, labels, trained, settings)
    assert calls == [ids[:128], ids[128:]]
    assert [row["ig_delta"] for row in rows] == [-0.5 * i for i in ids]


@pytest.mark.parametrize("fault", ["marker", "pairs", "swapped", "missing", "bad_zip", "settings",
                                   "probability", "enrichment", "missing_class", "missing_window",
                                   "missing_mean", "list_mean", "string_mean", "share", "beats", "time"])
def test_prechecks_preserve_outputs(published, monkeypatch, fault):
    paths, data, config = published
    files = _outputs(paths)
    for path in files:
        path.write_bytes(path.name.encode())
    marker = paths.atlas("val", "summary")
    pairs_path = paths.atlas("val", "pairs")
    pairs = pd.read_csv(pairs_path)
    pair = _eligible(pairs).iloc[0]
    path = paths.attribution("val", int(pair.ecg_id), pair["class"])
    message = "rerun stage 10"
    if fault == "marker":
        marker.unlink()
        message = "run stage 10"
    elif fault == "pairs":
        pairs_path.write_bytes(pairs_path.read_bytes() + b"\n")
        message = "pairs_sha256.*rerun stage 10"
    elif fault == "swapped":
        values = np.load(path)
        _, labels = _signal(paths, data, pair.ecg_id)
        positions = np.flatnonzero(labels == labels[0])
        j = positions[values[0, positions] != values[0, 0]][0]
        values[0, [0, j]] = values[0, [j, 0]]
        np.save(path, values)
        message = "attributions differ from the stage 10 fingerprint"
    elif fault == "missing":
        excluded = pairs.loc[~pairs.index.isin(_eligible(pairs).index)].iloc[0]
        path = paths.attribution("val", int(excluded.ecg_id), excluded["class"])
        path.unlink()
        message = f"{path.name}.*rerun stage 07"
    elif fault == "bad_zip":
        path.write_bytes(b"PK\x03\x04junk")
        message = r"attributions differ from the stage 10 fingerprint; rerun stage 10 \(atlas\)"
    elif fault == "settings":
        sidecar = attribution_sidecar(paths, "val")
        identity = read_json(sidecar)
        identity["n_steps"] += 1
        atomic_write_json(sidecar, identity)
        summary = read_json(marker)
        summary["fingerprints"]["index_json"] = sha256_file(sidecar)
        atomic_write_json(marker, summary)
        message = "n_steps.*rerun stage 10"
    elif fault == "probability":
        load = sanity.load_checkpoint

        def shifted(*args):
            model, checkpoint = load(*args)
            model.register_forward_hook(lambda module, inputs, output: output + 3)
            return model, checkpoint

        monkeypatch.setattr(sanity, "load_checkpoint", shifted)
        message = f"ecg_id {pair.ecg_id}, {pair['class']}.*rerun stages 06-10"
    elif fault in ("list_mean", "string_mean"):
        summary = read_json(marker)
        cell = summary["groups"]["true_positive"][pair["class"]]["enrichment"][WINDOWS[0]]
        cell["mean"] = [cell["mean"]] if fault == "list_mean" else str(cell["mean"])
        atomic_write_json(marker, summary)
        message = rf"{pair['class']}, {WINDOWS[0]}: .*rerun stage 10 \(atlas\)"
    elif fault in ("enrichment", "missing_class", "missing_window", "missing_mean"):
        read = sanity.read_json

        def changed(p):
            value = read(p)
            if p == marker:
                groups = value["groups"]["true_positive"]
                enrichment = groups[pair["class"]]["enrichment"]
                if fault == "missing_class":
                    del groups[pair["class"]]
                elif fault == "missing_window":
                    del enrichment[WINDOWS[0]]
                elif fault == "missing_mean":
                    del enrichment[WINDOWS[0]]["mean"]
                else:
                    enrichment[WINDOWS[0]]["mean"] = 12345
            return value

        monkeypatch.setattr(sanity, "read_json", changed)
        message = "enrichment.*rerun stage 10"
    else:
        col = {"share": SHARES[0], "beats": "n_beats", "time": f"time_{WINDOWS[0]}"}[fault]
        pairs.loc[pair.name, col] += 0.1 if fault != "beats" else 1
        _publish_pairs(paths, pairs)
    with pytest.raises(ValueError, match=message):
        sanity.sanity_run(paths.root, data, config)
    assert all(p.read_bytes() == p.name.encode() for p in files)


@pytest.mark.parametrize("header", [
    b"{", b"{1: 0, 'foo': 1}", b"{'descr': (), 'fortran_order': False, 'shape': (2,)}",
    b"{'descr': 'i4', 'fortran_order': False, 'shape': (10000000000000000000000,)}",
])
def test_unreadable_npy_header(tmp_path, header):
    paths = RunPaths(tmp_path)
    cls = SUPERCLASSES[0]
    pairs = pd.DataFrame({"ecg_id": [1], "class": [cls]})
    path = paths.attribution("val", 1, cls)
    path.parent.mkdir(parents=True)
    path.write_bytes(np.lib.format.magic(1, 0) + len(header).to_bytes(2, "little") + header)
    with pytest.raises(ValueError, match="attributions differ from the stage 10 fingerprint"):
        sanity._stored_maps(paths, "val", pairs, pairs, "old digest", 2)
    with pytest.raises(ValueError, match=rf"{path.name}.*rerun stage 07 \(explain\)"):
        sanity._stored_maps(paths, "val", pairs, pairs, sha256_file(path), 2)


@pytest.mark.parametrize("invalid", [True, False, {"mean": 1}, float("nan"), float("inf"), 10**500])
def test_enrichment_requires_finite_scalar(invalid):
    cls, window = SUPERCLASSES[0], WINDOWS[0]
    groups = {cls: {"references": {"trained": {"enrichment": {window: {"mean": 1.0}}}}}}
    atlas_groups = {cls: {"enrichment": {window: {"mean": invalid}}}}
    with pytest.raises(ValueError, match=rf"{cls}, {window}: .*rerun stage 10 \(atlas\)"):
        sanity._check_enrichment(groups, atlas_groups)


@pytest.mark.parametrize("nonfinite", [True, False])
def test_ig_failure_invalidates_marker_and_figure(published, monkeypatch, nonfinite):
    paths, data, config = published
    csv, png, marker = _outputs(paths)
    for path in (csv, png, marker):
        path.write_bytes(b"old")

    def broken(model, x, class_i, ids, **kwargs):
        if nonfinite:
            return np.full(x.shape, np.nan), np.zeros(len(ids))
        raise ValueError("IG failed")

    monkeypatch.setattr(sanity, "compute_attributions", broken)
    with pytest.raises(ValueError, match="trained_recomputed.*ecg_id" if nonfinite else "IG failed"):
        sanity.sanity_run(paths.root, data, config)
    assert not marker.exists() and not png.exists() and csv.read_bytes() == b"old"


def test_write_order_and_repeatability(published, monkeypatch):
    paths, data, config = published
    csv, png, marker = _outputs(paths)
    marker.write_bytes(b"old")
    writes = []

    def record(writer):
        def observed(path, contents):
            assert not marker.exists()
            writes.append(path)
            writer(path, contents)
        return observed

    for name in ("atomic_write_csv", "atomic_write_bytes", "atomic_write_json"):
        monkeypatch.setattr(sanity, name, record(getattr(sanity, name)))
    first = sanity.sanity_run(paths.root, data, config)
    table = csv.read_bytes()
    assert sanity.sanity_run(paths.root, data, config) == first
    assert table == csv.read_bytes()
    assert writes == [csv, png, marker] * 2


def test_outer_inference_mode_matches_normal_csv(published):
    paths, data, config = published
    summary = sanity.sanity_run(paths.root, data, config)
    assert summary["coverage"]["n_eligible_pairs"] > 0
    csv = paths.faithfulness("val", "sanity_pairs")
    expected = csv.read_bytes()
    with torch.inference_mode():
        sanity.sanity_run(paths.root, data, config)
        assert torch.is_inference_mode_enabled()
    assert csv.read_bytes() == expected


def test_outer_autocast_matches_normal_csv(published):
    paths, data, config = published
    normal = sanity.sanity_run(paths.root, data, config)
    assert normal["coverage"]["n_eligible_pairs"] > 0
    csv = paths.faithfulness("val", "sanity_pairs")
    expected = csv.read_bytes()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = sanity.sanity_run(paths.root, data, config)
    assert result["max_abs_prob_diff"] == normal["max_abs_prob_diff"]
    assert csv.read_bytes() == expected


def test_upstream_invalidation(published):
    paths, data, config = published
    files = _outputs(paths)
    for p in files:
        p.write_bytes(b"old")
    window_occlusion_run(paths.root, data, config)
    assert all(p.read_bytes() == b"old" for p in files)
    for run in (atlas.atlas_run, explain_run):
        files[-1].write_bytes(b"old")
        run(paths.root, data, config)
        assert not files[-1].exists()


@pytest.mark.parametrize("published", [1.0], indirect=True)
def test_empty_cohort(published):
    paths, data, config = published
    summary = sanity.sanity_run(paths.root, data, config)
    assert summary["max_abs_prob_diff"] is None and summary["max_abs_share_diff"] is None
    assert not any(summary["coverage"].values())
    rows = pd.read_csv(_outputs(paths)[0])
    assert rows.empty and tuple(rows.columns) == sanity.SANITY_COLUMNS
    fig = sanity.sanity_figure(summary["groups"], summary["references"], "val: 0 pairs from 0 ECGs")
    assert all("no data" in [t.get_text() for t in ax.texts] for ax in fig.axes)


def test_patient_weighting_and_missing_mass():
    rows = pd.DataFrame([{"ecg_id": i, "class": SUPERCLASSES[0], "patient_id": patient,
                          "reference": "head", "rho_abs": rho, "rho_signed": rho, "rho_cell": np.nan,
                          "ig_delta": delta, **dict.fromkeys(SHARES, mass),
                          **dict.fromkeys((f"time_{w}" for w in WINDOWS), 1 / len(WINDOWS))}
                         for i, (patient, rho, mass, delta) in enumerate([
                             ("01", 1, 0.1, -3), ("01", 1, 0.3, 2), ("1", -1, np.nan, np.nan)])])
    groups = {cls: {"references": {}} for cls in SUPERCLASSES}
    sanity._add_reference(groups, rows, "head", seed=4, ref_i=2)
    ref = groups[SUPERCLASSES[0]]["references"]["head"]
    assert ref["rho_abs"] == {"n_pairs": 3, "n_patients": 2, "median": 1, "q25": 0, "q75": 1,
                              "patient_mean": 0}
    assert ref["rho_cell"]["median"] is None and ref["rho_cell"]["n_pairs"] == 0
    assert ref["ig_delta"] == {"n_pairs": 2, "median_abs": 2.5, "max_abs": 3}
    e = ref["enrichment"][WINDOWS[0]]
    assert ref["n_pairs_with_mass"] == e["n_pairs"] == 2
    assert e["n_patients"] == 1 and e["mean"] == pytest.approx(0.2 * len(WINDOWS))


def test_sanity_figure():
    refs = ["trained", "amplitude"]
    groups = {cls: {"n_patients": 0, "references": {r: {
        "enrichment": {w: dict.fromkeys(("mean", "ci_low", "ci_high")) for w in WINDOWS},
        "rho_abs": dict.fromkeys(("median", "q25", "q75"))} for r in refs}} for cls in SUPERCLASSES}
    group = groups[SUPERCLASSES[1]]
    group["n_patients"] = 12
    group["references"]["amplitude"]["enrichment"][WINDOWS[0]].update(mean=0.1, ci_low=0.2, ci_high=0.4)
    group["references"]["trained"]["rho_abs"].update(median=0.5, q25=0.3, q75=0.7)
    fig = sanity.sanity_figure(groups, refs, "val: 12 pairs from 12 ECGs")
    assert len(fig.axes) == 2 * len(SUPERCLASSES)
    top, bottom = fig.axes[1], fig.axes[len(SUPERCLASSES) + 1]
    assert top.get_title() == f"{SUPERCLASSES[1]} (n=12 patients)"
    assert [t.get_text() for t in top.get_legend().get_texts()] == list(WINDOWS)
    for ax, expected in ((top, [[1, 0.2], [1, 0.4]]), (bottom, [[0, 0.3], [0, 0.7]])):
        segment, = [s for collection in ax.collections for s in collection.get_segments()]
        np.testing.assert_allclose(segment, expected)
    assert "no data" in [t.get_text() for t in fig.axes[0].texts]
    assert "val: 12 pairs from 12 ECGs" in fig.get_suptitle()


def test_faithfulness_paths(tmp_path):
    assert _outputs(RunPaths(tmp_path)) == [tmp_path / "xai_faithfulness" / f"val_{name}" for name in
                                           ("sanity_pairs.csv", "sanity.png", "sanity_summary.json")]
