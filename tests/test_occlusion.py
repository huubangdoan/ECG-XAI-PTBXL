"""Stage 08 occlusion checks on toy models and on stage 07 indexes over synthetic splits."""

import hashlib
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from scipy.stats import wilcoxon
from torch import nn

from ecgxai.artifacts import RunPaths, create_run
from ecgxai.config import LEADS, SUPERCLASSES, load_config
from ecgxai.data.dataset import PTBXLDataset
from ecgxai.evaluation.predict import load_checkpoint
from ecgxai.evaluation.thresholds import DEFAULT_GRID, write_thresholds
from ecgxai.explainability import occlusion as occlusion_module
from ecgxai.explainability.cli import main
from ecgxai.explainability.config import load_explain_config
from ecgxai.explainability.explain import INDEX_COLUMNS, attribution_sidecar, explain_run
from ecgxai.explainability.integrated_gradients import compute_attributions
from ecgxai.explainability.occlusion import (
    PROVENANCE_KEYS,
    REPORT_COLUMNS,
    STATISTIC_KEYS,
    SUMMARY_KEYS,
    check_control_windows,
    high_start,
    legal_starts,
    occlusion_pair,
    summarize_occlusion,
    verify_run,
)
from ecgxai.io_utils import read_json, sha256_file
from ecgxai.models import build_model

EXPLAIN_PATH = Path(__file__).resolve().parents[1] / "configs/explain.yaml"
MODEL_PARAMS = {"in_channels": len(LEADS), "num_classes": len(SUPERCLASSES), "base_filters": 8,
                "kernel_size": 7, "stride": 2, "dropout": 0.2, "blocks_per_stage": [1, 1, 1, 1]}


class WindowToy(nn.Module):
    """Every class logit is the sum of lead 0 over samples 100 to 149."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, 0, 100:150].sum(dim=-1, keepdim=True).repeat(1, len(SUPERCLASSES))


TOY_WEIGHTS = 0.002 + 0.0005 * np.arange(len(SUPERCLASSES))
TOY_BIASES = np.linspace(-1.0, -3.0, len(SUPERCLASSES))


class ClassLeadToy(nn.Module):
    """Class k's logit is TOY_WEIGHTS[k] * sum(x[lead k]) + TOY_BIASES[k] in float64: class k reads lead k."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sums = x[:, :len(SUPERCLASSES)].double().sum(dim=-1)
        return sums * torch.from_numpy(TOY_WEIGHTS) + torch.from_numpy(TOY_BIASES)


def _toy_probability(x: np.ndarray, class_index: int) -> float:
    """The test's own NumPy forward pass of ClassLeadToy for one class."""
    lead_sum = np.asarray(x, dtype=np.float64)[class_index].sum()
    logit = TOY_WEIGHTS[class_index] * lead_sum + TOY_BIASES[class_index]
    return float(1 / (1 + np.exp(-logit)))


def test_worked_example_finds_the_informative_window():
    x = np.ones((len(LEADS), 1000), dtype=np.float32)
    attribution, _ = compute_attributions(WindowToy(), x[None], 0, [1], baseline="zeros", n_steps=8,
                                          internal_batch_size=None, seed=0)
    result = occlusion_pair(WindowToy(), x, attribution[0], 0, window_size=50, step_size=25,
                            rng=np.random.default_rng(0))
    assert result["high_start"] == 100
    assert result["control_start"] + 50 <= 100 or result["control_start"] >= 150
    assert result["drop_high"] == pytest.approx(torch.sigmoid(torch.tensor(50.0)).item() - 0.5)
    assert result["drop_control"] == 0
    assert result["drop_high"] > result["drop_control"]


def test_occlusion_pair_matches_a_numpy_oracle_for_every_class():
    """Windows, keyed control draw and both drops of class k come from class k's logit and window."""
    n_samples, window, step, seed, ecg_id = 1000, 50, 25, 42, 905
    x = (0.5 + 0.1 * np.arange(len(LEADS))[:, None]
         + 0.3 * np.sin(np.arange(n_samples) / 7.0)[None, :]).astype(np.float32)
    model = ClassLeadToy()
    for k in range(len(SUPERCLASSES)):
        placed = 100 * (k + 1)
        attribution = np.zeros_like(x)
        attribution[k, placed:placed + window] = 1.0 + k
        result = occlusion_pair(model, x, attribution, k, window_size=window, step_size=step,
                                rng=np.random.default_rng([seed, ecg_id, k]))
        free = [start for start in range(0, n_samples - window + 1, step)
                if start + window <= placed or start >= placed + window]
        control = int(np.random.default_rng([seed, ecg_id, k]).choice(free))
        assert (result["high_start"], result["control_start"]) == (placed, control), SUPERCLASSES[k]
        for start, key in ((placed, "drop_high"), (control, "drop_control")):
            occluded = x.astype(np.float64)
            occluded[:, start:start + window] = 0  # every lead, the train mean in z-score space
            expected = _toy_probability(x, k) - _toy_probability(occluded, k)
            assert abs(expected) > 1e-4
            assert result[key] == pytest.approx(expected, rel=0, abs=1e-9), (SUPERCLASSES[k], key)
        # The toy is wired per class: zeroing lead k moves logit k and no other logit.
        lead_only = x.copy()
        lead_only[k, placed:placed + window] = 0
        with torch.no_grad():
            logits = model(torch.from_numpy(np.stack([x, lead_only]))).numpy()
        others = [j for j in range(len(SUPERCLASSES)) if j != k]
        np.testing.assert_array_equal(logits[0, others], logits[1, others])
        assert logits[0, k] != logits[1, k]


def test_window_rules():
    starts = legal_starts(1000, 50, 25)
    assert starts[0] == 0 and starts[-1] == 950 and len(starts) == 39
    assert high_start(np.ones((len(LEADS), 1000)), starts, 50) == 0
    negative = -np.ones((len(LEADS), 1000))
    negative[3, 500:550] = 0.5
    assert high_start(negative, starts, 50) == 500
    with pytest.raises(ValueError, match="window_size"):
        legal_starts(1000, 1001, 25)


def test_no_legal_control_window():
    x = np.ones((len(LEADS), 1000), dtype=np.float32)
    with pytest.raises(ValueError, match=r"window_size 600 / xai\.occlusion\.step_size 25"):
        occlusion_pair(WindowToy(), x, x, 0, window_size=600, step_size=25, rng=np.random.default_rng(0))


def test_control_window_feasibility_matches_brute_force():
    """Every legal high start needs a non-overlapping legal control start (1000/400/25 fails)."""
    outcomes = set()
    for n_samples, window, step in itertools.product((100, 1000), (1, 10, 33, 34, 40, 50, 51, 400, 1000),
                                                     (1, 7, 25)):
        if window > n_samples:
            continue
        starts = range(0, n_samples - window + 1, step)
        feasible = all(any(c + window <= h or c >= h + window for c in starts) for h in starts)
        outcomes.add(feasible)
        if feasible:
            check_control_windows(n_samples, window, step)
        else:
            with pytest.raises(ValueError, match=rf"window_size {window} / xai\.occlusion\.step_size {step}"):
                check_control_windows(n_samples, window, step)
    assert outcomes == {True, False}
    with pytest.raises(ValueError, match=r"xai\.occlusion\.window_size 400 / xai\.occlusion\.step_size 25"):
        check_control_windows(1000, 400, 25)
    check_control_windows(1000, 50, 25)


def _report(rows: list[tuple[int, str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame([{"ecg_id": index + 1, "patient_id": patient, "class": cls, "prob": 0.9,
                          "high_start": 0, "control_start": 100, "drop_high": high, "drop_control": control}
                         for index, (patient, cls, high, control) in enumerate(rows)], columns=REPORT_COLUMNS)


def test_summary_groups_repeated_patients_and_classes():
    rng = np.random.default_rng(2)
    rows = []
    for patient in range(12):
        for cls in SUPERCLASSES[:1 + patient % 3]:
            for _ in range(1 + patient % 2):
                rows.append((patient, cls, float(rng.uniform(0, 1)), float(rng.uniform(0, 0.6))))
    report = _report(rows)
    summary = summarize_occlusion(report)
    per_patient = (report.drop_high - report.drop_control).groupby(report.patient_id).mean()
    expected = wilcoxon(per_patient.to_numpy(), alternative="greater")
    assert tuple(summary) == STATISTIC_KEYS
    assert summary["n_pairs"] == len(rows) and summary["n_patients"] == 12
    assert summary["wilcoxon_statistic"] == pytest.approx(expected.statistic)
    assert summary["wilcoxon_p"] == pytest.approx(expected.pvalue)
    assert summary["wilcoxon_note"] is None
    assert summary["mean_drop_high"] == pytest.approx(report.drop_high.mean())
    assert summary["frac_high_gt_control"] == pytest.approx((report.drop_high > report.drop_control).mean())
    pair_level = wilcoxon((report.drop_high - report.drop_control).to_numpy(), alternative="greater")
    assert summary["wilcoxon_statistic"] != pytest.approx(pair_level.statistic)


def test_summary_nulls():
    few = summarize_occlusion(_report([(patient, "MI", 0.5, 0.1) for patient in range(9)]))
    assert few["n_patients"] == 9 and few["wilcoxon_p"] is None and few["wilcoxon_statistic"] is None
    assert "fewer than 10 patients" in few["wilcoxon_note"]
    ties = summarize_occlusion(_report([(patient, "MI", 0.2, 0.2) for patient in range(12)]))
    assert ties["wilcoxon_p"] is None and "zero" in ties["wilcoxon_note"]
    empty = summarize_occlusion(_report([]))
    assert empty["n_pairs"] == 0 and empty["n_patients"] == 0
    assert all(empty[key] is None for key in STATISTIC_KEYS[2:7]) and empty["wilcoxon_note"]


def test_wilcoxon_runs_from_exactly_ten_patients():
    differences = [0.4 + patient / 100 for patient in range(10)]
    ten = summarize_occlusion(_report([(patient, "MI", 0.5 + patient / 100, 0.1) for patient in range(10)]))
    expected = wilcoxon(np.array(differences), alternative="greater")
    assert ten["n_patients"] == 10 and ten["wilcoxon_note"] is None
    assert ten["wilcoxon_p"] == pytest.approx(expected.pvalue)
    assert ten["wilcoxon_statistic"] == pytest.approx(expected.statistic)
    nine = summarize_occlusion(_report([(patient, "MI", 0.5 + patient / 100, 0.1) for patient in range(9)]))
    assert nine["wilcoxon_p"] is None and "fewer than 10 patients (9)" in nine["wilcoxon_note"]


def test_summary_uses_per_patient_means_and_strict_greater():
    """Worked example: unequal pair counts and mixed signs, so per-patient means and sums rank differently.

    P0 has differences (+0.30, -0.05, -0.05): mean 0.0667 but sum 0.20; P1 has a negative mean; P2 holds a
    pair with drop_high == drop_control, which is not "greater".
    """
    differences = {0: [0.30, -0.05, -0.05], 1: [-0.10], 2: [0.04, 0.0], 3: [0.05], 4: [0.08], 5: [0.11],
                   6: [0.14], 7: [0.17], 8: [0.21], 9: [0.25]}
    rows, control = [], 0.1
    for patient, values in differences.items():
        for position, difference in enumerate(values):
            control = round(control + 0.013, 3)  # controls vary, so their mean differs from the highs'
            high = control if difference == 0.0 else control + difference
            rows.append((patient, SUPERCLASSES[position], high, control))
    assert any(high == control for _, _, high, control in rows)
    summary = summarize_occlusion(_report(rows))

    hand_means, hand_sums = [], []
    for patient in differences:
        own = [high - control for p, _, high, control in rows if p == patient]
        total = 0.0
        for value in own:
            total += value
        hand_sums.append(total)
        hand_means.append(total / len(own))
    greater = 0
    high_total = control_total = 0.0
    for _, _, high, control in rows:
        greater += 1 if high > control else 0
        high_total += high
        control_total += control
    expected = wilcoxon(np.array(hand_means), alternative="greater")
    by_sum = wilcoxon(np.array(hand_sums), alternative="greater")
    assert expected.statistic != pytest.approx(by_sum.statistic)  # the fixture separates mean from sum
    assert min(hand_means) < 0 and summary["n_patients"] == len(differences)
    assert summary["n_pairs"] == len(rows) and summary["wilcoxon_note"] is None
    assert summary["wilcoxon_statistic"] == pytest.approx(expected.statistic, rel=0, abs=1e-9)
    assert summary["wilcoxon_p"] == pytest.approx(expected.pvalue, rel=0, abs=1e-12)
    assert summary["mean_drop_high"] == pytest.approx(high_total / len(rows), rel=0, abs=1e-12)
    assert summary["mean_drop_control"] == pytest.approx(control_total / len(rows), rel=0, abs=1e-12)
    assert summary["mean_drop_high"] != pytest.approx(summary["mean_drop_control"], rel=0, abs=1e-6)
    assert summary["frac_high_gt_control"] == pytest.approx(greater / len(rows), rel=0, abs=1e-12)
    assert greater == len(rows) - 4  # three negative pairs and one tie are not greater


def test_high_window_counts_positive_attribution_only():
    """Worked example: window 100 holds +5 on lead 0 and -5 on lead 1 (signed 0, positive 250); window 500
    holds +3 on lead 0 (positive 150). The positive rule picks 100; a signed sum would pick 500."""
    window, step = 50, 25
    attribution = np.zeros((len(LEADS), 1000))
    attribution[0, 100:150] = 5.0
    attribution[1, 100:150] = -5.0
    attribution[0, 500:550] = 3.0
    starts = np.arange(0, 1000 - window + 1, step)
    signed = [attribution[:, start:start + window].sum() for start in starts]
    assert starts[int(np.argmax(signed))] == 500
    assert np.clip(attribution[:, 100:150], 0, None).sum() == 250
    assert np.clip(attribution[:, 500:550], 0, None).sum() == 150
    assert high_start(attribution, starts, window) == 100


class RecordingToy(ClassLeadToy):
    """ClassLeadToy that keeps a copy of every input batch it is given."""

    def __init__(self) -> None:
        super().__init__()
        self.batches = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.batches.append(x.detach().cpu().numpy().copy())
        return super().forward(x)


def test_occlusion_zeroes_the_window_on_every_lead():
    """The model sees the ECG, then the ECG with the high window and with the control window set to 0 on all
    leads, including leads that no class of ClassLeadToy reads."""
    n_samples, window = 1000, 50
    x = (1.0 + 0.2 * np.random.default_rng(9).normal(size=(len(LEADS), n_samples))).astype(np.float32)
    assert (x != 0).all()
    attribution = np.zeros_like(x)
    attribution[len(LEADS) - 1, 300:300 + window] = 1.0  # the last lead decides the high window
    model = RecordingToy()
    result = occlusion_pair(model, x, attribution, 0, window_size=window, step_size=25,
                            rng=np.random.default_rng(5))
    assert result["high_start"] == 300
    (batch,) = model.batches
    assert batch.shape == (3, len(LEADS), n_samples)
    np.testing.assert_array_equal(batch[0], x)
    for position, start in ((1, result["high_start"]), (2, result["control_start"])):
        expected = x.copy()
        expected[:, start:start + window] = 0
        np.testing.assert_array_equal(batch[position], expected)


def publish_toy_run(training_data: Path, tmp_path: Path, *, variant: str = "raw") -> RunPaths:
    """Publish an untrained small ResNet1D checkpoint and validation thresholds of 0 for every class."""
    data = load_config(training_data)
    paths = create_run(tmp_path / "runs", "toy")
    torch.manual_seed(3)
    model = build_model("ResNet1D", MODEL_PARAMS)
    torch.save({"model_state": model.state_dict(), "model_name": "ResNet1D", "model_params": MODEL_PARAMS,
                "classes": SUPERCLASSES, "leads": LEADS, "signal_variant": variant,
                "data_config_hash": read_json(data.processed_dir / "manifest.json")["config_hash"]},
               paths.best_checkpoint)
    write_thresholds(paths.thresholds, dict.fromkeys(SUPERCLASSES, 0.0), DEFAULT_GRID,
                     checkpoint_sha256=sha256_file(paths.best_checkpoint))
    return paths


@pytest.fixture
def toy_run(training_data, tmp_path):
    """Publish an untrained small ResNet1D checkpoint and validation thresholds of 0 for every class."""
    return publish_toy_run(training_data, tmp_path)


def _config(**changes):
    cfg = load_explain_config(EXPLAIN_PATH)
    occlusion = {"n_verification_samples": 1000, **changes.pop("occlusion", {})}
    values = {"n_steps": 4, "internal_batch_size": 4, "n_figures_per_class": 0, **changes}
    return replace(cfg, occlusion=replace(cfg.occlusion, **occlusion), **values)


def config_file(tmp_path: Path, **xai) -> Path:
    """Write configs/explain.yaml with the test defaults of ``_config`` and the given ``xai`` changes."""
    node = yaml.safe_load(EXPLAIN_PATH.read_text(encoding="utf-8"))
    node["xai"].update({"n_steps": 4, "internal_batch_size": 4, "n_figures_per_class": 0, **xai})
    node["xai"]["occlusion"]["n_verification_samples"] = 1000
    path = tmp_path / "explain.yaml"
    path.write_text(yaml.safe_dump(node), encoding="utf-8")
    return path


def _split_meta(training_data: Path, split: str) -> pd.DataFrame:
    return pd.read_csv(load_config(training_data).processed_dir / f"{split}_meta.csv")


def test_reduced_rerun_ignores_files_outside_the_latest_index(training_data, toy_run):
    explain_run(toy_run.root, training_data, _config(max_ecgs=3))
    first_ids = read_json(attribution_sidecar(toy_run, "val"))["ecg_ids"]
    assert len(first_ids) == 3
    explain_run(toy_run.root, training_data, _config(max_ecgs=2))
    assert toy_run.attribution("val", first_ids[2], "NORM").exists()
    index = pd.read_csv(toy_run.attribution_index("val"))
    assert tuple(index) == INDEX_COLUMNS and len(index) == 2 * len(SUPERCLASSES)
    assert read_json(attribution_sidecar(toy_run, "val"))["ecg_ids"] == first_ids[:2]
    summary = verify_run(toy_run.root, training_data, _config())
    report = pd.read_csv(toy_run.occlusion_report("val"))
    assert set(report.ecg_id) == set(first_ids[:2]) and summary["n_pairs"] == 2 * len(SUPERCLASSES)


def test_val_then_test_keep_separate_outputs_and_group_patients(training_data, toy_run):
    explain_run(toy_run.root, training_data, _config(max_ecgs=2))
    verify_run(toy_run.root, training_data, _config())
    val_files = {path: path.read_bytes() for path in (
        toy_run.attribution_index("val"), toy_run.occlusion_report("val"), toy_run.occlusion_summary("val"))}
    with pytest.raises(ValueError, match="stage 07"):
        verify_run(toy_run.root, training_data, _config(), split="test")

    explain_run(toy_run.root, training_data, _config(target_split="test"))
    summary = verify_run(toy_run.root, training_data, _config(target_split="test"))
    assert val_files == {path: path.read_bytes() for path in val_files}
    meta = _split_meta(training_data, "test")
    report = pd.read_csv(toy_run.occlusion_report("test"))
    assert tuple(report) == REPORT_COLUMNS
    assert sorted(set(report.ecg_id)) == sorted(meta.ecg_id)
    assert len(report) == len(meta) * len(SUPERCLASSES) == summary["n_pairs"]
    assert summary["n_patients"] == meta.patient_id.nunique() < len(meta)
    patients = dict(zip(meta.ecg_id, meta.patient_id, strict=True))
    assert report.patient_id.tolist() == report.ecg_id.map(patients).tolist()
    assert summary["wilcoxon_p"] is None and "fewer than 10" in summary["wilcoxon_note"]
    assert summary == json.loads(toy_run.occlusion_summary("test").read_text(encoding="utf-8"))
    assert ((report.high_start % 25 == 0) & (report.control_start % 25 == 0)).all()
    assert ((report.control_start + 50 <= report.high_start)
            | (report.control_start >= report.high_start + 50)).all()


def _signals(processed_dir: Path, split: str, variant: str) -> dict[int, np.ndarray]:
    """Map each ecg_id to its z-scored signal, read at its own row of ``<split>_meta.csv``."""
    meta = pd.read_csv(processed_dir / f"{split}_meta.csv", usecols=["ecg_id"])
    dataset = PTBXLDataset(processed_dir, split, variant=variant)
    return {int(ecg_id): dataset[row][0].numpy() for row, ecg_id in enumerate(meta.ecg_id)}


def _assert_rows_recompute(training_data: Path, toy_run: RunPaths, config, report: pd.DataFrame) -> None:
    """Each report row equals occlusion_pair on its own ECG, class attribution and keyed control draw."""
    model, checkpoint = load_checkpoint(toy_run.best_checkpoint, "cpu")
    signals = _signals(load_config(training_data).processed_dir, "val", checkpoint["signal_variant"])
    for row in report.itertuples(index=False):
        ecg_id, class_index = int(row.ecg_id), SUPERCLASSES.index(row[2])
        attribution = np.load(toy_run.attribution("val", ecg_id, row[2]), allow_pickle=False)
        rng = np.random.default_rng([config.seed, ecg_id, class_index])
        expected = occlusion_pair(model, signals[ecg_id], attribution, class_index,
                                  window_size=config.occlusion.window_size,
                                  step_size=config.occlusion.step_size, rng=rng)
        assert (row.high_start, row.control_start) == (expected["high_start"], expected["control_start"])
        assert row.drop_high == pytest.approx(expected["drop_high"], rel=0, abs=1e-6)
        assert row.drop_control == pytest.approx(expected["drop_control"], rel=0, abs=1e-6)


def test_report_rows_recompute_from_their_own_ecg_and_class(training_data, toy_run):
    config = _config(max_ecgs=3)
    explain_run(toy_run.root, training_data, config)
    verify_run(toy_run.root, training_data, config)
    report = pd.read_csv(toy_run.occlusion_report("val"))
    assert len(report) == 3 * len(SUPERCLASSES)  # thresholds of 0 keep every indexed pair
    assert report.ecg_id.nunique() >= 2 and (report["class"] != SUPERCLASSES[0]).any()
    _assert_rows_recompute(training_data, toy_run, config, report)


def _spy_publication(monkeypatch) -> list[tuple[str, str]]:
    """Record stage 08 deletes and atomic writes of the val report and summary, in call order."""
    events = []
    names = {"val_occlusion.csv", "val_summary.json"}
    real_unlink = Path.unlink

    def unlink(self, missing_ok=False):
        if self.name in names:
            events.append(("delete", self.name))
        return real_unlink(self, missing_ok=missing_ok)

    def writer(real):
        def write(path, value):
            events.append(("write", Path(path).name))
            return real(path, value)
        return write

    monkeypatch.setattr(Path, "unlink", unlink)
    for name in ("atomic_write_csv", "atomic_write_json"):
        monkeypatch.setattr(occlusion_module, name, writer(getattr(occlusion_module, name)))
    return events


def test_candidates_sampling_and_provenance_match_an_oracle(training_data, toy_run, monkeypatch):
    """Per-class thresholds, seeded sampling, publish order and stage 07 provenance follow the contract."""
    explain_run(toy_run.root, training_data, _config(max_ecgs=4, baseline="gaussian", n_steps=3))
    index = pd.read_csv(toy_run.attribution_index("val"))
    identity = read_json(attribution_sidecar(toy_run, "val"))
    thresholds = {SUPERCLASSES[0]: 0.0, SUPERCLASSES[1]: 1.0}
    for cls in SUPERCLASSES[2:]:
        probs = np.sort(index.loc[index["class"] == cls, "prob"].to_numpy())
        assert probs[1] < probs[2], cls
        thresholds[cls] = float((probs[1] + probs[2]) / 2)  # two of the four ECGs pass
    write_thresholds(toy_run.thresholds, thresholds, DEFAULT_GRID,
                     checkpoint_sha256=sha256_file(toy_run.best_checkpoint))
    passing = [(int(ecg_id), cls) for ecg_id, cls, prob in zip(index.ecg_id, index["class"], index.prob,
                                                                strict=True) if prob >= thresholds[cls]]
    candidates = sorted(passing, key=lambda pair: (pair[0], SUPERCLASSES.index(pair[1])))
    assert 0 < len(candidates) < len(index)

    events = _spy_publication(monkeypatch)
    every = _config(baseline="zeros", n_steps=7)
    verify_run(toy_run.root, training_data, every)
    report = pd.read_csv(toy_run.occlusion_report("val"))
    assert list(zip(report.ecg_id, report["class"], strict=True)) == candidates
    _assert_rows_recompute(training_data, toy_run, every, report)

    count = 3
    sampled = _config(baseline="zeros", n_steps=7, occlusion={"n_verification_samples": count})
    events.clear()
    summary = verify_run(toy_run.root, training_data, sampled)
    assert events == [("delete", "val_summary.json"), ("delete", "val_occlusion.csv"),
                      ("write", "val_occlusion.csv"), ("write", "val_summary.json")]
    chosen = sorted(np.random.default_rng(sampled.seed).choice(len(candidates), size=count, replace=False))
    report = pd.read_csv(toy_run.occlusion_report("val"))
    assert list(zip(report.ecg_id, report["class"], strict=True)) == [candidates[i] for i in chosen]
    _assert_rows_recompute(training_data, toy_run, sampled, report)

    assert tuple(summary) == SUMMARY_KEYS and SUMMARY_KEYS[:len(PROVENANCE_KEYS)] == PROVENANCE_KEYS
    assert summary == json.loads(toy_run.occlusion_summary("val").read_text(encoding="utf-8"))
    assert (identity["baseline"], identity["n_steps"]) == ("gaussian", 3)
    assert {key: summary[key] for key in PROVENANCE_KEYS} == {
        "checkpoint_sha256": hashlib.sha256(toy_run.best_checkpoint.read_bytes()).hexdigest(),
        "data_config_hash": identity["data_config_hash"], "signal_variant": identity["signal_variant"],
        "baseline": "gaussian", "n_steps": 3, "seed": identity["seed"],
        "window_size": sampled.occlusion.window_size, "step_size": sampled.occlusion.step_size}
    assert summary["n_pairs"] == count


def test_zero_candidates_write_header_only(training_data, toy_run):
    explain_run(toy_run.root, training_data, _config(max_ecgs=2))
    write_thresholds(toy_run.thresholds, dict.fromkeys(SUPERCLASSES, 1.0), DEFAULT_GRID,
                     checkpoint_sha256=sha256_file(toy_run.best_checkpoint))
    summary = verify_run(toy_run.root, training_data, _config())
    assert toy_run.occlusion_report("val").read_text(encoding="utf-8") == ",".join(REPORT_COLUMNS) + "\n"
    assert summary["n_pairs"] == 0 and summary["wilcoxon_p"] is None and summary["mean_drop_high"] is None
    assert summary["wilcoxon_note"]
    identity = read_json(attribution_sidecar(toy_run, "val"))
    assert tuple(summary) == SUMMARY_KEYS
    assert summary["checkpoint_sha256"] == identity["checkpoint_sha256"]
    assert (summary["baseline"], summary["window_size"], summary["step_size"]) == (
        identity["baseline"], 50, 25)


def test_unreadable_attribution_exits_one(training_data, toy_run, tmp_path, caplog):
    explain_run(toy_run.root, training_data, _config(max_ecgs=1))
    ecg_id = int(pd.read_csv(toy_run.attribution_index("val")).ecg_id[0])
    broken = toy_run.attribution("val", ecg_id, SUPERCLASSES[1])
    broken.write_bytes(b"")
    argv = ["verify", "--run-dir", str(toy_run.root), "--data-config", str(training_data),
            "--explain-config", str(config_file(tmp_path))]
    assert main(argv) == 1
    assert f"{broken.name}: unreadable attribution" in caplog.text
    assert not toy_run.occlusion_report("val").exists() and not toy_run.occlusion_summary("val").exists()


def test_infeasible_window_fails_before_loading_the_model(training_data, toy_run, monkeypatch):
    explain_run(toy_run.root, training_data, _config(max_ecgs=1))
    verify_run(toy_run.root, training_data, _config())
    published = {path: path.read_bytes() for path in (toy_run.occlusion_report("val"),
                                                       toy_run.occlusion_summary("val"))}
    loads = []

    def spy(*args, **kwargs):
        loads.append(args)
        return load_checkpoint(*args, **kwargs)

    monkeypatch.setattr(occlusion_module, "load_checkpoint", spy)
    with pytest.raises(ValueError, match=r"xai\.occlusion\.window_size 400 / xai\.occlusion\.step_size 25"):
        verify_run(toy_run.root, training_data, _config(occlusion={"window_size": 400}))
    assert loads == []
    assert published == {path: path.read_bytes() for path in published}
    verify_run(toy_run.root, training_data, _config())
    assert len(loads) == 1


def test_seed_must_match_stage_07(training_data, toy_run):
    """The summary records the stage 07 seed, so stage 08 refuses to sample with another one."""
    config = _config(max_ecgs=1)
    explain_run(toy_run.root, training_data, config)
    verify_run(toy_run.root, training_data, config)
    published = {path: path.read_bytes() for path in (toy_run.occlusion_report("val"),
                                                       toy_run.occlusion_summary("val"))}
    message = rf"xai\.seed: {config.seed + 1} differs .* stage 07 seed {config.seed}"
    with pytest.raises(ValueError, match=message):
        verify_run(toy_run.root, training_data, replace(config, seed=config.seed + 1))
    assert published == {path: path.read_bytes() for path in published}


def test_prerequisites_and_identity_are_checked(training_data, toy_run):
    explain_run(toy_run.root, training_data, _config(max_ecgs=1))
    with pytest.raises(ValueError, match=r"window_size 600 / xai\.occlusion\.step_size 25"):
        verify_run(toy_run.root, training_data, _config(occlusion={"window_size": 600}))
    with pytest.raises(ValueError, match="window_size: 1001 exceeds n_samples 1000"):
        verify_run(toy_run.root, training_data, _config(occlusion={"window_size": 1001}))
    checkpoint = torch.load(toy_run.best_checkpoint, weights_only=True)
    checkpoint["model_state"] = {key: value + 1 if value.is_floating_point() else value
                                 for key, value in checkpoint["model_state"].items()}
    torch.save(checkpoint, toy_run.best_checkpoint)
    # Thresholds selected for checkpoint A are stale once best.pt holds checkpoint B ...
    with pytest.raises(ValueError, match=r"thresholds\.json checkpoint_sha256.*stage 06"):
        verify_run(toy_run.root, training_data, _config())
    # ... and so are the stage 07 attributions once stage 06 has run again.
    write_thresholds(toy_run.thresholds, dict.fromkeys(SUPERCLASSES, 0.0), DEFAULT_GRID,
                     checkpoint_sha256=sha256_file(toy_run.best_checkpoint))
    with pytest.raises(ValueError, match=r"checkpoint_sha256.*stage 07"):
        verify_run(toy_run.root, training_data, _config())
    toy_run.thresholds.unlink()
    with pytest.raises(ValueError, match="stage 06"):
        verify_run(toy_run.root, training_data, _config())
    assert not toy_run.occlusion_report("val").exists()


def test_failed_prechecks_keep_the_published_report_and_summary(training_data, toy_run):
    """Every stage 08 pre-check failure raises before the old report and summary are touched."""
    config = _config(max_ecgs=2)
    explain_run(toy_run.root, training_data, config)
    verify_run(toy_run.root, training_data, config)
    published = {path: path.read_bytes() for path in (toy_run.occlusion_report("val"),
                                                       toy_run.occlusion_summary("val"))}

    def assert_kept(case: str) -> None:
        assert published == {path: path.read_bytes() for path in published}, case

    with pytest.raises(ValueError, match=r"xai\.seed"):
        verify_run(toy_run.root, training_data, replace(config, seed=config.seed + 1))
    assert_kept("seed mismatch")

    sidecar = attribution_sidecar(toy_run, "val")
    sidecar_bytes = sidecar.read_bytes()
    sidecar.write_text(json.dumps({**json.loads(sidecar_bytes), "target": "prob"}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"target.*stage 07"):
        verify_run(toy_run.root, training_data, config)
    assert_kept("attribution identity mismatch")
    sidecar.write_bytes(sidecar_bytes)

    thresholds_bytes = toy_run.thresholds.read_bytes()
    document = json.loads(thresholds_bytes)
    stale_hash, upper = r"checkpoint_sha256.*stage 06", document["checkpoint_sha256"].upper()
    stale = {
        "thresholds hash mismatch": ({**document, "checkpoint_sha256": "0" * 64}, stale_hash),
        "upper-case hash": ({**document, "checkpoint_sha256": upper}, stale_hash),
        "test source split": ({**document, "source_split": "test"}, "source_split"),
    }
    assert document["checkpoint_sha256"] != document["checkpoint_sha256"].upper()
    for case, (changed, message) in stale.items():
        toy_run.thresholds.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            verify_run(toy_run.root, training_data, config)
        assert_kept(case)
    toy_run.thresholds.unlink()
    with pytest.raises(ValueError, match="stage 06"):
        verify_run(toy_run.root, training_data, config)
    assert_kept("missing thresholds")

    # Stage 06 reran for another best.pt, so the stage 07 attributions belong to the old checkpoint.
    checkpoint = torch.load(toy_run.best_checkpoint, weights_only=True)
    checkpoint["model_state"] = {key: value + 1 if value.is_floating_point() else value
                                 for key, value in checkpoint["model_state"].items()}
    torch.save(checkpoint, toy_run.best_checkpoint)
    write_thresholds(toy_run.thresholds, dict.fromkeys(SUPERCLASSES, 0.0), DEFAULT_GRID,
                     checkpoint_sha256=sha256_file(toy_run.best_checkpoint))
    with pytest.raises(ValueError, match=r"checkpoint_sha256.*stage 07"):
        verify_run(toy_run.root, training_data, config)
    assert_kept("attribution checkpoint mismatch")


def _oracle_report_row(model: nn.Module, x: np.ndarray, attribution: np.ndarray, class_index: int, *,
                       window: int, step: int, seed: int, ecg_id: int) -> dict:
    """The test's own stage 08 rule for one pair, written without occlusion_pair or its helpers.

    High window: largest positive attribution summed over leads (lowest start on ties). Control: a draw
    from the non-overlapping legal starts with a generator keyed by [seed, ecg_id, class]. Occlusion sets
    every lead to 0 in the window; drops are sigmoid(before) - sigmoid(after) of the class logit.
    """
    starts = list(range(0, x.shape[-1] - window + 1, step))
    per_sample = np.clip(np.asarray(attribution, dtype=np.float64), 0, None).sum(axis=0)
    scores = [per_sample[start:start + window].sum() for start in starts]
    high = starts[int(np.argmax(scores))]
    free = [start for start in starts if start + window <= high or start >= high + window]
    control = int(np.random.default_rng([seed, ecg_id, class_index]).choice(free))
    copies = [np.array(x, dtype=np.float32)]
    for start in (high, control):
        occluded = np.array(x, dtype=np.float32)
        occluded[:, start:start + window] = 0
        copies.append(occluded)
    with torch.inference_mode():
        logits = model(torch.from_numpy(np.stack(copies)))[:, class_index].double().numpy()
    before, after_high, after_control = 1 / (1 + np.exp(-logits))
    return {"high_start": high, "control_start": control, "drop_high": before - after_high,
            "drop_control": before - after_control}


def test_filt_checkpoint_pipeline_matches_an_oracle(training_data, tmp_path):
    """A filt checkpoint explains and occludes filt signals; report probs come from the index; and a
    threshold equal to an indexed prob keeps that pair (rule prob >= threshold)."""
    run = publish_toy_run(training_data, tmp_path, variant="filt")
    processed = load_config(training_data).processed_dir
    filt, raw = _signals(processed, "val", "filt"), _signals(processed, "val", "raw")
    config = _config(max_ecgs=4, n_steps=3)
    explain_run(run.root, training_data, config)
    index = pd.read_csv(run.attribution_index("val"))
    ids = sorted(set(int(ecg_id) for ecg_id in index.ecg_id))
    assert len(ids) == 4
    assert any(np.abs(filt[ecg_id] - raw[ecg_id]).max() > 1e-3 for ecg_id in ids), "variants do not differ"
    model, checkpoint = load_checkpoint(run.best_checkpoint, "cpu")
    assert checkpoint["signal_variant"] == "filt"
    for row in index.itertuples(index=False):
        ecg_id, k = int(row.ecg_id), SUPERCLASSES.index(row[1])
        with torch.inference_mode():
            logit = model(torch.from_numpy(filt[ecg_id][None]))[0, k].double().item()
        assert row.prob == pytest.approx(1 / (1 + np.exp(-logit)), rel=0, abs=1e-6), (ecg_id, row[1])
        expected, _ = compute_attributions(model, filt[ecg_id][None], k, [ecg_id], baseline=config.baseline,
                                           n_steps=config.n_steps, internal_batch_size=None, seed=config.seed)
        np.testing.assert_allclose(np.load(run.root / row.path), expected[0], rtol=1e-5, atol=1e-6,
                                   err_msg=f"{ecg_id} {row[1]}")

    edge_class = SUPERCLASSES[0]
    edge_rows = index.loc[index["class"] == edge_class].sort_values("prob", kind="stable")
    assert edge_rows.prob.nunique() == len(edge_rows)
    edge_ecg, edge = int(edge_rows.ecg_id.iloc[1]), float(edge_rows.prob.iloc[1])
    thresholds = {cls: edge if cls == edge_class else 0.0 for cls in SUPERCLASSES}
    write_thresholds(run.thresholds, thresholds, DEFAULT_GRID,
                     checkpoint_sha256=sha256_file(run.best_checkpoint))
    verify_run(run.root, training_data, config)
    report = pd.read_csv(run.occlusion_report("val"))

    probs = {(int(ecg_id), cls): prob for ecg_id, cls, prob in zip(index.ecg_id, index["class"], index.prob,
                                                                    strict=True)}
    candidates = sorted((pair for pair, prob in probs.items() if prob >= thresholds[pair[1]]),
                        key=lambda pair: (pair[0], SUPERCLASSES.index(pair[1])))
    assert len(candidates) == len(index) - 1  # only the lowest edge-class prob is below its threshold
    pairs = [(int(ecg_id), cls) for ecg_id, cls in zip(report.ecg_id, report["class"], strict=True)]
    assert pairs == candidates and (edge_ecg, edge_class) in pairs
    meta = _split_meta(training_data, "val")
    patients = dict(zip(meta.ecg_id, meta.patient_id, strict=True))
    for row in report.itertuples(index=False):
        ecg_id, cls = int(row.ecg_id), row[2]
        assert row.prob == pytest.approx(probs[ecg_id, cls], rel=0, abs=1e-12), (ecg_id, cls)
        assert row.patient_id == patients[ecg_id]
        expected = _oracle_report_row(model, filt[ecg_id], np.load(run.attribution("val", ecg_id, cls)),
                                      SUPERCLASSES.index(cls), window=config.occlusion.window_size,
                                      step=config.occlusion.step_size, seed=config.seed, ecg_id=ecg_id)
        assert (row.high_start, row.control_start) == (expected["high_start"], expected["control_start"])
        assert row.drop_high == pytest.approx(expected["drop_high"], rel=0, abs=1e-6), (ecg_id, cls)
        assert row.drop_control == pytest.approx(expected["drop_control"], rel=0, abs=1e-6), (ecg_id, cls)
