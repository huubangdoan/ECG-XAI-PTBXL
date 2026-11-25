"""Stage 09 joins, error tables, subgroups and review ranking on hand-built predictions."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecgxai.artifacts import create_run
from ecgxai.config import SUPERCLASSES, load_config
from ecgxai.evaluation.error_analysis import analyze_run
from ecgxai.evaluation.evaluate import prediction_columns
from ecgxai.evaluation.thresholds import DEFAULT_GRID, write_thresholds
from ecgxai.io_utils import sha256_file

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"
OTHER = [c for c in SUPERCLASSES if c != "NORM"]


def _write(tmp_path, ids, truth, prob, *, meta_overrides=None, shuffle_meta=False, thresholds=None):
    """Publish a NORM-only scenario: other classes are negative with probability 0.1."""
    run = create_run(tmp_path / "runs", "run1")
    run.best_checkpoint.write_bytes(b"checkpoint A")  # stage 09 only hashes the checkpoint bytes
    cutoffs = thresholds or dict.fromkeys(SUPERCLASSES, 0.5)
    write_thresholds(run.thresholds, cutoffs, DEFAULT_GRID,
                     checkpoint_sha256=sha256_file(run.best_checkpoint))
    frame = pd.DataFrame({"ecg_id": ids})
    for cls in SUPERCLASSES:
        frame[f"true_{cls}"] = truth if cls == "NORM" else 0
    for cls in SUPERCLASSES:
        frame[f"prob_{cls}"] = prob if cls == "NORM" else 0.1
    for cls in SUPERCLASSES:
        frame[f"pred_{cls}"] = (frame[f"prob_{cls}"] >= cutoffs[cls]).astype(int)
    frame[prediction_columns()].to_csv(run.predictions("test"), index=False)
    meta = pd.DataFrame({
        "ecg_id": ids, "patient_id": ids, "strat_fold": 10,
        "age": [30.0, 45.0, 300.0, np.nan, 70.0, 85.0][:len(ids)],
        "age_over_89": [False, False, True, False, False, False][:len(ids)],
        "sex": [0, 1, 0, 1, 0, 1][:len(ids)],
        "NORM": truth, **dict.fromkeys(OTHER, 0),
        "any_qc_flag": [False, True, False, False, True, False][:len(ids)],
        "flat_leads": ["", "V1", "", "", "I;II", ""][:len(ids)],
        "extreme_leads": "", "plateau_leads": "", "high_var_leads": "", "max_abs_mv": 1.0,
    })
    for column, values in (meta_overrides or {}).items():
        meta[column] = values
    if shuffle_meta:
        meta = meta.sample(frac=1, random_state=3)
    processed = tmp_path / "processed"
    processed.mkdir()
    meta.to_csv(processed / "test_meta.csv", index=False)
    return run, replace(load_config(CONFIG_PATH), processed_dir=processed)


def test_worked_example(tmp_path):
    """NORM at 0.5 with true [1,1,0,0] and prob [.9,.2,.7,.1] yields FN 2 and FP 3."""
    run, cfg = _write(tmp_path, [1, 2, 3, 4], [1, 1, 0, 0], [.9, .2, .7, .1])
    summary = analyze_run(run.root, cfg, split="test", top_k=10)
    errors = pd.read_csv(run.error_analysis("test", "errors"), keep_default_na=False)
    assert errors[["ecg_id", "class", "error_type"]].values.tolist() == [[2, "NORM", "FN"], [3, "NORM", "FP"]]
    assert errors["prob"].tolist() == [0.2, 0.7] and errors["threshold"].tolist() == [0.5, 0.5]
    row = errors.iloc[0]
    assert (row["age"], row["sex"], row["flat_leads"], str(row["any_qc_flag"])) == (45.0, 1, "V1", "True")
    assert errors.iloc[1]["age_over_89"] in (True, "True")
    assert summary["errors_per_class"]["NORM"] == {"FP": 1, "FN": 1}
    assert all(summary["errors_per_class"][cls] == {"FP": 0, "FN": 0} for cls in OTHER)
    assert summary["by_any_qc_flag"] == {
        "false": {"n_ecgs": 3, "error_count": 1, "decision_count": 15, "error_rate": 1 / 15},
        "true": {"n_ecgs": 1, "error_count": 1, "decision_count": 5, "error_rate": 0.2},
    }
    assert json.loads(run.error_analysis("test", "summary").read_text(encoding="utf-8")) == summary

    review = pd.read_csv(run.error_analysis("test", "review_cases"))
    norm = review[review["class"] == "NORM"]
    assert norm[["ecg_id", "case_type", "rank"]].values.tolist() == [[3, "FP", 1], [2, "FN", 1], [1, "TP", 1]]
    assert review[review["class"] != "NORM"].empty

    subgroups = pd.read_csv(run.error_analysis("test", "subgroups"), keep_default_na=False)
    norm = subgroups[subgroups["class"] == "NORM"].set_index(["subgroup", "value"])
    assert norm.loc[("age_band", ">=80"), "n"] == 1  # age 300 with the privacy flag
    assert norm.loc[("age_band", "unknown"), "n"] == 1
    assert subgroups[subgroups["subgroup"] == "age_band"]["value"].tolist()[:4] == [
        "<40", "40-59", ">=80", "unknown"]
    assert norm.loc[("age_band", "<40"), "auroc"] == ""  # one label only
    assert float(norm.loc[("sex", "0"), "auroc"]) == 1.0
    whole = norm.loc[("any_qc_flag", "False")]
    assert (whole["n"], whole["n_pos"]) == (3, 1)


def test_shuffled_join_and_ties(tmp_path):
    """Metadata row order does not matter, and equal probabilities rank by ascending ecg_id."""
    ids = [40, 10, 30, 20, 60, 50]
    run, cfg = _write(tmp_path, ids, [0, 0, 0, 0, 1, 1], [.8, .8, .8, .1, .9, .9], shuffle_meta=True)
    analyze_run(run.root, cfg, split="test", top_k=2)
    errors = pd.read_csv(run.error_analysis("test", "errors"))
    assert errors["ecg_id"].tolist() == [10, 30, 40]
    assert errors["age"].tolist() == [45.0, 300.0, 30.0]
    review = pd.read_csv(run.error_analysis("test", "review_cases"))
    assert review[["ecg_id", "case_type", "rank"]].values.tolist() == [
        [10, "FP", 1], [30, "FP", 2], [50, "TP", 1], [60, "TP", 2]]


def test_join_rejections(tmp_path):
    """Duplicate IDs, missing IDs and disagreeing labels stop the analysis."""
    cases = [
        ({"ecg_id": [1, 1, 3, 4]}, "duplicate ecg_id"),
        ({"ecg_id": [1, 2, 3, 5]}, "lack metadata"),
        ({"NORM": [1, 0, 0, 0]}, "true_NORM"),
    ]
    for index, (overrides, message) in enumerate(cases):
        root = tmp_path / str(index)
        root.mkdir()
        run, cfg = _write(root, [1, 2, 3, 4], [1, 1, 0, 0], [.9, .2, .7, .1], meta_overrides=overrides)
        with pytest.raises(ValueError, match=message):
            analyze_run(run.root, cfg)


def test_stale_thresholds_and_arguments(tmp_path):
    """Predictions published with other thresholds and invalid arguments are rejected."""
    run, cfg = _write(tmp_path, [1, 2, 3, 4], [1, 1, 0, 0], [.9, .2, .7, .1])
    write_thresholds(run.thresholds, {**dict.fromkeys(SUPERCLASSES, 0.5), "NORM": 0.15}, DEFAULT_GRID,
                     checkpoint_sha256=sha256_file(run.best_checkpoint))
    with pytest.raises(ValueError, match="pred_NORM"):
        analyze_run(run.root, cfg)
    with pytest.raises(ValueError, match="top_k"):
        analyze_run(run.root, cfg, top_k=0)
    with pytest.raises(ValueError, match="split"):
        analyze_run(run.root, cfg, split="dev")

def test_thresholds_of_another_checkpoint_are_rejected(tmp_path):
    """Thresholds selected for checkpoint A do not apply once best.pt holds checkpoint B."""
    run, cfg = _write(tmp_path, [1, 2, 3, 4], [1, 1, 0, 0], [.9, .2, .7, .1])
    run.best_checkpoint.write_bytes(b"checkpoint B")
    with pytest.raises(ValueError, match=r"thresholds\.json checkpoint_sha256.*stage 06"):
        analyze_run(run.root, cfg)
    assert not run.error_analysis("test", "summary").exists()


def test_prob_equal_to_threshold_is_a_predicted_positive(tmp_path):
    """Oracle: the rule prob >= threshold. ECG 1 has NORM prob exactly 0.5 = threshold and pred 1, so stage 09
    accepts the table and counts it as a true positive, not a decision mismatch or an error."""
    run, cfg = _write(tmp_path, [1, 2, 3, 4], [1, 1, 0, 0], [.5, .9, .2, .1])
    predictions = pd.read_csv(run.predictions("test"))
    edge = predictions.loc[predictions["ecg_id"] == 1, ["prob_NORM", "pred_NORM"]]
    assert edge.values.tolist() == [[.5, 1]]
    summary = analyze_run(run.root, cfg, split="test", top_k=10)
    assert summary["errors_per_class"]["NORM"] == {"FP": 0, "FN": 0}
    assert pd.read_csv(run.error_analysis("test", "errors")).empty
    review = pd.read_csv(run.error_analysis("test", "review_cases"))
    assert review[["ecg_id", "class", "case_type"]].values.tolist() == [[2, "NORM", "TP"], [1, "NORM", "TP"]]


def test_no_errors_and_empty_flag_group(tmp_path):
    """Perfect predictions give empty error tables and a null rate for an empty QC group."""
    run, cfg = _write(tmp_path, [1, 2, 3, 4], [1, 1, 0, 0], [.9, .8, .2, .1],
                      meta_overrides={"any_qc_flag": False})
    summary = analyze_run(run.root, cfg)
    assert pd.read_csv(run.error_analysis("test", "errors")).empty
    assert summary["by_any_qc_flag"]["true"] == {
        "n_ecgs": 0, "error_count": 0, "decision_count": 0, "error_rate": None}
    assert summary["by_any_qc_flag"]["false"]["error_rate"] == 0.0
    assert json.loads(run.error_analysis("test", "summary").read_text(encoding="utf-8")) == summary
