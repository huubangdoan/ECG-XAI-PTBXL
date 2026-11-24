import pandas as pd
import pytest

from ecgxai.config import load_config
from ecgxai.data.splits import assert_patient_disjoint, assign_splits


def test_assign_folds_and_allow_same_patient_in_one_split(config_path):
    cfg = load_config(config_path)
    frame = pd.DataFrame({"strat_fold": [1, 8, 9, 10], "patient_id": [12, 12, 3, 7]})
    splits = assign_splits(frame, cfg)
    assert splits.tolist() == ["train", "train", "val", "test"]
    assert_patient_disjoint({split: frame.loc[splits.eq(split)] for split in cfg.folds})


def test_patient_overlap_names_both_splits():
    frames = {"train": pd.DataFrame({"patient_id": [12]}), "test": pd.DataFrame({"patient_id": [12]})}
    with pytest.raises(ValueError, match=r"12.*train.*test"):
        assert_patient_disjoint(frames)


def test_unknown_fold_names_the_key(config_path):
    with pytest.raises(ValueError, match="strat_fold"):
        assign_splits(pd.DataFrame({"strat_fold": [11]}), load_config(config_path))
