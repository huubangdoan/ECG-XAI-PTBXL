import numpy as np
import pandas as pd
import pytest

from ecgxai.config import load_config
from ecgxai.data.labels import (
    build_master_table,
    build_subclass_matrix,
    encode_multilabel_vector,
    load_scp_statements,
)


def test_master_table_keeps_zero_likelihood_and_excluded_rows(config_path, ptbxl_source):
    cfg = load_config(config_path)
    database = pd.read_csv(ptbxl_source / "ptbxl_database.csv", keep_default_na=False)
    database["burst_noise"] = np.nan
    table = build_master_table(
        database, ptbxl_source / "scp_statements.csv", cfg.min_likelihood, cfg.superclasses, folds=cfg.folds,
    )
    assert list(table.index) == list(range(10, 18))
    classes = list(cfg.superclasses)
    assert [col for col in table if col in classes] == classes
    assert all(pd.api.types.is_integer_dtype(table[col]) for col in classes)
    assert table.loc[10, classes].tolist() == [1, 1, 0, 0, 0]
    assert table.loc[17, "MI"] == 1
    assert table.loc[11, classes].tolist() == [0] * len(classes)
    assert not table.loc[11, "included"]
    assert table.loc[11, "exclusion_reason"] == "no_superclass"
    assert table.loc[10, "is_multilabel"]
    assert table.loc[10, "n_superclasses"] == 2
    assert table.loc[10, "age"] == 300
    assert table.loc[10, "age_over_89"]
    assert table.loc[10, "has_baseline_drift"]
    assert table.loc[10, "has_quality_annotation"]
    assert table.loc[12, "has_extra_beats"]
    assert not table["has_static_noise"].any()
    assert not table["has_burst_noise"].any()
    assert not table.loc[11, "has_quality_annotation"]
    assert table.loc[[11, 10, 14], "split"].tolist() == ["train", "val", "test"]
    np.testing.assert_array_equal(encode_multilabel_vector(["MI", "NORM"], classes), [1, 1, 0, 0, 0])


@pytest.mark.parametrize(("column", "value", "message"), [
    ("patient_id", 4, "patient_id.*multiple splits"),
    ("scp_codes", "[1]", "ecg_id 10"),
    ("strat_fold", 99, "strat_fold"),
])
def test_invalid_metadata_is_rejected(config_path, ptbxl_source, column, value, message):
    cfg = load_config(config_path)
    database = pd.read_csv(ptbxl_source / "ptbxl_database.csv", index_col="ecg_id")
    database.loc[10, column] = value
    with pytest.raises(ValueError, match=message):
        build_master_table(database, ptbxl_source / "scp_statements.csv", folds=cfg.folds)


def test_subclass_matrix_and_mappings(config_path, ptbxl_source):
    cfg = load_config(config_path)
    database = pd.read_csv(ptbxl_source / "ptbxl_database.csv", keep_default_na=False)
    statements = load_scp_statements(ptbxl_source / "scp_statements.csv")
    sub_matrix, subclasses_by_super = build_subclass_matrix(
        database.set_index("ecg_id")["scp_codes"],
        statements,
        min_likelihood=cfg.min_likelihood,
        target_classes=cfg.superclasses,
    )
    assert "NORM" in subclasses_by_super["NORM"]
    assert "IMI" in subclasses_by_super["MI"]
    assert "AMI" in subclasses_by_super["MI"]
    assert sub_matrix.loc[12, "IMI"] == 1
    assert sub_matrix.loc[12, "AMI"] == 1
    assert sub_matrix.loc[10, "NORM"] == 1
    assert sub_matrix.loc[10, "IMI"] == 1
    assert sub_matrix.loc[11, :].sum() == 0
