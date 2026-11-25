import numpy as np
import pytest


def test_multilabel_metrics():
    pytest.importorskip("sklearn")
    from ecgxai.evaluation.metrics import compute_multilabel_metrics

    truth = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    probability = np.array([[.9, .2], [.1, .8], [.6, .4], [.3, .1]])
    metrics = compute_multilabel_metrics(truth, probability, ["A", "B"], threshold=0.5)
    expected = {"macro_auroc": 1.0, "hamming_loss": 0.125, "f1_A": 1.0, "f1_B": 0.6667, "macro_f1": 0.8333}
    assert {key: metrics[key] for key in expected} == pytest.approx(expected, abs=1e-4)

def test_per_class_thresholds():
    pytest.importorskip("sklearn")
    from ecgxai.evaluation.metrics import compute_multilabel_metrics

    truth = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    probability = np.array([[.9, .2], [.1, .8], [.6, .4], [.3, .1]])
    same = compute_multilabel_metrics(truth, probability, ["A", "B"], threshold=0.5)
    assert compute_multilabel_metrics(truth, probability, ["A", "B"], threshold=[0.5, 0.5]) == same
    split = compute_multilabel_metrics(truth, probability, ["A", "B"], threshold=[0.95, 0.3])
    assert split["recall_A"] == 0.0 and split["f1_B"] == 1.0
    for wrong in ([0.5], [0.5, 0.5, 0.5], [[0.5, 0.5]]):
        with pytest.raises(ValueError, match="threshold"):
            compute_multilabel_metrics(truth, probability, ["A", "B"], threshold=wrong)
