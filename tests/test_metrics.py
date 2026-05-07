import numpy as np
import pytest
from src.config import LABELS
from src.metrics import compute_metrics_from_arrays


def _labels(n=50):
    return (list(range(10)) * (n // 10 + 1))[:n]


def test_perfect_predictions_accuracy():
    y = _labels()
    m = compute_metrics_from_arrays(y, y)
    assert m["accuracy"] == pytest.approx(1.0)


def test_perfect_predictions_macro_f1():
    y = _labels()
    m = compute_metrics_from_arrays(y, y)
    assert m["macro_f1"] == pytest.approx(1.0)


def test_all_labels_present_in_output():
    y = _labels()
    m = compute_metrics_from_arrays(y, y)
    assert set(m["per_class_f1"].keys()) == set(LABELS)


def test_confusion_matrix_shape():
    y = _labels()
    m = compute_metrics_from_arrays(y, y)
    cm = np.array(m["confusion_matrix"])
    assert cm.shape == (10, 10)


def test_macro_f1_lower_than_weighted_for_imbalanced():
    y_true = [0] * 90 + [1] * 10
    y_pred = [0] * 100
    m = compute_metrics_from_arrays(y_true, y_pred)
    assert m["macro_f1"] < m["weighted_f1"]


def test_zero_division_safe():
    y_true = list(range(9)) * 5
    y_pred = list(range(9)) * 5
    m = compute_metrics_from_arrays(y_true, y_pred)
    assert m["per_class_f1"]["SE"] == 0.0
