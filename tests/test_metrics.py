import numpy as np
import pytest

from citibike import metrics as M


def test_mae_rmse():
    y = [1, 2, 3]
    p = [2, 2, 5]
    assert M.mae(y, p) == pytest.approx(1.0)
    assert M.rmse(y, p) == pytest.approx(np.sqrt(5 / 3))


def test_wape():
    assert M.wape([10, 0, 10], [8, 1, 12]) == pytest.approx(5 / 20)
    assert M.wape([0, 0], [1, 1]) != M.wape([0, 0], [1, 1])  # NaN
    assert M.wape([-2, 2], [0, 0]) == pytest.approx(1.0)


def test_imbalance_ratio_and_zero_capacity():
    out = M.imbalance_ratio([4, -3, 2], [20, 30, 0])
    assert out[0] == pytest.approx(0.2)
    assert out[1] == pytest.approx(-0.1)
    assert np.isnan(out[2])
    assert M.imbalance_ratio(5, 25) == pytest.approx(0.2)


def test_risk_flags_thresholds_inclusive():
    ratio = [-0.2, -0.19, 0.0, 0.19, 0.2, np.nan]
    assert list(M.drain_risk(ratio)) == [True, False, False, False, False, False]
    assert list(M.fill_risk(ratio)) == [False, False, False, False, True, False]
    assert list(M.drain_risk(ratio, 0.15)) == [True, True, False, False, False, False]


def test_classification_scores():
    t = [1, 1, 0, 0, 1, 0]
    p = [1, 0, 1, 0, 1, 0]
    s = M.classification_scores(t, p)
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (2, 1, 1, 2)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["f1"] == pytest.approx(2 / 3)
    assert s["base_rate"] == pytest.approx(0.5)
    assert s["positives"] == 3 and s["predicted_positives"] == 3


def test_classification_scores_no_predictions():
    s = M.classification_scores([1, 0], [0, 0])
    assert s["precision"] == 0.0 and s["recall"] == 0.0 and s["f1"] == 0.0
