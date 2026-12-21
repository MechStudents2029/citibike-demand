"""Edge-case unit tests for Day 3 probabilistic risk, calibration, Top-K and conformal intervals."""

import math

import numpy as np
import pandas as pd
import pytest

from citibike.risk import (
    HGBRiskClassifier,
    IsotonicCalibrator,
    PlattCalibrator,
    SplitConformalInterval,
    average_precision,
    brier_score,
    evaluate_intervals,
    expected_calibration_error,
    hourly_topk_metrics,
    roc_auc,
    tune_probability_threshold,
)


def test_hgb_risk_classifier_all_zero_and_all_one_labels():
    X = pd.DataFrame({"a": np.linspace(0, 1, 30), "b": np.nan})
    y_zero = np.zeros(30, dtype=bool)
    y_one = np.ones(30, dtype=bool)

    clf = HGBRiskClassifier(max_iter=10, min_samples_leaf=5).fit(X, y_zero, y_one)
    probs = clf.predict_proba(X)
    assert np.allclose(probs["drain_prob"], 0.0)
    assert np.allclose(probs["fill_prob"], 1.0)


def test_metrics_on_all_zero_and_empty_inputs():
    y_zero = np.zeros(10, dtype=bool)
    s = np.linspace(0.1, 0.9, 10)
    assert math.isnan(average_precision(y_zero, s))
    assert math.isnan(roc_auc(y_zero, s))
    assert brier_score(y_zero, s) == pytest.approx(float(np.mean(s ** 2)))
    assert math.isnan(brier_score([], []))
    assert math.isnan(expected_calibration_error([], [])["ece"])

    tuned = tune_probability_threshold(y_zero, s)
    assert tuned["positives"] == 0
    assert tuned["f1_tuned"] == 0.0


def test_single_class_and_empty_validation_calibrators():
    p_val = np.array([0.1, 0.3, 0.6, 0.8])
    p_test = np.array([0.2, 0.7])

    for cal_cls in (PlattCalibrator, IsotonicCalibrator):
        c0 = cal_cls().fit(p_val, np.zeros(4, dtype=bool))
        assert np.allclose(c0.predict_proba(p_test), 0.0)

        c1 = cal_cls().fit(p_val, np.ones(4, dtype=bool))
        assert np.allclose(c1.predict_proba(p_test), 1.0)

        ce = cal_cls().fit([], [])
        assert np.allclose(ce.predict_proba(p_test), 0.0)

    # Constant probabilities on mixed labels
    iso_const = IsotonicCalibrator().fit(np.full(4, 0.5), [False, False, True, True])
    assert np.allclose(iso_const.predict_proba(p_test), 0.5)


def test_hourly_topk_zero_positive_hours_nan_scores_and_large_k():
    # All hours have zero positives
    hours = ["h1", "h1", "h2", "h2"]
    y = [False, False, False, False]
    scores = [0.8, 0.2, 0.9, np.nan]
    res = hourly_topk_metrics(hours, y, scores, ks=(5,))
    assert res["n_hours"] == 2
    assert res["n_active_hours"] == 0
    assert res["active_hour_rate"] == 0.0
    assert res["by_k"]["5"]["precision_at_k"] == 0.0
    assert math.isnan(res["by_k"]["5"]["recall_at_k"])
    assert math.isnan(res["by_k"]["5"]["hit_rate_at_k"])

    # Empty input
    empty = hourly_topk_metrics([], [], [], ks=(5, 10))
    assert empty["n_hours"] == 0
    assert math.isnan(empty["by_k"]["5"]["precision_at_k"])

    # NaN score must be ranked after finite scores
    res_nan = hourly_topk_metrics(["h1", "h1"], [True, False], [0.1, np.nan], ks=(1,))
    assert res_nan["by_k"]["1"]["hit_rate_at_k"] == 1.0


def test_split_conformal_zero_and_nan_capacity():
    y_cal = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    yhat_cal = np.array([8.0, 18.0, 28.0, 38.0, 48.0])
    cap_cal = np.array([0.0, np.nan, -5.0, 20.0, 40.0])

    sc = SplitConformalInterval(alpha=0.20, scale="capacity").fit(y_cal, yhat_cal, capacity=cap_cal)
    assert sc.fallback_capacity_ == pytest.approx(30.0)  # median of [20, 40]
    assert np.isfinite(sc.q_) and sc.q_ > 0

    lo, hi = sc.predict(np.array([10.0, 10.0, 10.0]), capacity=np.array([0.0, np.nan, 60.0]))
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    # Capacity 60 gets wider interval than fallback capacity 30
    assert (hi[2] - lo[2]) > (hi[0] - lo[0])

    # All-invalid calibration capacities fall back to min_capacity
    sc_min = SplitConformalInterval(alpha=0.20, scale="capacity", min_capacity=2.0).fit(
        np.array([1.0, 2.0]), np.array([0.0, 0.0]), capacity=np.array([0.0, np.nan])
    )
    assert sc_min.fallback_capacity_ == 2.0


def test_split_conformal_tiny_calibration_set_and_validation_errors():
    # n=3, alpha=0.10 -> ceil(4 * 0.9) = 4 > 3 -> capped at max residual and quantile_level=1.0
    sc = SplitConformalInterval(alpha=0.10, scale="global").fit([1.0, 2.0, 10.0], [0.0, 0.0, 0.0])
    assert sc.n_cal_ == 3
    assert sc.quantile_level_ == 1.0
    assert sc.q_ == pytest.approx(10.0)

    # n=1 works without crashing
    sc1 = SplitConformalInterval(alpha=0.20, scale="global").fit([5.0], [2.0])
    assert sc1.q_ == pytest.approx(3.0)

    # Empty evaluation returns NaN safely
    ev = evaluate_intervals([], [], [], alpha=0.10)
    assert ev["n"] == 0
    assert math.isnan(ev["coverage"])
    assert ev["nominal_coverage"] == pytest.approx(0.90)

    with pytest.raises(ValueError):
        SplitConformalInterval(alpha=1.0)
    with pytest.raises(ValueError):
        SplitConformalInterval(scale="unknown")
    with pytest.raises(RuntimeError):
        SplitConformalInterval().predict([1.0])
