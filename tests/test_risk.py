"""Offline unit tests for Day 3 probabilistic risk, calibration, top-K and split-conformal intervals."""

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


def _synthetic_classification_data(n: int = 800, seed: int = 7):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    x3 = rng.uniform(-1.0, 1.0, n)
    logit_drain = 1.6 * x1 - 0.8 * x2 - 1.2
    logit_fill = -1.4 * x1 + 0.9 * x3 - 1.1
    p_drain = 1.0 / (1.0 + np.exp(-logit_drain))
    p_fill = 1.0 / (1.0 + np.exp(-logit_fill))
    y_drain = rng.random(n) < p_drain
    y_fill = rng.random(n) < p_fill
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "all_nan": np.nan})
    return X, y_drain, y_fill


def test_hgb_risk_classifier_fit_predict_and_all_missing_column():
    X, y_drain, y_fill = _synthetic_classification_data(900)
    X_tr, X_te = X.iloc[:600], X.iloc[600:]
    clf = HGBRiskClassifier(max_iter=40, min_samples_leaf=10, random_state=0).fit(
        X_tr, y_drain[:600], y_fill[:600]
    )
    probs = clf.predict_proba(X_te)
    assert list(probs.columns) == ["drain_prob", "fill_prob"]
    assert list(probs.index) == list(X_te.index)
    assert ((probs["drain_prob"] >= 0.0) & (probs["drain_prob"] <= 1.0)).all()
    assert ((probs["fill_prob"] >= 0.0) & (probs["fill_prob"] <= 1.0)).all()
    assert average_precision(y_drain[600:], probs["drain_prob"]) > 0.55
    assert roc_auc(y_fill[600:], probs["fill_prob"]) > 0.70


def test_platt_and_isotonic_calibrators_improve_miscalibrated_probs():
    rng = np.random.default_rng(11)
    n = 1200
    true_p = rng.uniform(0.05, 0.95, n)
    y = rng.random(n) < true_p
    # Deliberately overconfident / shifted probabilities
    raw_p = np.clip(true_p ** 3, 1e-4, 1 - 1e-4)

    val_p, val_y = raw_p[:600], y[:600]
    test_p, test_y = raw_p[600:], y[600:]

    platt = PlattCalibrator().fit(val_p, val_y)
    iso = IsotonicCalibrator().fit(val_p, val_y)

    p_platt = platt.predict_proba(test_p)
    p_iso = iso.predict_proba(test_p)

    brier_raw = brier_score(test_y, test_p)
    ece_raw = expected_calibration_error(test_y, test_p, n_bins=10)["ece"]

    assert brier_score(test_y, p_platt) < brier_raw
    assert brier_score(test_y, p_iso) < brier_raw
    assert expected_calibration_error(test_y, p_platt, n_bins=10)["ece"] < ece_raw
    assert expected_calibration_error(test_y, p_iso, n_bins=10)["ece"] < ece_raw
    assert ((p_platt >= 0.0) & (p_platt <= 1.0)).all()
    assert ((p_iso >= 0.0) & (p_iso <= 1.0)).all()


def test_tune_probability_threshold_beats_default_on_imbalanced_probs():
    y = np.array([False] * 90 + [True] * 10)
    probs = np.concatenate([np.linspace(0.01, 0.15, 90), np.linspace(0.20, 0.40, 10)])
    res = tune_probability_threshold(y, probs)
    assert res["f1_at_050"] == 0.0
    assert res["f1_tuned"] == pytest.approx(1.0)
    assert 0.15 < res["threshold"] <= 0.20


def test_expected_calibration_error_perfect_and_bin_counts():
    y = np.array([0, 0, 0, 1, 1, 1], dtype=bool)
    p = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    res = expected_calibration_error(y, p, n_bins=5)
    assert res["ece"] == pytest.approx(0.0)
    assert sum(b["count"] for b in res["bins"]) == len(y)
    assert len(res["bins"]) == 5


def test_hourly_topk_metrics_exact_values():
    # 3 hours x 4 stations
    hours = ["h1"] * 4 + ["h2"] * 4 + ["h3"] * 4
    # h1: 2 positives at scores 0.9, 0.6 -> top-2 gets 2/2 (prec=1.0, rec=1.0, hit=1.0)
    # h2: 1 positive at score 0.1 (rank 4) -> top-2 gets 0/2 (prec=0.0, rec=0.0, hit=0.0)
    # h3: 0 positives -> inactive hour (prec=0.0; excluded from recall & hit_rate)
    y = [True, True, False, False, False, False, False, True, False, False, False, False]
    s = [0.9, 0.6, 0.5, 0.2, 0.8, 0.7, 0.4, 0.1, 0.9, 0.5, 0.3, 0.1]
    res = hourly_topk_metrics(hours, y, s, ks=(1, 2))
    assert res["n_hours"] == 3
    assert res["n_active_hours"] == 2
    assert res["active_hour_rate"] == pytest.approx(2 / 3)
    # k=1: h1 hits 1/1, h2 hits 0/1, h3 hits 0/1 -> prec_all = 1/3; active rec = (0.5 + 0.0)/2 = 0.25; hit = 0.5
    assert res["by_k"]["1"]["precision_at_k"] == pytest.approx(1 / 3)
    assert res["by_k"]["1"]["recall_at_k"] == pytest.approx(0.25)
    assert res["by_k"]["1"]["hit_rate_at_k"] == pytest.approx(0.5)
    # k=2: h1 hits 2/2, h2 hits 0/2, h3 hits 0/2 -> prec_all = 1/3; active rec = (1.0 + 0.0)/2 = 0.5; hit = 0.5
    assert res["by_k"]["2"]["precision_at_k"] == pytest.approx(1 / 3)
    assert res["by_k"]["2"]["recall_at_k"] == pytest.approx(0.5)
    assert res["by_k"]["2"]["hit_rate_at_k"] == pytest.approx(0.5)


def test_split_conformal_global_and_capacity_scaled_coverage():
    rng = np.random.default_rng(123)
    n_cal, n_test = 1000, 1000
    cap_cal = rng.integers(20, 80, size=n_cal).astype(float)
    cap_test = rng.integers(20, 80, size=n_test).astype(float)
    yhat_cal = rng.uniform(5.0, 25.0, size=n_cal)
    yhat_test = rng.uniform(5.0, 25.0, size=n_test)
    # Heteroscedastic noise proportional to capacity
    y_cal = yhat_cal + rng.normal(0.0, 0.08 * cap_cal)
    y_test = yhat_test + rng.normal(0.0, 0.08 * cap_test)

    for alpha in (0.20, 0.10):
        nominal = 1.0 - alpha
        sc_g = SplitConformalInterval(alpha=alpha, scale="global").fit(y_cal, yhat_cal)
        lo_g, hi_g = sc_g.predict(yhat_test)
        ev_g = evaluate_intervals(y_test, lo_g, hi_g, alpha=alpha)
        assert abs(ev_g["coverage"] - nominal) < 0.04

        sc_c = SplitConformalInterval(alpha=alpha, scale="capacity").fit(y_cal, yhat_cal, capacity=cap_cal)
        lo_c, hi_c = sc_c.predict(yhat_test, capacity=cap_test)
        ev_c = evaluate_intervals(y_test, lo_c, hi_c, alpha=alpha)
        assert abs(ev_c["coverage"] - nominal) < 0.04
        # Capacity-scaled intervals should be narrower on small stations than large stations
        small = cap_test < 35
        large = cap_test > 65
        assert np.mean(hi_c[small] - lo_c[small]) < np.mean(hi_c[large] - lo_c[large])

    # Lower clipping works for non-negative targets like departures
    sc_clip = SplitConformalInterval(alpha=0.10, scale="global").fit(np.zeros(20), np.ones(20) * 5.0)
    lo, hi = sc_clip.predict(np.array([1.0, 10.0]), clip_lower=0.0)
    assert lo[0] == 0.0
    assert hi[0] > lo[0]
