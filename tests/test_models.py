"""Day 2 models: Ridge, gradient boosting (derived / direct net flow), threshold tuning."""

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel
from citibike import features as F
from citibike import metrics as M
from citibike.models import HGBDemandModel, RidgeDemandModel, tune_risk_thresholds


@pytest.fixture(scope="module")
def xy():
    p = make_panel(stations=("A", "B", "C"), periods=24 * 30, seed=5)
    train = p[p["hour"] <= "2026-10-24 23:00"]
    test = p[p["hour"] > "2026-10-24 23:00"]
    out = {}
    for h in (24, 1):
        pipe = F.FeaturePipeline(h).fit(train)
        out[h] = (pipe.transform(train, history=p), train, pipe.transform(test, history=p), test)
    return out


@pytest.mark.parametrize("horizon", [24, 1])
def test_ridge_fits_and_predicts(xy, horizon):
    Xtr, tr, Xte, te = xy[horizon]
    m = RidgeDemandModel(alpha=1.0).fit(Xtr, tr["departures"], tr["arrivals"])
    pred = m.predict(Xte)
    assert list(pred.columns) == ["departures", "arrivals", "net_flow"]
    assert pred.index.equals(Xte.index)
    assert np.allclose(pred["net_flow"], pred["arrivals"] - pred["departures"])
    # beats predicting the training mean
    assert M.mae(te["departures"], pred["departures"]) < M.mae(te["departures"], np.full(len(te), tr["departures"].mean()))


def test_ridge_handles_missing_features(xy):
    Xtr, tr, Xte, te = xy[24]
    m = RidgeDemandModel().fit(Xtr, tr["departures"], tr["arrivals"])
    pred = m.predict(Xte)  # early rows have NaN lags
    assert Xtr.isna().any().any()
    assert np.isfinite(pred.to_numpy()).all()


def test_hgb_derived_net_flow(xy):
    Xtr, tr, Xte, te = xy[1]
    m = HGBDemandModel(max_iter=60).fit(Xtr, tr["departures"], tr["arrivals"], tr["net_flow"])
    assert not hasattr(m, "net_model_")
    pred = m.predict(Xte)
    assert np.allclose(pred["net_flow"], pred["arrivals"] - pred["departures"])
    assert M.mae(te["departures"], pred["departures"]) < M.mae(te["departures"], np.full(len(te), tr["departures"].mean()))


def test_hgb_direct_net_flow(xy):
    Xtr, tr, Xte, te = xy[1]
    m = HGBDemandModel(direct_net_flow=True, max_iter=60).fit(Xtr, tr["departures"], tr["arrivals"], tr["net_flow"])
    assert hasattr(m, "net_model_")
    pred = m.predict(Xte)
    derived = pred["arrivals"] - pred["departures"]
    assert not np.allclose(pred["net_flow"], derived)
    # direct model learns net flow: correlated with truth and can be negative
    assert np.corrcoef(pred["net_flow"], te["net_flow"])[0, 1] > 0.3
    assert (pred["net_flow"] < 0).any()
    # departures / arrivals predictions identical to the derived variant (same seed, same targets)
    m2 = HGBDemandModel(direct_net_flow=False, max_iter=60).fit(Xtr, tr["departures"], tr["arrivals"])
    pd.testing.assert_series_equal(pred["departures"], m2.predict(Xte)["departures"])


def test_direct_net_flow_defaults_to_arrivals_minus_departures(xy):
    Xtr, tr, Xte, _ = xy[24]
    a = HGBDemandModel(direct_net_flow=True, max_iter=30).fit(Xtr, tr["departures"], tr["arrivals"])
    b = HGBDemandModel(direct_net_flow=True, max_iter=30).fit(Xtr, tr["departures"], tr["arrivals"], tr["arrivals"] - tr["departures"])
    pd.testing.assert_frame_equal(a.predict(Xte), b.predict(Xte))


@pytest.mark.parametrize("model", [RidgeDemandModel(), HGBDemandModel(max_iter=30), HGBDemandModel(direct_net_flow=True, max_iter=30)])
def test_predictions_non_negative(xy, model):
    Xtr, tr, Xte, _ = xy[1]
    # force tiny targets so an unconstrained linear model would go negative
    m = model.fit(Xtr, np.zeros(len(tr)), np.zeros(len(tr)), np.zeros(len(tr)))
    pred = m.predict(Xte)
    assert (pred["departures"] >= 0).all() and (pred["arrivals"] >= 0).all()

    m = model.fit(Xtr, tr["departures"] * 0.01, tr["arrivals"] * 0.01)
    pred = m.predict(Xte * 3.0)
    assert (pred["departures"] >= 0).all() and (pred["arrivals"] >= 0).all()


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        RidgeDemandModel().predict(pd.DataFrame({"a": [1.0]}))


def test_tune_risk_thresholds_improves_or_matches_validation_f1():
    rng = np.random.default_rng(0)
    true_ratio = rng.normal(0, 0.15, 5000)
    # shrunk predictions: systematically smaller magnitude than the truth
    pred_ratio = 0.5 * true_ratio + rng.normal(0, 0.03, 5000)
    tuned = tune_risk_thresholds(true_ratio, pred_ratio)
    v = tuned["validation"]
    assert tuned["drain_threshold"] < 0.20 and tuned["fill_threshold"] < 0.20
    assert v["drain_f1_tuned"] >= v["drain_f1_raw"]
    assert v["fill_f1_tuned"] >= v["fill_f1_raw"]
    assert v["drain_positives"] == int(M.drain_risk(true_ratio).sum())
    assert tuned["target_threshold"] == 0.20


def test_tune_risk_thresholds_recovers_target_when_calibrated():
    rng = np.random.default_rng(1)
    true_ratio = rng.normal(0, 0.15, 20000)
    tuned = tune_risk_thresholds(true_ratio, true_ratio)
    assert tuned["drain_threshold"] == pytest.approx(0.20)
    assert tuned["fill_threshold"] == pytest.approx(0.20)
    assert tuned["validation"]["drain_f1_tuned"] == pytest.approx(1.0)


def test_tune_risk_thresholds_custom_grid():
    true_ratio = np.array([-0.3, -0.25, 0.0, 0.1, 0.3, 0.22])
    pred_ratio = np.array([-0.12, -0.11, 0.0, 0.02, 0.13, 0.09])
    tuned = tune_risk_thresholds(true_ratio, pred_ratio, grid=np.array([0.05, 0.10, 0.20]))
    assert tuned["drain_threshold"] == 0.10
    assert tuned["fill_threshold"] in (0.05, 0.10)

