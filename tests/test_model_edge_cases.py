"""Edge cases for Day 2 features and models.

Covers constant-zero targets, a single-station panel, missing weather values,
threshold tuning with no positive risk hours, and wall-clock lag continuity
across the DST fall-back hour.
"""

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel
from citibike import features as F
from citibike.models import HGBDemandModel, RidgeDemandModel, tune_risk_thresholds

STATIONS = pd.DataFrame({"station_id": ["A", "B"], "lat": [40.70, 40.75], "lon": [-74.01, -73.98]})

MODELS = [
    RidgeDemandModel(),
    HGBDemandModel(max_iter=30),
    HGBDemandModel(direct_net_flow=True, max_iter=30),
]


def _features(panel, horizon=1, stations=STATIONS, train=None):
    train = panel if train is None else train
    pipe = F.FeaturePipeline(horizon, stations).fit(train)
    return pipe.transform(panel, history=panel)


# ---------------------------------------------------------------- constant-zero targets
@pytest.mark.parametrize("model", MODELS)
def test_constant_zero_targets(model):
    p = make_panel(stations=("A", "B"), periods=24 * 14)
    p[["departures", "arrivals", "net_flow", "ebike_departures"]] = 0
    X = _features(p)
    m = model.fit(X, p["departures"], p["arrivals"], p["net_flow"])
    pred = m.predict(X)
    assert np.isfinite(pred.to_numpy()).all()
    assert np.allclose(pred.to_numpy(), 0.0)
    # encodings of an all-zero station are zero, e-bike share falls back to 0
    assert (X["station_train_dep_mean"] == 0).all()
    assert (X["station_train_ebike_share"] == 0).all()


# ---------------------------------------------------------------- single station
@pytest.mark.parametrize("horizon", [1, 24])
def test_single_station_panel(horizon):
    p = make_panel(stations=("A",), periods=24 * 20, seed=2)
    X = _features(p, horizon)
    assert len(X) == len(p)
    assert list(X.columns) == F.feature_names(horizon)
    for model in MODELS:
        m = model.fit(X, p["departures"], p["arrivals"], p["net_flow"])
        pred = m.predict(X)
        assert np.isfinite(pred.to_numpy()).all()
        assert (pred[["departures", "arrivals"]] >= 0).all().all()


# ---------------------------------------------------------------- missing weather
@pytest.mark.parametrize("horizon", [1, 24])
def test_missing_weather_values(horizon):
    p = make_panel(stations=("A", "B"), periods=24 * 20, seed=4)
    gap = (p["hour"] >= "2026-10-10 05:00") & (p["hour"] <= "2026-10-10 09:00")
    p.loc[gap, ["temp_c", "precip_mm", "wind_kmh"]] = np.nan
    X = _features(p, horizon)
    g = gap.to_numpy()
    assert X.loc[g, ["temp_c", "precip_mm", "wind_kmh", "is_rain", "heavy_rain"]].isna().all().all()
    # rolling precipitation over [t-2, t] is missing when any of the three hours is missing
    after = ((p["hour"] >= "2026-10-10 05:00") & (p["hour"] <= "2026-10-10 11:00")).to_numpy()
    assert X.loc[after, "precip_rolling_3h"].isna().all()
    ok = (p["hour"] == "2026-10-10 12:00").to_numpy()
    assert X.loc[ok, "precip_rolling_3h"].notna().all()
    # temp_diff_24h missing at the gap and 24 h later
    later = (p["hour"] == "2026-10-11 06:00").to_numpy()
    assert X.loc[g, "temp_diff_24h"].isna().all() and X.loc[later, "temp_diff_24h"].isna().all()
    # models still produce finite predictions
    for model in MODELS:
        pred = model.fit(X, p["departures"], p["arrivals"], p["net_flow"]).predict(X)
        assert np.isfinite(pred.to_numpy()).all()


def test_all_weather_missing():
    p = make_panel(stations=("A",), periods=24 * 10)
    p[["temp_c", "precip_mm", "wind_kmh"]] = np.nan
    X = _features(p, 24, stations=None)
    pred = HGBDemandModel(max_iter=20).fit(X, p["departures"], p["arrivals"]).predict(X)
    assert np.isfinite(pred.to_numpy()).all()
    pred = RidgeDemandModel().fit(X, p["departures"], p["arrivals"]).predict(X)
    assert np.isfinite(pred.to_numpy()).all()


# ---------------------------------------------------------------- threshold tuning, no positives
def test_threshold_tuner_with_zero_positives():
    rng = np.random.default_rng(0)
    true_ratio = rng.uniform(-0.1, 0.1, 1000)  # never reaches +/-0.20
    pred_ratio = rng.uniform(-0.3, 0.3, 1000)
    tuned = tune_risk_thresholds(true_ratio, pred_ratio)
    assert tuned["validation"]["drain_positives"] == 0
    assert tuned["validation"]["fill_positives"] == 0
    assert tuned["validation"]["drain_f1_tuned"] == 0.0
    # with no positives every candidate scores F1 0, so the tie-break keeps the target threshold
    assert tuned["drain_threshold"] == pytest.approx(0.20)
    assert tuned["fill_threshold"] == pytest.approx(0.20)


def test_threshold_tuner_with_no_rows():
    tuned = tune_risk_thresholds(np.array([]), np.array([]))
    assert tuned["validation"]["n"] == 0
    assert np.isfinite(tuned["drain_threshold"]) and np.isfinite(tuned["fill_threshold"])


# ---------------------------------------------------------------- DST wall-clock continuity
def test_dst_fallback_wall_clock_lags():
    # panel spanning the Nov 1 2026 fall-back; hours are wall-clock labels, one bucket per label
    p = make_panel(stations=("A",), start="2026-10-25 00:00", periods=24 * 14, seed=7)
    p = p.reset_index(drop=True)
    p["departures"] = np.arange(len(p))  # unique values make lookups checkable
    p["net_flow"] = p["arrivals"] - p["departures"]
    X = _features(p, 1, stations=None)
    h = p["hour"]
    idx = {t: i for i, t in enumerate(h)}

    def dep_at(ts):
        return p.loc[idx[pd.Timestamp(ts)], "departures"]

    # the repeated 01:00 label is a single bucket, so the hour after it is 02:00 and lag 1 is 01:00
    i = idx[pd.Timestamp("2026-11-01 02:00")]
    assert X.loc[i, "dep_lag_1"] == dep_at("2026-11-01 01:00")
    assert X.loc[i, "dep_lag_2"] == dep_at("2026-11-01 00:00")
    # 24 wall-clock hours earlier is Oct 31 02:00 (25 real hours, but the labels are what the data has)
    assert X.loc[i, "dep_lag_24"] == dep_at("2026-10-31 02:00")
    # day after the transition: lag 24 from Nov 2 01:00 lands on the merged Nov 1 01:00 bucket
    j = idx[pd.Timestamp("2026-11-02 01:00")]
    assert X.loc[j, "dep_lag_24"] == dep_at("2026-11-01 01:00")
    # rolling mean over [t-3..t-1] right after the transition uses wall-clock neighbours
    k = idx[pd.Timestamp("2026-11-01 03:00")]
    expected = np.mean([dep_at("2026-11-01 00:00"), dep_at("2026-11-01 01:00"), dep_at("2026-11-01 02:00")])
    assert X.loc[k, "dep_roll3_mean"] == pytest.approx(expected)
    # no lag is missing after the first hours, i.e. the transition does not create gaps
    after = (h >= "2026-11-01 00:00").to_numpy()
    assert X.loc[after, ["dep_lag_1", "dep_lag_24", "dep_lag_168", "dep_roll24_mean"]].notna().all().all()
