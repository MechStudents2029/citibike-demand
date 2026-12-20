"""Feature builder: leakage, train-only encodings, horizons, holidays, weather."""

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel
from citibike import features as F

STATIONS = pd.DataFrame({
    "station_id": ["A", "B"],
    "lat": [40.70, 40.75],
    "lon": [-74.01, -73.98],
    "capacity": [40, 50],
})


@pytest.fixture
def long_panel():
    # 30 days x 3 stations so 168 h lags exist for most rows
    return make_panel(stations=("A", "B", "C"), periods=24 * 45, seed=3)


def _pipe(train, horizon):
    return F.FeaturePipeline(horizon, STATIONS).fit(train)


def test_feature_columns_match_spec():
    cols24 = F.feature_names(24)
    expected24 = [
        "dep_lag_24", "dep_lag_48", "dep_lag_168", "arr_lag_24", "arr_lag_48", "arr_lag_168", "net_lag_24", "net_lag_168",
        "hour", "hour_sin", "hour_cos", "dow", "dow_sin", "dow_cos", "is_weekend", "is_holiday",
        "temp_c", "precip_mm", "wind_kmh", "is_rain", "heavy_rain", "temp_diff_24h", "precip_rolling_3h",
        "capacity", "lat", "lon",
        "station_train_dep_mean", "station_train_arr_mean", "station_train_net_mean", "station_train_ebike_share",
        "station_how_dep_mean", "station_how_arr_mean", "station_how_net_mean",
    ]
    assert cols24 == expected24
    cols1 = F.feature_names(1)
    for c in ["dep_lag_1", "dep_lag_2", "dep_lag_3", "arr_lag_1", "arr_lag_2", "arr_lag_3", "net_lag_1", "net_lag_2", "net_lag_3"]:
        assert c in cols1 and c not in cols24
    for p in ("dep", "arr", "net"):
        assert f"{p}_roll3_mean" in cols1 and f"{p}_roll24_mean" in cols1
    assert set(cols24) < set(cols1)
    with pytest.raises(ValueError):
        F.feature_names(6)


@pytest.mark.parametrize("horizon", [1, 24])
def test_no_future_leakage(long_panel, horizon):
    train = long_panel[long_panel["hour"] <= "2026-10-25 23:00"]
    pipe = _pipe(train, horizon)
    before = pipe.transform(long_panel, history=long_panel)

    T = pd.Timestamp("2026-10-20 10:00")
    mutated = long_panel.copy()
    fut = mutated["hour"] >= T
    rng = np.random.default_rng(0)
    for col in ["departures", "arrivals", "ebike_departures"]:
        mutated.loc[fut, col] = rng.integers(50, 200, int(fut.sum()))
    mutated.loc[fut, "net_flow"] = mutated.loc[fut, "arrivals"] - mutated.loc[fut, "departures"]
    mutated.loc[fut, "temp_c"] = 99.0
    mutated.loc[fut, "precip_mm"] = 42.0
    mutated.loc[fut, "wind_kmh"] = 77.0
    after = pipe.transform(mutated, history=mutated)

    past = (long_panel["hour"] < T).to_numpy()
    pd.testing.assert_frame_equal(before[past], after[past])
    # sanity: the mutation does change features at T itself or later (lag_1 / weather)
    assert not before[~past].equals(after[~past])


@pytest.mark.parametrize("horizon", [1, 24])
def test_target_row_itself_not_used(long_panel, horizon):
    train = long_panel[long_panel["hour"] <= "2026-10-25 23:00"]
    pipe = _pipe(train, horizon)
    before = pipe.transform(long_panel, history=long_panel)
    T = pd.Timestamp("2026-10-20 10:00")
    mutated = long_panel.copy()
    at = mutated["hour"] == T
    mutated.loc[at, ["departures", "arrivals", "net_flow"]] = [500, 1, -499]
    after = pipe.transform(mutated, history=mutated)
    lag_cols = [c for c in before.columns if "_lag_" in c or "_roll" in c]
    pd.testing.assert_frame_equal(before.loc[at, lag_cols], after.loc[at, lag_cols])


def test_train_only_stats_isolation(long_panel):
    train = long_panel[long_panel["hour"] <= "2026-10-25 23:00"]
    test = long_panel[long_panel["hour"] > "2026-10-25 23:00"]
    enc = F.fit_station_stats(train)
    a_mean = train.loc[train["station_id"] == "A", "departures"].mean()
    assert enc.station_mean_.loc["A", "departures"] == pytest.approx(a_mean)

    # changing test targets must not change the encodings of any row
    test2 = test.copy()
    test2["departures"] = test2["departures"] * 10 + 100
    pipe1 = _pipe(train, 24)
    x1 = pipe1.transform(test, history=long_panel)
    full2 = pd.concat([train, test2])
    x2 = pipe1.transform(test2, history=full2)
    enc_cols = F.ENCODING_FEATURES
    pd.testing.assert_frame_equal(x1[enc_cols], x2[enc_cols])

    # fitting on train+test (leaky) gives different station means than train only
    leaky = F.fit_station_stats(pd.concat([train, test2]))
    assert leaky.station_mean_.loc["A", "departures"] != pytest.approx(a_mean)
    assert pipe1.encoder_.n_train_rows_ == len(train)


def test_horizon_24_excludes_short_lags(long_panel):
    train = long_panel[long_panel["hour"] <= "2026-10-25 23:00"]
    X24 = _pipe(train, 24).transform(long_panel, history=long_panel)
    for c in X24.columns:
        if "_lag_" in c:
            assert int(c.rsplit("_", 1)[1]) >= 24
        assert "_roll3" not in c and "_roll24" not in c
    # changing hour T-1 must not change any horizon-24 feature at T
    T = pd.Timestamp("2026-10-20 10:00")
    m = long_panel.copy()
    prev = (m["hour"] == T - pd.Timedelta(hours=1))
    m.loc[prev, ["departures", "arrivals", "net_flow"]] = [999, 0, -999]
    X24b = _pipe(train, 24).transform(m, history=m)
    at = (long_panel["hour"] == T).to_numpy()
    pd.testing.assert_frame_equal(X24[at], X24b[at])
    X1 = _pipe(train, 1).transform(long_panel, history=long_panel)
    X1b = _pipe(train, 1).transform(m, history=m)
    assert not X1.loc[at, "dep_lag_1"].equals(X1b.loc[at, "dep_lag_1"])


def test_lag_values_are_correct(long_panel):
    train = long_panel[long_panel["hour"] <= "2026-10-25 23:00"]
    X = _pipe(train, 1).transform(long_panel, history=long_panel)
    p = pd.concat([long_panel, X.drop(columns=["hour"])], axis=1)
    a = p[p["station_id"] == "A"].set_index("hour")
    t = pd.Timestamp("2026-10-20 10:00")
    assert a.loc[t, "dep_lag_1"] == a.loc[t - pd.Timedelta(hours=1), "departures"]
    assert a.loc[t, "dep_lag_24"] == a.loc[t - pd.Timedelta(hours=24), "departures"]
    assert a.loc[t, "net_lag_168"] == a.loc[t - pd.Timedelta(hours=168), "net_flow"]
    past3 = [a.loc[t - pd.Timedelta(hours=k), "departures"] for k in (1, 2, 3)]
    assert a.loc[t, "dep_roll3_mean"] == pytest.approx(np.mean(past3))
    past24 = [a.loc[t - pd.Timedelta(hours=k), "net_flow"] for k in range(1, 25)]
    assert a.loc[t, "net_roll24_mean"] == pytest.approx(np.mean(past24))
    # lags never cross stations
    b = p[p["station_id"] == "B"].set_index("hour")
    assert b.loc[t, "arr_lag_2"] == b.loc[t - pd.Timedelta(hours=2), "arrivals"]


def test_holiday_and_calendar_flags(long_panel):
    X = _pipe(long_panel, 24).transform(long_panel, history=long_panel)
    d = long_panel["hour"].dt.normalize()
    flagged = set(d[X["is_holiday"] == 1].dt.strftime("%Y-%m-%d"))
    assert flagged == {"2026-10-12", "2026-11-11"}  # panel covers Oct 1-30
    assert set(F.HOLIDAYS) == {"2026-10-12", "2026-11-11", "2026-11-26", "2026-11-27"}
    # Oct 12 2026 is a Monday, Oct 10-11 a weekend
    assert (X.loc[(d == "2026-10-12").to_numpy(), "dow"] == 0).all()
    assert (X.loc[d.dt.day_of_week.isin([5, 6]).to_numpy(), "is_weekend"] == 1).all()
    assert (X.loc[(~d.dt.day_of_week.isin([5, 6])).to_numpy(), "is_weekend"] == 0).all()
    nov = make_panel(stations=("A",), start="2026-11-20 00:00", periods=24 * 10)
    Xn = _pipe(nov, 24).transform(nov, history=nov)
    dn = nov["hour"].dt.normalize()
    assert set(dn[Xn["is_holiday"] == 1].dt.strftime("%Y-%m-%d")) == {"2026-11-26", "2026-11-27"}


def test_weather_features():
    p = make_panel(stations=("A",), periods=48)
    hours = pd.date_range("2026-10-01", periods=48, freq="h")
    p["temp_c"] = np.arange(48, dtype=float)
    p["precip_mm"] = 0.0
    p.loc[p["hour"] == hours[10], "precip_mm"] = 0.5
    p.loc[p["hour"] == hours[11], "precip_mm"] = 2.0
    X = _pipe(p, 24).transform(p, history=p)
    assert X.loc[10, "is_rain"] == 1 and X.loc[10, "heavy_rain"] == 0
    assert X.loc[11, "heavy_rain"] == 1
    assert X.loc[9, "is_rain"] == 0
    assert X.loc[11, "precip_rolling_3h"] == pytest.approx(2.5)
    assert X.loc[12, "precip_rolling_3h"] == pytest.approx(2.5)
    assert X.loc[13, "precip_rolling_3h"] == pytest.approx(2.0)
    assert X.loc[14, "precip_rolling_3h"] == pytest.approx(0.0)
    assert np.isnan(X.loc[1, "precip_rolling_3h"])
    assert X.loc[30, "temp_diff_24h"] == pytest.approx(24.0)
    assert X.loc[0, "lat"] == 40.70 and X.loc[0, "lon"] == -74.01


def test_unseen_station_fallback(long_panel):
    train = long_panel[long_panel["station_id"] != "C"]
    enc = F.fit_station_stats(train)
    new = long_panel[long_panel["station_id"] == "C"]
    X = F.build_features(new, enc, 24, history=long_panel, stations=STATIONS)
    assert np.allclose(X["station_train_dep_mean"], train["departures"].mean())
    assert np.allclose(X["station_train_net_mean"], train["net_flow"].mean())
    assert np.allclose(X["station_train_ebike_share"], train["ebike_departures"].sum() / train["departures"].sum())
    how = new["hour"].dt.day_of_week * 24 + new["hour"].dt.hour
    expected = how.map(enc.global_how_mean_["arrivals"]).to_numpy()
    assert np.allclose(X["station_how_arr_mean"], expected)
    assert not X[F.ENCODING_FEATURES].isna().any().any()
    assert X["lat"].isna().all()  # station C has no metadata in STATIONS


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError):
        F.FeaturePipeline(24).transform(make_panel())

