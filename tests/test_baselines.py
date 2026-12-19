import numpy as np
import pandas as pd
import pytest

from citibike import baselines as B


def split(panel, cut="2026-10-15"):
    train = panel[panel["hour"] < pd.Timestamp(cut)]
    test = panel[panel["hour"] >= pd.Timestamp(cut)]
    return train, test


def test_same_hour_yesterday_uses_value_24h_earlier(panel):
    train, test = split(panel)
    m = B.SameHourYesterdayBaseline().fit(train, history=panel)
    pred = m.predict(test)
    p = panel.set_index(["station_id", "hour"])
    for i, row in test.iterrows():
        prev = p.loc[(row["station_id"], row["hour"] - pd.Timedelta(hours=24))]
        for t in B.TARGETS:
            assert pred.loc[i, t] == prev[t]


def test_same_hour_last_week_uses_value_168h_earlier(panel):
    train, test = split(panel)
    m = B.SameHourLastWeekBaseline().fit(train, history=panel)
    pred = m.predict(test)
    p = panel.set_index(["station_id", "hour"])
    for i, row in test.iterrows():
        prev = p.loc[(row["station_id"], row["hour"] - pd.Timedelta(hours=168))]
        for t in B.TARGETS:
            assert pred.loc[i, t] == prev[t]


def test_lag_baseline_history_defaults_to_train(panel):
    train, test = split(panel)
    m = B.SameHourYesterdayBaseline().fit(train)
    pred = m.predict(test)
    first_day = test["hour"] < test["hour"].min() + pd.Timedelta(days=1)
    p = train.set_index(["station_id", "hour"])
    for i, row in test[first_day].iterrows():
        assert pred.loc[i, "departures"] == p.loc[(row["station_id"], row["hour"] - pd.Timedelta(hours=24)), "departures"]
    # later test hours have no history in train -> fall back to the station's training mean
    later = ~first_day
    means = train.groupby("station_id")["departures"].mean()
    np.testing.assert_allclose(pred.loc[later, "departures"], test.loc[later, "station_id"].map(means))


def test_lag_fallback_for_unknown_station_uses_global_mean(panel):
    train, _ = split(panel)
    m = B.SameHourLastWeekBaseline().fit(train, history=panel)
    new = pd.DataFrame({"station_id": ["NEW"], "hour": [pd.Timestamp("2026-10-16 05:00")]})
    pred = m.predict(new)
    for t in B.TARGETS:
        assert pred[t].iloc[0] == pytest.approx(train[t].mean())


def test_station_hour_of_week_mean_matches_manual_mean(panel):
    train, test = split(panel)
    m = B.StationHourOfWeekMeanBaseline().fit(train)
    pred = m.predict(test)
    tr = train.assign(dow=train["hour"].dt.day_of_week, hod=train["hour"].dt.hour)
    table = tr.groupby(["station_id", "dow", "hod"])[list(B.TARGETS)].mean()
    for i, row in test.iterrows():
        key = (row["station_id"], row["hour"].day_of_week, row["hour"].hour)
        for t in B.TARGETS:
            assert pred.loc[i, t] == pytest.approx(table.loc[key, t])


def test_station_hour_of_week_mean_fallbacks(panel):
    train, _ = split(panel)
    m = B.StationHourOfWeekMeanBaseline().fit(train)
    # drop one key from the fitted table to force the station-mean fallback
    key = ("A", 1, 3)
    m.table_ = m.table_.drop(index=key)
    frame = pd.DataFrame({"station_id": ["A", "NEW"], "hour": [pd.Timestamp("2026-10-20 03:00")] * 2})
    assert pd.Timestamp("2026-10-20").day_of_week == 1
    pred = m.predict(frame)
    assert pred["departures"].iloc[0] == pytest.approx(train.loc[train.station_id == "A", "departures"].mean())
    assert pred["departures"].iloc[1] == pytest.approx(train["departures"].mean())


def test_predictions_keep_index_and_columns(panel):
    train, test = split(panel)
    sub = test.iloc[::-1].iloc[:20]
    for m in B.all_baselines():
        if isinstance(m, B._LagBaseline):
            m.fit(train, history=panel)
        else:
            m.fit(train)
        pred = m.predict(sub)
        assert list(pred.index) == list(sub.index)
        assert list(pred.columns) == list(B.TARGETS)
        assert pred.notna().all().all()


def test_predict_before_fit_raises(panel):
    with pytest.raises(RuntimeError):
        B.SameHourYesterdayBaseline().predict(panel)
    with pytest.raises(RuntimeError):
        B.StationHourOfWeekMeanBaseline().predict(panel)


def test_no_leakage_hour_of_week_mean_ignores_test_targets(panel):
    train, test = split(panel)
    before = B.StationHourOfWeekMeanBaseline().fit(train).predict(test)
    altered_test = test.copy()
    altered_test[["departures", "arrivals", "net_flow"]] = 999
    after = B.StationHourOfWeekMeanBaseline().fit(train).predict(altered_test)
    pd.testing.assert_frame_equal(before, after)
    # fitting on train+test would change the table; fitting on train only must equal a manual train mean
    both = B.StationHourOfWeekMeanBaseline().fit(panel).predict(test)
    assert not np.allclose(both["departures"], before["departures"])


@pytest.mark.parametrize("cls", [B.SameHourYesterdayBaseline, B.SameHourLastWeekBaseline])
def test_no_leakage_lag_fallback_uses_training_means_only(panel, cls):
    """Fallback values (station / global means) come from the training split only."""
    train, test = split(panel)
    altered_train = train.copy()
    m1 = cls().fit(train, history=train)
    future = test.iloc[:5].assign(station_id="NEW")
    p1 = m1.predict(future)
    altered_train = pd.concat([altered_train, test.assign(departures=500, arrivals=500, net_flow=0)])
    # the caller passes altered rows as "history" but the fallback is computed from `train`
    m2 = cls().fit(train, history=altered_train)
    p2 = m2.predict(future)
    pd.testing.assert_frame_equal(p1, p2)
    for t in B.TARGETS:
        assert p1[t].iloc[0] == pytest.approx(train[t].mean())


@pytest.mark.parametrize("cls,lag", [(B.SameHourYesterdayBaseline, 24), (B.SameHourLastWeekBaseline, 168)])
def test_lag_prediction_depends_only_on_strictly_earlier_hours(panel, cls, lag):
    """Changing the target at hour t (or later) never changes the prediction for hour t."""
    train, test = split(panel)
    t0 = pd.Timestamp("2026-10-18 12:00")
    base = cls().fit(train, history=panel).predict(test)
    changed = panel.copy()
    changed.loc[changed["hour"] >= t0, ["departures", "arrivals", "net_flow"]] += 100
    after = cls().fit(train, history=changed).predict(test)
    upto = test["hour"] <= t0
    pd.testing.assert_frame_equal(base[upto], after[upto])
    later = test["hour"] == t0 + pd.Timedelta(hours=lag)
    assert (after.loc[later, "departures"].to_numpy() == base.loc[later, "departures"].to_numpy() + 100).all()
