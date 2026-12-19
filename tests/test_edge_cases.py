"""Edge cases: DST fall-back hour, zero-capacity stations, weather joins, all-zero stations."""

import numpy as np
import pandas as pd

from conftest import make_trips
from citibike import baselines as B
from citibike import data as D
from citibike import metrics as M


def _weather(hours):
    return pd.DataFrame({"hour": hours, "temp_c": 8.0, "precip_mm": 0.0, "wind_kmh": 4.0})


# ---------------------------------------------------------------- DST fall-back
def test_dst_fallback_both_passes_share_one_wall_clock_bucket():
    # 01:30 during the first pass (EDT) and 01:30 during the second pass (EST) are
    # indistinguishable in the CSV; both must land in the 01:00 bucket.
    trips = make_trips([
        ("classic_bike", "2026-11-01 01:30:00.000", "2026-11-01 01:45:00.000", "A", "B"),
        ("electric_bike", "2026-11-01 01:30:00.000", "2026-11-01 01:50:00.000", "A", "B"),
        ("classic_bike", "2026-11-01 00:59:59.999", "2026-11-01 01:00:00.000", "B", "A"),
        ("classic_bike", "2026-11-01 02:00:00.000", "2026-11-01 02:10:00.000", "A", "B"),
    ])
    agg = D.TripAggregator()
    agg.add(trips)
    c = agg.counts().set_index(["station_id", "hour"])
    one = pd.Timestamp("2026-11-01 01:00")
    assert c.loc[("A", one), "departures"] == 2
    assert c.loc[("A", one), "ebike_departures"] == 1
    assert c.loc[("A", one), "arrivals"] == 1  # trip ending exactly at 01:00:00
    assert c.loc[("B", pd.Timestamp("2026-11-01 00:00")), "departures"] == 1
    assert c.loc[("A", pd.Timestamp("2026-11-01 02:00")), "departures"] == 1


def test_dst_fallback_day_has_24_wall_clock_labels_in_grid_and_panel():
    grid = D.hour_grid()
    nov1 = grid[grid.normalize() == pd.Timestamp("2026-11-01")]
    assert len(nov1) == 24
    assert list(nov1.hour) == list(range(24))
    hours = pd.date_range("2026-11-01 00:00", "2026-11-01 23:00", freq="h")
    top = pd.DataFrame({"station_id": ["A"], "capacity": [30]})
    panel = D.build_panel(D.TripAggregator().counts(), top, _weather(hours), hours=hours)
    assert len(panel) == 24
    assert (panel["departures"] == 0).all()


def test_lag_baselines_use_wall_clock_lags_across_dst():
    hours = pd.date_range("2026-10-25 00:00", "2026-11-02 23:00", freq="h")
    df = pd.DataFrame({"station_id": "A", "hour": hours})
    df["departures"] = np.arange(len(df))
    df["arrivals"] = 0
    df["net_flow"] = -df["departures"]
    train = df[df["hour"] < pd.Timestamp("2026-11-02")]
    target = df[df["hour"] == pd.Timestamp("2026-11-02 01:00")]
    m = B.SameHourYesterdayBaseline().fit(train, history=df)
    expected = df.loc[df["hour"] == pd.Timestamp("2026-11-01 01:00"), "departures"].iloc[0]
    assert m.predict(target)["departures"].iloc[0] == expected
    w = B.SameHourLastWeekBaseline().fit(train, history=df)
    expected_w = df.loc[df["hour"] == pd.Timestamp("2026-10-26 01:00"), "departures"].iloc[0]
    assert w.predict(target)["departures"].iloc[0] == expected_w


def test_hour_of_week_mean_treats_merged_dst_hour_as_hour_1():
    hours = pd.date_range("2026-10-01 00:00", periods=24 * 35, freq="h")
    df = pd.DataFrame({"station_id": "A", "hour": hours})
    df["departures"] = np.where(df["hour"] == pd.Timestamp("2026-11-01 01:00"), 100, 10)
    df["arrivals"] = 5
    df["net_flow"] = df["arrivals"] - df["departures"]
    m = B.StationHourOfWeekMeanBaseline().fit(df)
    q = pd.DataFrame({"station_id": ["A"], "hour": [pd.Timestamp("2026-11-08 01:00")]})
    sundays_at_1 = df[(df["hour"].dt.day_of_week == 6) & (df["hour"].dt.hour == 1)]
    assert m.predict(q)["departures"].iloc[0] == sundays_at_1["departures"].mean()


# ---------------------------------------------------------------- capacity
def test_zero_and_missing_capacity_stations_are_excluded():
    stations = D.parse_station_info({"data": {"stations": [
        {"short_name": "A", "name": "a", "lat": 1, "lon": 1, "capacity": 0},
        {"short_name": "B", "name": "b", "lat": 1, "lon": 1},
        {"short_name": "C", "name": "c", "lat": 1, "lon": 1, "capacity": 12},
    ]}})
    totals = pd.Series({"A": 1000, "B": 900, "C": 10}, name="total_trips")
    totals.index.name = "station_id"
    top = D.select_top_stations(totals, stations, n=150)
    assert list(top["station_id"]) == ["C"]


def test_risk_flags_undefined_for_zero_capacity():
    ratio = M.imbalance_ratio([-10, 10], [0, 0])
    assert np.isnan(ratio).all()
    assert not M.drain_risk(ratio).any()
    assert not M.fill_risk(ratio).any()


# ---------------------------------------------------------------- weather join
def test_panel_with_empty_weather_keeps_rows_with_missing_weather():
    hours = pd.date_range("2026-10-01 00:00", periods=3, freq="h")
    empty = pd.DataFrame({
        "hour": pd.Series(dtype="datetime64[ns]"),
        "temp_c": pd.Series(dtype=float),
        "precip_mm": pd.Series(dtype=float),
        "wind_kmh": pd.Series(dtype=float),
    })
    trips = make_trips([("classic_bike", "2026-10-01 01:10:00", "2026-10-01 01:20:00", "A", "B")])
    agg = D.TripAggregator()
    agg.add(trips)
    top = pd.DataFrame({"station_id": ["A", "B"], "capacity": [30, 20]})
    panel = D.build_panel(agg.counts(), top, empty, hours=hours)
    assert len(panel) == 6
    assert panel[["temp_c", "precip_mm", "wind_kmh"]].isna().all().all()
    assert panel["departures"].sum() == 1 and panel["arrivals"].sum() == 1


def test_weather_parse_empty_hourly_and_partial_gap():
    w = D.parse_weather({"hourly": {"time": [], "temperature_2m": [], "precipitation": [], "wind_speed_10m": []}})
    assert len(w) == 0
    hours = pd.date_range("2026-10-01 00:00", periods=4, freq="h")
    partial = _weather(hours[[0, 2]])
    top = pd.DataFrame({"station_id": ["A"], "capacity": [30]})
    panel = D.build_panel(D.TripAggregator().counts(), top, partial, hours=hours)
    assert panel["temp_c"].isna().tolist() == [False, True, False, True]


# ---------------------------------------------------------------- all-zero station
def test_all_zero_station_is_kept_dense_and_predicted_as_zero():
    hours = pd.date_range("2026-10-01 00:00", periods=24 * 14, freq="h")
    trips = make_trips([
        ("electric_bike", h.strftime("%Y-%m-%d %H:30:00"), (h + pd.Timedelta(minutes=10)).strftime("%Y-%m-%d %H:45:00"), "A", "A")
        for h in hours
    ])
    agg = D.TripAggregator()
    agg.add(trips)
    top = pd.DataFrame({"station_id": ["A", "Z"], "capacity": [30, 25]})
    panel = D.build_panel(agg.counts(), top, _weather(hours), hours=hours)
    z = panel[panel["station_id"] == "Z"]
    assert len(z) == len(hours)
    assert (z[["departures", "arrivals", "net_flow", "ebike_departures"]] == 0).all().all()

    train = panel[panel["hour"] < pd.Timestamp("2026-10-12")]
    test = panel[panel["hour"] >= pd.Timestamp("2026-10-12")]
    for m in B.all_baselines():
        if isinstance(m, B._LagBaseline):
            m.fit(train, history=panel)
        else:
            m.fit(train)
        pred = m.predict(test)
        assert (pred.loc[test["station_id"] == "Z"] == 0).all().all()
    ratio = M.imbalance_ratio(z["net_flow"], z["capacity"])
    assert (ratio == 0).all()
