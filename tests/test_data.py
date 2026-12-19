import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from conftest import make_trips
from citibike import data as D


def agg_from(df, **kw):
    a = D.TripAggregator(**kw)
    a.add(df)
    return a


TRIPS = make_trips([
    ("classic_bike", "2026-10-01 08:10:00.000", "2026-10-01 08:25:00.000", "A", "B"),
    ("electric_bike", "2026-10-01 08:59:59.999", "2026-10-01 09:05:00.000", "A", "C"),
    ("electric_bike", "2026-10-01 09:00:00.000", "2026-10-01 09:30:00.000", "B", "A"),
    ("classic_bike", "2026-10-01 10:15:00", "2026-10-01 10:20:00", None, "A"),
    ("classic_bike", "2026-10-01 11:15:00", "2026-10-01 11:20:00", "A", None),
])


def test_aggregation_counts_departures_arrivals_and_ebikes():
    c = agg_from(TRIPS).counts().set_index(["station_id", "hour"])
    t8, t9 = pd.Timestamp("2026-10-01 08:00"), pd.Timestamp("2026-10-01 09:00")
    assert c.loc[("A", t8), "departures"] == 2
    assert c.loc[("A", t8), "ebike_departures"] == 1
    assert c.loc[("A", t8), "arrivals"] == 0
    # B departs at 09:00 and arrives at 08:00
    assert c.loc[("B", t9), "departures"] == 1
    assert c.loc[("B", t8), "arrivals"] == 1
    assert c.loc[("C", t9), "arrivals"] == 1
    assert c.loc[("A", pd.Timestamp("2026-10-01 10:00")), "arrivals"] == 1


def test_missing_station_ids_are_counted_not_aggregated():
    a = agg_from(TRIPS)
    assert a.stats["departures_missing_station"] == 1
    assert a.stats["arrivals_missing_station"] == 1
    assert a.counts()["station_id"].isna().sum() == 0
    assert a.station_totals()["A"] == 3 + 2  # 3 departures, arrivals at 09, 10


def test_trips_outside_window_are_excluded():
    df = make_trips([
        ("classic_bike", "2026-09-30 23:50:00", "2026-10-01 00:10:00", "A", "B"),
        ("classic_bike", "2026-11-30 23:50:00", "2026-12-01 00:10:00", "A", "B"),
    ])
    a = agg_from(df)
    c = a.counts()
    # first trip: departure before window, arrival inside; second: departure inside, arrival after
    assert c["departures"].sum() == 1
    assert c["arrivals"].sum() == 1
    assert a.stats["arrivals_outside_window"] == 1


def test_chunked_aggregation_matches_single_chunk():
    a1 = agg_from(TRIPS)
    a2 = D.TripAggregator()
    for i in range(len(TRIPS)):
        a2.add(TRIPS.iloc[i:i + 1])
    pd.testing.assert_frame_equal(
        a1.counts().sort_values(["station_id", "hour"]).reset_index(drop=True),
        a2.counts().sort_values(["station_id", "hour"]).reset_index(drop=True),
    )


def _stations():
    return pd.DataFrame({
        "station_id": ["A", "B", "C", "D"],
        "name": ["a", "b", "c", "d"],
        "lat": [40.7] * 4, "lon": [-74.0] * 4,
        "capacity": [30, 0, 20, 25],
    })


def test_dense_panel_zero_fills_quiet_hours_and_joins_weather():
    counts = agg_from(TRIPS).counts()
    top = pd.DataFrame({"station_id": ["A", "B"], "capacity": [30, 10]})
    hours = pd.date_range("2026-10-01 07:00", periods=5, freq="h")
    weather = pd.DataFrame({"hour": hours, "temp_c": 12.0, "precip_mm": 0.0, "wind_kmh": 3.0})
    p = D.build_panel(counts, top, weather, hours=hours)
    assert list(p.columns) == D.PANEL_COLS
    assert len(p) == 2 * 5
    q = p.set_index(["station_id", "hour"])
    assert q.loc[("A", pd.Timestamp("2026-10-01 07:00")), "departures"] == 0
    assert q.loc[("B", pd.Timestamp("2026-10-01 08:00")), "arrivals"] == 1
    assert (p["net_flow"] == p["arrivals"] - p["departures"]).all()
    assert p[["temp_c", "precip_mm", "wind_kmh"]].notna().all().all()
    assert set(p.loc[p.station_id == "B", "capacity"]) == {10}
    assert p["departures"].dtype.kind == "i"


def test_panel_excludes_stations_outside_selection():
    counts = agg_from(TRIPS).counts()
    top = pd.DataFrame({"station_id": ["A"], "capacity": [30]})
    hours = pd.date_range("2026-10-01 00:00", periods=24, freq="h")
    weather = pd.DataFrame({"hour": hours, "temp_c": 1.0, "precip_mm": 0.0, "wind_kmh": 1.0})
    p = D.build_panel(counts, top, weather, hours=hours)
    assert set(p["station_id"]) == {"A"}
    assert p["arrivals"].sum() == 2


def test_select_top_stations_requires_gbfs_match_and_positive_capacity():
    totals = pd.Series({"A": 10, "B": 50, "C": 30, "Z": 100, "D": 30}, name="total_trips")
    totals.index.name = "station_id"
    top = D.select_top_stations(totals, _stations(), n=3)
    # B has capacity 0, Z not in GBFS; C and D tie at 30 -> station_id order
    assert list(top["station_id"]) == ["C", "D", "A"]
    assert list(top["rank"]) == [1, 2, 3]
    assert (top["capacity"] > 0).all()


def test_parse_station_info_uses_short_name_and_handles_missing_capacity():
    payload = {"data": {"stations": [
        {"station_id": "uuid-1", "short_name": "6926.01", "name": "X", "lat": 40.7, "lon": -73.9, "capacity": 55},
        {"station_id": "uuid-2", "short_name": "5000.01", "name": "Y", "lat": 40.7, "lon": -73.9},
        {"station_id": "uuid-3", "name": "no short name", "lat": 40.7, "lon": -73.9, "capacity": 10},
        {"station_id": "uuid-4", "short_name": "6926.01", "name": "dup", "lat": 40.7, "lon": -73.9, "capacity": 1},
    ]}}
    df = D.parse_station_info(payload)
    assert list(df.columns) == ["station_id", "name", "lat", "lon", "capacity"]
    assert list(df["station_id"]) == ["6926.01", "5000.01"]
    assert list(df["capacity"]) == [55, 0]
    assert df.loc[0, "name"] == "X"


def test_parse_weather_columns_and_nulls():
    payload = {"hourly": {
        "time": ["2026-10-01T00:00", "2026-10-01T01:00", "2026-11-01T01:00"],
        "temperature_2m": [17.8, None, 9.1],
        "precipitation": [0.0, 0.5, 0.0],
        "wind_speed_10m": [6.5, 6.0, 7.0],
    }}
    w = D.parse_weather(payload)
    assert list(w.columns) == ["hour", "temp_c", "precip_mm", "wind_kmh"]
    assert w["hour"].iloc[2] == pd.Timestamp("2026-11-01 01:00")
    assert np.isnan(w["temp_c"].iloc[1])
    assert w["precip_mm"].iloc[1] == 0.5


def test_csv_members_reads_all_parts_and_skips_macosx(tmp_path):
    zp = tmp_path / "m.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("202610-citibike-tripdata-part2.csv", "a\n")
        z.writestr("202610-citibike-tripdata-part1.csv", "a\n")
        z.writestr("__MACOSX/._202610-citibike-tripdata-part1.csv", "junk")
        z.writestr("readme.txt", "x")
    assert D.csv_members(zp) == ["202610-citibike-tripdata-part1.csv", "202610-citibike-tripdata-part2.csv"]


def test_iter_trip_chunks_streams_every_part(tmp_path):
    header = "ride_id,rideable_type,started_at,ended_at,start_station_name,start_station_id,end_station_name,end_station_id,start_lat,start_lng,end_lat,end_lng,member_casual\n"
    zp = tmp_path / "m.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for part in (1, 2):
            rows = "".join(
                f"id{part}{i},electric_bike,2026-10-0{part} 08:00:00.1,2026-10-0{part} 08:10:00.1,S,6140.05,E,6233.04,40,-74,40,-74,member\n"
                for i in range(3)
            )
            z.writestr(f"202610-citibike-tripdata-part{part}.csv", header + rows)
    chunks = list(D.iter_trip_chunks(zp, chunksize=2))
    assert len(chunks) == 4
    df = pd.concat(chunks)
    assert len(df) == 6
    assert set(df.columns) == set(D.TRIP_COLS)
    assert set(df["start_station_id"]) == {"6140.05"}


def test_hour_grid_full_window_has_1464_wall_clock_hours():
    g = D.hour_grid()
    assert len(g) == 61 * 24
    assert (g == pd.Timestamp("2026-11-01 01:00")).sum() == 1


def test_chronological_split_boundaries(panel):
    train, test = D.chronological_split(panel.assign(hour=panel["hour"] + pd.Timedelta(days=40)))
    assert train["hour"].max() <= pd.Timestamp(D.TRAIN_END)
    assert test["hour"].min() >= pd.Timestamp(D.TEST_START)
    assert train["hour"].max() < test["hour"].min()
    assert len(train) + len(test) == len(panel)
