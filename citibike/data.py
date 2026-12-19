"""Download and aggregate public Citi Bike, GBFS and Open-Meteo data.

Sources (all free, public, no API key):

* Citi Bike monthly trip history: ``https://s3.amazonaws.com/tripdata/YYYYMM-citibike-tripdata.zip``
* GBFS station information: ``https://gbfs.citibikenyc.com/gbfs/en/station_information.json``
* Open-Meteo historical weather: ``https://archive-api.open-meteo.com/v1/archive``

Time convention
---------------
Trip timestamps in the Citi Bike CSVs are NYC *local wall-clock* times with no UTC
offset. On the DST fall-back day (2026-11-01) the wall clock reads 01:00-01:59
twice, and the CSV cannot tell the two passes apart. Every trip is therefore
bucketed by its wall-clock hour label ``YYYY-MM-DD HH:00:00``; on 2026-11-01 the
01:00 bucket holds both passes of that hour (a two-hour bucket in real time).
The dense hourly grid uses the same labels, so 2026-11-01 has 24 buckets and the
Oct 1 - Nov 30 window has 61 * 24 = 1,464 hours. Open-Meteo, requested in
``America/New_York``, returns the same 1,464 wall-clock labels.
"""

from __future__ import annotations

import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import requests

TRIPDATA_URL = "https://s3.amazonaws.com/tripdata/{month}-citibike-tripdata.zip"
GBFS_STATION_INFO_URL = "https://gbfs.citibikenyc.com/gbfs/en/station_information.json"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"

MONTHS = ("202610", "202611")
START = "2026-10-01 00:00:00"
END = "2026-11-30 23:00:00"
TRAIN_END = "2026-11-16 23:00:00"
TEST_START = "2026-11-17 00:00:00"
TOP_N = 150
CHUNKSIZE = 250_000

TRIP_COLS = ["rideable_type", "started_at", "ended_at", "start_station_id", "end_station_id"]
PANEL_COLS = [
    "station_id", "hour", "departures", "arrivals", "net_flow", "ebike_departures",
    "temp_c", "precip_mm", "wind_kmh", "capacity",
]


# --------------------------------------------------------------------------- download
def _download(url: str, dest: Path, timeout: int = 600) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk_size=1 << 20):
                f.write(block)
    tmp.replace(dest)
    return dest


def download_tripdata(month: str, raw_dir: Path) -> Path:
    """Download one monthly trip zip (cached if already present)."""
    return _download(TRIPDATA_URL.format(month=month), Path(raw_dir) / f"{month}-citibike-tripdata.zip")


def download_station_info(raw_dir: Path) -> Path:
    """Download the live GBFS station_information feed (always refreshed)."""
    dest = Path(raw_dir) / "station_information.json"
    if dest.exists():
        dest.unlink()
    return _download(GBFS_STATION_INFO_URL, dest)


def download_weather(raw_dir: Path, start_date: str = "2026-10-01", end_date: str = "2026-11-30") -> Path:
    dest = Path(raw_dir) / f"weather_{start_date}_{end_date}.json"
    params = {
        "latitude": 40.7128,
        "longitude": -74.0060,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,precipitation,wind_speed_10m",
        "timezone": "America/New_York",
    }
    req = requests.Request("GET", WEATHER_URL, params=params).prepare()
    return _download(req.url, dest)


# --------------------------------------------------------------------------- parsing
def parse_station_info(payload: dict) -> pd.DataFrame:
    """GBFS station_information -> DataFrame[station_id, name, lat, lon, capacity].

    ``station_id`` is the GBFS ``short_name``, which matches ``start_station_id`` /
    ``end_station_id`` in the trip CSVs. Stations without a short name are dropped;
    capacity is coerced to a number (missing -> 0).
    """
    stations = payload.get("data", {}).get("stations", [])
    rows = []
    for s in stations:
        short = s.get("short_name")
        if short is None or str(short).strip() == "":
            continue
        cap = pd.to_numeric(s.get("capacity"), errors="coerce")
        rows.append(
            {
                "station_id": str(short).strip(),
                "name": s.get("name"),
                "lat": s.get("lat"),
                "lon": s.get("lon"),
                "capacity": 0 if pd.isna(cap) else int(cap),
            }
        )
    df = pd.DataFrame(rows, columns=["station_id", "name", "lat", "lon", "capacity"])
    return df.drop_duplicates("station_id", keep="first").reset_index(drop=True)


def parse_weather(payload: dict) -> pd.DataFrame:
    """Open-Meteo hourly JSON -> DataFrame[hour, temp_c, precip_mm, wind_kmh]."""
    h = payload["hourly"]
    df = pd.DataFrame(
        {
            "hour": pd.to_datetime(pd.Series(h["time"], dtype=str)),
            "temp_c": pd.to_numeric(pd.Series(h["temperature_2m"]), errors="coerce"),
            "precip_mm": pd.to_numeric(pd.Series(h["precipitation"]), errors="coerce"),
            "wind_kmh": pd.to_numeric(pd.Series(h["wind_speed_10m"]), errors="coerce"),
        }
    )
    return df.drop_duplicates("hour", keep="first").reset_index(drop=True)


def hour_grid(start: str = START, end: str = END) -> pd.DatetimeIndex:
    """Dense wall-clock hourly labels (the repeated DST hour appears once)."""
    return pd.date_range(start, end, freq="h")


# --------------------------------------------------------------------------- trips
def csv_members(zip_path: Path) -> list[str]:
    """All .csv members of a trip zip, ignoring macOS metadata (``__MACOSX``)."""
    with zipfile.ZipFile(zip_path) as z:
        return sorted(
            n for n in z.namelist()
            if n.lower().endswith(".csv") and "__MACOSX" not in n and not Path(n).name.startswith("._")
        )


def iter_trip_chunks(zip_path: Path, chunksize: int = CHUNKSIZE) -> Iterator[pd.DataFrame]:
    """Yield chunks of the needed columns from every CSV part inside a zip."""
    with zipfile.ZipFile(zip_path) as z:
        for name in csv_members(zip_path):
            with z.open(name) as f:
                yield from pd.read_csv(
                    f, chunksize=chunksize, usecols=TRIP_COLS, dtype=str, keep_default_na=True
                )


class TripAggregator:
    """Streaming aggregation of trip chunks into per-station hourly counts."""

    def __init__(self, start: str = START, end: str = END):
        self.start = pd.Timestamp(start)
        self.end = pd.Timestamp(end) + pd.Timedelta(hours=1)  # exclusive
        self.dep: Counter = Counter()
        self.arr: Counter = Counter()
        self.ebike_dep: Counter = Counter()
        self.station_dep: Counter = Counter()
        self.station_arr: Counter = Counter()
        self.stats: Counter = Counter()
        self.daily: Counter = Counter()
        self.started_min: pd.Timestamp | None = None
        self.started_max: pd.Timestamp | None = None

    def add(self, chunk: pd.DataFrame) -> None:
        self.stats["rows"] += len(chunk)
        self.stats.update({f"rideable:{k}": int(v) for k, v in chunk["rideable_type"].value_counts().items()})
        st = pd.to_datetime(chunk["started_at"], errors="coerce", format="ISO8601")
        et = pd.to_datetime(chunk["ended_at"], errors="coerce", format="ISO8601")
        if st.notna().any():
            lo, hi = st.min(), st.max()
            self.started_min = lo if self.started_min is None else min(self.started_min, lo)
            self.started_max = hi if self.started_max is None else max(self.started_max, hi)

        in_s = (st >= self.start) & (st < self.end)
        in_e = (et >= self.start) & (et < self.end)
        self.stats["departures_missing_station"] += int((in_s & chunk["start_station_id"].isna()).sum())
        self.stats["arrivals_missing_station"] += int((in_e & chunk["end_station_id"].isna()).sum())
        self.stats["arrivals_outside_window"] += int((et >= self.end).sum())

        # daily system-wide departures (all stations) for EDA
        self.daily.update({d.strftime("%Y-%m-%d"): int(c) for d, c in st[in_s].dt.floor("D").value_counts().items()})

        sid = chunk["start_station_id"].str.strip()
        m = in_s & sid.notna()
        self.station_dep.update(sid[m].value_counts().to_dict())
        self.dep.update(pd.Series(list(zip(sid[m], st[m].dt.floor("h")))).value_counts().to_dict())
        eb = m & (chunk["rideable_type"] == "electric_bike")
        self.ebike_dep.update(pd.Series(list(zip(sid[eb], st[eb].dt.floor("h")))).value_counts().to_dict())

        eid = chunk["end_station_id"].str.strip()
        m2 = in_e & eid.notna()
        self.station_arr.update(eid[m2].value_counts().to_dict())
        self.arr.update(pd.Series(list(zip(eid[m2], et[m2].dt.floor("h")))).value_counts().to_dict())

    @staticmethod
    def _to_frame(counter: Counter, col: str) -> pd.DataFrame:
        if not counter:
            return pd.DataFrame({
                "station_id": pd.Series(dtype=str),
                "hour": pd.Series(dtype="datetime64[ns]"),
                col: pd.Series(dtype=int),
            })
        idx = list(counter.keys())
        return pd.DataFrame(
            {
                "station_id": [k[0] for k in idx],
                "hour": pd.to_datetime([k[1] for k in idx]),
                col: [int(counter[k]) for k in idx],
            }
        )

    def counts(self) -> pd.DataFrame:
        """Sparse (station_id, hour) counts with departures, arrivals, ebike_departures."""
        d = self._to_frame(self.dep, "departures")
        a = self._to_frame(self.arr, "arrivals")
        e = self._to_frame(self.ebike_dep, "ebike_departures")
        out = d.merge(a, on=["station_id", "hour"], how="outer").merge(e, on=["station_id", "hour"], how="outer")
        for c in ["departures", "arrivals", "ebike_departures"]:
            out[c] = out[c].fillna(0).astype(int)
        return out

    def station_totals(self) -> pd.Series:
        """Total trips touching each station (departures + arrivals), busiest first."""
        tot = Counter(self.station_dep)
        tot.update(self.station_arr)
        s = pd.Series(dict(tot), dtype=int, name="total_trips")
        s.index.name = "station_id"
        return s.sort_values(ascending=False, kind="mergesort")


def select_top_stations(totals: pd.Series, stations: pd.DataFrame, n: int = TOP_N) -> pd.DataFrame:
    """Top ``n`` stations by total trips that exist in GBFS with capacity > 0.

    Ties are broken by station_id so the selection is deterministic.
    """
    meta = stations.set_index("station_id")
    df = totals.rename("total_trips").reset_index()
    df.columns = ["station_id", "total_trips"]
    df = df[df["station_id"].isin(meta.index)]
    df = df[df["station_id"].map(meta["capacity"]).fillna(0) > 0]
    df = df.sort_values(["total_trips", "station_id"], ascending=[False, True], kind="mergesort")
    df = df.head(n).reset_index(drop=True)
    for c in ["name", "lat", "lon", "capacity"]:
        df[c] = df["station_id"].map(meta[c])
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def build_panel(
    counts: pd.DataFrame,
    top_stations: pd.DataFrame,
    weather: pd.DataFrame,
    hours: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Dense top-stations x hours panel with zeros for quiet hours and weather joined."""
    hours = hour_grid() if hours is None else hours
    ids = list(top_stations["station_id"])
    grid = pd.MultiIndex.from_product([ids, hours], names=["station_id", "hour"]).to_frame(index=False)
    c = counts[counts["station_id"].isin(ids)]
    panel = grid.merge(c, on=["station_id", "hour"], how="left")
    for col in ["departures", "arrivals", "ebike_departures"]:
        panel[col] = panel[col].fillna(0).astype(int)
    panel["net_flow"] = panel["arrivals"] - panel["departures"]
    panel = panel.merge(weather, on="hour", how="left")
    panel["capacity"] = panel["station_id"].map(top_stations.set_index("station_id")["capacity"]).astype(int)
    panel = panel[PANEL_COLS].sort_values(["station_id", "hour"], kind="mergesort").reset_index(drop=True)
    return panel


def load_panel(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"station_id": str}, parse_dates=["hour"])


def chronological_split(
    panel: pd.DataFrame, train_end: str = TRAIN_END, test_start: str = TEST_START
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train rows with hour <= train_end, test rows with hour >= test_start."""
    h = pd.to_datetime(panel["hour"])
    train = panel[h <= pd.Timestamp(train_end)].copy()
    test = panel[h >= pd.Timestamp(test_start)].copy()
    return train, test
