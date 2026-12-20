"""Leak-free feature builder for hourly station demand models.

Two forecast horizons are supported:

* ``horizon=24`` (day-ahead planning). The forecast for hour *t* may only use
  observations from *t - 24 h* or earlier: lags 24, 48 and 168 h of departures,
  arrivals and net flow. No short-term lag or rolling feature is built.
* ``horizon=1`` (hour-ahead operational rebalancing). Everything from
  ``horizon=24`` plus short-term lags 1-3 h and causal rolling means over
  ``[t-3 .. t-1]`` and ``[t-24 .. t-1]``.

Every lag is looked up by wall-clock hour label (``hour - k hours``) per
station, the same convention the Day 1 lag baselines use, so lags stay
consistent across the DST fall-back day where the panel has one bucket per
wall-clock label.

Calendar, weather and station-metadata features describe the target hour
itself. Weather at the target hour is treated as a known input (a stand-in for
a weather forecast in a real deployment).

Target encodings (per-station means, per-station hour-of-week means and the
station e-bike share) are fitted **only on the training rows** by
:class:`StationStatsEncoder` and then applied to any frame. Unseen stations
fall back to the global training mean (and the global hour-of-week mean for
the hour-of-week encodings).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

HORIZONS = (1, 24)

TARGETS = ("departures", "arrivals", "net_flow")

# US holidays / holiday-adjacent days inside the Oct-Nov 2026 window.
HOLIDAYS: dict[str, str] = {
    "2026-10-12": "Columbus Day",
    "2026-11-11": "Veterans Day",
    "2026-11-26": "Thanksgiving",
    "2026-11-27": "Day After Thanksgiving",
}

RAIN_MM = 0.0  # is_rain: precip_mm > 0
HEAVY_RAIN_MM = 1.0  # heavy_rain: precip_mm >= 1.0 (same as the Day 1 "rainy hour")

DAY_AHEAD_LAGS: dict[str, tuple[int, ...]] = {
    "departures": (24, 48, 168),
    "arrivals": (24, 48, 168),
    "net_flow": (24, 168),
}
SHORT_LAGS: dict[str, tuple[int, ...]] = {
    "departures": (1, 2, 3),
    "arrivals": (1, 2, 3),
    "net_flow": (1, 2, 3),
}
ROLL_WINDOWS = (3, 24)
PREFIX = {"departures": "dep", "arrivals": "arr", "net_flow": "net"}

CALENDAR_FEATURES = ["hour", "hour_sin", "hour_cos", "dow", "dow_sin", "dow_cos", "is_weekend", "is_holiday"]
WEATHER_FEATURES = ["temp_c", "precip_mm", "wind_kmh", "is_rain", "heavy_rain", "temp_diff_24h", "precip_rolling_3h"]
STATION_FEATURES = ["capacity", "lat", "lon"]
ENCODING_FEATURES = [
    "station_train_dep_mean", "station_train_arr_mean", "station_train_net_mean", "station_train_ebike_share",
    "station_how_dep_mean", "station_how_arr_mean", "station_how_net_mean",
]


def _check_horizon(horizon: int) -> int:
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}, got {horizon!r}")
    return int(horizon)


def feature_names(horizon: int = 24) -> list[str]:
    """Ordered feature columns produced for ``horizon``."""
    _check_horizon(horizon)
    names: list[str] = []
    for t in TARGETS:
        names += [f"{PREFIX[t]}_lag_{k}" for k in DAY_AHEAD_LAGS[t]]
    if horizon == 1:
        for t in TARGETS:
            names += [f"{PREFIX[t]}_lag_{k}" for k in SHORT_LAGS[t]]
        for t in TARGETS:
            names += [f"{PREFIX[t]}_roll{w}_mean" for w in ROLL_WINDOWS]
    return names + CALENDAR_FEATURES + WEATHER_FEATURES + STATION_FEATURES + ENCODING_FEATURES


def _history_lookup(history: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["departures", "arrivals", "net_flow", "temp_c", "precip_mm"] if c in history.columns]
    h = history[["station_id", "hour", *cols]].copy()
    h["station_id"] = h["station_id"].astype(str)
    h["hour"] = pd.to_datetime(h["hour"])
    return h.drop_duplicates(["station_id", "hour"]).set_index(["station_id", "hour"]).sort_index()


def _lag(hist: pd.DataFrame, station: np.ndarray, hour: pd.Series, col: str, k: int) -> np.ndarray:
    """Value of ``col`` for the same station at wall-clock hour ``hour - k``."""
    key = pd.MultiIndex.from_arrays([station, (hour - pd.Timedelta(hours=k)).to_numpy()])
    return hist[col].reindex(key).to_numpy(dtype=float)


def _rolling_mean_past(hist: pd.DataFrame, station, hour, col: str, window: int) -> np.ndarray:
    """Mean of ``col`` over lags 1..window (strictly before the target hour)."""
    vals = np.vstack([_lag(hist, station, hour, col, k) for k in range(1, window + 1)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(vals, axis=0)


# --------------------------------------------------------------------------- encodings
class StationStatsEncoder:
    """Train-only target encodings per station and per (station, hour of week)."""

    def __init__(self) -> None:
        self.fitted_ = False

    @staticmethod
    def _how(hour: pd.Series) -> np.ndarray:
        h = pd.to_datetime(hour)
        return (h.dt.day_of_week * 24 + h.dt.hour).to_numpy()

    def fit(self, train: pd.DataFrame) -> "StationStatsEncoder":
        tr = train.copy()
        tr["station_id"] = tr["station_id"].astype(str)
        self.station_mean_ = tr.groupby("station_id")[list(TARGETS)].mean().astype(float)
        if "ebike_departures" in tr.columns:
            sums = tr.groupby("station_id")[["ebike_departures", "departures"]].sum()
            self.station_ebike_ = (sums["ebike_departures"] / sums["departures"].where(sums["departures"] > 0)).astype(float)
            tot_dep = float(tr["departures"].sum())
            self.global_ebike_ = float(tr["ebike_departures"].sum()) / tot_dep if tot_dep > 0 else 0.0
        else:
            self.station_ebike_ = pd.Series(dtype=float)
            self.global_ebike_ = float("nan")
        tr["_how"] = self._how(tr["hour"])
        self.how_mean_ = tr.groupby(["station_id", "_how"])[list(TARGETS)].mean().astype(float)
        self.global_how_mean_ = tr.groupby("_how")[list(TARGETS)].mean().astype(float)
        self.global_mean_ = {t: float(tr[t].mean()) if len(tr) else 0.0 for t in TARGETS}
        self.n_train_rows_ = int(len(tr))
        self.train_end_ = pd.to_datetime(tr["hour"]).max() if len(tr) else pd.NaT
        self.fitted_ = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("fit must be called before transform")
        sid = frame["station_id"].astype(str)
        how = self._how(frame["hour"])
        out = pd.DataFrame(index=frame.index)
        short = PREFIX
        st = self.station_mean_.reindex(sid.to_numpy())
        st_vals = {t: pd.Series(st[t].to_numpy(dtype=float), index=frame.index) for t in TARGETS}
        for t in TARGETS:
            out[f"station_train_{short[t]}_mean"] = st_vals[t].fillna(self.global_mean_[t])
        eb = pd.Series(self.station_ebike_.reindex(sid.to_numpy()).to_numpy(dtype=float), index=frame.index)
        out["station_train_ebike_share"] = eb.fillna(self.global_ebike_)

        key = pd.MultiIndex.from_arrays([sid.to_numpy(), how])
        hw = self.how_mean_.reindex(key)
        ghw = self.global_how_mean_.reindex(how)
        for t in TARGETS:
            vals = pd.Series(hw[t].to_numpy(dtype=float), index=frame.index)
            glob = pd.Series(ghw[t].to_numpy(dtype=float), index=frame.index).fillna(self.global_mean_[t])
            # unseen (station, hour-of-week): station train mean, then global hour-of-week mean
            vals = vals.fillna(st_vals[t]).fillna(glob)
            out[f"station_how_{short[t]}_mean"] = vals
        return out


def fit_station_stats(train: pd.DataFrame) -> StationStatsEncoder:
    """Fit the train-only station / hour-of-week target encodings."""
    return StationStatsEncoder().fit(train)


# --------------------------------------------------------------------------- features
def _attach_station_meta(frame: pd.DataFrame, stations: pd.DataFrame | None) -> pd.DataFrame:
    out = frame.copy()
    out["station_id"] = out["station_id"].astype(str)
    if stations is not None:
        st = stations.copy()
        st["station_id"] = st["station_id"].astype(str)
        st = st.drop_duplicates("station_id").set_index("station_id")
        for c in ("lat", "lon"):
            if c in st.columns:
                out[c] = out["station_id"].map(st[c]).astype(float)
        if "capacity" not in out.columns and "capacity" in st.columns:
            out["capacity"] = out["station_id"].map(st["capacity"])
    for c in ("lat", "lon"):
        if c not in out.columns:
            out[c] = np.nan
    return out


def build_features(
    frame: pd.DataFrame,
    encoder: StationStatsEncoder,
    horizon: int = 24,
    history: pd.DataFrame | None = None,
    stations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the feature matrix for ``frame`` using a fitted ``encoder``.

    ``history`` supplies past observations for lag lookups (defaults to
    ``frame``). It may contain rows after the rows being featurised: every
    lookup uses hours strictly earlier than the target hour, so later rows are
    never read. Returns a DataFrame indexed like ``frame`` with the columns
    from :func:`feature_names`.
    """
    _check_horizon(horizon)
    f = _attach_station_meta(frame, stations)
    f["hour"] = pd.to_datetime(f["hour"])
    hist = _history_lookup(f if history is None else history)
    sid = f["station_id"].to_numpy()
    hour = f["hour"]

    out = pd.DataFrame(index=f.index)
    for t in TARGETS:
        for k in DAY_AHEAD_LAGS[t]:
            out[f"{PREFIX[t]}_lag_{k}"] = _lag(hist, sid, hour, t, k)
    if horizon == 1:
        for t in TARGETS:
            for k in SHORT_LAGS[t]:
                out[f"{PREFIX[t]}_lag_{k}"] = _lag(hist, sid, hour, t, k)
        for t in TARGETS:
            for w in ROLL_WINDOWS:
                out[f"{PREFIX[t]}_roll{w}_mean"] = _rolling_mean_past(hist, sid, hour, t, w)

    hod = hour.dt.hour.to_numpy()
    dow = hour.dt.day_of_week.to_numpy()
    out["hour"] = hod
    out["hour_sin"] = np.sin(2 * np.pi * hod / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hod / 24)
    out["dow"] = dow
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["is_weekend"] = (dow >= 5).astype(int)
    holidays = pd.to_datetime(list(HOLIDAYS)).normalize()
    out["is_holiday"] = hour.dt.normalize().isin(holidays).astype(int).to_numpy()

    temp = f["temp_c"].astype(float).to_numpy()
    precip = f["precip_mm"].astype(float).to_numpy()
    out["temp_c"] = temp
    out["precip_mm"] = precip
    out["wind_kmh"] = f["wind_kmh"].astype(float).to_numpy()
    out["is_rain"] = np.where(np.isnan(precip), np.nan, (precip > RAIN_MM).astype(float))
    out["heavy_rain"] = np.where(np.isnan(precip), np.nan, (precip >= HEAVY_RAIN_MM).astype(float))
    out["temp_diff_24h"] = temp - _lag(hist, sid, hour, "temp_c", 24)
    p1 = _lag(hist, sid, hour, "precip_mm", 1)
    p2 = _lag(hist, sid, hour, "precip_mm", 2)
    out["precip_rolling_3h"] = precip + p1 + p2

    out["capacity"] = f["capacity"].astype(float).to_numpy()
    out["lat"] = f["lat"].astype(float).to_numpy()
    out["lon"] = f["lon"].astype(float).to_numpy()

    enc = encoder.transform(f)
    for c in ENCODING_FEATURES:
        out[c] = enc[c].to_numpy(dtype=float)
    return out[feature_names(horizon)].astype(float)


class FeaturePipeline:
    """Fit train-only encodings once, then featurise any split for one horizon."""

    def __init__(self, horizon: int = 24, stations: pd.DataFrame | None = None):
        self.horizon = _check_horizon(horizon)
        self.stations = stations
        self.encoder_: StationStatsEncoder | None = None

    @property
    def feature_names_(self) -> list[str]:
        return feature_names(self.horizon)

    def fit(self, train: pd.DataFrame) -> "FeaturePipeline":
        self.encoder_ = fit_station_stats(train)
        return self

    def transform(self, frame: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
        if self.encoder_ is None:
            raise RuntimeError("fit must be called before transform")
        return build_features(frame, self.encoder_, self.horizon, history=history, stations=self.stations)

    def fit_transform(self, train: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
        return self.fit(train).transform(train, history=history)

