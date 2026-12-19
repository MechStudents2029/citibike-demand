"""Leak-free Day 1 baselines for hourly station demand.

All baselines forecast one hour at a time using only observations strictly before
the target hour:

* ``SameHourYesterdayBaseline``: value 24 wall-clock hours earlier, same station.
* ``SameHourLastWeekBaseline``: value 168 wall-clock hours earlier, same station.
* ``StationHourOfWeekMeanBaseline``: mean per (station, day of week, hour of day),
  fitted on the training split only.

The lag baselines look up *actual* past values from the full panel. Because the
looked-up hour is 24 h (resp. 168 h) before the target, it is always known before
the target hour, and for the first test hour it lies inside the training period.
"""

from __future__ import annotations

import pandas as pd

TARGETS = ("departures", "arrivals", "net_flow")


class _LagBaseline:
    lag_hours: int = 0
    name: str = "lag"

    def __init__(self, targets=TARGETS):
        self.targets = tuple(targets)
        self._history: pd.DataFrame | None = None
        self._fallback: dict[str, float] = {}

    def fit(self, train: pd.DataFrame, history: pd.DataFrame | None = None) -> "_LagBaseline":
        """Store history for lag lookups and training means used as fallback."""
        hist = train if history is None else history
        h = hist[["station_id", "hour", *self.targets]].copy()
        h["hour"] = pd.to_datetime(h["hour"])
        self._history = h.drop_duplicates(["station_id", "hour"]).set_index(["station_id", "hour"])
        self._fallback = {t: float(train[t].mean()) for t in self.targets}
        self._station_mean = train.groupby("station_id")[list(self.targets)].mean()
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self._history is None:
            raise RuntimeError("fit must be called before predict")
        lag_hour = pd.to_datetime(frame["hour"]) - pd.Timedelta(hours=self.lag_hours)
        key = pd.MultiIndex.from_arrays([frame["station_id"].to_numpy(), lag_hour.to_numpy()])
        looked = self._history.reindex(key)
        out = pd.DataFrame(index=frame.index)
        for t in self.targets:
            vals = pd.Series(looked[t].to_numpy(dtype=float), index=frame.index)
            station_mean = frame["station_id"].map(self._station_mean[t])
            vals = vals.fillna(station_mean).fillna(self._fallback[t])
            out[t] = vals.astype(float)
        return out


class SameHourYesterdayBaseline(_LagBaseline):
    """Prediction = same station, same wall-clock hour, previous day."""

    lag_hours = 24
    name = "same_hour_yesterday"


class SameHourLastWeekBaseline(_LagBaseline):
    """Prediction = same station, same wall-clock hour, 7 days earlier."""

    lag_hours = 168
    name = "same_hour_last_week"


class StationHourOfWeekMeanBaseline:
    """Mean per (station, day of week, hour of day), fitted on the training split.

    Fallbacks: station mean, then the global training mean, for unseen keys.
    """

    name = "station_hour_of_week_mean"

    def __init__(self, targets=TARGETS):
        self.targets = tuple(targets)
        self.table_: pd.DataFrame | None = None

    @staticmethod
    def _keys(frame: pd.DataFrame) -> pd.DataFrame:
        h = pd.to_datetime(frame["hour"])
        return pd.DataFrame(
            {"station_id": frame["station_id"].to_numpy(), "dow": h.dt.day_of_week.to_numpy(), "hod": h.dt.hour.to_numpy()},
            index=frame.index,
        )

    def fit(self, train: pd.DataFrame) -> "StationHourOfWeekMeanBaseline":
        k = self._keys(train)
        df = pd.concat([k, train[list(self.targets)].astype(float)], axis=1)
        self.table_ = df.groupby(["station_id", "dow", "hod"])[list(self.targets)].mean()
        self._station_mean = train.groupby("station_id")[list(self.targets)].mean().astype(float)
        self._global = {t: float(train[t].mean()) for t in self.targets}
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.table_ is None:
            raise RuntimeError("fit must be called before predict")
        k = self._keys(frame)
        key = pd.MultiIndex.from_frame(k[["station_id", "dow", "hod"]])
        looked = self.table_.reindex(key)
        out = pd.DataFrame(index=frame.index)
        for t in self.targets:
            vals = pd.Series(looked[t].to_numpy(dtype=float), index=frame.index)
            vals = vals.fillna(frame["station_id"].map(self._station_mean[t])).fillna(self._global[t])
            out[t] = vals.astype(float)
        return out


def all_baselines():
    return [SameHourYesterdayBaseline(), SameHourLastWeekBaseline(), StationHourOfWeekMeanBaseline()]
