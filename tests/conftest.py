import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_trips(rows):
    """rows: (rideable_type, started_at, ended_at, start_station_id, end_station_id)"""
    return pd.DataFrame(rows, columns=["rideable_type", "started_at", "ended_at", "start_station_id", "end_station_id"]).astype(object)


def make_panel(stations=("A", "B"), start="2026-10-01 00:00", periods=24 * 21, seed=0):
    """Synthetic dense panel with a weekly + daily pattern."""
    import numpy as np

    rng = np.random.default_rng(seed)
    hours = pd.date_range(start, periods=periods, freq="h")
    frames = []
    for i, s in enumerate(stations):
        h = hours
        base = 5 + 3 * i + 4 * np.sin(2 * np.pi * h.hour / 24) + (h.day_of_week < 5) * 2
        dep = np.clip(np.round(base + rng.normal(0, 1.5, len(h))), 0, None).astype(int)
        arr = np.clip(np.round(base + rng.normal(0, 1.5, len(h)) + np.cos(2 * np.pi * h.hour / 24) * 3), 0, None).astype(int)
        frames.append(pd.DataFrame({
            "station_id": s, "hour": h, "departures": dep, "arrivals": arr, "net_flow": arr - dep,
            "ebike_departures": dep // 2, "temp_c": 10.0, "precip_mm": 0.0, "wind_kmh": 5.0, "capacity": 40 + 10 * i,
        }))
    return pd.concat(frames, ignore_index=True).sort_values(["station_id", "hour"]).reset_index(drop=True)


@pytest.fixture
def panel():
    return make_panel()
