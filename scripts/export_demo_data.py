#!/usr/bin/env python
"""Day 4: export real held-out forecasts for the interactive map demo.

Usage:
    python scripts/export_demo_data.py

Reads  data/processed/*, results/day2_models.json, results/day3_risk_uncertainty.json,
       results/station_neighborhoods.json (from scripts/build_demo_geo.py)
Writes demo/public/data/nyc_forecast.json               stations, summary metrics, regular-week window
       demo/public/data/nyc_forecast_thanksgiving.json  second window, loaded on demand

Refits the Day 3 hour-ahead models (about 15 s) and stops with an error if the
refit does not reproduce the committed Day 3 metrics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from citibike import demo_export as D  # noqa: E402
from citibike.data import load_panel  # noqa: E402
from citibike.metrics import RISK_THRESHOLD  # noqa: E402

OUT = ROOT / "demo" / "public" / "data"
WINDOWS = [
    {"id": "regular", "file": "nyc_forecast.json", "label": "Regular week", "range": "Nov 17–19", "start": "2026-11-17"},
    {"id": "thanksgiving", "file": "nyc_forecast_thanksgiving.json", "label": "Thanksgiving storm",
     "range": "Nov 25–27", "start": "2026-11-25"},
]
WINDOW_HOURS = 72


def load(name: str):
    return json.loads((ROOT / "results" / name).read_text())


def dump(name: str, obj: dict) -> int:
    path = OUT / name
    path.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n")
    return path.stat().st_size


def main() -> None:
    proc = ROOT / "data" / "processed"
    panel = load_panel(proc / "hourly_panel.csv.gz")
    meta = pd.read_json(proc / "stations.json", dtype={"station_id": str})
    day2, day3, hoods = load("day2_models.json"), load("day3_risk_uncertainty.json"), load("station_neighborhoods.json")

    pred, conformal = D.forecast_test(panel, meta, horizon=1)
    report = D.reproduction_report(pred, day3)
    for row in report:
        print(f"{row['metric']:<28} refit {row['refit']:.4f}  published {row['published']:.4f}")
    D.assert_reproduces(report)

    # Keep panel order: equal scores are then ranked the same way here, in Python and in the browser.
    ids = list(dict.fromkeys(pred["station_id"]))
    info = meta.set_index("station_id")
    stations = [
        {
            "id": sid, "name": info.at[sid, "name"],
            "lat": round(float(info.at[sid, "lat"]), 6), "lon": round(float(info.at[sid, "lon"]), 6),
            "capacity": int(info.at[sid, "capacity"]), "rank": int(info.at[sid, "rank"]),
            "borough": hoods[sid]["borough"], "neighborhood": hoods[sid]["neighborhood"],
        }
        for sid in ids
    ]
    D.validate_stations(stations)

    wins = {}
    for w in WINDOWS:
        win = D.build_window(pred, panel, ids, w["start"], WINDOW_HOURS, id=w["id"], label=w["label"], range=w["range"])
        D.validate_window(win, len(ids))
        wins[w["id"]] = win

    OUT.mkdir(parents=True, exist_ok=True)
    bundle = {
        "schema_version": D.SCHEMA_VERSION,
        "model": {
            "horizon_hours": 1,
            "point": "HGBDemandModel(direct_net_flow=True)", "risk": "HGBRiskClassifier + PlattCalibrator",
            "interval": "SplitConformalInterval(alpha=0.10, scale='capacity')",
            "risk_threshold": RISK_THRESHOLD, "conformal": conformal,
        },
        "stations": stations,
        "windows": [{k: w[k] for k in ("id", "file", "label", "range")} for w in WINDOWS],
        "summary": D.summary_metrics(day2, day3),
        "topk_test": D.topk_curve(pred),
        "window": wins["regular"],
    }
    sizes = {WINDOWS[0]["file"]: dump(WINDOWS[0]["file"], bundle)}
    sizes[WINDOWS[1]["file"]] = dump(WINDOWS[1]["file"], {"schema_version": D.SCHEMA_VERSION, "window": wins["thanksgiving"]})
    print({k: f"{v / 1000:.0f} kB" for k, v in sizes.items()}, f"{len(ids)} stations x {WINDOW_HOURS} h x {len(wins)} windows")


if __name__ == "__main__":
    main()
