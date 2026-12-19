#!/usr/bin/env python
"""Download raw data and build the hourly station panel.

Usage:
    python scripts/download_data.py            # download (cached) + build panel
    python scripts/download_data.py --skip-download

Outputs (gitignored):
    data/raw/202610-citibike-tripdata.zip, data/raw/202611-citibike-tripdata.zip
    data/raw/station_information.json, data/raw/weather_2026-10-01_2026-11-30.json
    data/processed/hourly_panel.csv.gz, data/processed/stations.json,
    data/processed/pipeline_stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from citibike import data as D  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-download", action="store_true", help="use files already in data/raw")
    ap.add_argument("--top-n", type=int, default=D.TOP_N)
    args = ap.parse_args()

    raw = ROOT / "data" / "raw"
    proc = ROOT / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        for m in D.MONTHS:
            print(f"downloading trip data {m} ...", flush=True)
            D.download_tripdata(m, raw)
        print("downloading GBFS station information ...", flush=True)
        D.download_station_info(raw)
        print("downloading Open-Meteo weather ...", flush=True)
        D.download_weather(raw)

    t0 = time.time()
    agg = D.TripAggregator()
    members = {}
    for m in D.MONTHS:
        zp = raw / f"{m}-citibike-tripdata.zip"
        members[m] = D.csv_members(zp)
        for chunk in D.iter_trip_chunks(zp):
            agg.add(chunk)
        print(f"{m}: {len(members[m])} CSV parts, cumulative rows {agg.stats['rows']:,} ({time.time() - t0:.0f}s)", flush=True)

    stations = D.parse_station_info(json.loads((raw / "station_information.json").read_text()))
    weather = D.parse_weather(json.loads((raw / "weather_2026-10-01_2026-11-30.json").read_text()))
    totals = agg.station_totals()
    top = D.select_top_stations(totals, stations, args.top_n)
    panel = D.build_panel(agg.counts(), top, weather)

    panel.to_csv(proc / "hourly_panel.csv.gz", index=False, compression="gzip")
    top.to_json(proc / "stations.json", orient="records", indent=2)

    gbfs_ids = set(stations["station_id"])
    stats = {
        "zip_csv_members": members,
        "trip_rows": int(agg.stats["rows"]),
        "rideable_type_counts": {k.split(":", 1)[1]: int(v) for k, v in agg.stats.items() if k.startswith("rideable:")},
        "started_at_min": str(agg.started_min),
        "started_at_max": str(agg.started_max),
        "departures_missing_station": int(agg.stats["departures_missing_station"]),
        "arrivals_missing_station": int(agg.stats["arrivals_missing_station"]),
        "arrivals_after_window": int(agg.stats["arrivals_outside_window"]),
        "stations_in_trips": int(len(totals)),
        "trip_stations_not_in_gbfs": int(len(set(totals.index) - gbfs_ids)),
        "gbfs_stations": int(len(stations)),
        "gbfs_stations_capacity_zero": int((stations["capacity"] <= 0).sum()),
        "top_n": int(len(top)),
        "top_n_share_of_station_events": float(top["total_trips"].sum() / totals.sum()),
        "panel_rows": int(len(panel)),
        "panel_hours": int(panel["hour"].nunique()),
        "panel_weather_missing": int(panel[["temp_c", "precip_mm", "wind_kmh"]].isna().any(axis=1).sum()),
        "weather_hours": int(len(weather)),
        "daily_departures_all_stations": dict(sorted(agg.daily.items())),
    }
    (proc / "pipeline_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "daily_departures_all_stations"}, indent=2))


if __name__ == "__main__":
    main()
