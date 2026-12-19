#!/usr/bin/env python
"""Evaluate the Day 1 baselines on the held-out test weeks and compute EDA facts.

Usage:
    python scripts/run_baselines.py

Reads  data/processed/hourly_panel.csv.gz, stations.json, pipeline_stats.json
Writes results/day1_baselines.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from citibike import baselines as B  # noqa: E402
from citibike import metrics as M  # noqa: E402
from citibike.data import chronological_split, load_panel  # noqa: E402

THRESHOLDS = (0.10, 0.15, 0.20, 0.25)
RAIN_MM = 1.0
MORNING = (6, 7, 8, 9)  # hours starting 06:00 .. 09:00


def r(x, nd=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def evaluate(test: pd.DataFrame, pred: pd.DataFrame) -> dict:
    out = {}
    for t in ("departures", "arrivals"):
        out[t] = {"mae": r(M.mae(test[t], pred[t])), "rmse": r(M.rmse(test[t], pred[t])), "wape": r(M.wape(test[t], pred[t]))}
    out["net_flow"] = {"mae": r(M.mae(test["net_flow"], pred["net_flow"])), "rmse": r(M.rmse(test["net_flow"], pred["net_flow"]))}
    true_ratio = M.imbalance_ratio(test["net_flow"], test["capacity"])
    pred_ratio = M.imbalance_ratio(pred["net_flow"], test["capacity"])
    out["imbalance_ratio"] = {"mae": r(M.mae(true_ratio, pred_ratio), 5), "rmse": r(M.rmse(true_ratio, pred_ratio), 5)}
    risk = {}
    for thr in THRESHOLDS:
        risk[f"{thr:.2f}"] = {
            "drain_risk": {k: (r(v) if isinstance(v, float) else v) for k, v in M.classification_scores(M.drain_risk(true_ratio, thr), M.drain_risk(pred_ratio, thr)).items()},
            "fill_risk": {k: (r(v) if isinstance(v, float) else v) for k, v in M.classification_scores(M.fill_risk(true_ratio, thr), M.fill_risk(pred_ratio, thr)).items()},
        }
    out["risk"] = risk
    return out


def eda(panel: pd.DataFrame, stations: pd.DataFrame, stats: dict, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    names = stations.set_index("station_id")["name"]
    rows = stats["trip_rows"]
    rc = stats["rideable_type_counts"]
    hourly = panel.drop_duplicates("hour").set_index("hour")[["temp_c", "precip_mm", "wind_kmh"]]
    sys_dep = panel.groupby("hour")["departures"].sum()  # departures at the top-150 stations

    rainy = hourly["precip_mm"] >= RAIN_MM
    rain = {
        "definition": f"rainy hour: precip_mm >= {RAIN_MM}; dry hour: precip_mm == 0; scope: departures at the top-{panel.station_id.nunique()} stations",
        "rainy_hours": int(rainy.sum()),
        "dry_hours": int((hourly["precip_mm"] == 0).sum()),
        "light_hours_between": int(((hourly["precip_mm"] > 0) & ~rainy).sum()),
        "mean_departures_per_hour_rainy": r(sys_dep[rainy].mean(), 2),
        "mean_departures_per_hour_dry": r(sys_dep[hourly["precip_mm"] == 0].mean(), 2),
    }
    rain["rainy_vs_dry_pct"] = r(100 * (rain["mean_departures_per_hour_rainy"] / rain["mean_departures_per_hour_dry"] - 1), 2)

    # controlled comparison: same day-of-week and hour-of-day, rainy vs dry
    df = pd.DataFrame({"dep": sys_dep, "precip": hourly["precip_mm"]})
    df["dow"] = df.index.day_of_week
    df["hod"] = df.index.hour
    df["cls"] = np.where(df["precip"] >= RAIN_MM, "rainy", np.where(df["precip"] == 0, "dry", "light"))
    piv = df[df.cls != "light"].pivot_table(index=["dow", "hod"], columns="cls", values="dep", aggfunc="mean")
    both = piv.dropna()
    w = df[df.cls == "rainy"].groupby(["dow", "hod"]).size().reindex(both.index)
    rain["matched_slots_with_both"] = int(len(both))
    rain["matched_rainy_vs_dry_pct"] = r(100 * (np.average(both["rainy"], weights=w) / np.average(both["dry"], weights=w) - 1), 2)

    # daily system-wide departures (all stations)
    daily = pd.Series(stats["daily_departures_all_stations"], dtype=float)
    daily.index = pd.to_datetime(daily.index)
    wk = daily.groupby(daily.index.day_of_week).mean()
    weeks = {
        "mean_daily_departures_by_weekday": {d: r(v, 1) for d, v in zip(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], wk.reindex(range(7)))},
    }
    tg_days = pd.date_range("2026-11-23", "2026-11-29")
    prev_days = pd.date_range("2026-11-16", "2026-11-22")
    tg = {
        "thanksgiving_week": "2026-11-23 to 2026-11-29 (Thanksgiving Day: Thu 2026-11-26)",
        "thanksgiving_week_total": int(daily.loc[tg_days].sum()),
        "prior_week_total": int(daily.loc[prev_days].sum()),
        "thanksgiving_day": int(daily.loc["2026-11-26"]),
    }
    tg["thanksgiving_week_vs_prior_week_pct"] = r(100 * (tg["thanksgiving_week_total"] / tg["prior_week_total"] - 1), 2)
    # same weekdays: Thanksgiving Thu vs the Thursday before
    tg["thanksgiving_day_vs_prior_thursday_pct"] = r(100 * (daily.loc["2026-11-26"] / daily.loc["2026-11-19"] - 1), 2)
    tg["daily"] = {d.strftime("%Y-%m-%d"): int(v) for d, v in daily.loc["2026-11-16":"2026-11-30"].items()}
    monthly = {"october_total": int(daily.loc["2026-10"].sum()), "november_total": int(daily.loc["2026-11"].sum())}

    # morning commute imbalance on weekdays, training period only (describes stations, not test outcomes)
    tr = train.copy()
    tr["dow"] = tr["hour"].dt.day_of_week
    tr["hod"] = tr["hour"].dt.hour
    morn = tr[(tr["dow"] < 5) & tr["hod"].isin(MORNING)]
    per = morn.groupby("station_id").agg(mean_net_flow=("net_flow", "mean"), capacity=("capacity", "first"))
    per["mean_imbalance_ratio"] = per["mean_net_flow"] / per["capacity"]
    per["name"] = per.index.map(names)

    def top(df, asc):
        d = df.sort_values("mean_net_flow", ascending=asc).head(5)
        return [
            {"station_id": i, "name": row["name"], "capacity": int(row["capacity"]),
             "mean_morning_net_flow": r(row["mean_net_flow"], 2), "mean_morning_imbalance_ratio": r(row["mean_imbalance_ratio"], 4)}
            for i, row in d.iterrows()
        ]

    dst = panel[panel["hour"] == pd.Timestamp("2026-11-01 01:00")]
    dst_prev = panel[panel["hour"] == pd.Timestamp("2026-10-25 01:00")]
    dst_next = panel[panel["hour"] == pd.Timestamp("2026-11-08 01:00")]

    return {
        "trips_processed": rows,
        "rideable_type_counts": rc,
        "ebike_share_pct": r(100 * rc.get("electric_bike", 0) / rows, 2),
        "classic_share_pct": r(100 * rc.get("classic_bike", 0) / rows, 2),
        "monthly_departures_all_stations": monthly,
        "weekday_pattern": weeks,
        "rain": rain,
        "thanksgiving": tg,
        "morning_commute_window": "weekdays, hours starting 06:00-09:00, training period 2026-10-01..2026-11-16",
        "top5_morning_drain_stations": top(per, True),
        "top5_morning_fill_stations": top(per, False),
        "dst_fallback": {
            "note": "2026-11-01 01:00 wall-clock bucket merges both passes of the repeated hour",
            "top150_departures_2026_11_01_01": int(dst["departures"].sum()),
            "top150_departures_2026_10_25_01": int(dst_prev["departures"].sum()),
            "top150_departures_2026_11_08_01": int(dst_next["departures"].sum()),
        },
        "temp_c_range": [r(hourly["temp_c"].min(), 1), r(hourly["temp_c"].max(), 1)],
    }


def main() -> None:
    proc = ROOT / "data" / "processed"
    panel = load_panel(proc / "hourly_panel.csv.gz")
    stations = pd.read_json(proc / "stations.json", dtype={"station_id": str})
    stats = json.loads((proc / "pipeline_stats.json").read_text())
    train, test = chronological_split(panel)

    results = {
        "dataset": {
            "months": list(stats["zip_csv_members"].keys()),
            "trip_rows": stats["trip_rows"],
            "started_at_min": stats["started_at_min"],
            "started_at_max": stats["started_at_max"],
            "stations": int(panel["station_id"].nunique()),
            "hours": int(panel["hour"].nunique()),
            "panel_rows": int(len(panel)),
            "panel_departures_top_stations": int(panel["departures"].sum()),
            "panel_arrivals_top_stations": int(panel["arrivals"].sum()),
            "top_stations_share_of_station_events": r(stats["top_n_share_of_station_events"]),
            "data_quality": {k: stats[k] for k in (
                "departures_missing_station", "arrivals_missing_station", "arrivals_after_window",
                "stations_in_trips", "trip_stations_not_in_gbfs", "gbfs_stations", "gbfs_stations_capacity_zero",
                "panel_weather_missing")},
            "capacity_range_top_stations": [int(stations["capacity"].min()), int(stations["capacity"].max())],
        },
        "split": {
            "train": {"start": str(train["hour"].min()), "end": str(train["hour"].max()),
                      "days": int(train["hour"].dt.normalize().nunique()), "rows": int(len(train))},
            "test": {"start": str(test["hour"].min()), "end": str(test["hour"].max()),
                     "days": int(test["hour"].dt.normalize().nunique()), "rows": int(len(test))},
        },
        "risk_threshold": M.RISK_THRESHOLD,
        "baselines": {},
    }

    # base rates of risk flags on train and test
    base = {}
    for split_name, part in (("train", train), ("test", test)):
        ratio = M.imbalance_ratio(part["net_flow"], part["capacity"])
        base[split_name] = {
            f"{thr:.2f}": {"drain_risk": r(np.mean(M.drain_risk(ratio, thr)), 5), "fill_risk": r(np.mean(M.fill_risk(ratio, thr)), 5),
                           "drain_positives": int(M.drain_risk(ratio, thr).sum()), "fill_positives": int(M.fill_risk(ratio, thr).sum())}
            for thr in THRESHOLDS
        }
    results["risk_base_rates"] = base

    for model in B.all_baselines():
        if isinstance(model, B._LagBaseline):
            model.fit(train, history=panel)
        else:
            model.fit(train)
        pred = model.predict(test)
        results["baselines"][model.name] = evaluate(test, pred)

    results["eda"] = eda(panel, stations, stats, train, test)
    out = ROOT / "results" / "day1_baselines.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: results[k] for k in ("split", "risk_base_rates", "baselines")}, indent=1))
    print(json.dumps(results["eda"], indent=1))


if __name__ == "__main__":
    main()
