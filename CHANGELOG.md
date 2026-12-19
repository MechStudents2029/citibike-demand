# Changelog

## 0.1.0 — 2026-12-19 (Day 1)

### Added
- `citibike.data`: downloads for the monthly Citi Bike trip zips, the GBFS
  `station_information` feed and Open-Meteo hourly weather; chunked reading of
  every CSV part in a zip; per-station hourly aggregation of departures (by
  `started_at`), arrivals (by `ended_at`) and e-bike departures; top-150 station
  selection with GBFS capacity > 0; dense station × hour panel with zero-filled
  quiet hours; chronological train/test split.
- `citibike.baselines`: `SameHourYesterdayBaseline`, `SameHourLastWeekBaseline`
  and `StationHourOfWeekMeanBaseline` (fitted on the training split only), with
  station-mean and global-mean fallbacks.
- `citibike.metrics`: MAE, RMSE, WAPE, capacity-normalized imbalance ratio,
  drain/fill risk flags and precision/recall/F1 with base rates.
- `scripts/download_data.py` and `scripts/run_baselines.py`; measured outputs in
  `results/day1_baselines.json`, `results/pipeline_stats.json` and
  `results/top150_stations.json`.
- Offline pytest suite (synthetic fixtures, no network), including edge cases
  for the DST fall-back hour, zero-capacity stations, missing weather and
  all-zero stations.
- GitHub Actions CI running pytest on Python 3.11 and 3.12.
- `docs/data-notes.md`: measured EDA for Oct–Nov 2026.

### Data and results
- 8,818,083 trips from Oct 1 to Nov 30, 2026; panel of 150 stations × 1,464
  wall-clock hours (219,600 rows).
- Held-out test Nov 17–30 (includes Thanksgiving week). Departures MAE: same
  hour yesterday 4.547, station × hour-of-week mean 5.267, same hour last week
  6.017. Net-flow MAE: 3.596 for the hour-of-week mean vs 4.191 (yesterday) and
  4.548 (last week). At the 0.20 risk threshold the hour-of-week mean reaches
  F1 0.383 (drain) and 0.384 (fill).
