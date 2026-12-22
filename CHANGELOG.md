# Changelog

## 0.4.0 — 2026-12-22 (Day 4)

### Added
- Interactive map at <https://citibike-demand.vercel.app> (`demo/`, Vite and
  TypeScript): four map layers, hour scrubber with playback, Top-K dispatch
  simulator, station view with 90% conformal bands, model results, station search,
  keyboard control, and dark and light themes.
- `citibike.demo_export` and `scripts/export_demo_data.py`: refit the Day 3 hour-ahead
  models, check 20 metrics against the published results, and export 150 stations ×
  72 hours for two test windows.
- `scripts/build_demo_geo.py`: basemap and station neighborhoods from NYC Open Data
  and Census boundaries.
- `tests/test_demo_export.py`, plus Vitest checks that the browser's Top-K numbers
  match Python.
- CI job that tests and builds the demo.
- `docs/demo-notes.md`.

### Changed
- `.gitignore` now ignores only the top-level `data/`, so the demo bundles are tracked.

## 0.3.0 — 2026-12-21 (Day 3)

### Added
- `citibike.risk`:
  - `HGBRiskClassifier`: two `HistGradientBoostingClassifier` models predicting
    hourly `drain_risk` and `fill_risk` probabilities (0.20 imbalance threshold),
    with all-missing feature handling and single-class fallback.
  - Validation-only post-hoc probability calibrators (`PlattCalibrator`,
    `IsotonicCalibrator`) and validation probability-threshold tuning
    (`tune_probability_threshold`).
  - Probabilistic and operational ranking metrics: `average_precision` (PR-AUC),
    `roc_auc`, `brier_score`, `expected_calibration_error` (10-bin ECE with
    reliability bin stats), and `hourly_topk_metrics` (Precision@K, Recall@K,
    Hit Rate@K).
  - `SplitConformalInterval` and `evaluate_intervals`: finite-sample
    split-conformal prediction intervals supporting both global and
    capacity-scaled nonconformity scores with optional lower clipping.
- `scripts/run_risk_uncertainty.py`: strictly leak-free evaluation on inner
  train (Oct 1–Nov 9), calibration/validation (Nov 10–16), and held-out test
  (Nov 17–30), comparing Day 1 baseline, Day 2 regression-derived risk scores,
  and Day 3 raw/Platt/isotonic classifiers plus 80%/90% split-conformal
  intervals across week, weather, and commute slices; writes
  `results/day3_risk_uncertainty.json`.
- `citibike.summary.format_day3_summary` and `python -m citibike --day3`;
  Day 3 public API exported from `citibike/__init__.py`.
- `docs/risk-uncertainty-notes.md`: calibration math, finite-sample conformal
  guarantee, measured Day 3 findings and distribution-shift limitations.
- Offline unit tests in `tests/test_risk.py` and `tests/test_risk_edge_cases.py`
  (92 tests total).

### Results (held-out test, Nov 17–30, 2026)
- Direct risk classification lifts PR-AUC to **0.3997** (drain) and **0.4383**
  (fill) on HGB 1 h vs **0.3690 / 0.3939** for HGB 1 h regression-derived
  scores and **0.3140 / 0.3192** for the hour-of-week baseline.
- Platt calibration on HGB 1 h cuts 10-bin ECE from **0.01395 → 0.00411**
  (drain) and **0.01555 → 0.00552** (fill) and lowers Brier score (**0.02147 →
  0.01948** drain, **0.02447 → 0.02206** fill) while preserving exact ranking.
- Hourly Top-10 dispatch with `hgb_1h_clf_platt` reaches Precision@10 **0.1351**
  / Recall@10 **0.3861** / Hit@10 **0.7617** (drain) and Precision@10 **0.1649**
  / Recall@10 **0.3972** / Hit@10 **0.7763** (fill).
- Split-conformal 90% `net_flow` coverage (HGB 1 h global): **89.33%** overall
  (**87.94%** normal week, **90.37%** Thanksgiving week; width 16.08). On 24 h
  `departures`, Thanksgiving week shift drops 90% global coverage from
  **88.38%** (normal week) to **81.60%**, and marginal intervals under-cover
  weekday commute peaks (**75.27%** on 1 h `net_flow` at 90%).

## 0.2.0 — 2026-12-20 (Day 2)

### Added
- `citibike.features`: leak-free feature builder for two horizons. `horizon=24`
  (day-ahead) uses only lags of 24 h or more; `horizon=1` (hour-ahead) adds
  causal lags 1–3 h and rolling means over `[t-3..t-1]` and `[t-24..t-1]`.
  Calendar and holiday flags (Oct 12, Nov 11, Nov 26, Nov 27), weather
  features, station capacity/location, and train-only station and
  station × hour-of-week target encodings (`StationStatsEncoder`,
  `FeaturePipeline`) with fallbacks for unseen stations. Lags use wall-clock
  hour labels, consistent with the DST fall-back bucket.
- `citibike.models`: `RidgeDemandModel` (median imputation, standardisation,
  Ridge) and `HGBDemandModel` (HistGradientBoosting), each predicting
  departures and arrivals with outputs clipped at 0; HGB can fit `net_flow`
  directly (`direct_net_flow=True`). `tune_risk_thresholds` selects
  predicted-ratio cut-offs on validation data.
- `scripts/run_models.py`: evaluates ridge_24h, hgb_24h, hgb_24h_direct,
  hgb_1h and hgb_1h_direct on the Day 1 test split, tunes risk thresholds on
  the Nov 10–16 validation slice (fit on Oct 1 – Nov 9, then refit on the full
  train split), computes slice breakdowns and permutation feature importance,
  and writes `results/day2_models.json`. `--summary` prints a compact table.
- `citibike.summary` and `python -m citibike`: print the Day 2 comparison table
  from the saved results. The package now exports its public API from
  `citibike/__init__.py`.
- `docs/modeling-notes.md`: Day 2 analysis of horizons, direct vs derived net
  flow, threshold tuning, slices and feature importance.
- Tests for features (no future leakage, train-only encodings, horizon lag
  rules, holidays, weather, unseen stations), models, edge cases
  (constant-zero targets, single-station panels, missing weather, tuning with
  no positives, DST wall-clock lags) and the summary.
- `scikit-learn>=1.5` added to dependencies.

### Fixed
- HistGradientBoosting no longer fails on scikit-learn 1.9 (Python 3.11 CI)
  when a feature column is entirely missing in training; such columns are
  filled with 0.

### Results (held-out test Nov 17–30)
- Departures MAE: HGB 1 h 3.147, HGB 24 h 3.874, Ridge 24 h 4.135, vs best
  Day 1 baseline (same hour yesterday) 4.547.
- Net-flow MAE: HGB 1 h 3.227 (direct 3.247), HGB 24 h 3.444 (direct 3.445),
  Ridge 24 h 3.570, vs best Day 1 baseline (station × hour-of-week mean) 3.596.
- Risk F1 with validation-tuned thresholds: HGB 1 h direct drain 0.440 /
  fill 0.449, HGB 24 h direct 0.420 / 0.413, vs 0.383 / 0.384 for the best
  Day 1 baseline at the raw 0.20 cut.
- Gains are concentrated in Thanksgiving week (departures MAE 6.827 for the
  hour-of-week mean vs 4.220 for HGB 24 h and 3.097 for HGB 1 h) and rainy
  hours (13.229 vs 4.047 and 1.045).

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
