# citibike-demand

[![CI](https://github.com/MechStudents2029/citibike-demand/actions/workflows/ci.yml/badge.svg)](https://github.com/MechStudents2029/citibike-demand/actions/workflows/ci.yml)

**Predicting hourly Citi Bike station demand and empty/full dock risk from free, public data.**

### [Open the live map → citibike-demand.vercel.app](https://citibike-demand.vercel.app)

[![Map of 150 Citi Bike stations colored by calibrated drain risk at 8 am, with the top 10 dispatch picks ringed](docs/demo-map.png)](https://citibike-demand.vercel.app)

Citi Bike stations swing between "no bikes" and "no free docks" over the day.
Riders who find an empty station in the morning, or a full one at their
destination, are the people rebalancing is meant to protect. Getting the next
hours right matters to:

- **Rebalancing teams** — deciding which stations to send bikes to (or pull
  bikes from) before the morning and evening peaks.
- **Operations planners** — sizing stations and scheduling trucks and valet
  corrals around recurring commute patterns.
- **Riders** — a station that is empty or full at the wrong moment is a failed
  trip, even when the system-wide bike count looks fine.

This repo builds the forecasting stack step by step, with honest baselines
first. **Status: Day 4 — an interactive map of
hour-ahead forecasts for all 150 stations, on top of the Day 3 risk classifiers,
calibration, Top-K dispatch and split-conformal intervals. Real Oct–Nov 2026 data
throughout.**

## Data

| Source | What | Access | Licence / terms |
|---|---|---|---|
| [Citi Bike system data](https://citibikenyc.com/system-data) | monthly trip history zips at `https://s3.amazonaws.com/tripdata/YYYYMM-citibike-tripdata.zip`; Oct 2026 and Nov 2026 used here, 4 CSV parts each | public, no key | [Citi Bike Data License Agreement](https://citibikenyc.com/data-sharing-policy) |
| [Citi Bike GBFS](https://gbfs.citibikenyc.com/gbfs/en/station_information.json) | live `station_information`: `short_name` (matches `start_station_id` / `end_station_id`), name, lat, lon, capacity | public, no key | same as above |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | hourly temperature (°C), precipitation (mm), wind speed (km/h) for lat 40.71, lon −74.01 | public, no key | [CC BY 4.0](https://open-meteo.com/en/license) — weather data by Open-Meteo.com |

Raw downloads and the processed panel live in `data/` (gitignored). Small
summaries are committed in `results/`.

**Measured dataset facts (Oct 1 – Nov 30, 2026):**

- **8,818,083 trips** processed (5,088,365 in October, 3,729,718 in November);
  first start `2026-10-01 00:00:00`, last start `2026-11-30 23:59:55`.
- **73.56% e-bike** (6,486,662 trips) vs **26.44% classic** (2,331,421).
- 2,472 distinct stations appear in the trips; 21 of them are not in the live
  GBFS feed (stations retired or renamed since), and 24 GBFS stations report
  capacity 0.
- Panel: the **top 150 stations** by departures + arrivals that are in GBFS
  with capacity > 0, over **1,464 wall-clock hours** = **219,600 rows**. These
  stations account for 28.15% of all station events (departures + arrivals).
  Capacities range from 23 to 120 docks.
- Data-quality drops: 4,735 departures and 26,571 arrivals have no station id;
  272 trips end after Nov 30 and are not counted as arrivals.

### Pipeline

1. Stream every `.csv` part inside each monthly zip (skipping `__MACOSX`) with
   `pandas.read_csv(..., chunksize=250_000)`, reading only the five needed columns.
2. Bucket departures by `started_at` hour and arrivals by `ended_at` hour, per
   station; count e-bike departures separately.
3. Rank stations, keep the top 150 with GBFS capacity > 0, and build the dense
   grid of 150 stations × 1,464 hours, filling **0** for station-hours with no
   trips so models see true zeros rather than missing rows.
4. Join hourly weather on the wall-clock hour (no missing weather hours).

Panel columns: `station_id, hour, departures, arrivals, net_flow`
(`arrivals − departures`), `ebike_departures, temp_c, precip_mm, wind_kmh, capacity`.

### DST fall-back (Nov 1, 2026)

Trip timestamps are NYC local wall-clock times without a UTC offset. On
Sunday 2026-11-01 clocks went back from 02:00 EDT to 01:00 EST, so the wall
clock showed 01:00–01:59 twice, and the CSV cannot tell the two passes apart.
The pipeline therefore works in **wall-clock hour labels**: the
`2026-11-01 01:00:00` bucket merges both passes of that hour. Nov 1 has 24
buckets like any other day, and the 1,464-hour grid lines up one-to-one with
Open-Meteo's local-time output (also 1,464 labels). The merge is visible in the
data: the top-150 stations had 2,577 departures in the `2026-11-01 01:00`
bucket, vs 767 on Oct 25 and 677 on Nov 8 at the same wall-clock hour. Lag
baselines use wall-clock lags (24 / 168 labels), which is off by one real hour
across the transition for lags that span it.

## Framing and evaluation

**Split (chronological, no shuffling):**

| Split | Hours | Days | Rows |
|---|---|---|---|
| Train | 2026-10-01 00:00 → 2026-11-16 23:00 | 47 | 169,200 |
| Test (held out) | 2026-11-17 00:00 → 2026-11-30 23:00 | 14 (2 full weeks) | 50,400 |

The test window **includes Thanksgiving week**. Thanksgiving 2026 (Thu Nov 26)
was also a storm day: 28.3 mm of precipitation fell at the Open-Meteo grid
point that day. System-wide departures in Nov 23–29 were 600,225 vs 1,004,001
in Nov 16–22 (−40.22%), and Nov 26 alone had 14,775 trips vs 157,895 on the
Thursday before (−90.64%). Baselines that copy last week therefore carry a
normal week into a holiday week, which is part of what the test measures.

More detail: [`docs/data-notes.md`](docs/data-notes.md).

**Targets.** Continuous: `departures`, `arrivals` (MAE, RMSE, WAPE) and
`net_flow` (MAE, RMSE). WAPE = Σ|y − ŷ| / Σ|y|.

**Operational risk flags.** With `imbalance_ratio = net_flow / capacity`:

- `drain_risk`: ratio ≤ −0.20 (the station loses at least 20% of its dock
  capacity in net flow within one hour)
- `fill_risk`: ratio ≥ +0.20 (the station gains at least 20%)

A baseline flags risk when its *predicted* net flow divided by capacity
crosses the same threshold. Precision, recall, F1 and the base rate are
reported on the test set.

Why keep 0.20: on the test set it flags 1,301 drain hours (2.58% base rate)
and 1,517 fill hours (3.01%), enough positives to estimate precision and
recall, while staying rare enough to be worth acting on. A 0.10 threshold
flags about 9% of station-hours and 0.25 flags 1.5–1.8%. Base rates for all
four thresholds are stored in `results/day1_baselines.json`.

Caveat: trip data records flows, not dock occupancy. `net_flow` is the change
in bikes implied by trips in that hour; it is a proxy for empty/full risk,
not a measurement of docks.

## Baselines (Day 1)

All three are leak-free: each prediction for hour *t* uses only observations
from strictly earlier hours.

1. **Same hour yesterday** — `ŷ(s, t) = y(s, t − 24 h)` per station.
2. **Same hour last week** — `ŷ(s, t) = y(s, t − 168 h)` per station.
3. **Station × hour-of-week mean** — mean of `y` per
   `(station, day of week, hour of day)`, fitted on the training split only.

The lag baselines look up actual past values. For a forecast made for hour
*t*, the value at *t − 24 h* (or *t − 168 h*) is already observed, so this is
the standard "previous day / previous week" reference. Fallbacks (unseen
station or missing lag) use the station's training mean, then the global
training mean.

### Results (held-out test, Nov 17–30, 2026)

| Baseline | Dep. MAE | Dep. RMSE | Dep. WAPE | Arr. MAE | Arr. RMSE | Arr. WAPE | Net MAE | Net RMSE |
|---|---|---|---|---|---|---|---|---|
| Same hour yesterday | 4.547 | 7.012 | 0.526 | 4.572 | 7.123 | 0.528 | 4.191 | 6.375 |
| Same hour last week | 6.017 | 9.465 | 0.696 | 6.027 | 9.559 | 0.696 | 4.548 | 6.917 |
| Station × hour-of-week mean | 5.267 | 8.428 | 0.609 | 5.266 | 8.489 | 0.608 | **3.596** | **5.560** |

Risk flags at the 0.20 threshold:

| Baseline | Drain precision | Drain recall | Drain F1 | Fill precision | Fill recall | Fill F1 |
|---|---|---|---|---|---|---|
| Same hour yesterday | 0.293 | 0.300 | 0.296 | 0.292 | 0.298 | 0.295 |
| Same hour last week | 0.256 | 0.337 | 0.291 | 0.254 | 0.331 | 0.288 |
| Station × hour-of-week mean | 0.427 | 0.348 | **0.383** | 0.436 | 0.343 | **0.384** |
| Test base rate | | | 0.0258 | | | 0.0301 |

What the numbers say:

- **Same hour yesterday** is the best baseline for departures and arrivals
  (MAE 4.55 / 4.57). It follows the recent level, which helps in a test window
  where demand fell.
- **Station × hour-of-week mean** is the best for `net_flow` (MAE 3.596) and
  for both risk flags (F1 0.383 drain, 0.384 fill). Averaging several weeks
  smooths hour-to-hour noise, and net flow is a difference of two noisy counts.
- **Same hour last week** is the weakest on every continuous metric, largely
  because the week before Thanksgiving week was a normal-demand week.
- All three catch only about a third of true risk hours; there is clear room
  for models that use weather, holidays and recent station state.

## Models (Day 2)

Day 2 trains supervised models on top of the Day 1 panel. Two forecast
horizons are supported by `citibike.features`:

- **24 h (day-ahead planning):** only lags of 24 h or more (`dep_lag_24`,
  `dep_lag_48`, `dep_lag_168`, the matching arrival lags, `net_lag_24`,
  `net_lag_168`), 33 features.
- **1 h (hour-ahead rebalancing):** the same features plus causal short lags
  (`dep/arr/net_lag_1..3`) and rolling means over `[t-3..t-1]` and
  `[t-24..t-1]`, 48 features.

Both use calendar and holiday flags (Oct 12, Nov 11, Nov 26, Nov 27), weather,
station capacity and location, and **train-only** station and
station × hour-of-week target encodings fitted by `StationStatsEncoder`.
Weather at the target hour is treated as known (a stand-in for a weather
forecast at the 24 h horizon).

Models: `RidgeDemandModel` (median imputation, standardisation, Ridge) and
`HGBDemandModel` (HistGradientBoosting). Both fit departures and arrivals and
derive `net_flow = arrivals − departures`; HGB can also fit `net_flow`
directly (`direct_net_flow=True`). `tune_risk_thresholds` picks predicted-ratio
cut-offs on a validation slice inside train (fit Oct 1 – Nov 9, validate
Nov 10–16); the models are then refitted on the full train split and evaluated
on test.

### Results (held-out test, Nov 17–30, 2026)

| Model | Horizon | Dep. MAE | Dep. RMSE | Dep. WAPE | Arr. MAE | Net MAE | Net RMSE |
|---|---|---|---|---|---|---|---|
| Same hour yesterday (Day 1) | – | 4.547 | 7.012 | 0.526 | 4.572 | 4.191 | 6.375 |
| Same hour last week (Day 1) | – | 6.017 | 9.465 | 0.696 | 6.027 | 4.548 | 6.917 |
| Station × hour-of-week mean (Day 1) | – | 5.267 | 8.428 | 0.609 | 5.266 | 3.596 | 5.560 |
| Ridge | 24 h | 4.135 | 6.596 | 0.478 | 4.169 | 3.570 | 5.562 |
| HGB, derived net flow | 24 h | 3.874 | 5.777 | 0.448 | 3.914 | **3.444** | **5.162** |
| HGB, direct net flow | 24 h | 3.874 | 5.777 | 0.448 | 3.914 | 3.445 | 5.174 |
| HGB, derived net flow | 1 h | **3.147** | **4.729** | **0.364** | **3.174** | **3.227** | **4.843** |
| HGB, direct net flow | 1 h | 3.147 | 4.729 | 0.364 | 3.174 | 3.247 | 4.877 |

Risk flags (true label at 0.20). "Tuned" uses the cut-offs chosen on validation:

| Model | Drain F1 raw | Fill F1 raw | Tuned drain / fill cut-off | Drain F1 tuned | Fill F1 tuned |
|---|---|---|---|---|---|
| Station × hour-of-week mean (Day 1) | 0.383 | 0.384 | – | – | – |
| Ridge 24 h | 0.384 | 0.390 | 0.180 / 0.170 | 0.386 | 0.397 |
| HGB 24 h | 0.397 | 0.393 | 0.155 / 0.150 | 0.414 | 0.406 |
| HGB 24 h direct | 0.399 | 0.409 | 0.165 / 0.165 | 0.420 | 0.413 |
| HGB 1 h | 0.420 | 0.427 | 0.185 / 0.170 | 0.424 | 0.445 |
| HGB 1 h direct | 0.422 | 0.434 | 0.170 / 0.170 | **0.440** | **0.449** |

- HGB 1 h cuts departures MAE by 30.80% vs the best Day 1 departures baseline
  (same hour yesterday) and net-flow MAE by 10.27% vs the best Day 1 net-flow
  baseline (hour-of-week mean). HGB 24 h cuts them by 14.80% and 4.23%.
- Direct and derived net flow are essentially tied on MAE; the direct variants
  score slightly higher on tuned risk F1.
- All tuned cut-offs are below 0.20, which raises recall and test F1.

### Slice breakdown (test MAE, raw 0.20 risk F1)

| Slice | Rows | Model | Dep. MAE | Net MAE | Drain F1 | Fill F1 |
|---|---|---|---|---|---|---|
| Normal week Nov 17–22 | 21,600 | hour-of-week mean | 3.568 | 3.598 | 0.451 | 0.469 |
| | | HGB 24 h | 3.582 | 3.665 | 0.448 | 0.459 |
| | | HGB 1 h | 3.264 | 3.529 | 0.471 | 0.485 |
| Thanksgiving week Nov 23–29 | 25,200 | hour-of-week mean | 6.827 | 3.638 | 0.264 | 0.265 |
| | | HGB 24 h | 4.220 | 3.297 | 0.306 | 0.287 |
| | | HGB 1 h | 3.097 | 2.997 | 0.338 | 0.333 |
| Dry hours (`precip_mm == 0`) | 45,000 | hour-of-week mean | 4.600 | 3.593 | 0.398 | 0.407 |
| | | HGB 24 h | 3.870 | 3.547 | 0.405 | 0.401 |
| | | HGB 1 h | 3.311 | 3.381 | 0.428 | 0.432 |
| Rainy hours (`precip_mm >= 1.0`) | 2,550 | hour-of-week mean | 13.229 | 3.442 | 0.125 | 0.087 |
| | | HGB 24 h | 4.047 | 2.144 | 0.125 | 0.333 |
| | | HGB 1 h | 1.045 | 1.304 | 0.000 | 0.364 |
| Weekday commute peaks (Mon–Fri, 07–09 & 17–19) | 9,000 | hour-of-week mean | 10.330 | 6.386 | 0.472 | 0.471 |
| | | HGB 24 h | 6.504 | 5.712 | 0.495 | 0.491 |
| | | HGB 1 h | 5.159 | 5.175 | 0.526 | 0.535 |
| Off-peak | 41,400 | hour-of-week mean | 4.166 | 2.989 | 0.213 | 0.226 |
| | | HGB 24 h | 3.302 | 2.951 | 0.218 | 0.228 |
| | | HGB 1 h | 2.709 | 2.803 | 0.224 | 0.251 |

In the normal week HGB 24 h is about level with the hour-of-week mean; its
overall gain comes from Thanksgiving week and rainy hours, where demand
dropped and the baseline kept predicting normal levels. Nov 30 is reported
separately in `results/day2_models.json`.

### Feature importance (permutation, test set)

Top features by increase in test MAE when shuffled:

- **HGB 24 h, departures:** `station_how_dep_mean` (5.702), `precip_rolling_3h`
  (0.416), `dep_lag_168` (0.121), `wind_kmh` (0.111), `arr_lag_168` (0.109).
- **HGB 24 h, net flow:** `station_how_arr_mean` (7.038), `station_how_dep_mean`
  (6.822), `arr_lag_168` (0.100), `arr_lag_24` (0.078), `dep_lag_24` (0.073).
- **HGB 1 h, departures:** `station_how_dep_mean` (4.124), `dep_lag_1` (0.570),
  `arr_lag_1` (0.124), `precip_rolling_3h` (0.112), `arr_roll24_mean` (0.078).
- **HGB 1 h, net flow:** `station_how_arr_mean` (4.949), `station_how_dep_mean`
  (4.723), `arr_lag_1` (0.615), `dep_lag_1` (0.523), `dep_roll24_mean` (0.064).

The station × hour-of-week encodings dominate; rain matters at 24 h, and the
previous hour's counts matter at 1 h. Full top-10 lists and discussion:
[`docs/modeling-notes.md`](docs/modeling-notes.md).

## Probabilistic risk, calibration, Top-K dispatch & conformal intervals (Day 3)

Strictly leak-free three-way chronological split: **inner train** Oct 1–Nov 9
(144,000 rows, fitting encoders/regressors/classifiers), **calibration/validation**
Nov 10–16 (25,200 rows, fitting Platt/isotonic calibrators, F1 thresholds, and
conformal quantiles), and **held-out test** Nov 17–30 (50,400 rows). Full math
and slice analysis: [`docs/risk-uncertainty-notes.md`](docs/risk-uncertainty-notes.md)
and [`results/day3_risk_uncertainty.json`](results/day3_risk_uncertainty.json).

### Risk classification & calibration (held-out test, Nov 17–30)

| Model | Drain PR-AUC | Drain Brier | Drain ECE | Drain F1* | Fill PR-AUC | Fill Brier | Fill ECE | Fill F1* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_how_mean` | 0.3140 | — | — | 0.3798 | 0.3192 | — | — | 0.3851 |
| `hgb_24h_reg_direct` | 0.3238 | — | — | 0.3834 | 0.3432 | — | — | 0.3953 |
| `hgb_24h_clf_raw` | 0.3398 | 0.02349 | 0.01691 | 0.3846 | 0.3858 | 0.02642 | 0.01888 | 0.4085 |
| `hgb_24h_clf_platt` | 0.3398 | 0.02062 | 0.00472 | 0.3825 | 0.3858 | 0.02320 | 0.00646 | 0.4063 |
| `hgb_24h_clf_isotonic` | 0.3203 | 0.02076 | 0.00442 | 0.3844 | 0.3654 | 0.02332 | 0.00614 | 0.4060 |
| `hgb_1h_reg_direct` | 0.3690 | — | — | 0.4060 | 0.3939 | — | — | 0.4343 |
| `hgb_1h_clf_raw` | **0.3997** | 0.02147 | 0.01395 | 0.4163 | **0.4383** | 0.02447 | 0.01555 | **0.4370** |
| `hgb_1h_clf_platt` | **0.3997** | **0.01948** | 0.00411 | 0.4160 | **0.4383** | **0.02206** | 0.00552 | 0.4309 |
| `hgb_1h_clf_isotonic` | 0.3812 | 0.01960 | **0.00375** | **0.4185** | 0.4168 | 0.02212 | **0.00536** | 0.4366 |

(* threshold tuned on the Nov 10–16 validation week. Platt scaling cuts ECE by
~3×–3.6× and lowers Brier score while preserving exact ranking.)

### Hourly Top-K rebalancing dispatch (held-out test)

| Model | Drain P@10 | Drain R@10 | Drain Hit@10 | Drain R@20 | Fill P@10 | Fill R@10 | Fill Hit@10 | Fill R@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_how_mean` | 0.1333 | 0.3670 | 0.7430 | 0.4846 | 0.1494 | 0.3370 | 0.7215 | 0.4831 |
| `hgb_24h_clf_platt` | 0.1301 | 0.3625 | 0.7336 | 0.5179 | 0.1494 | 0.3528 | 0.7306 | 0.5227 |
| `hgb_1h_reg_direct` | 0.1327 | 0.3576 | 0.7150 | 0.4866 | 0.1580 | 0.3646 | 0.7397 | 0.5078 |
| `hgb_1h_clf_platt` | **0.1351** | **0.3861** | **0.7617** | **0.5529** | **0.1649** | **0.3972** | **0.7763** | **0.5744** |

### Split-conformal prediction intervals (held-out test)

| Model & target | Nominal | Scale | Overall cov | Mean width | Normal wk | Thanksgiving wk | Peak | Off-peak |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `hgb_24h_direct` `net_flow` | 80% | global | 0.7801 | 11.21 | 0.7600 | 0.7944 | 0.5759 | 0.8245 |
| `hgb_24h_direct` `net_flow` | 90% | global | 0.8883 | 16.59 | 0.8778 | 0.8955 | 0.7340 | 0.9219 |
| `hgb_1h_direct` `net_flow` | 80% | global | 0.7892 | 10.83 | 0.7656 | 0.8070 | 0.6041 | 0.8294 |
| `hgb_1h_direct` `net_flow` | 90% | global | 0.8933 | 16.08 | 0.8794 | 0.9037 | 0.7527 | 0.9238 |
| `hgb_24h_direct` `departures` | 90% | global | 0.8512 | 15.19 | 0.8838 | 0.8160 | 0.6568 | 0.8934 |
| `hgb_24h_direct` `departures` | 90% | capacity | 0.8601 | 16.89 | 0.8922 | 0.8267 | 0.6818 | 0.8989 |
| `hgb_1h_direct` `departures` | 90% | global | 0.8723 | 13.16 | 0.8800 | 0.8613 | 0.7142 | 0.9067 |
| `hgb_1h_direct` `departures` | 90% | capacity | 0.8757 | 14.51 | 0.8838 | 0.8649 | 0.7297 | 0.9075 |

## Interactive map (Day 4)

[citibike-demand.vercel.app](https://citibike-demand.vercel.app) replays two 72-hour
windows from the held-out test period: a regular week (Nov 17–19) and the
Thanksgiving storm (Nov 25–27). Every prediction sits next to what happened.

- **Four map layers:** calibrated risk, forecast, 90% interval width, and forecast error.
- **Dispatch:** choose K from 5 to 50 and see hits, false alarms and misses for the
  hour, plus average precision and recall over all 336 test hours.
- **Station view:** predicted and observed values by hour with the 90% conformal band.
- **Model results:** Day 1–3 comparison tables, reliability diagrams and coverage by slice.
- **Keyboard:** Space plays, ←/→ step an hour, 1–4 switch layers, / finds a station,
  Esc clears.

The export refits the Day 3 models and refuses to write if they do not reproduce the
published metrics. The basemap is built from NYC Open Data and Census boundaries, so
the site needs no map token.

```bash
cd demo && npm ci
npm run dev      # local server
npm test && npm run build
```

Architecture, data schema and caveats: [`docs/demo-notes.md`](docs/demo-notes.md).

## Exploratory findings (measured)

- **Rain:** 48 hours had precipitation ≥ 1.0 mm and 1,321 hours were dry.
  Top-150 departures averaged 638.5 per rainy hour vs 1,775.6 per dry hour
  (−64.04%). Comparing only matching weekday × hour-of-day slots that had both
  rainy and dry hours (39 slots) gives −73.40%. Much of this comes from two
  storm days (Oct 11 and Nov 26), so it mixes rain with the storm and holiday.
- **Thanksgiving week:** see the split section above.
- **Morning commute imbalance** (weekdays, hours starting 06:00–09:00,
  training period only), mean hourly net flow:

| Most draining stations | Mean net flow | Capacity | Most filling stations | Mean net flow | Capacity |
|---|---|---|---|---|---|
| W 43 St & 10 Ave | −21.16 | 117 | 9 Ave & W 33 St | +33.03 | 94 |
| E 10 St & Ave A | −16.70 | 107 | North Moore St & Greenwich St | +25.89 | 44 |
| E 2 St & Ave B | −15.52 | 85 | 1 Ave & E 68 St | +19.92 | 63 |
| W 44 St & 11 Ave | −14.39 | 79 | Broadway & W 48 St | +19.02 | 103 |
| 12 Ave & W 40 St | −13.59 | 76 | Broadway & W 25 St | +18.79 | 109 |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/download_data.py     # downloads ~550 MB of zips, builds data/processed/
python scripts/run_baselines.py     # writes results/day1_baselines.json
python scripts/run_models.py           # writes results/day2_models.json
python scripts/run_risk_uncertainty.py # writes results/day3_risk_uncertainty.json
python scripts/export_demo_data.py     # writes demo/public/data/ for the map
python -m citibike                     # prints Day 2 comparison table
python -m citibike --day3              # prints Day 3 risk, Top-K & conformal summary

pytest -q                           # offline: synthetic fixtures and the committed demo data
```

## Layout

```
citibike/data.py        downloads, GBFS + weather parsing, chunked aggregation, dense panel, split
citibike/baselines.py   three leak-free baselines
citibike/metrics.py     MAE, RMSE, WAPE, imbalance ratio, risk flags, precision/recall/F1
citibike/features.py    leak-free 24 h / 1 h feature builder, train-only station encodings
citibike/models.py      Ridge and HistGradientBoosting demand models, risk-threshold tuning
citibike/risk.py        HGB risk classifiers, Platt/isotonic calibrators, Top-K metrics, split-conformal intervals
citibike/demo_export.py refit, reproduction check and JSON export for the map
citibike/summary.py     text summaries of Day 2 and Day 3 results (python -m citibike [--day3])
scripts/                download_data.py, run_baselines.py, run_models.py, run_risk_uncertainty.py,
                        build_demo_geo.py, export_demo_data.py
demo/                   interactive map (Vite + TypeScript, no map token)
docs/                   data-notes.md (Day 1), modeling-notes.md (Day 2), risk-uncertainty-notes.md (Day 3), demo-notes.md (Day 4)
results/                day1_baselines.json, day2_models.json, day3_risk_uncertainty.json, pipeline_stats.json, top150_stations.json,
                        station_neighborhoods.json
tests/                  offline pytest suite
```

## License

MIT
