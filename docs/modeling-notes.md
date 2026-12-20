# Day 2 modeling notes

All numbers below are measured by `scripts/run_models.py` on the real
Oct–Nov 2026 panel and stored in [`results/day2_models.json`](../results/day2_models.json).
The split is the Day 1 split: train 2026-10-01 00:00 → 2026-11-16 23:00
(169,200 rows), held-out test 2026-11-17 00:00 → 2026-11-30 23:00 (50,400 rows).

## 1. Two forecast horizons

A forecast is only as useful as the information available when it is made, so
the feature builder ties the allowed lags to the horizon.

| Horizon | Use | Past observations allowed | Features |
|---|---|---|---|
| 24 h | day-ahead planning (truck routes, staffing for tomorrow) | lags ≥ 24 h: `dep/arr_lag_24`, `dep/arr_lag_48`, `dep/arr/net_lag_168`, `net_lag_24` | 33 |
| 1 h | hour-ahead rebalancing | everything above + `dep/arr/net_lag_1..3` and rolling means over `[t-3..t-1]` and `[t-24..t-1]` | 48 |

Both horizons share calendar features (hour, day of week, cyclic sin/cos
encodings, weekend flag, holiday flag for Oct 12, Nov 11, Nov 26 and Nov 27),
weather at the target hour (`temp_c`, `precip_mm`, `wind_kmh`, `is_rain`,
`heavy_rain`, `temp_diff_24h`, `precip_rolling_3h`), station metadata
(`capacity`, `lat`, `lon`) and train-only target encodings.

Lags are looked up by wall-clock hour label per station, the same convention as
the Day 1 lag baselines, so they stay aligned across the Nov 1 DST fall-back
bucket. Rolling means average strictly earlier hours; the target hour itself is
never used.

**Weather caveat.** Weather at the target hour is used as a known input. For a
1 h horizon that is close to reality; for a 24 h horizon it stands in for a
weather forecast, so the 24 h results are slightly optimistic compared with a
deployment that only has forecast weather.

**Target encodings are train-only.** `station_train_*_mean`,
`station_train_ebike_share` and `station_how_*_mean` (station × hour of week)
are fitted by `StationStatsEncoder` on the training rows only and then applied
to validation and test. A station never seen in training falls back to the
global training mean; an unseen (station, hour-of-week) pair falls back to the
station mean, then to the global hour-of-week mean. `tests/test_features.py`
checks that changing rows at or after a time *T* leaves every feature before
*T* unchanged, and that changing test targets does not change the encodings.

## 2. Models

- **Ridge 24 h**: median imputation → standardisation → Ridge, separate fits
  for departures and arrivals, predictions clipped at 0, `net_flow = arrivals − departures`.
- **HistGradientBoosting (HGB)**: same two-target setup, NaN-aware, 300
  iterations, learning rate 0.08, fixed seed.
- **Direct vs derived net flow**: the *derived* variant computes
  `net_flow = ârrivals − d̂epartures`. The *direct* variant fits a third booster
  on `net_flow` itself. Departures and arrivals predictions are identical
  between the two variants, so any difference is purely in how net flow is
  produced.

## 3. Held-out results (test Nov 17–30)

| Model | Horizon | Dep. MAE | Dep. RMSE | Dep. WAPE | Arr. MAE | Net MAE | Net RMSE |
|---|---|---|---|---|---|---|---|
| Same hour yesterday (Day 1) | – | 4.547 | 7.012 | 0.526 | 4.572 | 4.191 | 6.375 |
| Same hour last week (Day 1) | – | 6.017 | 9.465 | 0.696 | 6.027 | 4.548 | 6.917 |
| Station × hour-of-week mean (Day 1) | – | 5.267 | 8.428 | 0.609 | 5.266 | **3.596** | 5.560 |
| Ridge | 24 h | 4.135 | 6.596 | 0.478 | 4.169 | 3.570 | 5.562 |
| HGB, derived net | 24 h | 3.874 | 5.777 | 0.448 | 3.914 | 3.444 | 5.162 |
| HGB, direct net | 24 h | 3.874 | 5.777 | 0.448 | 3.914 | 3.445 | 5.174 |
| HGB, derived net | 1 h | **3.147** | **4.729** | **0.364** | **3.174** | **3.227** | **4.843** |
| HGB, direct net | 1 h | 3.147 | 4.729 | 0.364 | 3.174 | 3.247 | 4.877 |

Reading the table:

- Every Day 2 model beats the best Day 1 departures baseline (same hour
  yesterday, 4.547). Ridge lowers departures MAE by 9.05%, HGB 24 h by 14.80%,
  and HGB 1 h by 30.80%.
- Net flow is harder to beat: the hour-of-week mean (3.596) is a strong
  smoother. Ridge 24 h only edges it (3.570, −0.72%). HGB 24 h reaches 3.444
  (−4.23%) and HGB 1 h 3.227 (−10.27%).
- **1 h vs 24 h.** Knowing the last few hours helps a lot for departures
  (3.147 vs 3.874, about 0.73 trips per station-hour) and less for net flow
  (3.227 vs 3.444). Net flow is a difference of two counts, so much of its
  variance is noise that recent history cannot remove.
- **Direct vs derived net flow.** At 24 h the two are essentially tied
  (3.445 direct vs 3.444 derived). At 1 h the derived version is slightly
  better (3.227 vs 3.247). Fitting net flow directly does not help here: the
  derived difference keeps the information in the separate departure and
  arrival models, and direct fitting gives up nothing either. Risk F1
  (below) tells a slightly different story.

## 4. Risk flags and validation-tuned thresholds

Risk labels use the true imbalance ratio `net_flow / capacity`: drain if
≤ −0.20, fill if ≥ +0.20. A *raw* flag applies the same 0.20 cut to the
predicted ratio. Regression models shrink predictions toward the mean, so
predicted ratios cross ±0.20 less often than true ones and recall suffers.

To correct this without touching the test set, thresholds are tuned on a
chronological validation slice **inside train**: models and encodings are fitted
on Oct 1 – Nov 9 (144,000 rows) and the cut-offs are chosen on Nov 10–16
(25,200 rows) to maximise F1, scanning 0.005 to 0.40 in steps of 0.005. The
models are then refitted on the full Oct 1 – Nov 16 train, and the tuned
cut-offs are applied unchanged to test.

| Model | Drain thr | Fill thr | Drain F1 raw | Drain F1 tuned | Fill F1 raw | Fill F1 tuned |
|---|---|---|---|---|---|---|
| Station × hour-of-week mean (Day 1) | 0.20 | 0.20 | 0.383 | – | 0.384 | – |
| Ridge 24 h | 0.180 | 0.170 | 0.384 | 0.386 | 0.390 | 0.397 |
| HGB 24 h | 0.155 | 0.150 | 0.397 | 0.414 | 0.393 | 0.406 |
| HGB 24 h direct | 0.165 | 0.165 | 0.399 | 0.420 | 0.409 | 0.413 |
| HGB 1 h | 0.185 | 0.170 | 0.420 | 0.424 | 0.427 | 0.445 |
| HGB 1 h direct | 0.170 | 0.170 | 0.422 | 0.440 | 0.434 | 0.449 |

Precision / recall on test, raw → tuned:

| Model | Drain precision | Drain recall | Fill precision | Fill recall |
|---|---|---|---|---|
| HGB 24 h | 0.508 → 0.394 | 0.326 → 0.437 | 0.497 → 0.385 | 0.325 → 0.431 |
| HGB 24 h direct | 0.499 → 0.415 | 0.333 → 0.424 | 0.506 → 0.417 | 0.343 → 0.410 |
| HGB 1 h | 0.548 → 0.502 | 0.340 → 0.367 | 0.542 → 0.474 | 0.353 → 0.420 |
| HGB 1 h direct | 0.534 → 0.461 | 0.348 → 0.422 | 0.544 → 0.476 | 0.361 → 0.426 |

What this says:

- Every tuned threshold is below 0.20 (0.150–0.185), as expected for shrunk
  predictions. Tuning trades precision for recall and raises test F1 for every
  model, by between 0.002 (Ridge drain) and 0.021 (HGB 24 h drain).
- The direct net-flow variants have slightly higher risk F1 than the derived
  ones even though their net-flow MAE is equal or worse. MAE and F1 reward
  different things: F1 depends on getting the tails right, and a model fitted
  on net flow directly can put slightly more mass near the ±0.20 boundary.
- Best tuned test F1: HGB 1 h direct, drain 0.440 and fill 0.449, compared with
  0.383 / 0.384 for the best Day 1 baseline.

## 5. Slice breakdowns

Best Day 1 baseline (station × hour-of-week mean, chosen by net-flow MAE) vs
the best 24 h model (`hgb_24h`) and best 1 h model (`hgb_1h`). Risk F1 in
slices uses the raw 0.20 threshold.

### Normal week vs Thanksgiving week

| Slice | Rows | Mean dep. | Model | Dep. MAE | Net MAE | Drain F1 | Fill F1 |
|---|---|---|---|---|---|---|---|
| Normal week Nov 17–22 | 21,600 | 11.504 | hour-of-week mean | 3.568 | 3.598 | 0.451 | 0.469 |
| | | | HGB 24 h | 3.582 | 3.665 | 0.448 | 0.459 |
| | | | HGB 1 h | 3.264 | 3.529 | 0.471 | 0.485 |
| Thanksgiving week Nov 23–29 | 25,200 | 6.303 | hour-of-week mean | 6.827 | 3.638 | 0.264 | 0.265 |
| | | | HGB 24 h | 4.220 | 3.297 | 0.306 | 0.287 |
| | | | HGB 1 h | 3.097 | 2.997 | 0.338 | 0.333 |
| Nov 30 (Monday after) | 3,600 | 7.963 | hour-of-week mean | 4.534 | 3.296 | 0.500 | 0.392 |
| | | | HGB 24 h | 3.205 | 3.150 | 0.397 | 0.353 |
| | | | HGB 1 h | 2.785 | 3.019 | 0.339 | 0.369 |

In the normal week the 24 h model is **not** better than the hour-of-week
mean: departures MAE 3.582 vs 3.568, net MAE 3.665 vs 3.598. The overall gain
of HGB 24 h comes from Thanksgiving week, where demand roughly halved (mean
departures 6.303 vs 11.504) and the hour-of-week mean kept predicting October
levels (departures MAE 6.827). HGB 24 h cuts that to 4.220 and HGB 1 h to
3.097, because the 1 h model sees the lower recent level in its short lags.
The 1 h model is the only one that beats the baseline on net MAE in the normal
week (3.529 vs 3.598).

### Dry vs rainy hours

| Slice | Rows | Mean dep. | Model | Dep. MAE | Net MAE |
|---|---|---|---|---|---|
| Dry (`precip_mm == 0`) | 45,000 | 9.396 | hour-of-week mean | 4.600 | 3.593 |
| | | | HGB 24 h | 3.870 | 3.547 |
| | | | HGB 1 h | 3.311 | 3.381 |
| Rainy (`precip_mm >= 1.0`) | 2,550 | 0.784 | hour-of-week mean | 13.229 | 3.442 |
| | | | HGB 24 h | 4.047 | 2.144 |
| | | | HGB 1 h | 1.045 | 1.304 |
| Light (0 < `precip_mm` < 1.0) | 2,850 | 3.910 | hour-of-week mean | 8.667 | 3.783 |
| | | | HGB 24 h | 3.791 | 2.973 |
| | | | HGB 1 h | 2.437 | 2.511 |

Rain is where the weather features pay off most. In rainy test hours mean
departures fall to 0.784, and the baseline, which ignores weather, has a
departures MAE of 13.229. HGB 24 h brings it to 4.047 and HGB 1 h to 1.045.
Risk F1 in rainy hours is based on very few positives, so it is noisy (for
example HGB 1 h drain F1 is 0.000 there).

### Weekday commute peaks vs off-peak

Commute peak = Monday–Friday, hours starting 07–09 or 17–19.

| Slice | Rows | Mean dep. | Model | Dep. MAE | Net MAE | Drain F1 | Fill F1 |
|---|---|---|---|---|---|---|---|
| Weekday commute peak | 9,000 | 15.373 | hour-of-week mean | 10.330 | 6.386 | 0.472 | 0.471 |
| | | | HGB 24 h | 6.504 | 5.712 | 0.495 | 0.491 |
| | | | HGB 1 h | 5.159 | 5.175 | 0.526 | 0.535 |
| Off-peak | 41,400 | 7.189 | hour-of-week mean | 4.166 | 2.989 | 0.213 | 0.226 |
| | | | HGB 24 h | 3.302 | 2.951 | 0.218 | 0.228 |
| | | | HGB 1 h | 2.709 | 2.803 | 0.224 | 0.251 |

Peaks are where rebalancing decisions matter most and where errors are
largest. Both HGB models clearly beat the baseline there (departures MAE
6.504 and 5.159 vs 10.330), partly because the peaks in the test window fall
inside Thanksgiving week. Risk F1 is also highest in peaks (up to 0.526 drain,
0.535 fill for HGB 1 h), while off-peak risk events are rare and F1 stays
around 0.22–0.25 for all models.

## 6. Permutation feature importance

Increase in test MAE when a single feature is shuffled (3 repeats,
`random_state=42`). Larger means more important.

| Rank | HGB 24 h, departures | Δ MAE | HGB 24 h, net flow | Δ MAE |
|---|---|---|---|---|
| 1 | station_how_dep_mean | 5.702 | station_how_arr_mean | 7.038 |
| 2 | precip_rolling_3h | 0.416 | station_how_dep_mean | 6.822 |
| 3 | dep_lag_168 | 0.121 | arr_lag_168 | 0.100 |
| 4 | wind_kmh | 0.111 | arr_lag_24 | 0.078 |
| 5 | arr_lag_168 | 0.109 | dep_lag_24 | 0.073 |
| 6 | temp_c | 0.101 | net_lag_168 | 0.067 |
| 7 | dow | 0.065 | precip_rolling_3h | 0.056 |
| 8 | hour | 0.049 | dep_lag_168 | 0.055 |
| 9 | dep_lag_24 | 0.044 | temp_c | 0.015 |
| 10 | is_holiday | 0.038 | is_holiday | 0.013 |

| Rank | HGB 1 h, departures | Δ MAE | HGB 1 h, net flow | Δ MAE |
|---|---|---|---|---|
| 1 | station_how_dep_mean | 4.124 | station_how_arr_mean | 4.949 |
| 2 | dep_lag_1 | 0.570 | station_how_dep_mean | 4.723 |
| 3 | arr_lag_1 | 0.124 | arr_lag_1 | 0.615 |
| 4 | precip_rolling_3h | 0.112 | dep_lag_1 | 0.523 |
| 5 | arr_roll24_mean | 0.078 | dep_roll24_mean | 0.064 |
| 6 | wind_kmh | 0.065 | net_roll24_mean | 0.058 |
| 7 | station_train_dep_mean | 0.059 | net_lag_168 | 0.054 |
| 8 | hour_sin | 0.053 | arr_lag_168 | 0.050 |
| 9 | dep_lag_168 | 0.053 | precip_rolling_3h | 0.045 |
| 10 | station_how_net_mean | 0.050 | arr_roll24_mean | 0.038 |

- The station × hour-of-week encodings dominate every list. They carry the
  typical weekly profile of each station, which is the backbone of the
  forecast. The very large Δ MAE also reflects correlation: shuffling one
  encoding breaks the combination with the other encodings and calendar
  features, so importances of correlated features should be read as a group.
- For the 24 h departures model, `precip_rolling_3h` is the second most
  important feature (0.416), consistent with the rainy-slice results.
  `is_holiday` appears in the top 10 for both 24 h targets.
- For the 1 h models the previous hour matters most after the encodings:
  `dep_lag_1` (0.570) for departures, and `arr_lag_1` (0.615) plus
  `dep_lag_1` (0.523) for net flow. This is the information the 24 h horizon
  is not allowed to use, and it explains most of the 1 h advantage.

## 7. Takeaways and next steps

- Gradient boosting beats Ridge and all Day 1 baselines on every headline
  metric, and the gain is concentrated in regime changes (Thanksgiving week,
  rain) and commute peaks.
- Threshold tuning on a validation slice inside train gives a small but
  consistent F1 gain on test without any test leakage.
- Direct net-flow modelling is not better on MAE, but is slightly better on
  tuned risk F1 at both horizons.
- Next: probabilistic forecasts or quantile models for risk, weather
  *forecasts* instead of observed weather for the 24 h horizon, and features
  that describe the Thanksgiving holiday more explicitly.
