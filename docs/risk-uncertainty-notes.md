# Day 3 risk & uncertainty notes

All numbers below are measured by `scripts/run_risk_uncertainty.py` on the real
Oct–Nov 2026 panel (`data/processed/hourly_panel.csv.gz`) and stored in
[`results/day3_risk_uncertainty.json`](../results/day3_risk_uncertainty.json).

## 1. Strictly leak-free three-way chronological protocol

Days 1 and 2 evaluated point forecasts on Nov 17–30. Day 3 adds probability
calibration, decision-threshold tuning, and split-conformal prediction
intervals—all of which require a held-out calibration split that the base
models never saw during training:

| Split | Dates | Rows | Role |
|---|---|---:|---|
| Inner train | 2026-10-01 00:00 → 2026-11-09 23:00 | 144,000 | Fit feature encoders, regressors, and risk classifiers |
| Calibration / validation | 2026-11-10 00:00 → 2026-11-16 23:00 | 25,200 | Fit Platt/isotonic calibrators, tune F1 thresholds, compute split-conformal quantiles |
| Held-out test | 2026-11-17 00:00 → 2026-11-30 23:00 | 50,400 | Evaluate every metric once, untouched |

On the held-out test set, `drain_risk` (imbalance ratio ≤ −0.20) occurs in
**1,301 / 50,400** station-hours (base rate **2.581%**), and `fill_risk`
(imbalance ratio ≥ +0.20) occurs in **1,517 / 50,400** station-hours (base rate
**3.010%**).

## 2. Direct probabilistic risk classifiers vs regression-derived scores

Day 2 predicted hourly net flow and flagged risk via the point-estimate ratio
`pred_net_flow / capacity`. Because point-regression predictions regress toward
the conditional mean, they understate tail variance and conflate quiet stations
with high-variance commute hubs.

`HGBRiskClassifier` fits two separate `HistGradientBoostingClassifier` models
directly on the binary indicators `drain_risk` and `fill_risk`.

### Drain risk (test Nov 17–30)

| Model | PR-AUC | ROC-AUC | Brier | ECE (10-bin) | Tuned F1 | Val thr |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_how_mean` | 0.3140 | 0.8367 | — | — | 0.3798 | 0.170 |
| `hgb_24h_reg_direct` | 0.3238 | 0.8245 | — | — | 0.3834 | 0.165 |
| `hgb_24h_clf_raw` | 0.3398 | 0.9013 | 0.02349 | 0.01691 | 0.3846 | 0.410 |
| `hgb_24h_clf_platt` | 0.3398 | 0.9013 | 0.02062 | 0.00472 | 0.3825 | 0.260 |
| `hgb_24h_clf_isotonic` | 0.3203 | 0.8998 | 0.02076 | 0.00442 | 0.3844 | 0.240 |
| `hgb_1h_reg_direct` | 0.3690 | 0.8360 | — | — | 0.4060 | 0.170 |
| `hgb_1h_clf_raw` | 0.3997 | 0.9145 | 0.02147 | 0.01395 | 0.4163 | 0.390 |
| `hgb_1h_clf_platt` | 0.3997 | 0.9145 | 0.01948 | 0.00411 | 0.4160 | 0.260 |
| `hgb_1h_clf_isotonic` | 0.3812 | 0.9125 | 0.01960 | 0.00375 | 0.4185 | 0.280 |

### Fill risk (test Nov 17–30)

| Model | PR-AUC | ROC-AUC | Brier | ECE (10-bin) | Tuned F1 | Val thr |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_how_mean` | 0.3192 | 0.8381 | — | — | 0.3851 | 0.165 |
| `hgb_24h_reg_direct` | 0.3432 | 0.8248 | — | — | 0.3953 | 0.165 |
| `hgb_24h_clf_raw` | 0.3858 | 0.9091 | 0.02642 | 0.01888 | 0.4085 | 0.430 |
| `hgb_24h_clf_platt` | 0.3858 | 0.9091 | 0.02320 | 0.00646 | 0.4063 | 0.260 |
| `hgb_24h_clf_isotonic` | 0.3654 | 0.9086 | 0.02332 | 0.00614 | 0.4060 | 0.250 |
| `hgb_1h_reg_direct` | 0.3939 | 0.8452 | — | — | 0.4343 | 0.170 |
| `hgb_1h_clf_raw` | 0.4383 | 0.9235 | 0.02447 | 0.01555 | 0.4370 | 0.350 |
| `hgb_1h_clf_platt` | 0.4383 | 0.9235 | 0.02206 | 0.00552 | 0.4309 | 0.240 |
| `hgb_1h_clf_isotonic` | 0.4168 | 0.9226 | 0.02212 | 0.00536 | 0.4366 | 0.280 |

Direct risk classification lifts PR-AUC by **+0.0307** (drain) and **+0.0444**
(fill) over the 1 h direct regressor, and ROC-AUC jumps from ~0.84 to **0.91–0.92**.

## 3. Probability calibration math & findings

### Platt scaling and isotonic regression

- **Platt scaling** (`PlattCalibrator`) maps raw probability $p \in (0, 1)$
  through its clipped log-odds $z = \log\frac{\tilde p}{1 - \tilde p}$
  ($\tilde p = \operatorname{clip}(p, \varepsilon, 1-\varepsilon)$) and fits
  a 1D logistic regression on validation:
  $$\hat p_{\text{Platt}} = \sigma(a z + b).$$
  Because $a > 0$ is strictly monotonic, Platt scaling preserves exact station
  ranking (PR-AUC, ROC-AUC, and top-$K$ dispatch are unchanged) while correcting
  overconfidence and base-rate shift.
- **Isotonic calibration** (`IsotonicCalibrator`) fits a non-decreasing
  piecewise-constant function $\hat p_{\text{iso}} = g(p)$ via PAV
  (`IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")`).
- **Expected Calibration Error (ECE)** partitions $[0, 1]$ into $M = 10$ uniform
  bins $B_1, \dots, B_M$ and measures the weighted reliability gap:
  $$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \bar y_{B_m} - \bar p_{B_m} \right|.$$

### Measured effect

Raw boosted classifiers are noticeably miscalibrated on late-November test data
(ECE 0.01395–0.01888) due to both boosting sharpness and declining seasonal
ridership relative to October. Fitting Platt scaling on the Nov 10–16
validation week cuts ECE by **~3× to 3.6×** (e.g., HGB 1 h drain ECE
**0.01395 → 0.00411**, Brier **0.02147 → 0.01948**; fill ECE
**0.01555 → 0.00552**, Brier **0.02447 → 0.02206**) with zero loss in PR-AUC or
top-$K$ ranking. Isotonic regression achieves slightly lower ECE (0.00375 drain,
0.00536 fill), but its piecewise-constant steps introduce score ties that lower
PR-AUC by ~0.018–0.021. **Platt scaling is the preferred calibrator here.**

## 4. Operational hourly Top-K rebalancing dispatch

In practice, rebalancing trucks have a fixed hourly budget of $K$ stations to
visit. `hourly_topk_metrics` ranks all 150 stations within each hour by
predicted risk score and computes:

- **Precision@K**: mean fraction of top-$K$ stations that experience a true risk event (over all 336 test hours).
- **Recall@K**: mean fraction of that hour's true risk events caught in the top-$K$ (over active hours with ≥ 1 true event: 214/336 hours for drain, 219/336 for fill).
- **Hit Rate@K**: fraction of active hours where the top-$K$ catches at least one true risk event.

| Model | Drain P@5 | Drain P@10 | Drain R@10 | Drain Hit@10 | Fill P@5 | Fill P@10 | Fill R@10 | Fill Hit@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_how_mean` | 0.1768 | 0.1333 | 0.3670 | 0.7430 | 0.1839 | 0.1494 | 0.3370 | 0.7215 |
| `hgb_24h_reg_direct` | 0.1631 | 0.1265 | 0.3436 | 0.7150 | 0.1780 | 0.1455 | 0.3332 | 0.6986 |
| `hgb_24h_clf_platt` | 0.1655 | 0.1301 | 0.3625 | 0.7336 | 0.1786 | 0.1494 | 0.3528 | 0.7306 |
| `hgb_1h_reg_direct` | 0.1702 | 0.1327 | 0.3576 | 0.7150 | 0.1899 | 0.1580 | 0.3646 | 0.7397 |
| `hgb_1h_clf_platt` | **0.1732** | **0.1351** | **0.3861** | **0.7617** | **0.1958** | **0.1649** | **0.3972** | **0.7763** |

At $K = 20$ stations per hour (13.3% of the 150-station panel), `hgb_1h_clf_platt`
captures **55.29%** of all hourly drain events and **57.44%** of all hourly fill
events (vs 48.46% and 48.31% for the hour-of-week baseline).

## 5. Split-conformal prediction intervals

### Finite-sample guarantee and nonconformity scores

Given $n$ calibration points $\{(X_i, Y_i)\}_{i=1}^n$ held out from training,
`SplitConformalInterval` computes nonconformity scores:

- **Global**: $s_i = |Y_i - \hat Y_i|$ → constant half-width $q$.
- **Capacity-scaled**: $s_i = |Y_i - \hat Y_i| / C_i$ → half-width $q \cdot C_{\text{test}}$, scaling uncertainty with dock capacity $C$.

Let $k = \min(\lceil (n + 1)(1 - \alpha) \rceil, n)$ and let $q = s_{(k)}$ be
the $k$-th order statistic of the calibration scores. Under exchangeability of
calibration and test points, the interval $[\hat Y - h, \hat Y + h]$ satisfies
the finite-sample marginal guarantee:
$$\mathbb{P}(Y_{\text{test}} \in [\hat Y_{\text{test}} - h, \hat Y_{\text{test}} + h]) \ge 1 - \alpha.$$
For `departures`, the lower bound is clipped at 0 (counts are non-negative),
which reduces interval width without affecting coverage.

### Measured coverage and honest distribution-shift limitations

| Model & target | Nominal | Scale | Overall cov | Mean width | Normal wk | Thanksgiving wk | Dry | Rainy | Peak | Off-peak |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hgb_24h_direct` `net_flow` | 80% | global | 0.7801 | 11.21 | 0.7600 | 0.7944 | 0.7714 | 0.8969 | 0.5759 | 0.8245 |
| `hgb_24h_direct` `net_flow` | 80% | capacity | 0.7805 | 12.09 | 0.7592 | 0.7949 | 0.7709 | 0.9071 | 0.5831 | 0.8234 |
| `hgb_24h_direct` `net_flow` | 90% | global | 0.8883 | 16.59 | 0.8778 | 0.8955 | 0.8840 | 0.9443 | 0.7340 | 0.9219 |
| `hgb_24h_direct` `net_flow` | 90% | capacity | 0.8862 | 18.07 | 0.8751 | 0.8937 | 0.8810 | 0.9541 | 0.7418 | 0.9177 |
| `hgb_1h_direct` `net_flow` | 80% | global | 0.7892 | 10.83 | 0.7656 | 0.8070 | 0.7773 | 0.9471 | 0.6041 | 0.8294 |
| `hgb_1h_direct` `net_flow` | 90% | global | 0.8933 | 16.08 | 0.8794 | 0.9037 | 0.8871 | 0.9741 | 0.7527 | 0.9238 |
| `hgb_24h_direct` `departures` | 80% | global | 0.7353 | 10.83 | 0.7817 | 0.6883 | 0.7522 | 0.5012 | 0.4918 | 0.7883 |
| `hgb_24h_direct` `departures` | 90% | global | 0.8512 | 15.19 | 0.8838 | 0.8160 | 0.8591 | 0.7412 | 0.6568 | 0.8934 |
| `hgb_24h_direct` `departures` | 90% | capacity | 0.8601 | 16.89 | 0.8922 | 0.8267 | 0.8677 | 0.7486 | 0.6818 | 0.8989 |
| `hgb_1h_direct` `departures` | 80% | global | 0.7559 | 9.15 | 0.7627 | 0.7462 | 0.7463 | 0.8808 | 0.5370 | 0.8035 |
| `hgb_1h_direct` `departures` | 90% | global | 0.8723 | 13.16 | 0.8800 | 0.8613 | 0.8659 | 0.9431 | 0.7142 | 0.9067 |
| `hgb_1h_direct` `departures` | 90% | capacity | 0.8757 | 14.51 | 0.8838 | 0.8649 | 0.8708 | 0.9380 | 0.7297 | 0.9075 |

Three real-world limitations stand out clearly in the slice breakdown:

1. **Exchangeability fails across Thanksgiving week (especially 24 h departures).**
   On `hgb_24h_direct departures`, 90% global coverage holds near nominal during
   the normal week (**88.38%**), then drops to **81.60%** during Thanksgiving
   week (and 80% coverage drops from 78.17% to **68.83%**). The 1 h model is
   much more resilient (**88.00% → 86.13%**) because recent 1–3 h lags adapt to
   holiday volume shifts.
2. **Marginal conformal intervals under-cover during weekday commute peaks.**
   Because demand variance is far larger at 07:00–09:00 and 17:00–19:00 than at
   03:00, a single marginal quantile over-covers off-peak hours (90% intervals
   hit **92.4%** on 1 h `net_flow`) while under-covering commute peaks
   (**75.3%**). Fixing this requires group-conditional (Mondrian) conformal
   calibration by hour-of-day or Conformalized Quantile Regression (CQR).
3. **Rainy hours affect `net_flow` and 24 h `departures` in opposite ways.**
   Rain suppresses total volume, so `net_flow` variance shrinks and intervals
   over-cover (**94.4%–97.5%** at 90%). Conversely, 24 h `departures` suffers
   from systematic over-prediction during storms, pushing 80% coverage down to
   **50.12%** (whereas 1 h `departures` adapts and reaches **88.08%**).
