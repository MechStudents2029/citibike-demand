# Day 4: interactive map demo

Live: <https://citibike-demand.vercel.app>

The demo is a static site. It reads three JSON files, needs no server, map token
or tile service, and shows predictions beside what actually happened.

## Where the numbers come from

`scripts/export_demo_data.py` refits the Day 3 hour-ahead models with the Day 3
protocol: fit on Oct 1 – Nov 9, calibrate on Nov 10–16, predict Nov 17–30. Before
writing anything it compares 20 refit metrics (coverage, width, PR-AUC, Brier,
Precision@K, Recall@K) with `results/day3_risk_uncertainty.json` and stops if one
drifts by more than 0.002
(0.2% for values above 1). All 20 matched to four decimals for the committed bundle.

The site ships two 72-hour windows from the test period:

| Window | Hours | Why |
|---|---|---|
| Regular week | Nov 17–19 (Tue–Thu) | Normal commute pattern, no rain |
| Thanksgiving storm | Nov 25–27 (Wed–Fri) | Holiday plus 28.3 mm of rain on Nov 26, where the forecast has to adapt |

Averages over the test set always cover all 336 hours, not just the window shown.

## Bundle schema

`demo/public/data/nyc_forecast.json` (636 kB, about 215 kB compressed):

| Key | Contents |
|---|---|
| `model` | horizon, 0.20 risk threshold, conformal quantile `q` and calibration size per target |
| `stations[150]` | id, name, lat, lon, capacity, volume rank, borough, neighborhood |
| `summary` | Day 1–3 metrics, reliability bins and coverage slices, copied from `results/` |
| `topk_test` | Precision@K, Recall@K and hit rate for K = 1..50 over the whole test set |
| `window` | `hours`, `weather`, `topk` for the window, and `series` |

Each entry in `series` is a stations × hours array in the order of `stations`:

- `net`, `dep`: observed net flow and departures
- `net_pred`, `net_lo`, `net_hi` and `dep_pred`, `dep_lo`, `dep_hi`: prediction and 90% interval
- `p_drain`, `p_fill`: Platt-calibrated risk

`nyc_forecast_thanksgiving.json` holds the second `window` and loads on demand.
Hours are New York wall-clock labels and are never shifted to the viewer's zone.

## Map

- **Projection.** Web Mercator, computed in `demo/src/geo.ts`. Stations sit at their
  GBFS coordinates.
- **Basemap.** `scripts/build_demo_geo.py` downloads borough boundaries, parks and
  street centerlines from NYC Open Data and neighbouring counties from the Census
  Bureau. It simplifies them, snaps them to a 1e-5° grid (about 1 m) and
  delta-encodes them into `nyc_geo.json` (244 kB). Neighborhood names come from the
  2020 NTA polygons.
- **Rendering.** Two canvases. The basemap redraws only when the view changes; the
  station layer redraws as hours change.
- **Colour.** Inferno for risk, cividis for departures, viridis for interval width,
  and berlin (dark theme) or RdBu (light theme) for signed values. Domains are
  fixed per window, so a colour means the same thing at every hour. Marker size
  follows the same value, and hits, false alarms and misses differ by shape.

## Conformal bands

The interval is `prediction ± q × capacity`, with `q` set on Nov 10–16. A net-flow band
therefore has one width per station all day. The departures band is cut at zero,
so it narrows when demand is low.

Measured coverage at the 90% level is 89.1% for net flow and 87.6% for departures.
In weekday commute peaks it drops to 75.8% and 73.0%: errors grow at rush hour and
the band does not. The station panel marks every observed point that falls outside.

## Top-K dispatch

For each hour the browser ranks stations by calibrated risk and takes the top K
(5 to 50). A hit is a station whose observed net flow reached 20% of its docks in
that direction.

- Precision@K = hits / K
- Recall@K = hits / stations with the event, shown as "n/a" when there were none

Both Python and TypeScript break ties by station order. Tests on each side check
that the browser's numbers match `citibike.risk.hourly_topk_metrics`.

One busy hour can look far better than the average. At K = 10 and 8 am on Nov 17
all ten picks drained, while the drain average over the test set is 13.5% precision
and 38.6% recall, because many hours have few or no events to find.

## Keyboard

| Key | Action |
|---|---|
| Space | Play or pause |
| ← / → | Previous or next hour |
| 1–4 | Risk, forecast, interval width, forecast error |
| / | Find a station |
| Esc | Clear the selection |

## Build

```bash
cd demo
npm ci
npm run dev      # local server
npm test         # projection, scales, top-K parity with Python
npm run build    # type-check and build to dist/
```

To rebuild the data, run `python scripts/export_demo_data.py` (needs `data/processed/`).
The basemap only needs rebuilding if the sources change: `pip install shapely`, then
`python scripts/build_demo_geo.py`.
