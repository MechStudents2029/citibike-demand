# citibike-demand

[![CI](https://github.com/MechStudents2029/citibike-demand/actions/workflows/ci.yml/badge.svg)](https://github.com/MechStudents2029/citibike-demand/actions/workflows/ci.yml)

**Predicting hourly Citi Bike station demand and empty/full dock risk from free, public data.**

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
first. **Status: Day 1 — data pipeline, hourly station panel, and three
leak-free baselines on real Oct–Nov 2026 data.**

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

More detail: [\`docs/data-notes.md\`](docs/data-notes.md).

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

pytest -q                           # offline, synthetic fixtures only
```

## Layout

```
citibike/data.py        downloads, GBFS + weather parsing, chunked aggregation, dense panel, split
citibike/baselines.py   three leak-free baselines
citibike/metrics.py     MAE, RMSE, WAPE, imbalance ratio, risk flags, precision/recall/F1
scripts/                download_data.py, run_baselines.py
results/                day1_baselines.json, pipeline_stats.json, top150_stations.json
tests/                  offline pytest suite
```

## License

MIT
