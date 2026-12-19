# Data notes: Citi Bike, Oct–Nov 2026

All numbers below come from `results/day1_baselines.json` and
`results/pipeline_stats.json`, produced by `scripts/download_data.py` and
`scripts/run_baselines.py` on the real downloaded files.

## Volume

| Month | Trips (rows in monthly zip) |
|---|---|
| October 2026 | 5,088,365 |
| November 2026 | 3,729,718 |
| **Total** | **8,818,083** |

Each monthly zip holds 4 CSV parts (`...-part1.csv` to `...-part4.csv`).
Ride types: 6,486,662 e-bike trips (73.56%) and 2,331,421 classic bike trips
(26.44%).

Mean daily system-wide departures by weekday over the two months:

| Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|
| 143,337.7 | 160,159.1 | 161,993.1 | 149,755.8 | 141,181.6 | 148,221.3 | 110,933.1 |

Midweek (Tue/Wed) is busiest and Sunday is clearly the quietest day. Saturday
is close to a weekday, which fits a large leisure share.

Busiest stations by departures + arrivals:

| Rank | Station | Total trips | Capacity |
|---|---|---|---|
| 1 | W 21 St & 6 Ave | 64,618 | 74 |
| 2 | Pier 61 at Chelsea Piers | 59,890 | 43 |
| 3 | E 17 St & Broadway | 54,193 | 78 |
| 4 | W 31 St & 7 Ave | 53,524 | 84 |
| 5 | Park Ave & E 42 St | 52,759 | 83 |

In the top-150 panel, 13.81% of station-hours have zero departures and 14.28%
have zero arrivals, so keeping explicit zero rows matters.

## Data quality

- 4,735 departures and 26,571 arrivals have no station id (typical for trips
  ending outside a dock); they are excluded from station counts.
- 272 trips end after 2026-11-30 23:59 and are not counted as arrivals.
- 21 station ids in the trips are missing from the live GBFS feed downloaded
  for this project; 24 GBFS stations report capacity 0. Neither group can enter
  the top-150 selection, which requires a GBFS match with capacity > 0.
- Every panel hour has weather; no weather values are missing.

## Rain

Definition: a rainy hour has precipitation ≥ 1.0 mm; a dry hour has 0 mm.
Counts are departures at the top-150 stations.

| | Hours | Mean departures per hour |
|---|---|---|
| Rainy (≥ 1.0 mm) | 48 | 638.48 |
| Dry (0 mm) | 1,321 | 1,775.61 |
| Light (0 < mm < 1.0) | 95 | — |

Raw difference: **−64.04%**. Matching on weekday and hour of day (39 slots that
contain both rainy and dry hours, weighted by rainy-hour count): **−73.4%**.

Caveat: 27 of the 48 rainy hours fall on two storm days, Oct 11 (61.1 mm over
the day) and Thanksgiving Day, Nov 26 (28.3 mm). The comparison therefore mixes
rain with storm conditions, weekends and a holiday, and should be read as an
association, not a causal rain effect.

## Thanksgiving week (inside the test window)

Daily system-wide trips, Nov 16–30:

| Date | Day | Trips |
|---|---|---|
| 2026-11-16 | Mon | 126,141 |
| 2026-11-17 | Tue | 143,508 |
| 2026-11-18 | Wed | 155,216 |
| 2026-11-19 | Thu | 157,895 |
| 2026-11-20 | Fri | 164,192 |
| 2026-11-21 | Sat | 149,652 |
| 2026-11-22 | Sun | 107,397 |
| 2026-11-23 | Mon | 138,663 |
| 2026-11-24 | Tue | 119,911 |
| 2026-11-25 | Wed | 97,262 |
| 2026-11-26 | Thu (Thanksgiving) | 14,775 |
| 2026-11-27 | Fri | 53,625 |
| 2026-11-28 | Sat | 80,956 |
| 2026-11-29 | Sun | 95,033 |
| 2026-11-30 | Mon | 103,195 |

Thanksgiving week (Nov 23–29) had 600,225 trips vs 1,004,001 the week before,
**−40.22%**. Thanksgiving Day had **−90.64%** vs the previous Thursday. Demand
was already falling on the Wednesday before, and it had not returned to the
prior week's level by Nov 30. This is why "same hour last week" is the weakest
baseline on the test set.

## Morning commute imbalance

Weekdays, hours starting 06:00–09:00, training period only (Oct 1 – Nov 16), so
these rankings do not use test outcomes. Mean hourly `net_flow`
(`arrivals − departures`):

| Draining | Mean net flow | Mean ratio | Filling | Mean net flow | Mean ratio |
|---|---|---|---|---|---|
| W 43 St & 10 Ave | −21.16 | −0.181 | 9 Ave & W 33 St | +33.03 | +0.351 |
| E 10 St & Ave A | −16.70 | −0.156 | North Moore St & Greenwich St | +25.89 | +0.588 |
| E 2 St & Ave B | −15.52 | −0.183 | 1 Ave & E 68 St | +19.92 | +0.316 |
| W 44 St & 11 Ave | −14.39 | −0.182 | Broadway & W 48 St | +19.02 | +0.185 |
| 12 Ave & W 40 St | −13.59 | −0.179 | Broadway & W 25 St | +18.79 | +0.172 |

Draining stations sit in residential areas (Hell's Kitchen west side, East
Village / Alphabet City), where riders pick up bikes in the morning. Filling
stations are near Midtown offices and transit hubs (Penn Station area at 9 Ave
& W 33 St, Grand Central area), where riders drop bikes off.

## DST fall-back (Nov 1, 2026)

Trip timestamps are local wall-clock strings with no UTC offset. When clocks
fell back at 02:00 EDT to 01:00 EST, the 01:00 hour happened twice, and both
passes carry the same timestamps. The pipeline buckets by wall-clock hour, so
`2026-11-01 01:00:00` holds both passes. Evidence: top-150 departures in that
bucket were 2,577, vs 767 on Oct 25 and 677 on Nov 8 at 01:00.

Consequences:

- Nov 1 has 24 hour labels, and the Oct 1 – Nov 30 grid has 1,464 labels, the
  same as Open-Meteo's local-time series.
- The merged bucket has roughly double the usual count, so models that treat
  every row as one real hour will see an outlier there.
- Wall-clock lags of 24 h / 168 h differ from real elapsed time by one hour
  when the lag crosses the transition.
