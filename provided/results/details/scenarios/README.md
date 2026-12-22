# 2022 demand and lead-time scenarios (input for a two-stage stochastic MIP)

Made by `python -m forecasting.scenarios` (real data) and
`DEMAND_DATASET=synthetic python -m forecasting.scenarios` (synthetic data, written to
`synthetic/`). 50 scenarios per site and product, every day of 2022,
seed 2022. The method is described in detail at the top of `forecasting/scenarios.py`.

## What a scenario is (and is not)

The 2021 demand history is the same in every scenario, and so is the **point forecast**:
the `combination` model (SES + Holt-Winters + TSB + 12-week weekday mean) tuned on 2021
and projected at the end of 31 Dec 2021 over the whole of 2022. That is the forecast the
"MIP whole year" plan uses. **A scenario is not another forecast.** It is one possible
2022 demand path around that single forecast, built from how far actual demand strayed
from the same model's forecasts during 2021. The stochastic MIP will choose one order
plan that does well across all 50 paths, instead of one that is only right if demand
equals the forecast.

## How a path is built

* **Regular series** (2021 H2 average demand interval < 1.32):
  `demand = (forecast + c) x error - c`, then x a level factor.
  * *error*: actual/forecast ratios from a rolling 2021 backtest (origins from late
    February, horizons 1 to 28 days). Each path is filled with 7- or 14-day runs taken
    from one backtest origin (keeps day-to-day correlation), from origins whose target
    weekday matches (weekdays stay aligned), in the same horizon bucket (1-7, 8-14,
    15-28 days) and the same calendar quarter (season bucket). Ratios are rescaled to
    mean 1 so the paths are centred on the forecast. `c` = 2% of mean daily demand keeps
    ratios finite and lets a zero day stay zero.
  * *level*: in the backtest, 28-day totals strayed from the forecast by more than the
    daily errors explain, and that error persisted from one month to the next. A slow,
    mean-one level factor (log AR(1), plus a random walk if the error grew with the
    horizon) adds the missing month-to-month spread with the measured persistence.
* **Intermittent / lumpy series** (2021 H2 ADI >= 1.32): each day has demand with the
  TSB probability at the end of 2021; sizes are drawn from 2021's non-zero demands (the
  last 120 days when there are at least 15), rescaled to the TSB size, times the same
  level factor. In the synthetic set: `intermittent`, `lumpy`, `slow_moving`.
* **Lead time**: every scenario and order day has its own lead time, drawn from the
  lead-time distribution in `lead_times.csv` (gamma, mean 7, std 2, whole days, at
  least 1).

## Files

* `<dataset>/data/scenarios_training.csv`: one row per Site, Product, scenario, date, with `demand`
  (units, whole numbers), `lead_time_days` (lead time of an order placed that day in
  that scenario) and `point_forecast` (the fixed forecast, repeated for reference).
* `fan_charts/<Site>_<Product>.png`: weekly totals, P5-P95 and P25-P75 bands, three
  sample paths, the fixed forecast (dashed) and 2022 actuals (gray).
* `TABLES.md`, `scenario_summary.csv`: calibration and the fitted parameters per series.

## Calibration (2022 actual 7-day totals vs the scenario quantiles)

Target: about 90% of actual weeks at or under the scenario P90, 10% under the P10.

* **Real data, W1-W5**: 89%, 95%, 91%, 93%, 93% of weeks under the P90. The upper
  tail, which drives stockouts, is well calibrated. The lower tail is not: 18-43% of
  weeks fell under the P10 instead of 10%, because 2022 ran about 20-25% below the
  late-2021 level the forecast starts from, a drop the 2021 errors never showed.
  Plans built on these scenarios will lean towards too much stock, not too little.
* **Synthetic data**: well calibrated where a flat-level forecast suits the pattern
  (`smooth` 96%, `intermittent` 90%, `lumpy` 90%, `slow_moving` 96%, `seasonal_weekly`
  96%, `seasonal_yearly` 98% under P90; `erratic` and `promo_spikes` 85%). It fails
  where the forecast has no trend or break: `trend_up` 21%, `level_shift` 15%,
  `seasonal_weekly_yearly` 54% under P90, and actuals sit under the P10 most weeks for
  `trend_down`, `level_drop`, `end_of_life` and `random_walk`. The scenarios widen
  around a fixed forecast; they cannot invent a trend the forecast does not have.

## Shortcuts and choices to know about

1. **Lead times are not empirical.** There is no lead-time history, only the
   placeholder mean 7 / std 2 in `lead_times.csv`, so lead times are drawn from that
   gamma (the same draw the safety-stock and simulation code use). Swap in real
   receipts when available.
2. **The backtest uses parameters tuned on all of 2021** (in-sample), because there is
   only one year; the errors are therefore a little optimistic.
3. **Seasonal-shape uncertainty is off by default** (`SEASONAL_SHAPE = False`). The
   point forecast has no yearly season to shift, so the option imposes 2021's yearly
   swing (shifted by up to 14 days and scaled 0.8-1.2 per scenario). With one year of
   data that swing cannot be told apart from noise: on the real data it doubled W1's
   2022 (its scenario P10-P90 for the year became 1.18-1.48 million against 0.6 million
   forecast) and put every W1 and W5 week under the P90 (100%). On the synthetic data it helped only the
   series that truly have a yearly cycle. Turn it on with `--seasonal-shape` once there
   are two or more years of history.
4. Longer horizons (29 days to a year) reuse the 15-28-day error runs; how the error
   grows beyond that comes from the level factor, measured on 28-day windows up to
   about six months ahead.
5. Calibration uses 2022 actuals, so treat it as a check, not as evidence for tuning.
