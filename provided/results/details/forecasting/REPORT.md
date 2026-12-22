# Per-site demand forecasting: train on 2021, validate on 2022

Item `P1` at plants W1–W5. Every model is tuned on 2021 only, then run through
2022 (1 Jan to 8 Nov) day by day with its parameters frozen. Each day it forecasts
the next 7 days using the actuals up to the day before. Re-run with
`python -m forecasting.run_validation`. All numbers below come from the generated
[`TABLES.md`](TABLES.md) and CSVs in this folder.

## Headline

* **Day-level demand is mostly noise.** The best one-day-ahead WAPE is 78–88% per
  site. Autocorrelation is ≤0.18 at every lag. Little beyond the level and a weekday
  shape (Fridays and Saturdays run roughly 40–80% below Mon–Thu) is predictable.
* **Lead-time totals are much more predictable.** For 7-day demand the best
  models reach 37–47% WAPE. That is the quantity that matters for replenishment.
* **Heavily smoothed level models win.** The tuned smoothing constants are tiny
  (alpha ≈ 0.01–0.09; moving-average windows of 56–91 days), so the best forecast is
  essentially a slowly moving average level, with a weekday profile for daily use.
* **Recommended default: `combination`.** This is an equal-weight average of SES,
  Holt-Winters (additive weekly), TSB and a 12-week same-weekday moving average. Its
  7-day RMSE is within 1.6% of the best model at every site. The per-site "winners"
  (TSB, moving average) beat it by margins well inside the noise. Picking them on 2022
  would also overfit the validation year.

| site | 7-day RMSE, `combination` | vs seasonal naive | vs 2021 mean | 7-day WAPE | 7-day bias |
|---|---:|---:|---:|---:|---:|
| W1 | 6,821 | −22% | −2% | 44% | +5.6% |
| W2 | 5,260 | −22% | −12% | 38% | +3.9% |
| W3 | 4,532 | −23% | −19% | 39% | +4.5% |
| W4 | 5,253 | −22% | −3% | 47% | +2.5% |
| W5 | 3,104 | −30% | −3% | 38% | +5.2% |

All smoothing methods cut 7-day RMSE by 22–30% against seasonal naive and by about
50% against naive. Against the flat 2021 mean, the gain depends on how far 2022
drifted from 2021: 12–19% at W2/W3, only 2–3% at W1/W4/W5.

## Methods compared

| group | model | notes |
|---|---|---|
| baseline | `naive` | tomorrow = today |
| baseline | `seasonal_naive` | same weekday last week |
| baseline | `train_mean` | flat 2021 average, never updated |
| smoothing | `moving_average` | window tuned on 2021 (7–91 days) |
| smoothing | `seasonal_moving_average` | mean of the same weekday over the last k weeks |
| smoothing | `ses` | simple exponential smoothing |
| smoothing | `ses_weekday_profile` | SES × fixed 2021 weekday profile |
| smoothing | `holt_winters` | ETS(A,N,A), weekly additive seasonality |
| intermittent | `croston_sba` | Croston with Syntetos–Boylan correction |
| intermittent | `tsb` | Teunter–Syntetos–Babai |
| ML | `gradient_boosting` | direct 1–7 day model on level-normalised lags, rolling stats and weekday |
| ensemble | `combination` | mean of SES, Holt-Winters, TSB, seasonal MA (members fixed beforehand) |

Parameters are picked by one-step squared error on 2021, so forecasts target the mean.
Tuned values are in [`model_params.csv`](model_params.csv).

## Findings that matter for safety stock

1. **2022 demand fell 16–28% below 2021** at every site. All adaptive models still
   over-forecast by about 1–6% (they lag the decline), and the static 2021 mean
   over-forecasts by 18–40%. Re-tune or re-level at least quarterly.
2. **Errors are right-skewed.** Shortfalls (demand above forecast) have a long tail.
   The empirical 95th-percentile 7-day shortfall exceeds the normal approximation
   (1.645 × error σ) by **55% at W1**, 35% at W2, 33% at W4, 11% at W3, and matches
   at W5. A σ-based safety stock under-protects W1/W2/W4. Use the empirical quantiles in
   [`lead_time_shortfall_quantiles.csv`](lead_time_shortfall_quantiles.csv), or a
   skewed distribution such as gamma or negative binomial.

   | site | 7-day error σ | p95 shortfall | p99 shortfall |
   |---|---:|---:|---:|
   | W1 | 6,808 | 17,329 | 25,312 |
   | W2 | 5,254 | 11,704 | 17,770 |
   | W3 | 4,521 | 8,245 | 14,246 |
   | W4 | 5,257 | 11,473 | 16,763 |
   | W5 | 3,090 | 5,127 | 6,094 |

   (`combination` model; 2022 rolling origins; units of P1 over 7 days.)
3. **Gradient boosting does not pay off yet.** With one year of training history it
   is 3–29% worse than the smoothers on 7-day RMSE (biased +22% at W5). With more history,
   a model pooled across sites is the natural next ML attempt.
4. **Plants are only weakly correlated** (daily correlation 0.06–0.30). Pooling
   inventory or transshipment between plants would buy real risk reduction.

![weekly actual vs forecast](weekly_actual_vs_forecast.png)

![7-day shortfall distribution](lead_time_error_distribution.png)

## Safety stock

`python -m forecasting.safety_stock` turns the `combination` model's 2022 errors and
the lead times in [`provided/data/lead_times.csv`](../../../data/lead_times.csv) into a safety stock
and reorder point per site. Results are in [`SAFETY_STOCK.md`](SAFETY_STOCK.md) and
[`safety_stock.csv`](safety_stock.csv) (90/95/98/99% cycle service levels).
**The lead times are placeholders (7 ± 2 days) until real values are supplied.**

* **Normal formula:** `SS = z·sqrt(L·σ_e² + f²·σ_L²)`, where σ_e is the one-day-ahead error σ
  and f is the current daily forecast.
* **Empirical (recommended):** Monte Carlo over lead time ~ Gamma(mean, std), rounded
  to days, and over 2022 forecast origins. The shortfall is actual demand over the
  drawn lead time minus the forecast over the mean lead time. SS is its p-quantile.
* **Reorder point** = forecast over the mean lead time (as of 2022-11-08) + empirical SS.

At 95% with the placeholder lead times, the normal formula's safety stock would have
stocked out in 6–9% of 2022 cycles instead of 5%. The empirical SS is 4–55% larger
(largest at W1, which has the heaviest demand spikes).

## Caveats

* Days with no row are treated as zero demand. The panel ends 2022-11-08, the last
  date present for all plants (W2's single 2022-11-09 row is dropped so the
  extract's ragged edge is not read as zeros).
* "Best model per site" in [`best_model_per_site.csv`](best_model_per_site.csv) is
  chosen on the validation year itself, so its scores are optimistic. The
  `combination` numbers are the honest out-of-sample estimate.
* The empirical safety stock rests on one year (about 310 origins) of errors, so the
  98–99% quantiles are driven by a handful of spikes. Treat them as rough.
* The 7-day horizon stands in for lead time in the accuracy tables. Use `forecasts_2022_h1.csv` or re-run
  with another horizon if the real lead time differs.

## Files

| file | content |
|---|---|
| `demand_forecast_full_horizon.csv` | Site, Product, Date, Demand, Forecast for 2021-01-01 to 2022-11-08. Forecast = Demand in 2021 (training); one-day-ahead `combination` forecast from 2022 on |
| `TABLES.md` | generated metric tables for all models and sites |
| `metrics_daily_h1.csv` | one-day-ahead MAE, RMSE, WAPE, bias, MASE per site × model |
| `metrics_7day_lead_time.csv` | same for 7-day totals, plus error σ |
| `lead_time_shortfall_quantiles.csv` | p05…p99 of 7-day (actual − forecast) per site × model |
| `best_model_per_site.csv` | per-site winner vs best baseline |
| `forecasts_2022_h1.csv` | every one-day-ahead 2022 forecast with actuals |
| `forecasts_2022_7day_totals.csv` | every 7-day total forecast with actuals and error |
| `model_params.csv` | tuned parameters |
| `SAFETY_STOCK.md`, `safety_stock.csv` | safety stock and reorder point per site and service level |
