# Data

## `demand.csv`

Daily demand for a single item (`P1`) across five distribution centers / plants (`W1`–`W5`), 2021–2022.

| Column | Description |
| --- | --- |
| `Plant` | Distribution center / plant ID (`W1`–`W5`) |
| `Material_Number` | Item ID (only `P1`) |
| `Billing_Date` | Billing date, `M/D/YYYY` |
| `Sum of Demand` | Units demanded on that date |

3,164 rows (about 620–650 per DC). Not every calendar day appears, presumably days with no billed demand. The file is UTF-8 with a BOM; with pandas, read it with `encoding="utf-8-sig"`.

## `lead_times.csv`

Replenishment lead time per plant/item, in days: `lead_time_mean_days` and
`lead_time_std_days`. **The current values (7 ± 2 days everywhere) are placeholders**
(`is_placeholder=true`). Replace them with real figures and set the flag to `false`,
then re-run `python -m forecasting.safety_stock`.

## `synthetic/`

Synthetic demand in the same format, product `P1` with one site per demand pattern
(16 sites); see `synthetic/PATTERNS.md` and `python -m synthetic.generate`. Select it with
`DATASET = "synthetic"` in `forecasting/data.py`.
