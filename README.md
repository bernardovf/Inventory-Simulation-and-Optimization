# Inventory simulation and optimization

## Quick start

```bash
pip install -r requirements.txt
python -m forecasting.run_validation   # forecast models: train 2021, validate 2022
python -m forecasting.safety_stock     # safety stock + reorder points (edit data/lead_times.csv first)
python -m simulation.run               # (s,Q), (s,S), (R,S) policies replayed over 2022 (costs: data/inventory_costs.csv)
python -m simulation.mip_planner       # free-form ordering MIP (settings in the CONFIG block at the top of the file)
python -m simulation.mip_planner --mode both --parallel   # whole-year and rolling MIPs, as in results/
python -m pytest -q tests
```

Run from the repository root. The scripts also work as plain files
(`python forecasting/safety_stock.py`) from any folder. Outputs go to
`results/forecasting/`; see its `REPORT.md`.

## Synthetic demand

`python -m synthetic.generate` writes seeded synthetic demand in the same format as
`data/demand.csv` (2021-2022, daily) for 16 patterns: the four Syntetos-Boylan classes
(smooth, erratic, intermittent, lumpy), slow-moving low volume, weekly, yearly and
weekly + yearly seasonality, trend up, trend down, random-walk level, level shift up
and down (structural breaks in spring 2022), promotion spikes with post-promo dips,
new-product ramp-up and end-of-life phase-out. Each pattern gets its own folder
`data/synthetic/<pattern>/` with five independent sites W1-W5, and
`data/synthetic/all_patterns/` puts one draw of every pattern in a single file (pattern
name as the site). `data/synthetic/PATTERNS.md` lists ADI and CV² per series, with the
Syntetos-Boylan class, and plots every pattern.

To run the pipeline on one of them, set `DATASET` at the top of `forecasting/data.py`,
for example `DATASET = "synthetic/lumpy"` or `"synthetic/all_patterns"` (or set the
environment variable `DEMAND_DATASET`). Every script then reads that folder's
`demand.csv`, `lead_times.csv`, `inventory_costs.csv` and `initial_inventory.csv` and
writes to `results/synthetic/<pattern>/` so the real results are kept. With
`all_patterns`, `SITES` in the MIP CONFIG takes pattern names, e.g. `["lumpy", "new_product"]`.

## Inventory policy simulation

`python -m simulation.run` replays 2022 daily demand at each site through three
policies with stochastic lead times: (s,Q) reorder point + fixed quantity, (s,S)
min-max, and (R,S) periodic review. Parameters are chosen from 2021 only (see the
module docstring); pass `--params` with an edited `policy_parameters.csv` to try your
own. Placeholder costs live in `data/inventory_costs.csv`; opening stock (30,000 per site) in `data/initial_inventory.csv`. Outputs go to
`results/simulation/`: `policy_simulation.csv` (Site, Product, Policy, s, Q, S, R,
Date, Demand, Demand Met, Demand Unmet, Inventory) and `SUMMARY.md`.

`python -m simulation.mip_planner` drops the fixed policies. "MIP whole year" solves one
lot-sizing MIP per site over all of 2022 with the forecast made on 31 Dec 2021 and
executes that order plan unchanged. "MIP" (rolling) re-plans daily: every day the MIP plans orders for the next 28 days from that day's forecast and the average lead
time (holding, fixed ordering and lost-sales costs, optional safety-stock floor), and
only today's order is placed. The orders are replayed against actual 2022 demand with
the same random lead times as the policies. Outputs: `mip_simulation.csv` (same
columns, policy parameters blank), `mip_orders.csv`, `all_strategies_simulation.csv`,
`strategy_summary.csv` and `MIP.md`.
