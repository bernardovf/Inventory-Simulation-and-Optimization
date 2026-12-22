# Inventory simulation and optimization

## Folders

Three data sets, each with the same layout:

```
provided/                 the real demand of P1 at W1-W5
provided/bibitor/         3 products at 5 stores of the Bibitor teaching case (see its data/README.md)
synthetic/                16 generated demand patterns, one site each
  data/                   inputs: demand, lead times, costs, opening stock, the 50 training scenarios
  results/
    results_model.csv                   both models' plans on the point forecast
    results_simulation_training.csv     both plans on the 50 scenarios the stochastic model is built on
    results_simulation_testing.csv      both plans on 200 scenarios neither model has seen
    results_simulation_actual.csv       both plans on the 2022 demand in demand.csv
    details/                            forecasts, policy simulations, MIP plans, reports and charts
```

The four result tables have one row per day and a `Strategy` column (`Deterministic` = the
whole-year MIP without safety stock, `Stochastic` = the two-stage MIP). The training and
testing tables also have `Scenario`. All four end with `Holding Cost`, `Ordering Cost`, `Lost Sales Cost` and `Total Cost`
per day. For example, the expected yearly cost per site:

```python
sim = pd.read_csv("provided/results/results_simulation_testing.csv")
sim.groupby(["Strategy", "Site", "Scenario"])["Total Cost"].sum().groupby(["Strategy", "Site"]).mean()
```

The synthetic tables cover `erratic`, `intermittent` and `lumpy`. To change that, edit
`SYNTHETIC_SITES` in `forecasting/data.py` (`None` = all 16). The two MIPs then solve those
patterns by default too. With all 16, the testing table is about 190 MB, over GitHub's 100 MB
limit per file.

`simulation.stochastic_mip` rebuilds the tables at the end of each run. After running only
`simulation.mip_planner`, or to price the same plans with other costs, run
`python -m simulation.results_tables` (it solves nothing). Column details are at the top of
`simulation/results_tables.py`.

## Quick start

```bash
pip install -r requirements.txt
python -m forecasting.run_validation   # forecast models: train 2021, validate 2022
python -m forecasting.safety_stock     # safety stock + reorder points (edit provided/data/lead_times.csv first)
python -m forecasting.scenarios        # 50 demand + lead-time scenarios per site for 2022 (provided/results/details/scenarios/README.md)
python -m simulation.run               # (s,Q), (s,S), (R,S) policies replayed over 2022 (costs: provided/data/inventory_costs.csv)
python -m simulation.mip_planner       # free-form ordering MIP (settings in the CONFIG block at the top of the file)
python -m simulation.mip_planner --mode both --parallel   # whole-year and rolling MIPs, as in results/details/
python -m simulation.stochastic_mip    # two-stage stochastic MIP over the 50 scenarios (results/details/stochastic/STOCHASTIC.md)
python -m simulation.results_tables    # rebuild the four result tables from the saved plans
python -m pytest -q tests
```

Run from the repository root. The scripts also work as plain files
(`python forecasting/safety_stock.py`) from any folder. They use
`provided/` unless you switch the data set (below). Forecasting outputs go to
`results/details/forecasting/`; see its `REPORT.md`.

## Bibitor data

`provided/bibitor/` has a second data set with several products per site and lead times taken from
purchase orders. Select it with `DATASET = "bibitor"` in `forecasting/data.py` or
`DEMAND_DATASET=bibitor`. It has one year, so it trains on January to June 2016 and tests on July to
December. Its results cover two products of one store so far (`--sites S34/B6570 S34/B3405`). Sources and
assumptions are in `provided/bibitor/data/README.md`.

## Synthetic demand

`python -m forecasting.synthetic` writes `synthetic/data/demand.csv`, seeded synthetic
daily demand (2021-2022) in the same format as `provided/data/demand.csv`: product `P1` and one
site per demand pattern, 16 in all. The sites are `smooth`, `erratic`, `intermittent`,
`lumpy` (the four Syntetos-Boylan classes), `slow_moving`, `seasonal_weekly`,
`seasonal_yearly`, `seasonal_weekly_yearly`, `trend_up`, `trend_down`, `random_walk`,
`level_shift`, `level_drop` (structural breaks in spring 2022), `promo_spikes`,
`new_product` and `end_of_life`. `synthetic/data/PATTERNS.md` lists ADI and CV² per site,
with the Syntetos-Boylan class, and plots every site.

To run the pipeline on it, set `DATASET = "synthetic"` at the top of
`forecasting/data.py` (or the environment variable `DEMAND_DATASET=synthetic`). Every
script then reads `synthetic/data/` (demand, lead times, costs and initial inventory)
and writes to `synthetic/results/`, so the provided results are kept. `SITES` in the MIP
CONFIG takes these site names, e.g. `["lumpy", "new_product"]`.

## Inventory policy simulation

`python -m simulation.run` replays 2022 daily demand at each site through three
policies with stochastic lead times: (s,Q) reorder point + fixed quantity, (s,S)
min-max, and (R,S) periodic review. Parameters are chosen from 2021 only (see the
module docstring); pass `--params` with an edited `policy_parameters.csv` to try your
own. Placeholder costs live in `provided/data/inventory_costs.csv`; opening stock (30,000 per site) in `provided/data/initial_inventory.csv`. Outputs go to
`results/details/simulation/`: `policy_simulation.csv` (Site, Product, Policy, s, Q, S, R,
Date, Demand, Demand Met, Demand Unmet, Inventory) and `SUMMARY.md`.

`python -m simulation.mip_planner` drops the fixed policies. "MIP whole year" solves one
lot-sizing MIP per site over all of 2022 with the forecast made on 31 Dec 2021 and
executes that order plan unchanged. "MIP" (rolling) re-plans daily: every day the MIP plans orders for the next 28 days from that day's forecast and the average lead
time (holding, fixed ordering and lost-sales costs, optional safety-stock floor, optional
`--min-fill-rate` on forecast demand), and
only today's order is placed. The orders are replayed against actual 2022 demand with
the same random lead times as the policies. Outputs: `mip_simulation.csv` (same
columns, policy parameters blank), `mip_orders.csv`, `all_strategies_simulation.csv`,
`strategy_summary.csv` and `MIP.md`.

## Stochastic ordering MIP

`python -m simulation.stochastic_mip` solves one two-stage stochastic MIP per site. The
order plan (which days to order and how much) is one set of decisions shared by all 50
demand and lead-time scenarios from `forecasting.scenarios`; stock and lost sales are
worked out per scenario, and the objective is the expected holding + ordering +
lost-sales cost. `--min-fill-rate 0.97` also requires that fill rate, by default over all
scenarios together (`--fill-rate-mode average`); `--fill-rate-mode per-scenario` requires it
in every scenario, a worst case that needs much more stock.
The plan is checked on 200 fresh hold-out scenarios next to the three policies and the
deterministic "MIP whole year" plans, and replayed on actual 2022. Settings are in the
CONFIG block at the top of the file (`SOLVER = "gurobi"` works as in `mip_planner`).
Its own outputs go to `results/details/stochastic/` (see `STOCHASTIC.md` there), and it
rebuilds the four result tables in `results/`. With `--out`, everything goes to that folder instead.
