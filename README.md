# Inventory simulation and optimization

## Quick start

```bash
pip install -r requirements.txt
python -m forecasting.run_validation   # forecast models: train 2021, validate 2022
python -m forecasting.safety_stock     # safety stock + reorder points (edit data/lead_times.csv first)
python -m simulation.run               # (s,Q), (s,S), (R,S) policies replayed over 2022 (costs: data/inventory_costs.csv)
python -m pytest -q tests
```

Run from the repository root. The scripts also work as plain files
(`python forecasting/safety_stock.py`) from any folder. Outputs go to
`results/forecasting/`; see its `REPORT.md`.

## Inventory policy simulation

`python -m simulation.run` replays 2022 daily demand at each site through three
policies with stochastic lead times: (s,Q) reorder point + fixed quantity, (s,S)
min-max, and (R,S) periodic review. Parameters are chosen from 2021 only (see the
module docstring); pass `--params` with an edited `policy_parameters.csv` to try your
own. Placeholder costs live in `data/inventory_costs.csv`; opening stock (30,000 per site) in `data/initial_inventory.csv`. Outputs go to
`results/simulation/`: `policy_simulation.csv` (Site, Product, Policy, s, Q, S, R,
Date, Demand, Demand Met, Demand Unmet, Inventory) and `SUMMARY.md`.
