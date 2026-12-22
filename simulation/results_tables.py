"""The four result tables: both models' plans on the point forecast, every scenario and actual 2022, with costs.

    python -m simulation.results_tables                        # rebuild the tables from the saved plans
    python -m simulation.results_tables --costs my_costs.csv   # ... priced with other costs
    DEMAND_DATASET=synthetic python -m simulation.results_tables

:mod:`simulation.stochastic_mip` calls this at the end of every run. Run it yourself after
:mod:`simulation.mip_planner`, or when only the costs changed. It does not solve anything: it
reads the order plans that the two models saved in ``<dataset>/results/details/``.

``Strategy`` is ``Deterministic`` (the "MIP whole year" plan, without safety stock) or
``Stochastic`` (the two-stage plan over the 50 scenarios). Both are fixed order plans for 2022.

Outputs in ``<dataset>/results/``, one row per day:

* ``results_model.csv``: the plans against the **point forecast** with the average lead time.
  Deterministic rows are that MIP's own solution. The stochastic MIP has no single solution
  path (it has one per scenario), so its rows are its order plan run against the point forecast.
  Columns: Strategy, Site, Product, Date, Forecast, ``Order (y_t)``, ``q_t``,
  ``Arrival (q_{t-L})``, ``I_t`` (end-of-day stock), ``u_t`` (unmet demand) and the costs.
* ``results_simulation_training.csv``: both plans replayed on the 50 scenarios the
  stochastic MIP was built on (``<dataset>/data/scenarios_training.csv``).
* ``results_simulation_testing.csv``: the same on 200 fresh scenarios that neither model
  has seen (same generator, seed ``EVAL_SEED`` of :mod:`simulation.stochastic_mip`).
  Columns of both: Strategy, Scenario, Site, Product, Date, Demand, Order Quantity, Arrivals,
  Demand Met, Demand Unmet, Inventory and the costs.
* ``results_simulation_actual.csv``: both plans replayed on the real 2022 demand, with the same
  lead-time draws as the policies of :mod:`simulation.run` (there are no real lead times).
  Same columns without Scenario.

Costs per day: Holding Cost, Ordering Cost, Lost Sales Cost and Total Cost. Sum them over the
days for a year's cost; average over ``Scenario`` for the expected cost.

The synthetic tables cover the patterns in ``SYNTHETIC_SITES`` of ``forecasting/data.py``
(erratic, intermittent and lumpy). With all 16, the testing table is about 190 MB, over GitHub's
100 MB limit per file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # run as a file: make package imports work
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "simulation"

from forecasting import evaluate as ev
from forecasting.data import DEFAULT_SITES, RESULTS_DIR, load_demand
from forecasting.run_validation import VALIDATION_START
from forecasting.safety_stock import LEAD_TIMES_CSV, load_lead_times, sample_lead_times

from .mip_planner import forecast_from_origin, replay_fixed_orders
from .run import COSTS_CSV, INITIAL_INVENTORY_CSV, SIM_START, load_costs, load_initial_inventory
from .stochastic_mip import (
    DETERMINISTIC_CSV,
    EVAL_SCENARIOS,
    EVAL_SEED,
    N_SCENARIOS,
    OUT_DIR,
    SCENARIOS_CSV,
    holdout_scenarios,
    load_scenarios,
)

DETERMINISTIC_VARIANT = "MIP whole year"  # or "MIP whole year + safety stock"
STOCHASTIC_CSV = OUT_DIR / "stochastic_solution.csv"
MODEL_CSV = "results_model.csv"
TRAINING_CSV = "results_simulation_training.csv"
TESTING_CSV = "results_simulation_testing.csv"
ACTUAL_CSV = "results_simulation_actual.csv"
DECIMALS = 4  # a day's holding cost of a slow mover is a few cents


def cost_columns(orders: np.ndarray, inventory: np.ndarray, unmet: np.ndarray, cost) -> dict[str, np.ndarray]:
    holding = float(cost.holding_cost_per_unit_day) * inventory
    ordering = float(cost.ordering_cost) * (orders > 0)
    lost = float(cost.stockout_cost_per_unit) * unmet
    return {"Holding Cost": holding, "Ordering Cost": ordering, "Lost Sales Cost": lost, "Total Cost": holding + ordering + lost}


def load_plans(deterministic: Path, stochastic: Path, sites: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """The saved daily solution of each model ({} for a model that was not solved)."""
    plans = {}
    if Path(deterministic).exists():
        sol = pd.read_csv(deterministic, dtype={"Site": str, "Product": str})
        plans["Deterministic"] = sol[sol.Variant == DETERMINISTIC_VARIANT]
    if Path(stochastic).exists():
        plans["Stochastic"] = pd.read_csv(stochastic, dtype={"Site": str, "Product": str})
    if sites:
        plans = {k: v[v.Site.isin(sites)] for k, v in plans.items()}
    return {k: v for k, v in plans.items() if len(v)}


def model_rows(strategy: str, sol: pd.DataFrame, forecast: np.ndarray, mean_lt: float, init: float, cost) -> pd.DataFrame:
    """One site's plan against the point forecast with the average lead time."""
    q = sol["q_t"].to_numpy(float)
    if strategy == "Deterministic":  # the MIP's own solution
        forecast, arrivals = sol["Forecast"].to_numpy(float), sol["Arrival (q_{t-L})"].to_numpy(float)
        inventory, unmet = sol["I_t"].to_numpy(float), sol["u_t"].to_numpy(float)
    else:
        lead_times = np.full(len(q), max(int(round(mean_lt)), 1))
        r = replay_fixed_orders(forecast, q, lead_times, init)
        arrivals, inventory, unmet = r.receipts, r.inventory, r.unmet
    return pd.DataFrame({"Date": sol["Date"].to_numpy(), "Forecast": forecast, "Order (y_t)": (q > 0).astype(int), "q_t": q,
                         "Arrival (q_{t-L})": arrivals, "I_t": inventory, "u_t": unmet, **cost_columns(q, inventory, unmet, cost)})


def scenario_rows(orders: np.ndarray, D: np.ndarray, L: np.ndarray, dates, init: float, cost) -> pd.DataFrame:
    """One site's plan replayed on every scenario (rows of ``D`` and ``L``)."""
    N, n = D.shape
    runs = [replay_fixed_orders(D[s], orders, L[s], init) for s in range(N)]
    col = lambda name: np.concatenate([getattr(r, name) for r in runs])  # noqa: E731
    q, inventory, unmet = col("orders"), col("inventory"), col("unmet")
    return pd.DataFrame({"Scenario": np.repeat(np.arange(1, N + 1), n), "Date": np.tile(dates, N), "Demand": D.ravel(),
                         "Order Quantity": q, "Arrivals": col("receipts"), "Demand Met": col("met"), "Demand Unmet": unmet,
                         "Inventory": inventory, **cost_columns(q, inventory, unmet, cost)})


def _write(frames: list[pd.DataFrame], path: Path) -> pd.DataFrame:
    out = pd.concat(frames, ignore_index=True).round(DECIMALS)
    for c in out.select_dtypes("float"):  # whole-unit columns as integers: smaller files
        if (out[c] == out[c].round()).all():
            out[c] = out[c].astype("int64")
    out.to_csv(path, index=False)
    print(f"wrote {path} ({len(out):,} rows, {path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out


def build(out: Path = RESULTS_DIR, deterministic: Path = DETERMINISTIC_CSV, stochastic: Path = STOCHASTIC_CSV,
          scenarios: Path = SCENARIOS_CSV, costs: Path = COSTS_CSV, lead_times: Path = LEAD_TIMES_CSV,
          initial_inventory: Path = INITIAL_INVENTORY_CSV, sites: list[str] | None = None, n_scenarios: int | None = N_SCENARIOS,
          eval_scenarios: int = EVAL_SCENARIOS, eval_seed: int = EVAL_SEED, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Write the four tables to ``out`` and return them by file name. ``eval_scenarios=0`` skips the testing one.

    ``seed`` picks the lead-time draws of the actual-2022 replay, as in :mod:`simulation.run`.
    """
    plans = load_plans(deterministic, stochastic, sites)
    if not plans:
        raise SystemExit(f"no plans in {deterministic} or {stochastic} (run simulation.mip_planner and simulation.stochastic_mip)")
    solved = {k: set(v.Site) for k, v in plans.items()}
    for name in ("Deterministic", "Stochastic"):
        missing = set.union(*solved.values()) - solved.get(name, set())
        if missing:
            print(f"--- no {name} plan for {', '.join(sorted(missing))}: their rows have the other strategy only", flush=True)

    panel = load_demand()
    lt, cost_table, init_all = load_lead_times(lead_times), load_costs(costs), load_initial_inventory(initial_inventory)
    start, dates = ev.split_index(panel.index, VALIDATION_START), panel.loc[SIM_START:].index.strftime("%Y-%m-%d")
    n = len(dates)
    model, training, testing, actual = [], [], [], []
    for i, series in enumerate(panel.columns):
        site, product = series.split("/")
        found = {k: v[(v.Site == site) & (v.Product == product)] for k, v in plans.items()}
        found = {k: v for k, v in found.items() if len(v)}
        if not found:
            continue
        cost, init = cost_table.loc[series], float(init_all[series])
        mean_lt, std_lt = float(lt.loc[series, "lead_time_mean_days"]), float(lt.loc[series, "lead_time_std_days"])
        forecast = forecast_from_origin(panel[series], n)
        sets = [(training, load_scenarios(scenarios, series, n, n_scenarios))]
        if eval_scenarios:  # the same draws as the hold-out check of simulation.stochastic_mip
            sets.append((testing, holdout_scenarios(panel[series].iloc[:start], mean_lt, std_lt, eval_scenarios, n, eval_seed + i)))
        actual_demand = panel.loc[SIM_START:, series].to_numpy()[None, :]  # one "scenario": what happened
        actual_lt = sample_lead_times(mean_lt, std_lt, n, np.random.default_rng([seed, i, 1]))[None, :]
        for strategy, sol in found.items():
            if list(sol["Date"]) != list(dates):
                raise SystemExit(f"the {strategy} plan of {series} does not cover {dates[0]} to {dates[-1]}: solve it again")
            keys = {"Strategy": strategy, "Site": site, "Product": product}
            model.append(model_rows(strategy, sol, forecast, mean_lt, init, cost).assign(**keys))
            orders = np.where(sol["Order (y_t)"] > 0, np.round(sol["q_t"].to_numpy(float)), 0.0)
            for rows, (D, L) in sets:
                rows.append(scenario_rows(orders, D, L, dates, init, cost).assign(**keys))
            actual.append(scenario_rows(orders, actual_demand, actual_lt, dates, init, cost).drop(columns="Scenario").assign(**keys))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, rows, first in ((MODEL_CSV, model, ["Strategy", "Site", "Product"]),
                              (TRAINING_CSV, training, ["Strategy", "Scenario", "Site", "Product"]),
                              (TESTING_CSV, testing, ["Strategy", "Scenario", "Site", "Product"]),
                              (ACTUAL_CSV, actual, ["Strategy", "Site", "Product"])):
        if rows:
            rows = sorted(rows, key=lambda f: f["Strategy"].iloc[0])  # stable: sites keep their order
            tables[name] = _write([f[first + [c for c in f if c not in first]] for f in rows], out / name)
        elif (out / name).exists():
            print(f"--- {out / name} was not rebuilt (no testing scenarios asked for): it is from an earlier run", flush=True)
    return tables


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", default=DEFAULT_SITES, help="only these sites (default: W1-W5, or SYNTHETIC_SITES of forecasting/data.py)")
    ap.add_argument("--deterministic", type=Path, default=DETERMINISTIC_CSV, help="mip_solution_whole_year.csv")
    ap.add_argument("--stochastic", type=Path, default=STOCHASTIC_CSV, help="stochastic_solution.csv")
    ap.add_argument("--scenarios", type=Path, default=SCENARIOS_CSV, help="the training scenarios")
    ap.add_argument("--n-scenarios", type=int, default=N_SCENARIOS, help="use only the first N training scenarios")
    ap.add_argument("--eval-scenarios", type=int, default=EVAL_SCENARIOS, help="testing scenarios per site (0 = skip)")
    ap.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    ap.add_argument("--seed", type=int, default=0, help="lead-time draws of the actual-2022 replay (as simulation.run)")
    ap.add_argument("--costs", type=Path, default=COSTS_CSV)
    ap.add_argument("--lead-times", type=Path, default=LEAD_TIMES_CSV)
    ap.add_argument("--initial-inventory", type=Path, default=INITIAL_INVENTORY_CSV)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    return build(**vars(ap.parse_args(argv)))


if __name__ == "__main__":
    main()
