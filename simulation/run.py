"""Simulate (s,Q), (s,S) and (R,S) inventory policies per site over 2022.

    python -m simulation.run                          # choose parameters from 2021, replay 2022
    python -m simulation.run --service-level 0.98 --review-period 14
    python -m simulation.run --params my_params.csv   # replay with your own s, Q, S, R

Parameters are chosen from 2021 data only, so the 2022 replay is out of sample:

* ``s`` (reorder point) = the ``p``-quantile of demand over a random lead time, from a
  Monte Carlo over 2021 start days with ``L ~ Gamma(mean, std)`` from
  ``<dataset>/data/lead_times.csv``. It includes the safety stock (``s - mean demand x mean L``).
* ``Q`` = EOQ = ``sqrt(2 * annual demand * ordering cost / annual holding cost per unit)``
  with 2021 demand and the costs in ``<dataset>/data/inventory_costs.csv``.
* ``(s,S)`` uses the same ``s`` and ``S = s + Q``.
* ``(R,S)`` reviews every ``R`` days (default 7) and ``S`` = the ``p``-quantile of
  demand over ``R + L`` days, by the same Monte Carlo.

Every site starts with the stock in ``<dataset>/data/initial_inventory.csv`` (30,000 units by
default) and nothing on order. Each day an order could be placed gets one pre-drawn lead time, shared by all policies
at that site. Unmet demand is lost. Costs per day: holding = unit cost x annual rate /
365 x end-of-day inventory; ordering cost per order; stockout cost per unit unmet.

Outputs in ``<dataset>/results/details/simulation/``:

* ``policy_simulation.csv``: Site, Product, Policy, s, Q, S, R, Date, Demand,
  Demand Met, Demand Unmet, Inventory (one row per site, policy and day).
* ``policy_parameters.csv``: the parameters used (edit it and pass ``--params``).
* ``policy_summary.csv`` and ``SUMMARY.md``: fill rate, stockout days, average
  inventory, orders and costs per site and policy.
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

from forecasting.data import DATA_DIR, DATASET, DETAILS_DIR, SIM_START, load_demand
from forecasting.run_validation import _md
from forecasting.safety_stock import LEAD_TIMES_CSV, load_lead_times, sample_lead_times

from .policies import POLICIES, Policy, simulate

COSTS_CSV = DATA_DIR / "inventory_costs.csv"
INITIAL_INVENTORY_CSV = DATA_DIR / "initial_inventory.csv"
OUT_DIR = DETAILS_DIR / "simulation"
N_DRAWS = 20_000
OUTPUT_COLUMNS = ["Site", "Product", "Policy", "s", "Q", "S", "R", "Date", "Demand", "Demand Met", "Demand Unmet", "Inventory"]


def load_costs(path: Path | str = COSTS_CSV) -> pd.DataFrame:
    c = pd.read_csv(path)
    c["series"] = c["Plant"] + "/" + c["Material_Number"]
    cols = ["unit_cost", "holding_cost_rate_annual", "ordering_cost", "stockout_cost_per_unit"]
    if (c[cols] < 0).any().any() or (c.unit_cost * c.holding_cost_rate_annual <= 0).any():
        raise ValueError("costs must be >= 0 and unit_cost x holding_cost_rate_annual > 0")
    c["is_placeholder"] = c.get("is_placeholder", False).astype(str).str.lower().eq("true")
    c["holding_cost_per_unit_day"] = c.unit_cost * c.holding_cost_rate_annual / 365
    return c.set_index("series")


def load_initial_inventory(path: Path | str = INITIAL_INVENTORY_CSV) -> pd.Series:
    s = pd.read_csv(path)
    if (s.initial_inventory < 0).any():
        raise ValueError("initial_inventory must be >= 0")
    return s.set_index(s.Plant + "/" + s.Material_Number).initial_inventory.astype(float)


def demand_quantile_over(values: np.ndarray, days: np.ndarray, p: float, rng: np.random.Generator) -> float:
    """``p``-quantile of total demand over ``days[i]`` consecutive days from a random start."""
    csum = np.concatenate([[0.0], np.cumsum(values)])
    origin = np.floor(rng.random(len(days)) * (len(values) - days + 1)).astype(int)
    return float(np.quantile(csum[origin + days] - csum[origin], p))


def eoq(annual_demand: float, ordering_cost: float, holding_per_unit_year: float) -> float:
    return float(np.sqrt(2 * annual_demand * ordering_cost / holding_per_unit_year))


def choose_parameters(design: np.ndarray, mean_lt: float, std_lt: float, cost: pd.Series, service_level: float, review_period: int, rng) -> dict[str, Policy]:
    L = sample_lead_times(mean_lt, std_lt, N_DRAWS, rng)
    s = round(demand_quantile_over(design, L, service_level, rng))
    S_rs = round(demand_quantile_over(design, L + review_period, service_level, rng))
    Q = max(round(eoq(design.mean() * 365, cost.ordering_cost, cost.unit_cost * cost.holding_cost_rate_annual)), 1)
    return {
        "(s,Q)": Policy("(s,Q)", s=s, Q=Q),
        "(s,S)": Policy("(s,S)", s=s, S=s + Q),
        "(R,S)": Policy("(R,S)", R=review_period, S=S_rs),
    }


def read_parameters(path: Path) -> dict[str, dict[str, Policy]]:
    p = pd.read_csv(path)
    out: dict[str, dict[str, Policy]] = {}
    for r in p.itertuples(index=False):
        val = lambda x: None if pd.isna(x) else float(x)  # noqa: E731
        R = val(r.R)
        out.setdefault(f"{r.Site}/{r.Product}", {})[r.Policy] = Policy(r.Policy, s=val(r.s), Q=val(r.Q), S=val(r.S), R=None if R is None else int(R))
    return out


def keep_sites(table: pd.DataFrame, sites: list[str] | None) -> pd.DataFrame:
    """Rows of the chosen ``sites`` (None = all): ``"S34"`` takes all its products, ``"S34/B6570"`` only one."""
    if not sites:
        return table
    return table[table.Site.isin(sites) | (table.Site + "/" + table.Product).isin(sites)]


def label_sites(table: pd.DataFrame) -> pd.DataFrame:
    """For the reports: name rows ``site/product`` when a site has more than one product."""
    if table.empty or (table.groupby("Site").Product.nunique() == 1).all():
        return table
    return table.assign(Site=table.Site + "/" + table.Product)


def summarize(res, policy: Policy, cost: pd.Series) -> dict:
    holding = float(res.inventory.sum() * cost.holding_cost_per_unit_day)
    n_orders = int((res.orders > 0).sum())
    ordering = n_orders * float(cost.ordering_cost)
    stockout = float(res.unmet.sum() * cost.stockout_cost_per_unit)
    total_demand = res.demand.sum()
    return {
        "fill_rate": res.met.sum() / total_demand if total_demand > 0 else np.nan,
        "stockout_days": int((res.unmet > 0).sum()),
        "demand": total_demand,
        "demand_unmet": res.unmet.sum(),
        "avg_inventory": res.inventory.mean(),
        "avg_inventory_days_of_demand": res.inventory.mean() / res.demand.mean() if res.demand.mean() > 0 else np.nan,
        "orders": n_orders,
        "avg_order_qty": res.orders[res.orders > 0].mean() if n_orders else 0.0,
        "holding_cost": holding,
        "ordering_cost": ordering,
        "stockout_cost": stockout,
        "total_cost": holding + ordering + stockout,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--service-level", type=float, default=0.95, help="cycle service level for s and S (default 0.95)")
    ap.add_argument("--review-period", type=int, default=7, help="R in days for (R,S) (default 7)")
    ap.add_argument("--params", type=Path, help="CSV like policy_parameters.csv to use instead of choosing parameters")
    ap.add_argument("--lead-times", type=Path, default=LEAD_TIMES_CSV)
    ap.add_argument("--costs", type=Path, default=COSTS_CSV)
    ap.add_argument("--initial-inventory", type=Path, default=INITIAL_INVENTORY_CSV, help="CSV with stock on hand per site on the first simulated day")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    panel = load_demand()
    lt, costs = load_lead_times(args.lead_times), load_costs(args.costs)
    init = load_initial_inventory(args.initial_inventory)
    for name, table in (("lead time", lt), ("cost", costs), ("initial inventory", init)):
        missing = sorted(set(panel.columns) - set(table.index))
        if missing:
            raise SystemExit(f"no {name} row for {missing}")
    given = read_parameters(args.params) if args.params else None

    sim = panel.loc[SIM_START:]
    frames, params, summary = [], [], []
    for i, series in enumerate(panel.columns):
        site, product = series.split("/")
        rng = np.random.default_rng([args.seed, i])
        mean_lt, std_lt = float(lt.loc[series, "lead_time_mean_days"]), float(lt.loc[series, "lead_time_std_days"])
        cost = costs.loc[series]
        design = panel.loc[panel.index < SIM_START, series].to_numpy()
        policies = given[series] if given else choose_parameters(design, mean_lt, std_lt, cost, args.service_level, args.review_period, rng)
        # own stream, so the draws do not depend on how parameters were chosen; shared by all policies at this site
        lead_times = sample_lead_times(mean_lt, std_lt, len(sim), np.random.default_rng([args.seed, i, 1]))
        demand = sim[series].to_numpy()
        for name in POLICIES:
            if name not in policies:
                continue
            pol = policies[name]
            res = simulate(pol, demand, lead_times, start_inventory=init[series])
            keys = {"Site": site, "Product": product, "Policy": name, "s": pol.s, "Q": pol.Q, "S": pol.S, "R": pol.R}
            frames.append(
                pd.DataFrame(
                    {
                        **keys,
                        "Date": sim.index.strftime("%Y-%m-%d"),
                        "Demand": demand,
                        "Demand Met": res.met,
                        "Demand Unmet": res.unmet,
                        "Inventory": res.inventory,
                    }
                )
            )
            params.append(keys)
            summary.append({**keys, **summarize(res, pol, cost)})

    out = pd.concat(frames, ignore_index=True)[OUTPUT_COLUMNS]
    for c in ("s", "Q", "S", "R"):
        out[c] = out[c].astype("Int64") if (out[c].dropna() % 1 == 0).all() else out[c]
    args.out.mkdir(parents=True, exist_ok=True)
    out.round(2).to_csv(args.out / "policy_simulation.csv", index=False)
    pd.DataFrame(params).to_csv(args.out / "policy_parameters.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.round(4).to_csv(args.out / "policy_summary.csv", index=False)
    write_markdown(summ, args, costs, lt, sim, given is not None, init)
    pd.set_option("display.width", 220)
    print(summ[["Site", "Policy", "s", "Q", "S", "R", "fill_rate", "stockout_days", "avg_inventory", "orders", "total_cost"]].round(3).to_string(index=False))
    return out, summ


def write_markdown(summ: pd.DataFrame, args, costs, lt, sim, user_params: bool, init: pd.Series):
    summ = label_sites(summ)
    fmt = lambda v: "" if pd.isna(v) else f"{v:,.0f}"  # noqa: E731
    t = pd.DataFrame(
        {
            "site": summ.Site,
            "policy": summ.Policy,
            "s": summ.s.map(fmt),
            "Q": summ.Q.map(fmt),
            "S": summ.S.map(fmt),
            "R": summ.R.map(fmt),
            "fill rate": summ.fill_rate.map("{:.1%}".format),
            "stockout days": summ.stockout_days,
            "avg inventory": summ.avg_inventory.map(fmt),
            "days of demand": summ.avg_inventory_days_of_demand.map("{:.1f}".format),
            "orders": summ.orders,
            "holding": summ.holding_cost.map(fmt),
            "ordering": summ.ordering_cost.map(fmt),
            "stockout": summ.stockout_cost.map(fmt),
            "total cost": summ.total_cost.map(fmt),
        }
    )
    agg = summ.groupby("Policy", sort=False).agg(
        demand=("demand", "sum"), unmet=("demand_unmet", "sum"), stockout_days=("stockout_days", "sum"),
        avg_inventory=("avg_inventory", "sum"), orders=("orders", "sum"), total_cost=("total_cost", "sum"),
    )
    tot = pd.DataFrame(
        {
            "policy": agg.index,
            "fill rate": (1 - agg.unmet / agg.demand).map("{:.1%}".format).to_numpy(),
            "stockout days (site-days)": agg.stockout_days.to_numpy(),
            "avg inventory (all sites)": agg.avg_inventory.map(fmt).to_numpy(),
            "orders": agg.orders.to_numpy(),
            "total cost": agg.total_cost.map(fmt).to_numpy(),
        }
    )
    c = costs.iloc[0]
    same_costs = costs[["unit_cost", "holding_cost_rate_annual", "ordering_cost", "stockout_cost_per_unit"]].nunique().max() == 1
    cost_note = (
        f"unit cost {c.unit_cost:g}, holding {c.holding_cost_rate_annual:.0%} of unit cost per year "
        f"({c.holding_cost_per_unit_day:.4f} per unit-day), ordering {c.ordering_cost:g} per order, "
        f"stockout {c.stockout_cost_per_unit:g} per unit of lost demand"
        if same_costs else f"per-site values in `{DATASET}/data/inventory_costs.csv`"
    )
    init_note = f"{init.iloc[0]:,.0f} units at every site" if init.nunique() == 1 else "per site"
    placeholder = f" **Placeholders**: edit `{DATASET}/data/inventory_costs.csv`." if costs.is_placeholder.any() else ""
    lt_note = ", ".join(sorted({f"{a:g} ± {b:g} days" for a, b in zip(lt.lead_time_mean_days, lt.lead_time_std_days)}))
    how = (
        f"Parameters read from `{args.params}`."
        if user_params
        else f"Parameters chosen from demand before {SIM_START} only: `s` and the (R,S) `S` are the {args.service_level:.0%} "
        f"quantiles of demand over a random lead time (plus R = {args.review_period} days for (R,S)); "
        f"`Q` is the EOQ; (s,S) uses `S = s + Q`."
    )
    (args.out / "SUMMARY.md").write_text(
        "<!-- generated by python -m simulation.run; do not edit -->\n"
        f"# Inventory policy simulation, {sim.index[0]:%d %b %Y} to {sim.index[-1]:%d %b %Y}\n\n"
        f"{how} Lead times {lt_note} (gamma, whole days, same draws for every policy at a site). "
        f"Opening stock on {sim.index[0]:%d %b %Y}: {init_note} (`{DATASET}/data/initial_inventory.csv`), nothing on order. "
        f"Unmet demand is lost. Costs: {cost_note}.{placeholder} Fill rate = demand met / demand.\n\n"
        "## All sites\n\n" + _md(tot) + "\n\n## Per site and policy\n\n" + _md(t) + "\n"
    )


if __name__ == "__main__":
    main()
