"""Free-form ordering with a MIP per site: no (s,Q)/(s,S)/(R,S) rule, the model decides.

    python -m simulation.mip_planner                       # 28-day horizon, re-planned daily
    python -m simulation.mip_planner --horizon 42 --no-safety-stock

Each day of 2022, at the end of the day, a mixed-integer lot-sizing model plans orders
for the next ``H`` days and only today's order is placed (rolling horizon). The plan is
then replayed against actual demand with random lead times, exactly like the policies in
:mod:`simulation.run`.

Inputs to the MIP (nothing about actual future demand or lead times):

* the forecast of each of the next ``H`` days made with data up to today (the
  ``combination`` model from :mod:`forecasting`, tuned on 2021);
* the average lead time from ``data/lead_times.csv`` (rounded to whole days);
* stock on hand and the orders still in transit (expected at order day + average
  lead time, or tomorrow if already late);
* costs from ``data/inventory_costs.csv``.

MIP for days ``k = 1..H`` after today, order days ``j = 0..H-1`` (``j = 0`` is today)::

    min  sum_k h*I_k + p*u_k + c_ss*v_k   +   sum_j K*y_j
    s.t. I_k = I_{k-1} + arrivals_k + q_{k-L} - (f_k - u_k)   (planned flow)
         0 <= u_k <= f_k                                     (unmet forecast demand)
         I_k + v_k >= SS,  v_k >= 0                           (soft safety-stock floor)
         0 <= q_j <= M*y_j,  y_j binary                       (fixed cost per order)
         I_k >= 0

``p`` (the lost-sales cost) is how the model trades cost against fill rate: every unit
of forecast demand left unmet costs ``p``. Because the forecast is a mean, a plan that
just meets the forecast still runs out on high-demand days, so there is an optional
safety-stock floor ``SS`` priced at ``c_ss`` per unit-day below it. ``SS`` defaults to
the 2021-based safety stock that :mod:`simulation.run` uses (95% quantile of
lead-time demand minus its mean). Both variants are run: with and without the floor.

Outputs in ``results/simulation/``: ``mip_simulation.csv`` (same columns as
``policy_simulation.csv``, policy parameters blank), ``mip_orders.csv`` (every order
placed), ``all_strategies_simulation.csv`` (policies + MIP in one file),
``strategy_summary.csv`` and ``MIP.md``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

if __package__ in (None, ""):  # run as a file: make package imports work
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "simulation"

from forecasting import evaluate as ev
from forecasting.data import load_demand
from forecasting.run_validation import VALIDATION_START, _md
from forecasting.safety_stock import LEAD_TIMES_CSV, load_lead_times, model_class, sample_lead_times

from . import run as policy_run
from .policies import SimResult
from .run import (
    COSTS_CSV,
    DESIGN_YEAR,
    INITIAL_INVENTORY_CSV,
    OUT_DIR,
    OUTPUT_COLUMNS,
    SIM_START,
    demand_quantile_over,
    load_costs,
    load_initial_inventory,
)

FORECAST_MODEL = "combination"


def rolling_forecasts(y: pd.Series, horizon: int, model: str = FORECAST_MODEL) -> np.ndarray:
    """``F[i, k]``: forecast of day ``SIM_START + i + 1 + k`` made at the end of day ``SIM_START + i``.

    The model is tuned on data before 2022 and only sees demand up to the forecast day.
    """
    dates, values = y.index, y.to_numpy(dtype=float)
    start = ev.split_index(dates, VALIDATION_START)
    assert dates[start] == pd.Timestamp(SIM_START)
    m = model_class(model)().fit(values[:start], dates[:start])
    ext_dates = pd.date_range(dates[0], periods=len(values) + 1, freq="D")
    F = np.clip(m.rolling_forecast(np.append(values, 0.0), ext_dates, start, horizon), 0, None)
    return F[1:]  # row r of the model uses data up to day start + r - 1; shift so row i ends on day i


def plan_order(forecast, on_hand, arrivals, L: int, cost, safety_stock: float, ss_penalty: float, time_limit: float):
    """Solve the lot-sizing MIP; return today's order quantity and the planned cost."""
    H = len(forecast)
    h, K, p = float(cost.holding_cost_per_unit_day), float(cost.ordering_cost), float(cost.stockout_cost_per_unit)
    M = float(forecast.sum()) + safety_stock + 1
    prob = pulp.LpProblem("plan", pulp.LpMinimize)
    nj = max(H - L + 1, 1)  # orders that can arrive inside the horizon
    q = [pulp.LpVariable(f"q{j}", 0, M) for j in range(nj)]
    y = [pulp.LpVariable(f"y{j}", cat="Binary") for j in range(nj)]
    I = [pulp.LpVariable(f"I{k}", 0) for k in range(1, H + 1)]
    u = [pulp.LpVariable(f"u{k}", 0, float(forecast[k - 1])) for k in range(1, H + 1)]
    v = [pulp.LpVariable(f"v{k}", 0) for k in range(1, H + 1)]
    for j in range(nj):
        prob += q[j] <= M * y[j]
    for k in range(1, H + 1):
        prev = I[k - 2] if k > 1 else on_hand
        inflow = arrivals[k - 1] + (q[k - L] if 0 <= k - L < nj else 0)
        prob += I[k - 1] == prev + inflow - (float(forecast[k - 1]) - u[k - 1])
        if safety_stock > 0:
            prob += I[k - 1] + v[k - 1] >= safety_stock
    prob += pulp.lpSum(h * I[k] + p * u[k] + ss_penalty * v[k] for k in range(H)) + pulp.lpSum(K * yy for yy in y)
    prob.solve(pulp.HiGHS(msg=False, timeLimit=time_limit, threads=1))
    if pulp.LpStatus[prob.status] != "Optimal":
        raise RuntimeError(f"planning MIP: {pulp.LpStatus[prob.status]}")
    qty = float(q[0].value()) if y[0].value() > 0.5 else 0.0
    return round(qty), pulp.value(prob.objective)


def run_site(demand: np.ndarray, F: np.ndarray, lead_times: np.ndarray, L_mean: int, init: float, cost, safety_stock: float, ss_penalty: float, time_limit: float):
    """Replay 2022: plan at the end of each day, place today's order, actual demand and lead times."""
    n, H = len(demand), F.shape[1]
    met, unmet, inv, orders, receipts = (np.zeros(n) for _ in range(5))
    arrivals_actual = np.zeros(n + int(lead_times.max()) + 1)
    in_transit: list[tuple[int, float, int]] = []  # (order day, qty, actual arrival day)
    on_hand = float(init)
    for t in range(n):
        receipts[t] = arrivals_actual[t]
        on_hand += receipts[t]
        in_transit = [o for o in in_transit if o[2] > t]
        met[t] = min(on_hand, demand[t])
        unmet[t] = demand[t] - met[t]
        on_hand -= met[t]
        inv[t] = on_hand
        # what the planner believes: each open order lands at order day + mean lead time (tomorrow if late)
        expected = np.zeros(H)
        for day, qty, _ in in_transit:
            k = max(day + L_mean - t, 1)
            if k <= H:
                expected[k - 1] += qty
        qty, _ = plan_order(F[t], on_hand, expected, L_mean, cost, safety_stock, ss_penalty, time_limit)
        if qty > 0:
            orders[t] = qty
            in_transit.append((t, qty, t + int(lead_times[t])))
            arrivals_actual[t + int(lead_times[t])] += qty
    return SimResult(demand, met, unmet, inv, orders, receipts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizon", type=int, default=28, help="planning horizon in days (default 28)")
    ap.add_argument("--service-level", type=float, default=0.95, help="for the safety-stock floor (default 0.95)")
    ap.add_argument("--ss-penalty", type=float, help="cost per unit-day below safety stock (default: the lost-sales cost)")
    ap.add_argument("--no-safety-stock", action="store_true", help="only run the variant without a safety-stock floor")
    ap.add_argument("--time-limit", type=float, default=10, help="seconds per daily MIP")
    ap.add_argument("--sites", nargs="+")
    ap.add_argument("--lead-times", type=Path, default=LEAD_TIMES_CSV)
    ap.add_argument("--costs", type=Path, default=COSTS_CSV)
    ap.add_argument("--initial-inventory", type=Path, default=INITIAL_INVENTORY_CSV)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    panel = load_demand()
    lt, costs, init_all = load_lead_times(args.lead_times), load_costs(args.costs), load_initial_inventory(args.initial_inventory)
    sim = panel.loc[SIM_START:]
    variants = [("MIP", False)] + ([] if args.no_safety_stock else [("MIP + safety stock", True)])

    frames, order_rows, summary = [], [], []
    for i, series in enumerate(panel.columns):
        site, product = series.split("/")
        if args.sites and site not in args.sites:
            continue
        mean_lt, std_lt = float(lt.loc[series, "lead_time_mean_days"]), float(lt.loc[series, "lead_time_std_days"])
        L_mean = max(int(round(mean_lt)), 1)
        cost, init = costs.loc[series], float(init_all[series])
        ss_penalty = float(cost.stockout_cost_per_unit) if args.ss_penalty is None else args.ss_penalty
        design = panel.loc[str(DESIGN_YEAR), series].to_numpy()
        # same streams as simulation.run, so the 2022 lead-time draws are the ones the policies saw
        rng = np.random.default_rng([args.seed, i])
        L_draws = sample_lead_times(mean_lt, std_lt, policy_run.N_DRAWS, rng)
        ss = max(demand_quantile_over(design, L_draws, args.service_level, rng) - design.mean() * mean_lt, 0.0)
        lead_times = sample_lead_times(mean_lt, std_lt, len(sim), np.random.default_rng([args.seed, i, 1]))
        F = rolling_forecasts(panel[series], args.horizon)
        demand = sim[series].to_numpy()
        for label, use_ss in variants:
            r = run_site(demand, F, lead_times, L_mean, init, cost, ss if use_ss else 0.0, ss_penalty, args.time_limit)
            keys = {"Site": site, "Product": product, "Policy": label, "s": None, "Q": None, "S": None, "R": None}
            frames.append(pd.DataFrame({**keys, "Date": sim.index.strftime("%Y-%m-%d"), "Demand": demand,
                                        "Demand Met": r.met, "Demand Unmet": r.unmet, "Inventory": r.inventory}))
            for t in np.flatnonzero(r.orders):
                order_rows.append({"Site": site, "Product": product, "Policy": label, "Order Date": sim.index[t].strftime("%Y-%m-%d"),
                                   "Quantity": r.orders[t], "Lead Time (days)": int(lead_times[t]),
                                   "Arrival Date": (sim.index[t] + pd.Timedelta(days=int(lead_times[t]))).strftime("%Y-%m-%d")})
            s = policy_run.summarize(r, None, cost)
            summary.append({**keys, "safety_stock_floor": ss if use_ss else 0.0, **s})
            print(f"{series} {label}: fill {s['fill_rate']:.1%}, avg inv {s['avg_inventory']:,.0f}, orders {s['orders']}, cost {s['total_cost']:,.0f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    mip = pd.concat(frames, ignore_index=True)[OUTPUT_COLUMNS]
    mip.round(2).to_csv(args.out / "mip_simulation.csv", index=False)
    pd.DataFrame(order_rows).to_csv(args.out / "mip_orders.csv", index=False)
    msum = pd.DataFrame(summary)

    # comparison with the policies (re-run them so the inputs are identical)
    pol_out, pol_sum = policy_run.main(["--out", str(args.out), "--costs", str(args.costs), "--lead-times", str(args.lead_times),
                                        "--initial-inventory", str(args.initial_inventory), "--seed", str(args.seed)])
    if args.sites:
        pol_out, pol_sum = pol_out[pol_out.Site.isin(args.sites)], pol_sum[pol_sum.Site.isin(args.sites)]
    allsim = pd.concat([pol_out, mip.astype({c: pol_out[c].dtype for c in ("s", "Q", "S", "R")})], ignore_index=True)
    allsim.round(2).to_csv(args.out / "all_strategies_simulation.csv", index=False)
    comp = pd.concat([pol_sum, msum], ignore_index=True)
    comp.round(4).to_csv(args.out / "strategy_summary.csv", index=False)
    write_markdown(comp, args, init_all)
    return mip, comp


def write_markdown(comp: pd.DataFrame, args, init_all):
    fmt = lambda v: "" if pd.isna(v) else f"{v:,.0f}"  # noqa: E731
    agg = comp.groupby("Policy", sort=False).agg(
        demand=("demand", "sum"), unmet=("demand_unmet", "sum"), stockout_days=("stockout_days", "sum"),
        avg_inventory=("avg_inventory", "sum"), orders=("orders", "sum"), holding=("holding_cost", "sum"),
        ordering=("ordering_cost", "sum"), stockout=("stockout_cost", "sum"), total=("total_cost", "sum")).reset_index()
    tot = pd.DataFrame({
        "strategy": agg.Policy, "fill rate": (1 - agg.unmet / agg.demand).map("{:.1%}".format),
        "stockout days": agg.stockout_days, "avg inventory": agg.avg_inventory.map(fmt), "orders": agg.orders,
        "holding": agg.holding.map(fmt), "ordering": agg.ordering.map(fmt), "lost sales": agg.stockout.map(fmt),
        "total cost": agg.total.map(fmt),
    })
    per = comp.pivot_table(index="Site", columns="Policy", values="total_cost", sort=False).map(fmt)
    fill = comp.pivot_table(index="Site", columns="Policy", values="fill_rate", sort=False).map("{:.1%}".format)
    per, fill = per[agg.Policy].reset_index(), fill[agg.Policy].reset_index()
    ss = comp[comp.Policy == "MIP + safety stock"][["Site", "safety_stock_floor"]]
    ss_note = ", ".join(f"{s} {fmt(v)}" for s, v in zip(ss.Site, ss.safety_stock_floor))
    init_note = f"{init_all.iloc[0]:,.0f} units at every site" if init_all.nunique() == 1 else "per site"
    (args.out / "MIP.md").write_text(
        "<!-- generated by python -m simulation.mip_planner; do not edit -->\n"
        "# Free-form ordering MIP vs the three policies, 2022\n\n"
        f"Every day the MIP plans orders for the next {args.horizon} days from the `{FORECAST_MODEL}` forecast made that day "
        "and the average lead time, and places only today's order (rolling horizon). Orders then arrive after the random lead "
        "time that the policies also got on that day, and actual 2022 demand is served; unmet demand is lost. "
        f"Opening stock {init_note}. Costs are the placeholders in `data/inventory_costs.csv`. "
        "\"MIP\" only prices lost forecast demand; \"MIP + safety stock\" also keeps a soft floor"
        + (f" ({ss_note} units, 2021-based, {args.service_level:.0%})" if ss_note else "") + ".\n\n"
        "## All sites\n\n" + _md(tot) + "\n\n## Total cost per site\n\n" + _md(per)
        + "\n\n## Fill rate per site\n\n" + _md(fill) + "\n"
    )


if __name__ == "__main__":
    main()
