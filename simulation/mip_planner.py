"""Free-form ordering with a MIP per site: no (s,Q)/(s,S)/(R,S) rule, the model decides.

    python -m simulation.mip_planner                       # both modes below
    python -m simulation.mip_planner --mode whole-year     # one MIP per site over all of 2022 (~5 min)
    python -m simulation.mip_planner --mode whole-year --sites W1 --whole-year-time-limit 60 --out mip_w1
    python -m simulation.mip_planner --mode rolling --horizon 42 --no-safety-stock
    python -m simulation.mip_planner --mode whole-year --min-fill-rate 0.98   # meet at least 98% of the forecast

Two ways to use the same lot-sizing MIP:

* **whole year** ("MIP whole year"): one MIP per site (facility-location form, hard
  safety-stock floor when used), solved once at the end of
  31 Dec 2021 over every day of 2022 with the forecast made then from 2021 data only
  (the ``combination`` model projected over the whole year). The resulting order plan
  (dates and quantities) is executed as is, whatever happens.
* **rolling** ("MIP"): each day of 2022, at the end of the day, the MIP plans the next
  ``H`` days with the forecast made that day, and only today's order is placed.

Either way the orders are then replayed against actual demand with random lead times,
exactly like the policies in :mod:`simulation.run`. Orders are placed from the end of
1 Jan 2022, as for the policies.

Inputs to the MIP (nothing about actual future demand or lead times):

* the forecast of each of the next ``H`` days made with data up to today (the
  ``combination`` model from :mod:`forecasting`, tuned on 2021);
* the average lead time from ``<dataset>/data/lead_times.csv`` (rounded to whole days);
* stock on hand and the orders still in transit (expected at order day + average
  lead time, or tomorrow if already late);
* costs from ``<dataset>/data/inventory_costs.csv``.

MIP for days ``k = 1..H`` after today, order days ``j = 0..H-1`` (``j = 0`` is today)::

    min  sum_k h*I_k + p*u_k + c_ss*v_k   +   sum_j K*y_j
    s.t. I_k = I_{k-1} + arrivals_k + q_{k-L} - (f_k - u_k)   (planned flow)
         0 <= u_k <= f_k                                     (unmet forecast demand)
         I_k + v_k >= SS,  v_k >= 0                           (soft safety-stock floor)
         0 <= q_j <= M*y_j,  y_j binary                       (fixed cost per order)
         I_k >= 0
         optional: sum_{k >= k0} u_k <= (1 - fill) * sum_{k >= k0} f_k       (minimum fill rate)

``p`` (the lost-sales cost) is how the model trades cost against fill rate: every unit
of forecast demand left unmet costs ``p``. Because the forecast is a mean, a plan that
just meets the forecast still runs out on high-demand days, so there is an optional
safety-stock floor ``SS`` priced at ``c_ss`` per unit-day below it. ``SS`` defaults to
the 2021-based safety stock that :mod:`simulation.run` uses (95% quantile of
lead-time demand minus its mean). Both variants are run: with and without the floor.

``--min-fill-rate`` (``MIN_FILL_RATE``) makes the plan meet at least that share of the
**forecast** demand, whatever ``p`` is: with a low lost-sales cost the model would
otherwise choose to leave forecast demand unmet. It counts only the days from ``k0``,
the first day an order placed in this solve can reach (``L``, or ``L + 1`` when it cannot
order today); earlier days are already decided by the stock on hand and in transit, so
including them could make the MIP infeasible. It is measured against the forecast, not
actual demand: demand above the forecast is what the safety stock is for.

Outputs in ``<dataset>/results/details/simulation/``: ``mip_simulation.csv`` (same columns as
``policy_simulation.csv``, policy parameters blank), ``mip_orders.csv`` (every order
placed), ``all_strategies_simulation.csv`` (policies + MIP in one file),
``strategy_summary.csv``, ``MIP.md`` and ``mip_solution_whole_year.csv``: the whole-year
MIP's own solution (planned, against the forecast, before the replay): per date the
forecast, ``y_t`` (1 = order placed at the end of that day), ``q_t``, the planned arrival
``q_{t-L}``, ``I_t`` (planned end-of-day stock), ``u_t`` (planned unmet forecast
demand) and ``v_t`` (shortfall below the safety-stock floor).
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

if __package__ in (None, ""):  # run as a file: make package imports work
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "simulation"

from forecasting import evaluate as ev
from forecasting.data import DATASET, DEFAULT_SITES, REPO_ROOT, SIM_LABEL, TRAIN_END_LABEL, TRAIN_LABEL, load_demand
from forecasting.run_validation import VALIDATION_START, _md
from forecasting.safety_stock import LEAD_TIMES_CSV, load_lead_times, model_class, sample_lead_times

from . import run as policy_run
from .policies import SimResult
from .run import (
    COSTS_CSV,
    INITIAL_INVENTORY_CSV,
    OUT_DIR,
    OUTPUT_COLUMNS,
    SIM_START,
    demand_quantile_over,
    keep_sites,
    label_sites,
    load_costs,
    load_initial_inventory,
)

FORECAST_MODEL = "combination"

# =============================================================================
# CONFIG: used when you run this file with no arguments (e.g. PyCharm's Run button).
# Command-line arguments, if given, override these values.
# =============================================================================
MODE = "whole-year"          # "whole-year" (one MIP per site over 2022), "rolling" or "both"
SITES = DEFAULT_SITES        # W1-W5, or SYNTHETIC_SITES of forecasting/data.py; or a list such as ["W1", "W3"]
SAFETY_STOCK_VARIANTS = [False, True]  # run without and/or with the safety-stock floor
MIN_FILL_RATE = None         # e.g. 0.98 = meet at least 98% of forecast demand in every MIP; None = only priced by p
TIME_LIMIT = 300             # seconds per whole-year MIP
GAP = 0.005                  # stop a whole-year MIP when it is proven within this relative gap (0.5%)
PARALLEL = False             # True = solve whole-year MIPs 3 at a time (faster, solver logs are hidden)
VERBOSE = False              # True = show the HiGHS log of each solve (only when PARALLEL is False)
OUT_DIR_MIP = OUT_DIR        # where the CSV and MD outputs go (<dataset>/results/details/simulation by default)
ROLLING_HORIZON = 28         # days planned ahead in "rolling" mode
ROLLING_TIME_LIMIT = 10      # seconds per daily MIP in "rolling" mode
SOLVER = "highs"             # "highs" (free, bundled) or "gurobi" (needs gurobipy and a licence or Gurobi Cloud)
# Gurobi Cloud credentials are NOT written here, so they never get committed. Either set the
# environment variables GUROBI_CLOUD_ACCESS_ID, GUROBI_CLOUD_SECRET_KEY and GUROBI_CLOUD_POOL,
# or create gurobi_cloud.json in the repository root (it is in .gitignore; gurobi_cloud.json.txt also works):
#     {"CloudAccessID": "...", "CloudSecretKey": "...", "CloudPool": "...", "CSTLSInsecure": 0}
# With neither, SOLVER = "gurobi" uses your local Gurobi licence.
GUROBI_CLOUD_FILE = REPO_ROOT / "gurobi_cloud.json"
# =============================================================================

_SOLVER = SOLVER
_GUROBI_ENV = None


def find_gurobi_cloud_file() -> Path | None:
    """gurobi_cloud.json in the repository root; also accepts gurobi_cloud.json.txt and
    gurobi_cloud.txt (Windows Notepad adds .txt and hides it)."""
    for name in (GUROBI_CLOUD_FILE.name, GUROBI_CLOUD_FILE.name + ".txt", GUROBI_CLOUD_FILE.stem + ".txt"):
        path = GUROBI_CLOUD_FILE.with_name(name)
        if path.is_file():
            return path
    return None


def gurobi_cloud_params() -> dict:
    """Gurobi Cloud parameters from the environment or gurobi_cloud.json ({} = local licence)."""
    env = {k: os.environ.get(v) for k, v in (("CloudAccessID", "GUROBI_CLOUD_ACCESS_ID"),
                                             ("CloudSecretKey", "GUROBI_CLOUD_SECRET_KEY"),
                                             ("CloudPool", "GUROBI_CLOUD_POOL"))}
    if env["CloudAccessID"] and env["CloudSecretKey"]:
        print("--- Gurobi Cloud credentials: from environment variables", flush=True)
        return {k: v for k, v in env.items() if v} | {"CSTLSInsecure": int(os.environ.get("GUROBI_CLOUD_TLS_INSECURE", 0))}
    path = find_gurobi_cloud_file()
    if path is None:
        print(f"--- Gurobi Cloud credentials: none found (no environment variables, no {GUROBI_CLOUD_FILE}"
              " or .json.txt), using the local Gurobi licence", flush=True)
        return {}
    try:
        params = json.loads(path.read_text(encoding="utf-8-sig"))  # utf-8-sig: Notepad may add a BOM
    except json.JSONDecodeError as e:
        raise SystemExit(f"{path} is not valid JSON ({e}). It should look like "
                         '{"CloudAccessID": "...", "CloudSecretKey": "...", "CloudPool": "...", "CSTLSInsecure": 0}')
    missing = [k for k in ("CloudAccessID", "CloudSecretKey") if not params.get(k)]
    if missing:
        raise SystemExit(f"{path} is missing {missing}")
    print(f"--- Gurobi Cloud credentials: from {path}", flush=True)
    return params


def gurobi_env():
    """One Gurobi environment (cloud session) shared by every solve in this run."""
    global _GUROBI_ENV
    if _GUROBI_ENV is None:
        import gurobipy as gp

        params = gurobi_cloud_params()
        print(f"--- starting Gurobi {'Cloud (pool ' + str(params.get('CloudPool', 'default')) + ')' if params else 'with the local licence'}", flush=True)
        _GUROBI_ENV = gp.Env(params={"OutputFlag": 0, **params})
    return _GUROBI_ENV


def close_gurobi_env():
    global _GUROBI_ENV
    if _GUROBI_ENV is not None:
        _GUROBI_ENV.dispose()
        _GUROBI_ENV = None


class _HiGHSWarm(pulp.HiGHS):
    """HiGHS (highspy) that starts from the variables' current values (``setInitialValue``)."""

    def callSolver(self, lp):
        import highspy

        sol = highspy.HighsSolution()
        sol.col_value = [float(v.varValue or 0.0) for v in lp.variables()]  # same order as the columns
        sol.value_valid = True
        lp.solverModel.setSolution(sol)
        super().callSolver(lp)


def _solve(prob: pulp.LpProblem, time_limit: float, gap: float, msg: bool, warm_start: bool = False):
    """Solve with the configured solver; return (status text, best bound).

    ``warm_start=True`` hands the solver the variables' current values as a first solution.
    """
    if _SOLVER == "gurobi":
        solver = pulp.GUROBI(msg=msg, timeLimit=time_limit, gapRel=gap, env=gurobi_env(), OutputFlag=int(msg), warmStart=warm_start)
        prob.solve(solver)
        m = prob.solverModel
        status = {2: "Optimal", 9: "Time limit reached", 3: "Infeasible", 5: "Unbounded"}.get(m.Status, f"Gurobi status {m.Status}")
        obj = pulp.value(prob.objective)
        bound = obj - m.MIPGap * abs(obj) if m.SolCount and m.IsMIP else obj
        m.dispose()
        return status, bound
    if _SOLVER != "highs":
        raise ValueError(f"SOLVER must be 'highs' or 'gurobi', not {_SOLVER!r}")
    solver = (_HiGHSWarm if warm_start else pulp.HiGHS)(msg=msg, timeLimit=time_limit, threads=1, gapRel=gap, **({} if msg else {"log_to_console": False, "output_flag": False}))
    prob.solve(solver)
    hs = prob.solverModel
    # PuLP passes the objective constant to HiGHS as an offset, so the bound is comparable
    return hs.modelStatusToString(hs.getModelStatus()), hs.getInfo().mip_dual_bound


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


def plan_orders(forecast, on_hand, arrivals, L: int, cost, safety_stock: float, ss_penalty: float, time_limit: float,
                order_today: bool = True, gap: float = 1e-4, tight: bool = True, msg: bool = False, hard_floor: bool = False,
                min_fill: float | None = None):
    """Solve the lot-sizing MIP over ``len(forecast)`` days.

    Returns ``(q, info)``: ``q[j]`` is the planned order placed ``j`` days from now
    (arriving ``j + L`` days from now), ``info`` has the objective, solver status and gap.

    ``tight=True`` adds the facility-location reformulation of lot sizing: ``x[j,k]`` is
    the part of order ``j`` used for day ``k``'s demand (``x[j,k] <= forecast_k * y_j``),
    ``z_k`` the part served from stock already on hand or in transit (oldest first), and
    ``e_j`` what is left of order ``j`` at the end. Any plan splits this way, so the
    optimum is unchanged, but the LP relaxation is much tighter than ``q_j <= M y_j``
    alone and the gap closes far faster.

    ``hard_floor=True`` (needs ``on_hand >= safety_stock``) plans stock never below the
    safety stock instead of pricing the shortfall. The safety stock is then a reserve
    taken from the opening stock, and only stock above it serves demand
    (``sum z <= known stock - SS``), which keeps the reformulation tight.

    ``min_fill``: meet at least this share of the forecast on the days an order placed in
    this solve can still reach (from day ``L``, or ``L + 1`` if ``order_today`` is False).
    """
    hard_floor = hard_floor and safety_stock > 0 and on_hand >= safety_stock
    H = len(forecast)
    h, K, p = float(cost.holding_cost_per_unit_day), float(cost.ordering_cost), float(cost.stockout_cost_per_unit)
    prob = pulp.LpProblem("plan", pulp.LpMinimize)
    nj = max(H - L + 1, 1)  # orders that can arrive inside the horizon
    # tight big-M: an order never needs to exceed the demand left after it lands plus the floor
    tail = np.concatenate([np.cumsum(np.asarray(forecast, float)[::-1])[::-1], [0.0]])
    Mj = [float(tail[min(j + L - 1, H)]) + safety_stock + 1 for j in range(nj)]
    q = [pulp.LpVariable(f"q{j}", 0, Mj[j]) for j in range(nj)]
    y = [pulp.LpVariable(f"y{j}", cat="Binary") for j in range(nj)]
    I = [pulp.LpVariable(f"I{k}", 0) for k in range(1, H + 1)]
    u = [pulp.LpVariable(f"u{k}", 0, float(forecast[k - 1])) for k in range(1, H + 1)]
    v = [pulp.LpVariable(f"v{k}", 0) for k in range(1, H + 1)]
    for j in range(nj):
        prob += q[j] <= Mj[j] * y[j]
    if min_fill is not None:
        k0 = L + (0 if order_today else 1)
        reach = [k for k in range(max(k0, 1), H + 1)]
        if reach:
            prob += pulp.lpSum(u[k - 1] for k in reach) <= (1 - min_fill) * float(sum(forecast[k - 1] for k in reach))
    if not order_today:
        prob += y[0] == 0
    for k in range(1, H + 1):
        prev = I[k - 2] if k > 1 else on_hand
        inflow = arrivals[k - 1] + (q[k - L] if 0 <= k - L < nj else 0)
        prob += I[k - 1] == prev + inflow - (float(forecast[k - 1]) - u[k - 1])
        if hard_floor:
            prob += I[k - 1] >= safety_stock
            prob += v[k - 1] == 0
        elif safety_stock > 0:
            prob += I[k - 1] + v[k - 1] >= safety_stock
    if tight:
        f = np.asarray(forecast, float)
        x = {}
        for j in range(nj):
            for k in range(j + L, H + 1):  # order j lands on day j + L
                if f[k - 1] > 0:
                    x[j, k] = pulp.LpVariable(f"x{j}_{k}", 0, f[k - 1])
                    prob += x[j, k] <= f[k - 1] * y[j]
        e = [pulp.LpVariable(f"e{j}", 0) for j in range(nj)]
        z = [pulp.LpVariable(f"z{k}", 0) for k in range(1, H + 1)]
        by_order = {j: [] for j in range(nj)}
        by_day = {k: [] for k in range(1, H + 1)}
        for (j, k), var in x.items():
            by_order[j].append(var)
            by_day[k].append(var)
        for j in range(nj):
            prob += q[j] == pulp.lpSum(by_order[j]) + e[j]
        known = on_hand + np.cumsum(np.asarray(arrivals, float)[:H]) - (safety_stock if hard_floor else 0.0)
        for k in range(1, H + 1):
            prob += f[k - 1] - u[k - 1] == pulp.lpSum(by_day[k]) + z[k - 1]
            prob += pulp.lpSum(z[:k]) <= float(known[k - 1])
    prob += pulp.lpSum(h * I[k] + p * u[k] + ss_penalty * v[k] for k in range(H)) + pulp.lpSum(K * yy for yy in y)
    status, bound = _solve(prob, time_limit, gap, msg)
    # sol_status 0: the solver stopped (e.g. at the time limit) before finding any plan; HiGHS then reports zeros
    if "infeasible" in status.lower() or prob.sol_status == pulp.LpSolutionNoSolutionFound or not all(v.value() is not None for v in y):
        raise RuntimeError(f"planning MIP found no solution: {status} (raise the time limit?)")
    plan = np.array([round(q[j].value()) if y[j].value() > 0.5 else 0.0 for j in range(nj)], dtype=float)
    obj = pulp.value(prob.objective)
    solution = {  # day k = 1..H after the planning day; order j is placed j days after it
        "y": np.array([round(y[j].value()) for j in range(nj)]),
        "q": np.array([q[j].value() if y[j].value() > 0.5 else 0.0 for j in range(nj)]),  # unrounded
        "I": np.array([I[k].value() for k in range(H)]),
        "u": np.array([u[k].value() for k in range(H)]),
        "v": np.array([v[k].value() or 0.0 for k in range(H)]),  # None when unused (no floor and zero penalty)
    }
    return plan, {"objective": obj, "bound": bound, "gap": (obj - bound) / obj if obj else 0.0, "status": status, "solution": solution}


def plan_order(forecast, on_hand, arrivals, L: int, cost, safety_stock: float, ss_penalty: float, time_limit: float,
               min_fill: float | None = None):
    """Rolling use: solve over the horizon, return only today's order quantity and the planned cost."""
    plan, info = plan_orders(forecast, on_hand, arrivals, L, cost, safety_stock, ss_penalty, time_limit, min_fill=min_fill)
    return plan[0], info["objective"]


def replay_fixed_orders(demand: np.ndarray, orders: np.ndarray, lead_times: np.ndarray, init: float) -> SimResult:
    """Place ``orders[t]`` at the end of day ``t`` whatever happens; serve actual demand."""
    n = len(demand)
    met, unmet, inv, receipts = (np.zeros(n) for _ in range(4))
    arrivals = np.zeros(n + int(lead_times.max()) + 1)
    on_hand = float(init)
    for t in range(n):
        receipts[t] = arrivals[t]
        on_hand += arrivals[t]
        met[t] = min(on_hand, demand[t])
        unmet[t] = demand[t] - met[t]
        on_hand -= met[t]
        inv[t] = on_hand
        if orders[t] > 0:
            arrivals[t + int(lead_times[t])] += orders[t]
    return SimResult(np.asarray(demand, float), met, unmet, inv, np.asarray(orders, float), receipts)


def forecast_from_origin(y: pd.Series, n: int, model: str = FORECAST_MODEL) -> np.ndarray:
    """Forecast of the first ``n`` days of 2022 made at the end of 31 Dec 2021 (no 2022 data)."""
    dates, values = y.index, y.to_numpy(dtype=float)
    start = ev.split_index(dates, VALIDATION_START)
    m = model_class(model)().fit(values[:start], dates[:start])
    # only data before ``start`` is used for row 0; the rest of the series is never read for it
    F = m.rolling_forecast(values[: start + 1], dates[: start + 1], start, n)
    return np.clip(F[0], 0, None)


def run_site(demand: np.ndarray, F: np.ndarray, lead_times: np.ndarray, L_mean: int, init: float, cost, safety_stock: float, ss_penalty: float, time_limit: float,
             min_fill: float | None = None):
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
        qty, _ = plan_order(F[t], on_hand, expected, L_mean, cost, safety_stock, ss_penalty, time_limit, min_fill)
        if qty > 0:
            orders[t] = qty
            in_transit.append((t, qty, t + int(lead_times[t])))
            arrivals_actual[t + int(lead_times[t])] += qty
    return SimResult(demand, met, unmet, inv, orders, receipts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizon", type=int, default=ROLLING_HORIZON, help="rolling planning horizon in days")
    ap.add_argument("--service-level", type=float, default=0.95, help="for the safety-stock floor (default 0.95)")
    ap.add_argument("--ss-penalty", type=float, help="cost per unit-day below safety stock (default: the lost-sales cost)")
    ap.add_argument("--min-fill-rate", type=float, default=MIN_FILL_RATE,
                    help="meet at least this share of forecast demand in every MIP (default: none, only priced by the lost-sales cost)")
    ap.add_argument("--no-safety-stock", action="store_true", help="only run the variant without a safety-stock floor")
    ap.add_argument("--time-limit", type=float, default=ROLLING_TIME_LIMIT, help="seconds per daily MIP (rolling)")
    ap.add_argument("--mode", choices=["rolling", "whole-year", "whole year", "both"], default=MODE, help="whole-year: only the one-shot MIP over all of 2022")
    ap.add_argument("--whole-year-time-limit", type=float, default=TIME_LIMIT, help="seconds per whole-year MIP")
    ap.add_argument("--whole-year-gap", type=float, default=GAP, help="relative optimality gap for the whole-year MIP")
    ap.add_argument("--parallel", action=argparse.BooleanOptionalAction, default=PARALLEL, help="solve whole-year MIPs 3 at a time")
    ap.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=VERBOSE, help="show HiGHS logs (sequential only)")
    ap.add_argument("--sites", nargs="+", default=SITES, help="sites (W1), or one product of a site (S34/B6570)")
    ap.add_argument("--solver", choices=["highs", "gurobi"], default=SOLVER)
    ap.add_argument("--lead-times", type=Path, default=LEAD_TIMES_CSV)
    ap.add_argument("--costs", type=Path, default=COSTS_CSV)
    ap.add_argument("--initial-inventory", type=Path, default=INITIAL_INVENTORY_CSV)
    ap.add_argument("--out", type=Path, default=OUT_DIR_MIP)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    global _SOLVER
    _SOLVER = args.solver
    if args.solver == "gurobi" and args.parallel:
        print("--- PARALLEL is ignored with Gurobi: one Gurobi session solves the MIPs one after another", flush=True)
        args.parallel = False
    try:
        return _main(args)
    finally:
        close_gurobi_env()


def _main(args):

    panel = load_demand()
    lt, costs, init_all = load_lead_times(args.lead_times), load_costs(args.costs), load_initial_inventory(args.initial_inventory)
    sim = panel.loc[SIM_START:]
    modes = ["rolling", "whole year"] if args.mode == "both" else [args.mode.replace("-", " ")]
    variants = [(m, use_ss) for m in modes for use_ss in ([False] if args.no_safety_stock else SAFETY_STOCK_VARIANTS)]
    label = lambda m, use_ss: ("MIP" if m == "rolling" else "MIP whole year") + (" + safety stock" if use_ss else "")  # noqa: E731

    sites = {}
    for i, series in enumerate(panel.columns):
        site, product = series.split("/")
        if args.sites and not {site, series} & set(args.sites):
            continue
        mean_lt, std_lt = float(lt.loc[series, "lead_time_mean_days"]), float(lt.loc[series, "lead_time_std_days"])
        cost = costs.loc[series]
        design = panel.loc[panel.index < SIM_START, series].to_numpy()
        # same streams as simulation.run, so the 2022 lead-time draws are the ones the policies saw
        rng = np.random.default_rng([args.seed, i])
        L_draws = sample_lead_times(mean_lt, std_lt, policy_run.N_DRAWS, rng)
        sites[series] = dict(
            site=site, product=product, cost=cost, init=float(init_all[series]), L_mean=max(int(round(mean_lt)), 1),
            ss=max(demand_quantile_over(design, L_draws, args.service_level, rng) - design.mean() * mean_lt, 0.0),
            ss_penalty=float(cost.stockout_cost_per_unit) if args.ss_penalty is None else args.ss_penalty,
            lead_times=sample_lead_times(mean_lt, std_lt, len(sim), np.random.default_rng([args.seed, i, 1])),
            demand=sim[series].to_numpy(),
        )

    # whole-year plans: one MIP per site and variant (3 at a time if --parallel)
    pool = ProcessPoolExecutor(max_workers=3) if args.parallel else None
    jobs = {}

    def whole_year_job(series, use_ss):
        c = sites[series]
        call = (forecast_from_origin(panel[series], len(sim)), c["init"], np.zeros(len(sim)), c["L_mean"], c["cost"],
                c["ss"] if use_ss else 0.0, c["ss_penalty"], args.whole_year_time_limit, False, args.whole_year_gap)
        kw = {"msg": args.verbose and not args.parallel, "hard_floor": True, "min_fill": args.min_fill_rate}
        print(f"--- solving {series} {label('whole year', use_ss)} (time limit {args.whole_year_time_limit:g} s, gap {args.whole_year_gap:.1%})", flush=True)
        return pool.submit(plan_orders, *call, **kw) if pool else plan_orders(*call, **kw)

    if pool:
        for series in sites:
            for m, use_ss in variants:
                if m == "whole year":
                    jobs[(series, use_ss)] = whole_year_job(series, use_ss)

    frames, order_rows, summary, solution_rows = [], [], [], []
    for series, c in sites.items():
        F = rolling_forecasts(panel[series], args.horizon) if "rolling" in modes else None
        for m, use_ss in variants:
            name = label(m, use_ss)
            info = {}
            if m == "rolling":
                r = run_site(c["demand"], F, c["lead_times"], c["L_mean"], c["init"], c["cost"], c["ss"] if use_ss else 0.0,
                             c["ss_penalty"], args.time_limit, args.min_fill_rate)
            else:
                plan, info = jobs[(series, use_ss)].result() if pool else whole_year_job(series, use_ss)
                sol = info["solution"]
                n = len(sim)
                # Date row t: order placed at the end of day t is plan index j = t + 1; I_t, u_t are day k = t + 1
                pad = lambda a: np.concatenate([a[1:], np.zeros(max(n - len(a) + 1, 0))])[:n]  # noqa: E731
                F0 = forecast_from_origin(panel[series], n)
                solution_rows.append(pd.DataFrame({
                    "Site": c["site"], "Product": c["product"], "Variant": name, "Date": sim.index.strftime("%Y-%m-%d"),
                    "Forecast": F0.round(2), "Order (y_t)": pad(sol["y"]).astype(int), "q_t": pad(sol["q"]),
                    "Arrival (q_{t-L})": np.concatenate([np.zeros(c["L_mean"] - 1), sol["q"]])[:n],
                    "I_t": sol["I"].round(2), "u_t": sol["u"].round(2), "SS shortfall (v_t)": sol["v"].round(2),
                }))
                orders = np.zeros(len(sim))
                orders[: len(plan) - 1] = plan[1:]  # plan[j] is placed at the end of 2022 day j - 1 (plan[0] = 31 Dec, not allowed)
                r = replay_fixed_orders(c["demand"], orders, c["lead_times"], c["init"])
            lead_times = c["lead_times"]
            keys = {"Site": c["site"], "Product": c["product"], "Policy": name, "s": None, "Q": None, "S": None, "R": None}
            frames.append(pd.DataFrame({**keys, "Date": sim.index.strftime("%Y-%m-%d"), "Demand": c["demand"],
                                        "Demand Met": r.met, "Demand Unmet": r.unmet, "Inventory": r.inventory}))
            for t in np.flatnonzero(r.orders):
                order_rows.append({"Site": c["site"], "Product": c["product"], "Policy": name, "Order Date": sim.index[t].strftime("%Y-%m-%d"),
                                   "Quantity": r.orders[t], "Lead Time (days)": int(lead_times[t]),
                                   "Arrival Date": (sim.index[t] + pd.Timedelta(days=int(lead_times[t]))).strftime("%Y-%m-%d")})
            s = policy_run.summarize(r, None, c["cost"])
            summary.append({**keys, "safety_stock_floor": c["ss"] if use_ss else 0.0, **s,
                            "planned_cost": info.get("objective"), "mip_status": info.get("status"), "mip_gap": info.get("gap")})
            extra = f", MIP {info['status']} gap {info['gap']:.2%}, planned cost {info['objective']:,.0f}" if info else ""
            print(f"{series} {name}: fill {s['fill_rate']:.1%}, avg inv {s['avg_inventory']:,.0f}, orders {s['orders']}, cost {s['total_cost']:,.0f}{extra}", flush=True)
    if pool:
        pool.shutdown()

    args.out.mkdir(parents=True, exist_ok=True)
    mip = pd.concat(frames, ignore_index=True)[OUTPUT_COLUMNS]
    mip.round(2).to_csv(args.out / "mip_simulation.csv", index=False)
    pd.DataFrame(order_rows).to_csv(args.out / "mip_orders.csv", index=False)
    if solution_rows:
        pd.concat(solution_rows, ignore_index=True).to_csv(args.out / "mip_solution_whole_year.csv", index=False)
    msum = pd.DataFrame(summary)

    # comparison with the policies (re-run them so the inputs are identical)
    pol_out, pol_sum = policy_run.main(["--out", str(args.out), "--costs", str(args.costs), "--lead-times", str(args.lead_times),
                                        "--initial-inventory", str(args.initial_inventory), "--seed", str(args.seed)])
    pol_out, pol_sum = keep_sites(pol_out, args.sites), keep_sites(pol_sum, args.sites)
    allsim = pd.concat([pol_out, mip.astype({c: pol_out[c].dtype for c in ("s", "Q", "S", "R")})], ignore_index=True)
    allsim.round(2).to_csv(args.out / "all_strategies_simulation.csv", index=False)
    comp = pd.concat([pol_sum, msum], ignore_index=True)
    comp.round(4).to_csv(args.out / "strategy_summary.csv", index=False)
    write_markdown(comp, args, init_all, sim.index[-1])
    if solution_rows:
        print("--- to put this plan in results_model.csv and results_simulation_*.csv, run python -m simulation.results_tables"
              " (simulation.stochastic_mip also does it)", flush=True)
    return mip, comp


def write_markdown(comp: pd.DataFrame, args, init_all, last_day: pd.Timestamp):
    comp = label_sites(comp)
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
    w = comp[comp.mip_status.notna()] if "mip_status" in comp else comp.iloc[:0]
    whole_note = ("Solver result per site and variant: " + "; ".join(
        f"{r.Site} {r.Policy.replace('MIP whole year', '').strip(' +') or 'no floor'}: {r.mip_status}, gap {r.mip_gap:.1%}"
        for r in w.itertuples()) + ".") if len(w) else ""
    (args.out / "MIP.md").write_text(
        "<!-- generated by python -m simulation.mip_planner; do not edit -->\n"
        f"# Free-form ordering MIP vs the three policies, {SIM_LABEL}\n\n"
        f"**MIP whole year**: one MIP per site solved once over all of {SIM_LABEL} (1 {pd.Timestamp(SIM_START):%b} to {last_day.day} {last_day:%b}) with the forecast made at the "
        f"end of {TRAIN_END_LABEL} from {TRAIN_LABEL} data only, projected over the whole period, and the average lead time. Its order plan "
        "is executed unchanged. With safety stock, the plan never goes below the safety stock (a hard floor). " + whole_note + "\n\n"
        f"**MIP (rolling)**: every day the MIP plans orders for the next {args.horizon} days from the `{FORECAST_MODEL}` forecast made that day "
        "and the average lead time, and places only today's order (rolling horizon). Orders then arrive after the random lead "
        f"time that the policies also got on that day, and actual {SIM_LABEL} demand is served; unmet demand is lost. "
        f"Opening stock {init_note}. Costs are in `{DATASET}/data/inventory_costs.csv`. "
        "\"MIP\" only prices lost forecast demand; \"MIP + safety stock\" also keeps a soft floor"
        + (f" ({ss_note} units, {TRAIN_LABEL}-based, {args.service_level:.0%})" if ss_note else "") + "."
        + (f" Every MIP also meets at least {args.min_fill_rate:.1%} of the forecast demand it can still reach."
           if getattr(args, "min_fill_rate", None) is not None else "") + "\n\n"
        "## All sites\n\n" + _md(tot) + "\n\n## Total cost per site\n\n" + _md(per)
        + "\n\n## Fill rate per site\n\n" + _md(fill) + "\n"
    )


if __name__ == "__main__":
    main()
