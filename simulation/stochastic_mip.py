"""Two-stage stochastic ordering MIP per site: one order plan that does well across all scenarios.

    python -m simulation.stochastic_mip                         # every site, 50 scenarios, 300 s per site
    python -m simulation.stochastic_mip --sites W1 --time-limit 60
    python -m simulation.stochastic_mip --min-fill-rate 0.97    # also require 97% fill over all scenarios together
    python -m simulation.stochastic_mip --min-fill-rate 0.97 --fill-rate-mode per-scenario   # ... in every scenario
    DEMAND_DATASET=synthetic python -m simulation.stochastic_mip --parallel

Same idea as "MIP whole year" in :mod:`simulation.mip_planner` (one plan for all of
2022, decided at the end of 31 Dec 2021 and executed unchanged), but instead of one
forecast and the average lead time, the MIP sees the 50 demand and lead-time
scenarios from :mod:`forecasting.scenarios` (``<dataset>/data/scenarios_training.csv``).

* **First stage** (shared by every scenario, decided now): for each day ``t`` of 2022,
  ``y_t`` (1 = place an order at the end of day ``t``) and ``q_t`` (its quantity).
* **Second stage** (one copy per scenario ``s``, the consequence of the plan): end-of-day
  stock ``I_{s,t}`` and lost demand ``u_{s,t}``. The order placed on day ``t`` lands at
  the start of day ``t + L_{s,t}``, where ``L_{s,t}`` is that scenario's lead time.

::

    min  K * sum_t y_t  +  (1/N) sum_s sum_t ( h * I_{s,t} + p * u_{s,t} )
    s.t. I_{s,t} = I_{s,t-1} + sum_{j : j + L_{s,j} = t} q_j - d_{s,t} + u_{s,t}   (every s, t)
         0 <= u_{s,t} <= d_{s,t},  I_{s,t} >= 0,  I_{s,-1} = opening stock
         0 <= q_t <= M_t * y_t,  y_t binary
         optional, "average":      sum_s sum_t u_{s,t} <= (1 - fill) * sum_s sum_t d_{s,t}   (one constraint)
                   "per-scenario": sum_t u_{s,t} <= (1 - fill) * sum_t d_{s,t}               (every s)

Unmet demand is lost (as in the simulation), ``h``, ``K``, ``p`` come from
``<dataset>/data/inventory_costs.csv`` and the opening stock from ``<dataset>/data/initial_inventory.csv``.
``M_t`` is the most any scenario demands in the ``MAX_COVER_DAYS`` (60) days after the
order; if an order reaches it, the site is solved again with twice the days.

The objective is the **expected** cost over the scenarios. With ``--min-fill-rate`` the plan
must also reach that fill rate: by default over all scenarios together (``--fill-rate-mode
average``: total demand met / total demand, so a bad scenario can be offset by good ones),
or in every single scenario (``per-scenario``: a worst case, which costs far more stock).

How the plan is judged, all with the same costs:

* **in sample**: the MIP's own expected cost over the 50 scenarios it was built on;
* **hold-out**: ``EVAL_SCENARIOS`` (200) fresh scenarios from the same generator with
  another seed, never seen by the MIP. The plan is replayed on each, next to the three
  policies of :mod:`simulation.run` (same 2021-based parameters) and the deterministic
  "MIP whole year" plans (read from ``<dataset>/results/details/simulation/mip_solution_whole_year.csv``
  when it is there). This is the fair comparison: in-sample cost flatters the MIP;
* **actual 2022**: one replay against real demand with the same lead-time draws as the
  policies and the other MIPs.

Outputs in ``<dataset>/results/details/stochastic/``:
``stochastic_orders.csv`` (the plan), ``stochastic_solution.csv`` (per day: order, and
the stock and lost demand across scenarios: mean, P5, P95), ``stochastic_simulation.csv``
(replay on actual 2022, same columns as ``policy_simulation.csv``), ``holdout_costs.csv``
(cost per hold-out scenario and strategy), ``stochastic_summary.csv`` and ``STOCHASTIC.md``.
The run ends by rebuilding the four result tables in ``<dataset>/results/``
(:mod:`simulation.results_tables`): this plan and the deterministic one, on the point
forecast, every training and testing scenario and actual 2022, with costs.
"""
from __future__ import annotations

import argparse
import time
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
from forecasting import scenarios as scen
from forecasting.data import (
    DATASET,
    DEFAULT_SITES,
    DETAILS_DIR,
    RESULTS_DIR,
    SIM_END,
    SIM_LABEL,
    TRAIN_END_LABEL,
    TRAIN_LABEL,
    load_demand,
)
from forecasting.run_validation import VALIDATION_START, _md
from forecasting.safety_stock import LEAD_TIMES_CSV, load_lead_times, sample_lead_times

from . import mip_planner
from .mip_planner import replay_fixed_orders
from .policies import POLICIES, simulate
from .run import (
    COSTS_CSV,
    INITIAL_INVENTORY_CSV,
    OUTPUT_COLUMNS,
    SIM_START,
    choose_parameters,
    label_sites,
    load_costs,
    load_initial_inventory,
)

# =============================================================================
# CONFIG: used when you run this file with no arguments (e.g. PyCharm's Run button).
# Command-line arguments, if given, override these values.
# =============================================================================
SITES = DEFAULT_SITES        # W1-W5, or SYNTHETIC_SITES of forecasting/data.py; or a list such as ["W1", "W3"]
N_SCENARIOS = None           # None = every scenario in the file (50), or fewer for a quick run
TIME_LIMIT = 300             # seconds per site
GAP = 0.005                  # stop when proven within this relative gap (0.5%)
MIN_FILL_RATE = None         # e.g. 0.97 = require 97% fill rate; None = expected cost only
FILL_RATE_MODE = "average"   # "average": over all scenarios together; "per-scenario": in every scenario
MAX_COVER_DAYS = 60          # big-M: an order never exceeds the most demand any scenario has in this many days
EVAL_SCENARIOS = 200         # fresh hold-out scenarios per site for the out-of-sample check (0 = skip)
EVAL_SEED = 2023             # their seed (the MIP's scenarios use 2022)
WARM_START = True            # start from the best deterministic "MIP whole year" plan, if it was solved
PARALLEL = False             # True = solve 3 sites at a time (solver logs hidden)
VERBOSE = False              # True = show the HiGHS log (only when PARALLEL is False)
SOLVER = "highs"             # "highs" or "gurobi" (credentials as in simulation/mip_planner.py)
SCENARIOS_CSV = scen.SCENARIOS_CSV
DETERMINISTIC_CSV = DETAILS_DIR / "simulation" / "mip_solution_whole_year.csv"
OUT_DIR = DETAILS_DIR / "stochastic"
# =============================================================================

LABEL = "Stochastic MIP"


def load_scenarios(path: Path, series: str, n_days: int, n_scenarios: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``D[s, t]`` demand and ``L[s, t]`` lead time of an order placed on day ``t``, for the first ``n_days`` of 2022."""
    site, product = series.split("/")
    sc = pd.read_csv(path, dtype={"Site": str, "Product": str})
    sc = sc[(sc.Site == site) & (sc.Product == product)]
    if sc.empty:
        raise SystemExit(f"no scenarios for {series} in {path} (run python -m forecasting.scenarios)")
    if n_scenarios:
        sc = sc[sc.scenario.isin(sorted(sc.scenario.unique())[:n_scenarios])]
    dates = pd.date_range(SIM_START, periods=n_days, freq="D").strftime("%Y-%m-%d")
    D = sc.pivot(index="scenario", columns="date", values="demand").reindex(columns=dates)
    L = sc.pivot(index="scenario", columns="date", values="lead_time_days").reindex(columns=dates)
    if D.isna().any().any():
        raise SystemExit(f"scenarios for {series} do not cover {dates[0]} to {dates[-1]}")
    return D.to_numpy(float), L.to_numpy(int)


def holdout_scenarios(history: pd.Series, mean_lt: float, std_lt: float, n: int, n_days: int, seed: int):
    """Fresh scenarios from the same generator (2021 data only), as in :func:`forecasting.scenarios.main`."""
    rng = np.random.default_rng(seed)
    dates22 = pd.date_range(SIM_START, SIM_END, freq="D")
    _, D, _ = scen.scenarios_for_series(history, dates22, n, rng, scen.SEASONAL_SHAPE)
    L = sample_lead_times(mean_lt, std_lt, D.size, rng).reshape(D.shape)
    return np.round(D[:, :n_days]).astype(float), L[:, :n_days].astype(int)


def solve_stochastic(D: np.ndarray, L: np.ndarray, init: float, cost, time_limit: float, gap: float = GAP,
                     min_fill: float | None = None, max_cover_days: int = MAX_COVER_DAYS, msg: bool = False,
                     starts: list[np.ndarray] | None = None, fill_mode: str = FILL_RATE_MODE):
    """Solve the two-stage MIP. Returns ``(orders, info)``.

    ``orders[t]`` is the quantity to order at the end of day ``t`` (0 = none); ``info`` has
    the objective (expected cost), bound, gap, status, the per-scenario stock ``I`` and
    lost demand ``u`` (arrays ``N x n``) and how many orders reached their big-M.

    ``min_fill`` with ``fill_mode`` "average" bounds total lost demand over all scenarios by
    ``(1 - min_fill)`` x total demand; "per-scenario" applies that bound to every scenario.

    ``starts``: candidate order plans (same shape as ``orders``), e.g. the deterministic
    plans. The cheapest one on these scenarios that fits the model is handed to the solver
    as its first solution, so the result is never worse than it on these scenarios.
    """
    N, n = D.shape
    h, K, p = float(cost.holding_cost_per_unit_day), float(cost.ordering_cost), float(cost.stockout_cost_per_unit)
    if fill_mode not in ("average", "per-scenario"):
        raise ValueError(f"fill_mode must be 'average' or 'per-scenario', not {fill_mode!r}")
    prob = pulp.LpProblem("stochastic_plan", pulp.LpMinimize)
    cs = np.concatenate([np.zeros((N, 1)), np.cumsum(D, axis=1)], axis=1)
    # an order placed at the end of day t serves days t+1 onwards
    M = [float((cs[:, min(t + 1 + max_cover_days, n)] - cs[:, t + 1]).max()) + 1 for t in range(n)]
    ordered = [t for t in range(n - 1) if M[t] > 1 and (t + L[:, t]).min() < n]  # can land before the end
    q = {t: pulp.LpVariable(f"q{t}", 0, M[t]) for t in ordered}
    y = {t: pulp.LpVariable(f"y{t}", cat="Binary") for t in ordered}
    for t in ordered:
        prob += q[t] <= M[t] * y[t]
    I = [[pulp.LpVariable(f"I{s}_{t}", 0) for t in range(n)] for s in range(N)]
    u = [[pulp.LpVariable(f"u{s}_{t}", 0, float(D[s, t])) for t in range(n)] for s in range(N)]
    for s in range(N):
        arrivals = {t: [] for t in range(n)}
        for j in ordered:
            if j + L[s, j] < n:
                arrivals[j + L[s, j]].append(q[j])
        for t in range(n):
            prev = I[s][t - 1] if t else float(init)
            prob += I[s][t] == prev + pulp.lpSum(arrivals[t]) - float(D[s, t]) + u[s][t]
        if min_fill is not None and fill_mode == "per-scenario":
            prob += pulp.lpSum(u[s]) <= (1 - min_fill) * float(D[s].sum())
    if min_fill is not None and fill_mode == "average":
        prob += pulp.lpSum(u[s][t] for s in range(N) for t in range(n)) <= (1 - min_fill) * float(D.sum())
    prob += K * pulp.lpSum(y.values()) + (1.0 / N) * pulp.lpSum(h * I[s][t] + p * u[s][t] for s in range(N) for t in range(n))
    start = _best_start(starts or [], D, L, init, cost, ordered, M, min_fill, fill_mode)
    if start is not None:
        o, runs = start
        for t in ordered:
            q[t].setInitialValue(o[t])
            y[t].setInitialValue(1 if o[t] > 0 else 0)
        for s, r in enumerate(runs):
            for t in range(n):
                I[s][t].setInitialValue(r.inventory[t])
                u[s][t].setInitialValue(r.unmet[t])
    status, bound = mip_planner._solve(prob, time_limit, gap, msg, warm_start=start is not None)
    # sol_status 0: the solver stopped (e.g. at the time limit) before finding any plan; HiGHS then reports zeros
    if "infeasible" in status.lower() or prob.sol_status == pulp.LpSolutionNoSolutionFound or any(v.value() is None for v in y.values()):
        raise RuntimeError(f"stochastic MIP found no solution: {status} (raise the time limit?)")
    orders = np.zeros(n)
    for t in ordered:
        if y[t].value() > 0.5:
            orders[t] = round(q[t].value())
    obj = pulp.value(prob.objective)
    info = {
        "objective": obj, "bound": bound, "gap": (obj - bound) / obj if obj else 0.0, "status": status,
        "I": np.array([[v.value() for v in row] for row in I]), "u": np.array([[v.value() for v in row] for row in u]),
        "at_big_m": int(sum(orders[t] >= M[t] - 1 for t in ordered)),
    }
    return orders, info


def _best_start(starts, D, L, init, cost, ordered, M, min_fill, fill_mode=FILL_RATE_MODE):
    """The cheapest candidate plan that the model accepts, with its replay on every scenario."""
    best, best_cost = None, np.inf
    allowed = np.zeros(D.shape[1], bool)
    allowed[ordered] = True
    for o in starts:
        o = np.where(allowed[: len(o)], np.round(o), 0.0)
        o = np.concatenate([o, np.zeros(D.shape[1] - len(o))])[: D.shape[1]]
        if any(o[t] > M[t] for t in ordered):
            continue
        runs = [replay_fixed_orders(D[s], o, L[s], init) for s in range(len(D))]
        if min_fill is not None:
            if fill_mode == "per-scenario":
                fill = min(r.met.sum() / max(r.demand.sum(), 1e-9) for r in runs)
            else:
                fill = sum(r.met.sum() for r in runs) / max(sum(r.demand.sum() for r in runs), 1e-9)
            if fill < min_fill:
                continue
        c = np.mean([cost_of(r, cost)["total"] for r in runs])
        if c < best_cost:
            best, best_cost = (o, runs), c
    return best


def cost_of(r, cost) -> dict:
    h, K, p = float(cost.holding_cost_per_unit_day), float(cost.ordering_cost), float(cost.stockout_cost_per_unit)
    hold, order, lost = h * r.inventory.sum(), K * int((r.orders > 0).sum()), p * r.unmet.sum()
    return {"holding": hold, "ordering": order, "lost_sales": lost, "total": hold + order + lost,
            "fill_rate": r.met.sum() / r.demand.sum() if r.demand.sum() else 1.0, "orders": int((r.orders > 0).sum()),
            "avg_inventory": r.inventory.mean(), "stockout_days": int((r.unmet > 0).sum())}


def deterministic_plans(path: Path, site: str, product: str, n: int) -> dict[str, np.ndarray]:
    """The "MIP whole year" order plans (orders[t] placed at the end of 2022 day t), if they were solved."""
    if not path.exists():
        return {}
    sol = pd.read_csv(path)
    sol = sol[(sol.Site == site) & (sol.Product == product)]
    out = {}
    for variant, g in sol.groupby("Variant", sort=False):
        o = np.zeros(n)
        o[: min(len(g), n)] = np.where(g["Order (y_t)"].to_numpy()[:n] > 0, np.round(g["q_t"].to_numpy()[:n]), 0.0)
        out[variant] = o
    return out


def solve_job(D, L, init, cost, time_limit, gap, min_fill, max_cover_days, msg, solver, starts=None, fill_mode=FILL_RATE_MODE):
    mip_planner._SOLVER = solver  # also set in worker processes
    t0 = time.time()
    while True:
        orders, info = solve_stochastic(D, L, init, cost, time_limit, gap, min_fill, max_cover_days, msg, starts, fill_mode)
        if not info["at_big_m"] or max_cover_days >= D.shape[1]:
            break
        max_cover_days *= 2  # an order hit the cap (e.g. a slow mover worth ordering once a year): allow more and re-solve
    info["max_cover_days"] = min(max_cover_days, D.shape[1])
    info["seconds"] = time.time() - t0
    return orders, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", default=SITES, help="sites (W1), or one product of a site (S34/B6570)")
    ap.add_argument("--scenarios", type=Path, default=SCENARIOS_CSV, help="scenario file (from forecasting.scenarios)")
    ap.add_argument("--n-scenarios", type=int, default=N_SCENARIOS, help="use only the first N scenarios")
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT, help="seconds per site")
    ap.add_argument("--gap", type=float, default=GAP)
    ap.add_argument("--min-fill-rate", type=float, default=MIN_FILL_RATE, help="fill rate the plan must reach (see --fill-rate-mode)")
    ap.add_argument("--fill-rate-mode", choices=["average", "per-scenario"], default=FILL_RATE_MODE,
                    help="average: over all scenarios together (default); per-scenario: in every scenario")
    ap.add_argument("--max-cover-days", type=int, default=MAX_COVER_DAYS)
    ap.add_argument("--eval-scenarios", type=int, default=EVAL_SCENARIOS, help="hold-out scenarios per site (0 = skip)")
    ap.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    ap.add_argument("--deterministic", type=Path, default=DETERMINISTIC_CSV, help="mip_solution_whole_year.csv to compare with")
    ap.add_argument("--warm-start", action=argparse.BooleanOptionalAction, default=WARM_START,
                    help="start the solver from the best deterministic whole-year plan")
    ap.add_argument("--parallel", action=argparse.BooleanOptionalAction, default=PARALLEL)
    ap.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=VERBOSE)
    ap.add_argument("--solver", choices=["highs", "gurobi"], default=SOLVER)
    ap.add_argument("--lead-times", type=Path, default=LEAD_TIMES_CSV)
    ap.add_argument("--costs", type=Path, default=COSTS_CSV)
    ap.add_argument("--initial-inventory", type=Path, default=INITIAL_INVENTORY_CSV)
    ap.add_argument("--service-level", type=float, default=0.95, help="for the policies' parameters, as in simulation.run")
    ap.add_argument("--review-period", type=int, default=7)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=0, help="lead-time stream of the actual-2022 replay (as simulation.run)")
    args = ap.parse_args(argv)
    if args.solver == "gurobi" and args.parallel:
        print("--- PARALLEL is ignored with Gurobi: one Gurobi session solves the MIPs one after another", flush=True)
        args.parallel = False
    mip_planner._SOLVER = args.solver
    try:
        return _main(args)
    finally:
        mip_planner.close_gurobi_env()


def _main(args):
    panel = load_demand()
    lt, costs, init_all = load_lead_times(args.lead_times), load_costs(args.costs), load_initial_inventory(args.initial_inventory)
    sim = panel.loc[SIM_START:]
    n = len(sim)
    start = ev.split_index(panel.index, VALIDATION_START)

    sites = {}
    for i, series in enumerate(panel.columns):
        site, product = series.split("/")
        if args.sites and not {site, series} & set(args.sites):
            continue
        mean_lt, std_lt = float(lt.loc[series, "lead_time_mean_days"]), float(lt.loc[series, "lead_time_std_days"])
        D, L = load_scenarios(args.scenarios, series, n, args.n_scenarios)
        sites[series] = dict(site=site, product=product, i=i, mean_lt=mean_lt, std_lt=std_lt, cost=costs.loc[series],
                             init=float(init_all[series]), D=D, L=L, demand=sim[series].to_numpy(),
                             lead_times=sample_lead_times(mean_lt, std_lt, n, np.random.default_rng([args.seed, i, 1])))

    pool = ProcessPoolExecutor(max_workers=3) if args.parallel else None
    jobs = {}
    for series, c in sites.items():
        c["deterministic"] = deterministic_plans(args.deterministic, c["site"], c["product"], n)
        # the deterministic plans, and the same plans with every order 10-30% larger (a hedge against high demand)
        starts = [o * f for o in c["deterministic"].values() for f in (1.0, 1.1, 1.2, 1.3)]
        call = (c["D"], c["L"], c["init"], c["cost"], args.time_limit, args.gap, args.min_fill_rate, args.max_cover_days,
                args.verbose and not pool, args.solver, starts if args.warm_start else None, args.fill_rate_mode)
        print(f"--- solving {series}: {len(c['D'])} scenarios x {n} days (time limit {args.time_limit:g} s, gap {args.gap:.1%})", flush=True)
        jobs[series] = pool.submit(solve_job, *call) if pool else solve_job(*call)

    sim_frames, order_rows, sol_frames, hold_rows, summary = [], [], [], [], []
    for series, c in sites.items():
        orders, info = jobs[series].result() if pool else jobs[series]
        site, product, cost = c["site"], c["product"], c["cost"]
        dates = sim.index.strftime("%Y-%m-%d")
        I, u = info["I"], info["u"]
        sol_frames.append(pd.DataFrame({
            "Site": site, "Product": product, "Date": dates, "Order (y_t)": (orders > 0).astype(int), "q_t": orders,
            "Scenario demand mean": c["D"].mean(0).round(1), "I mean": I.mean(0).round(1),
            "I P5": np.quantile(I, 0.05, axis=0).round(1), "I P95": np.quantile(I, 0.95, axis=0).round(1),
            "Lost mean": u.mean(0).round(2), "Scenarios with lost demand": (u > 0.5).sum(0),
        }))
        for t in np.flatnonzero(orders):
            order_rows.append({"Site": site, "Product": product, "Order Date": dates[t], "Quantity": orders[t]})

        # in sample: replay the plan on the MIP's own scenarios (equals the MIP objective up to rounding)
        insample = [cost_of(replay_fixed_orders(c["D"][s], orders, c["L"][s], c["init"]), cost) for s in range(len(c["D"]))]

        # actual 2022, same lead-time draws as the policies and the other MIPs
        r = replay_fixed_orders(c["demand"], orders, c["lead_times"], c["init"])
        sim_frames.append(pd.DataFrame({"Site": site, "Product": product, "Policy": LABEL, "s": None, "Q": None, "S": None, "R": None,
                                        "Date": dates, "Demand": c["demand"], "Demand Met": r.met, "Demand Unmet": r.unmet,
                                        "Inventory": r.inventory}))
        actual = cost_of(r, cost)

        # hold-out scenarios: every strategy on the same fresh paths and lead times
        strategies = {LABEL: ("plan", orders)}
        for name, o in c["deterministic"].items():
            strategies[name] = ("plan", o)
        design = panel.loc[panel.index < SIM_START, series].to_numpy()
        pols = choose_parameters(design, c["mean_lt"], c["std_lt"], cost, args.service_level, args.review_period,
                                 np.random.default_rng([args.seed, c["i"]]))
        for name in POLICIES:
            strategies[name] = ("policy", pols[name])
        if args.eval_scenarios:
            Dh, Lh = holdout_scenarios(panel[series].iloc[:start], c["mean_lt"], c["std_lt"], args.eval_scenarios, n,
                                       args.eval_seed + c["i"])
            for name, (kind, obj) in strategies.items():
                for s in range(len(Dh)):
                    rr = replay_fixed_orders(Dh[s], obj, Lh[s], c["init"]) if kind == "plan" else simulate(obj, Dh[s], Lh[s], c["init"])
                    hold_rows.append({"Site": site, "Product": product, "Strategy": name, "scenario": s + 1, **cost_of(rr, cost)})

        mean = lambda rows, k: float(np.mean([x[k] for x in rows]))  # noqa: E731
        summary.append({
            "Site": site, "Product": product, "scenarios": len(c["D"]), "mip_status": info["status"], "mip_gap": info["gap"],
            "mip_seconds": info["seconds"], "max_cover_days": info["max_cover_days"], "orders_at_big_m": info["at_big_m"], "orders": int((orders > 0).sum()),
            "planned_expected_cost": info["objective"], "bound": info["bound"],
            "insample_cost": mean(insample, "total"), "insample_fill_rate": mean(insample, "fill_rate"),
            "insample_min_fill_rate": min(x["fill_rate"] for x in insample),
            **{f"actual_{k}": v for k, v in actual.items()},
        })
        print(f"{series}: {info['status']} gap {info['gap']:.2%} in {info['seconds']:.0f} s, {int((orders > 0).sum())} orders, "
              f"expected cost {info['objective']:,.0f}; actual 2022 cost {actual['total']:,.0f}, fill {actual['fill_rate']:.1%}", flush=True)
    if pool:
        pool.shutdown()

    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(sim_frames, ignore_index=True)[OUTPUT_COLUMNS].round(2).to_csv(args.out / "stochastic_simulation.csv", index=False)
    pd.DataFrame(order_rows).to_csv(args.out / "stochastic_orders.csv", index=False)
    pd.concat(sol_frames, ignore_index=True).to_csv(args.out / "stochastic_solution.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.round(4).to_csv(args.out / "stochastic_summary.csv", index=False)
    hold = pd.DataFrame(hold_rows)
    if len(hold):
        hold.round(2).to_csv(args.out / "holdout_costs.csv", index=False)
    write_markdown(summ, hold, args, sim.index[-1])

    from . import results_tables  # it imports this module

    # next to the other outputs when --out is given, so a trial run does not replace the main tables
    results_tables.build(
        out=RESULTS_DIR if args.out == OUT_DIR else args.out, deterministic=args.deterministic,
        stochastic=args.out / "stochastic_solution.csv", scenarios=args.scenarios, costs=args.costs, lead_times=args.lead_times,
        initial_inventory=args.initial_inventory, sites=list(sites), n_scenarios=args.n_scenarios,
        eval_scenarios=args.eval_scenarios, eval_seed=args.eval_seed, seed=args.seed)
    return summ, hold


def write_markdown(summ: pd.DataFrame, hold: pd.DataFrame, args, last_day: pd.Timestamp):
    summ, hold = label_sites(summ), label_sites(hold)
    fmt = lambda v: "" if pd.isna(v) else f"{v:,.0f}"  # noqa: E731
    pct = lambda v: "" if pd.isna(v) else f"{v:.1%}"  # noqa: E731
    mip = pd.DataFrame({
        "Site": summ.Site, "solver": summ.mip_status, "gap": summ.mip_gap.map(pct), "seconds": summ.mip_seconds.map(fmt),
        "orders": summ.orders, "expected cost (MIP)": summ.planned_expected_cost.map(fmt),
        "in-sample fill": summ.insample_fill_rate.map(pct), "worst scenario fill": summ.insample_min_fill_rate.map(pct),
        "hold-out cost": summ.Site.map(hold[hold.Strategy == LABEL].groupby("Site").total.mean() if len(hold) else {}).map(fmt),
        f"actual {SIM_LABEL} cost": summ.actual_total.map(fmt), f"actual {SIM_LABEL} fill": summ.actual_fill_rate.map(pct),
    })
    text = (
        "<!-- generated by python -m simulation.stochastic_mip; do not edit -->\n"
        f"# Two-stage stochastic ordering MIP, {SIM_LABEL}\n\n"
        f"One MIP per site, solved once at the end of {TRAIN_END_LABEL} over 1 {pd.Timestamp(SIM_START):%b} to {last_day.day} {last_day:%b %Y}. The order plan "
        f"(days and quantities) is shared by all {int(summ.scenarios.iloc[0])} demand and lead-time scenarios in "
        f"`{args.scenarios.name}`; stock and lost sales are worked out per scenario, and the MIP minimizes the expected "
        "holding + ordering + lost-sales cost"
        + ((f", with at least {args.min_fill_rate:.1%} fill rate "
            + ("in every scenario" if getattr(args, "fill_rate_mode", FILL_RATE_MODE) == "per-scenario" else "over all scenarios together"))
           if args.min_fill_rate else "")
        + f". The plan is then executed unchanged. Costs are `{DATASET}/data/inventory_costs.csv`; unmet demand is lost.\n\n"
        "## Solve and in-sample result\n\n" + _md(mip) + "\n\n"
        "\"Expected cost (MIP)\" is the cost the MIP sees on its own scenarios; \"hold-out cost\" is the same plan on fresh "
        "scenarios. The difference is how much the plan is tuned to the particular scenarios it was given.\n\n"
        + ("Big-M raised (an order reached the cap of the default cover days, so the site was solved again with more): "
           + ", ".join(f"{s} {d:.0f} days" for s, d in zip(summ.Site, summ.max_cover_days) if d > args.max_cover_days) + ".\n\n"
           if (summ.max_cover_days > args.max_cover_days).any() else "")
        + ("Orders still at the big-M cap: " + ", ".join(f"{s} {k}" for s, k in zip(summ.Site, summ.orders_at_big_m) if k) + ".\n\n"
           if summ.orders_at_big_m.any() else "")
    )
    if len(hold):
        agg = hold.groupby(["Site", "Strategy"], sort=False).agg(total=("total", "mean"), fill=("fill_rate", "mean"),
                                                                  p95=("total", lambda x: np.quantile(x, 0.95))).reset_index()
        order = list(dict.fromkeys(hold.Strategy))
        cost_tab = agg.pivot(index="Site", columns="Strategy", values="total")[order].map(fmt).reset_index()
        fill_tab = agg.pivot(index="Site", columns="Strategy", values="fill")[order].map(pct).reset_index()
        tail_tab = agg.pivot(index="Site", columns="Strategy", values="p95")[order].map(fmt).reset_index()
        tot = hold.groupby(["Strategy", "scenario"], sort=False).agg(total=("total", "sum"), holding=("holding", "sum"),
                                                                     ordering=("ordering", "sum"), lost=("lost_sales", "sum")).groupby(
            "Strategy", sort=False).mean().reindex(order)
        all_tab = pd.DataFrame({"strategy": tot.index, "holding": tot.holding.map(fmt), "ordering": tot.ordering.map(fmt),
                                "lost sales": tot.lost.map(fmt), "expected total cost": tot.total.map(fmt)})
        n_eval = hold.scenario.nunique()
        text += (
            f"## Hold-out check: {n_eval} fresh scenarios per site\n\n"
            f"Same scenario generator, seed {args.eval_seed}, never seen by the MIP. Every strategy faces the same demand "
            f"paths and lead times. The policies use the {TRAIN_LABEL}-based parameters of `simulation.run`; \"MIP whole year\" is the "
            "deterministic plan from the point forecast (when `mip_solution_whole_year.csv` is there).\n\n"
            "### All sites, expected cost per year\n\n" + _md(all_tab)
            + "\n\n### Expected total cost per site\n\n" + _md(cost_tab)
            + "\n\n### 95th percentile of total cost per site (a bad year)\n\n" + _md(tail_tab)
            + "\n\n### Expected fill rate per site\n\n" + _md(fill_tab) + "\n"
        )
    ref_path = Path(args.deterministic).with_name("strategy_summary.csv")
    if ref_path.exists():  # actual-2022 results of the policies and the deterministic MIPs, same replay
        ref = label_sites(pd.read_csv(ref_path))
        ref = ref[ref.Site.isin(summ.Site) & ~ref.Policy.str.fullmatch(r"MIP( \+ safety stock)?")]  # rolling MIPs re-plan daily: not comparable
        both = pd.concat([ref[["Site", "Policy", "total_cost", "fill_rate"]],
                          pd.DataFrame({"Site": summ.Site, "Policy": LABEL, "total_cost": summ.actual_total, "fill_rate": summ.actual_fill_rate})])
        order = [LABEL] + [p for p in dict.fromkeys(ref.Policy)]
        cost_tab = both.pivot(index="Site", columns="Policy", values="total_cost")[order]
        cost_tab.loc["All sites"] = cost_tab.sum()
        fill_tab = both.pivot(index="Site", columns="Policy", values="fill_rate")[order]
        text += (
            f"\n## Actual {SIM_LABEL} (one path)\n\n"
            f"The plan replayed on real {SIM_LABEL} demand with the same lead-time draws as the policies and the deterministic MIPs "
            f"(their results from `{ref_path.name}`)."
            + (" Real 2022 ran 20-25% below the level the scenarios start from, so a fixed "
               "plan built on them carries too much stock." if DATASET == "provided" else "")
            + "\n\n### Total cost\n\n" + _md(cost_tab.map(fmt).reset_index())
            + "\n\n### Fill rate\n\n" + _md(fill_tab.map(pct).reset_index()) + "\n"
        )
    (args.out / "STOCHASTIC.md").write_text(text)


if __name__ == "__main__":
    main()
