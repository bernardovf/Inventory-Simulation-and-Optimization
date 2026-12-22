import numpy as np
import pandas as pd
import pytest

from simulation.policies import Policy, simulate
from simulation.run import OUTPUT_COLUMNS, main


@pytest.fixture(scope="module")
def demand():
    rng = np.random.default_rng(1)
    return rng.gamma(1.0, 1000, 200) * (rng.random(200) > 0.1)


@pytest.mark.parametrize(
    "pol",
    [Policy("(s,Q)", s=8000, Q=5000), Policy("(s,S)", s=8000, S=15000), Policy("(R,S)", R=7, S=16000)],
    ids=lambda p: p.name,
)
def test_flow_balance(pol, demand):
    L = np.random.default_rng(2).integers(3, 11, len(demand))
    r = simulate(pol, demand, L)
    assert np.allclose(r.met + r.unmet, demand)
    assert (r.inventory >= -1e-9).all() and (r.unmet[r.inventory > 1e-9] == 0).all()
    # stock in = stock out + closing stock
    assert pol.start_inventory + r.receipts.sum() == pytest.approx(r.met.sum() + r.inventory[-1])
    if pol.name == "(R,S)":
        assert set(np.flatnonzero(r.orders)) <= set(range(0, len(demand), 7))
    if pol.name == "(s,Q)":
        assert np.allclose(r.orders[r.orders > 0] % 5000, 0)


def test_lead_time_and_lost_sales():
    pol = Policy("(s,S)", s=5, S=10)
    r = simulate(pol, [6, 0, 0, 20, 0], [2, 2, 2, 2, 2])
    # day 0: 10 -> 4, order 6 arriving day 2; day 2: 10; day 3: 20 demand, 10 met, 10 lost
    assert r.inventory.tolist() == [4, 4, 10, 0, 0]
    assert r.unmet.tolist() == [0, 0, 0, 10, 0]
    assert r.orders.tolist() == [6, 0, 0, 10, 0]


def test_invalid_policy():
    with pytest.raises(ValueError):
        Policy("(s,Q)", s=10)
    with pytest.raises(ValueError):
        Policy("(s,S)", s=10, S=5)


def test_output_columns_and_blank_parameters(tmp_path):
    out, summ = main(["--out", str(tmp_path)])
    csv = pd.read_csv(tmp_path / "policy_simulation.csv")
    assert list(csv.columns) == OUTPUT_COLUMNS
    unused = {"(s,Q)": ["S", "R"], "(s,S)": ["Q", "R"], "(R,S)": ["s", "Q"]}
    for pol, cols in unused.items():
        rows = csv[csv.Policy == pol]
        assert rows[cols].isna().all().all()
        assert rows[[c for c in "sQSR" if c not in cols]].notna().all().all()
    assert np.allclose(csv["Demand Met"] + csv["Demand Unmet"], csv.Demand, atol=0.02)
    assert len(summ) == 15 and summ.fill_rate.between(0, 1).all()
    # replaying the written parameters reproduces the run
    _, again = main(["--out", str(tmp_path / "b"), "--params", str(tmp_path / "policy_parameters.csv")])
    assert np.allclose(again.total_cost, summ.total_cost)


def test_planning_mip_orders_for_lead_time_gap():
    from simulation.mip_planner import plan_order
    from simulation.run import load_costs

    cost = load_costs().iloc[0]
    f = np.full(20, 1000.0)
    # 2,000 on hand, nothing in transit, L = 3: only an order placed today arrives by day 3
    qty, _ = plan_order(f, 2000.0, np.zeros(20), 3, cost, 0.0, 0.0, 10)
    assert qty > 0
    # plenty on hand: no order today
    qty, _ = plan_order(f, 30000.0, np.zeros(20), 3, cost, 0.0, 0.0, 10)
    assert qty == 0
    # in-transit stock counts: 3,000 on hand + 20,000 arriving tomorrow covers the horizon
    arr = np.zeros(20)
    arr[0] = 20000
    qty, _ = plan_order(f, 3000.0, arr, 3, cost, 0.0, 0.0, 10)
    assert qty == 0


def test_rolling_forecast_has_no_lookahead():
    from forecasting.data import load_demand
    from simulation.mip_planner import rolling_forecasts

    y = load_demand()["W1/P1"]
    F = rolling_forecasts(y, 7)
    y2 = y.copy()
    y2.loc["2022-03-01":] *= 3  # change the future after 28 Feb
    F2 = rolling_forecasts(y2, 7)
    cut = (pd.Timestamp("2022-02-28") - pd.Timestamp("2022-01-01")).days  # row made at end of 28 Feb
    assert np.allclose(F[: cut + 1], F2[: cut + 1]) and not np.allclose(F[cut + 1 :], F2[cut + 1 :])


def test_whole_year_forecast_uses_2021_only_and_fixed_orders_replay():
    from forecasting.data import load_demand
    from simulation.mip_planner import forecast_from_origin, replay_fixed_orders

    y = load_demand()["W1/P1"]
    y2 = y.copy()
    y2.loc["2022-01-01":] *= 3
    assert np.allclose(forecast_from_origin(y, 300), forecast_from_origin(y2, 300))
    r = replay_fixed_orders(np.array([5.0, 5, 5, 5]), np.array([10.0, 0, 0, 0]), np.array([2, 2, 2, 2]), 8)
    assert r.inventory.tolist() == [3, 0, 5, 0] and r.unmet.tolist() == [0, 2, 0, 0]


def test_gurobi_matches_highs():
    pytest.importorskip("gurobipy")
    import simulation.mip_planner as mp
    from simulation.run import load_costs

    cost = load_costs().iloc[0]
    f = np.random.default_rng(0).gamma(1, 1500, 45)
    objs = {}
    try:
        for s in ("highs", "gurobi"):
            mp._SOLVER = s
            try:
                _, info = mp.plan_orders(f, 8000.0, np.zeros(45), 7, cost, 5000, 5.0, 60, False, 1e-6, hard_floor=True)
            except Exception as e:  # no licence / cloud reachable
                pytest.skip(f"{s}: {e}")
            objs[s] = info["objective"]
    finally:
        mp._SOLVER = "highs"
        mp.close_gurobi_env()
    assert objs["gurobi"] == pytest.approx(objs["highs"], rel=1e-6)


@pytest.mark.parametrize("order_today", [True, False])
def test_planning_mip_min_fill_rate(order_today):
    """With a tiny lost-sales cost the MIP leaves forecast demand unmet; the floor forces it to serve it."""
    from simulation.mip_planner import plan_orders
    from simulation.run import load_costs

    cost = load_costs().iloc[0].copy()
    cost["stockout_cost_per_unit"] = 0.001  # cheaper to lose a sale than to order
    f = np.full(30, 500.0)
    L, k0 = 4, 4 + (0 if order_today else 1)
    kw = dict(order_today=order_today, gap=1e-6)
    _, free = plan_orders(f, 1000.0, np.zeros(30), L, cost, 0.0, 0.0, 30, **kw)
    _, held = plan_orders(f, 1000.0, np.zeros(30), L, cost, 0.0, 0.0, 30, min_fill=0.9, **kw)
    reach = slice(k0 - 1, None)  # days k0..H (u is indexed from day 1)
    assert free["solution"]["u"][reach].sum() > 0.1 * f[reach].sum()
    assert held["solution"]["u"][reach].sum() <= 0.1 * f[reach].sum() + 1e-6
    # days before k0 cannot be helped by this solve: 1,000 on hand covers only 2 of them, and that is still feasible
    assert held["solution"]["u"][: k0 - 1].sum() > 0


def test_planning_mip_zero_stockout_cost():
    """With a zero lost-sales cost and no floor the shortfall variables are unused; the solution must still be complete."""
    from simulation.mip_planner import plan_orders
    from simulation.run import load_costs

    cost = load_costs().iloc[0].copy()
    cost["stockout_cost_per_unit"] = 0.0
    _, info = plan_orders(np.full(20, 500.0), 1000.0, np.zeros(20), 3, cost, 0.0, 0.0, 30, min_fill=0.9)
    assert np.allclose(info["solution"]["v"], 0)
