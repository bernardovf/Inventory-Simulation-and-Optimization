import numpy as np
import pandas as pd
import pytest

from simulation.mip_planner import replay_fixed_orders
from simulation.stochastic_mip import cost_of, solve_stochastic

COST = pd.Series({"holding_cost_per_unit_day": 0.01, "ordering_cost": 50.0, "stockout_cost_per_unit": 5.0})


@pytest.fixture(scope="module")
def scenarios():
    rng = np.random.default_rng(3)
    D = np.round(rng.gamma(2.0, 50, (4, 30)))
    L = rng.integers(2, 6, (4, 30))
    return D, L


def test_objective_matches_replay(scenarios):
    """The MIP's expected cost equals the average cost of replaying its plan on each scenario."""
    D, L = scenarios
    orders, info = solve_stochastic(D, L, 300.0, COST, time_limit=30, gap=1e-6)
    replays = [replay_fixed_orders(D[s], orders, L[s], 300.0) for s in range(len(D))]
    avg = np.mean([cost_of(r, COST)["total"] for r in replays])
    assert avg == pytest.approx(info["objective"], rel=1e-3, abs=1.0)  # orders are rounded to whole units
    for s, r in enumerate(replays):
        assert np.allclose(r.inventory, info["I"][s], atol=1.0)
    assert info["at_big_m"] == 0


def test_one_plan_for_all_scenarios_beats_a_one_scenario_plan(scenarios):
    """Optimizing over every scenario is at least as good, on those scenarios, as planning for the first one only."""
    D, L = scenarios
    _, all_info = solve_stochastic(D, L, 300.0, COST, time_limit=30, gap=1e-6)
    first, _ = solve_stochastic(D[:1], L[:1], 300.0, COST, time_limit=30, gap=1e-6)
    cost_first = np.mean([cost_of(replay_fixed_orders(D[s], first, L[s], 300.0), COST)["total"] for s in range(len(D))])
    assert all_info["objective"] <= cost_first + 1.0


@pytest.fixture(scope="module")
def fill_plans(scenarios):
    """Plans with cheap lost sales: none, an average fill-rate floor, a per-scenario floor."""
    D, L = scenarios
    cheap = COST.copy()
    cheap["stockout_cost_per_unit"] = 0.05  # losing sales is cheap, so only the constraint keeps the fill rate up
    kw = dict(time_limit=30, gap=1e-6)
    return {
        "free": solve_stochastic(D, L, 800.0, cheap, **kw),
        "average": solve_stochastic(D, L, 800.0, cheap, min_fill=0.9, fill_mode="average", **kw),
        "per-scenario": solve_stochastic(D, L, 800.0, cheap, min_fill=0.9, fill_mode="per-scenario", **kw),
    }


def _fills(D, L, orders):
    runs = [replay_fixed_orders(D[s], orders, L[s], 800.0) for s in range(len(D))]
    return [r.met.sum() / r.demand.sum() for r in runs], sum(r.met.sum() for r in runs) / D.sum()


def test_min_fill_rate_per_scenario_holds_in_every_scenario(scenarios, fill_plans):
    D, L = scenarios
    assert min(_fills(D, L, fill_plans["free"][0])[0]) < 0.9  # the floor binds
    assert min(_fills(D, L, fill_plans["per-scenario"][0])[0]) >= 0.9 - 1e-3


def test_min_fill_rate_average_holds_over_all_scenarios(scenarios, fill_plans):
    D, L = scenarios
    assert _fills(D, L, fill_plans["free"][0])[1] < 0.9  # the floor binds
    assert _fills(D, L, fill_plans["average"][0])[1] >= 0.9 - 1e-3


def test_average_fill_rate_is_cheaper_than_per_scenario(fill_plans):
    """The average floor is a relaxation of the per-scenario one, so it can only cost less (both solved to optimality)."""
    assert fill_plans["average"][1]["objective"] <= fill_plans["per-scenario"][1]["objective"] + 1e-6


def test_unknown_fill_rate_mode_raises(scenarios):
    D, L = scenarios
    with pytest.raises(ValueError):
        solve_stochastic(D, L, 800.0, COST, time_limit=5, min_fill=0.9, fill_mode="median")


def test_infeasible_fill_rate_raises(scenarios):
    D, L = scenarios
    with pytest.raises(RuntimeError):
        solve_stochastic(D, L, 0.0, COST, time_limit=30, min_fill=0.99)  # nothing can arrive in the first days
