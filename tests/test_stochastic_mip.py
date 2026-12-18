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


def test_min_fill_rate_holds_in_every_scenario(scenarios):
    D, L = scenarios
    cheap = COST.copy()
    cheap["stockout_cost_per_unit"] = 0.05  # losing sales is cheap, so only the constraint keeps the fill rate up
    free, _ = solve_stochastic(D, L, 800.0, cheap, time_limit=30, gap=1e-6)
    orders, _ = solve_stochastic(D, L, 800.0, cheap, time_limit=30, gap=1e-6, min_fill=0.9)
    fill = lambda o, s: replay_fixed_orders(D[s], o, L[s], 800.0).met.sum() / D[s].sum()  # noqa: E731
    assert min(fill(free, s) for s in range(len(D))) < 0.9
    assert min(fill(orders, s) for s in range(len(D))) >= 0.9 - 1e-3


def test_infeasible_fill_rate_raises(scenarios):
    D, L = scenarios
    with pytest.raises(RuntimeError):
        solve_stochastic(D, L, 0.0, COST, time_limit=30, min_fill=0.99)  # nothing can arrive in the first days
