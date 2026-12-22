import numpy as np
import pandas as pd
import pytest

from simulation import results_tables as rt

COSTS = ["Holding Cost", "Ordering Cost", "Lost Sales Cost", "Total Cost"]


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    """W5's committed plans on a few scenarios."""
    out = tmp_path_factory.mktemp("results")
    rt.build(out=out, sites=["W5"], n_scenarios=3, eval_scenarios=4)
    return {name: pd.read_csv(out / name) for name in (rt.MODEL_CSV, rt.TRAINING_CSV, rt.TESTING_CSV, rt.ACTUAL_CSV)}


def test_schema(tables):
    model, train, test = tables[rt.MODEL_CSV], tables[rt.TRAINING_CSV], tables[rt.TESTING_CSV]
    assert list(train.columns) == list(test.columns)
    assert "Scenario" in train and "Scenario" not in model
    for t, n in ((model, None), (train, 3), (test, 4)):
        assert set(t.Strategy) == {"Deterministic", "Stochastic"}
        assert list(t.columns[-4:]) == COSTS and not t.isna().any().any()
        if n:
            assert set(t.Scenario) == set(range(1, n + 1))


def test_strategies_face_the_same_demand_and_stock_balances(tables):
    for name in (rt.TRAINING_CSV, rt.TESTING_CSV):
        t = tables[name]
        a, b = (t[t.Strategy == s] for s in ("Deterministic", "Stochastic"))
        assert np.array_equal(a.Demand, b.Demand)
        for _, g in t.groupby(["Strategy", "Scenario"]):
            opening = g.Inventory.iloc[0] + g["Demand Met"].iloc[0] - g.Arrivals.iloc[0]
            assert np.allclose(opening + (g.Arrivals - g["Demand Met"]).cumsum(), g.Inventory, atol=0.01)


def test_deterministic_rows_are_the_mip_solution(tables):
    """The yearly cost in results_model.csv is the cost the deterministic MIP planned."""
    t = tables[rt.MODEL_CSV]
    s = pd.read_csv(rt.DETERMINISTIC_CSV.with_name("strategy_summary.csv"))
    planned = s[(s.Site == "W5") & (s.Policy == rt.DETERMINISTIC_VARIANT)].planned_cost.iloc[0]
    assert t[t.Strategy == "Deterministic"]["Total Cost"].sum() == pytest.approx(planned, rel=1e-4)


def test_testing_costs_match_the_holdout_check(tmp_path):
    """Same 200 scenarios and costs as holdout_costs.csv of simulation.stochastic_mip."""
    t = rt.build(out=tmp_path, sites=["W5"], n_scenarios=1)[rt.TESTING_CSV]
    h = pd.read_csv(rt.OUT_DIR / "holdout_costs.csv")
    for strategy, label in (("Deterministic", rt.DETERMINISTIC_VARIANT), ("Stochastic", "Stochastic MIP")):
        want = h[(h.Site == "W5") & (h.Strategy == label)].sort_values("scenario").total
        got = t[t.Strategy == strategy].groupby("Scenario")["Total Cost"].sum()
        assert len(got) == 200 and np.allclose(got, want, atol=0.05)


def test_actual_2022_matches_the_earlier_replays(tables):
    """Real demand, and the actual-2022 costs that both MIP scripts report."""
    t = tables[rt.ACTUAL_CSV]
    assert list(t.columns) == [c for c in tables[rt.TRAINING_CSV].columns if c != "Scenario"]
    got = t.groupby("Strategy")["Total Cost"].sum()
    s = pd.read_csv(rt.DETERMINISTIC_CSV.with_name("strategy_summary.csv"))
    det = s[(s.Site == "W5") & (s.Policy == rt.DETERMINISTIC_VARIANT)].total_cost.iloc[0]
    sto = pd.read_csv(rt.OUT_DIR / "stochastic_summary.csv").set_index("Site").loc["W5", "actual_total"]
    assert got["Deterministic"] == pytest.approx(det, abs=0.1) and got["Stochastic"] == pytest.approx(sto, abs=0.1)
    demand = rt.load_demand()["W5/P1"].loc[rt.SIM_START:]
    assert np.array_equal(t[t.Strategy == "Stochastic"].Demand, demand)


def test_custom_costs_reprice_the_same_plans(tables, tmp_path):
    costs = pd.read_csv(rt.COSTS_CSV)
    costs["stockout_cost_per_unit"] = 0.1
    costs.to_csv(tmp_path / "costs.csv", index=False)
    new = rt.build(out=tmp_path, sites=["W5"], n_scenarios=3, eval_scenarios=0, costs=tmp_path / "costs.csv")
    old = tables[rt.TRAINING_CSV]
    assert set(new) == {rt.MODEL_CSV, rt.TRAINING_CSV, rt.ACTUAL_CSV}
    assert np.allclose(new[rt.TRAINING_CSV]["Lost Sales Cost"], old["Demand Unmet"] * 0.1)
    assert np.allclose(new[rt.TRAINING_CSV]["Holding Cost"], old["Holding Cost"])
