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
