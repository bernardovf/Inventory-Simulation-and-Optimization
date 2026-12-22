import os
import subprocess
import sys

import pandas as pd
import pytest

from forecasting import bibitor
from forecasting.data import REPO_ROOT, load_demand


@pytest.fixture
def raw():
    days = pd.date_range("2016-01-01", "2016-12-31")
    sales = pd.DataFrame([(1, 10, 2, 9.0, d) for d in days[::2]] + [(2, 20, 1, 5.0, days[0])],
                         columns=["Store", "Brand", "SalesQuantity", "SalesPrice", "date"])
    buys = pd.DataFrame([(1, 10, 6.0, 300, 7, days[20]), (1, 10, 6.0, 100, 9, days[250])],
                        columns=["Store", "Brand", "PurchasePrice", "Quantity", "lead_time", "received"])
    idx = lambda v: pd.Series([v], index=pd.MultiIndex.from_tuples([(1, 10)]))  # noqa: E731
    return sales, buys, idx(50), idx(50 + 400 - 2 * 183)


def test_convert_uses_the_input_format_and_rebuilds_opening_stock(raw):
    t = bibitor.convert(*raw, n_stores=1, n_products=1)
    assert t["demand.csv"]["Sum of Demand"].sum() == 366
    assert t["demand.csv"].Billing_Date.iloc[-1] == "12/31/2016"  # written although nothing was sold
    assert t["initial_inventory.csv"].initial_inventory.item() == 50 + 300 - 2 * 91  # end of 30 June
    assert t["lead_times.csv"].lead_time_mean_days.item() == 8
    assert t["inventory_costs.csv"].stockout_cost_per_unit.item() == 3


def test_convert_rejects_stock_that_does_not_reconcile(raw):
    sales, buys, begin, end = raw
    with pytest.raises(ValueError, match="closing stock"):
        bibitor.convert(sales, buys, begin, end + 1, n_stores=1, n_products=1)


def test_dates_move_by_whole_years():
    moved = bibitor.to_2016(pd.Series(["2024-02-29", "2024-12-31"]))
    assert list(moved) == [pd.Timestamp("2016-02-29"), pd.Timestamp("2016-12-31")]


def test_committed_files_cover_the_same_series_and_the_year():
    folder = REPO_ROOT / "provided" / "bibitor" / "data"
    panel = load_demand(folder / "demand.csv")
    assert (panel.index[0], panel.index[-1], len(panel)) == (pd.Timestamp("2016-01-01"), pd.Timestamp("2016-12-31"), 366)
    for name in ("lead_times.csv", "inventory_costs.csv", "initial_inventory.csv"):
        t = pd.read_csv(folder / name)
        assert set(t.Plant + "/" + t.Material_Number) == set(panel.columns)
    scen = pd.read_csv(folder / "scenarios_training.csv")
    assert set(scen.Site + "/" + scen.Product) == set(panel.columns)
    assert (scen.date.min(), scen.date.max()) == ("2016-07-01", "2016-12-31")
    assert scen.demand.ge(0).all() and scen.demand.mean() < 10 * panel.to_numpy().mean()  # NaN is written as a huge negative number


def test_dataset_switch():
    code = "from forecasting import data as d; print(d.DATA_DIR.relative_to(d.REPO_ROOT).as_posix(), d.SIM_START)"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env={**os.environ, "DEMAND_DATASET": "bibitor"},
                         capture_output=True, text=True, check=True).stdout
    assert out.split() == ["provided/bibitor/data", "2016-07-01"]


def test_reports_and_filters_handle_several_products_per_site():
    from simulation.run import keep_sites, label_sites

    t = pd.DataFrame({"Site": ["S1", "S1", "S2"], "Product": ["A", "B", "A"]})
    assert list(label_sites(t).Site) == ["S1/A", "S1/B", "S2/A"]
    assert list(label_sites(t[t.Product == "A"]).Site) == ["S1", "S2"]
    assert len(keep_sites(t, ["S1"])) == 2 and len(keep_sites(t, ["S1/B"])) == 1 and len(keep_sites(t, None)) == 3
