"""Convert the Bibitor liquor-store case into the input files the models read.

    python -m forecasting.bibitor --raw path/to/unzipped/files

Writes ``provided/bibitor/data/`` (demand, lead times, costs and opening stock) in the same
format as ``provided/data/``. Select it with ``DATASET = "bibitor"`` in ``forecasting/data.py``
or ``DEMAND_DATASET=bibitor``.

The raw files (about 2 GB, not in this repository) are ``sales.csv``, ``purchases.csv``,
``begin_inventory.csv`` and ``end_inventory.csv`` from
https://www.kaggle.com/datasets/harshmadhavan/vendor-performance-analysis. That copy has the
whole year of sales, but its dates were moved from 2016 to 2024; they are moved back here so
that weekdays are right. (The copy with 2016 dates, bhanupratapbiswas/inventory-analysis-case-study,
has only the first 1,048,575 sales rows, which end in February.)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):  # run as a file: make package imports work
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "forecasting"

from .data import REPO_ROOT, SIM_PERIOD

# =============================================================================
# CONFIG
N_STORES = 5     # the stores that sell the most units ...
N_PRODUCTS = 3   # ... and the products that sell the most units in those stores
HOLDING_RATE = 0.25    # per year: an assumption, as in provided/data/
ORDERING_COST = 10.0   # per order of one product by one store: an assumption
# =============================================================================
YEAR = 2016
SIM_START = pd.Timestamp(SIM_PERIOD["provided/bibitor"][0])
OUT_DIR = REPO_ROOT / "provided" / "bibitor" / "data"
KEYS = ["Store", "Brand"]


def to_2016(dates: pd.Series) -> pd.Series:
    """Move dates by whole years so that the sales year is 2016 (2016 and 2024 are both leap years)."""
    dates = pd.to_datetime(dates)
    return dates - pd.DateOffset(years=int(dates.dt.year.max()) - YEAR)


def load_raw(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    sales = pd.read_csv(raw / "sales.csv", usecols=KEYS + ["SalesQuantity", "SalesPrice", "SalesDate"])
    sales["date"] = to_2016(sales.pop("SalesDate"))
    if sales.date.max() < pd.Timestamp(YEAR, 12, 1):
        raise SystemExit(f"sales.csv stops on {sales.date.max():%d %b}: this is a truncated copy, see the module docstring")
    buys = pd.read_csv(raw / "purchases.csv", usecols=KEYS + ["PODate", "ReceivingDate", "PurchasePrice", "Quantity"])
    buys["lead_time"] = (pd.to_datetime(buys.ReceivingDate) - pd.to_datetime(buys.pop("PODate"))).dt.days
    buys["received"] = to_2016(buys.pop("ReceivingDate"))
    begin, end = (pd.read_csv(raw / f"{n}_inventory.csv", usecols=KEYS + ["onHand"]).groupby(KEYS).onHand.sum() for n in ("begin", "end"))
    return sales, buys, begin, end


def convert(sales: pd.DataFrame, buys: pd.DataFrame, begin: pd.Series, end: pd.Series,
            n_stores: int = N_STORES, n_products: int = N_PRODUCTS) -> dict[str, pd.DataFrame]:
    """The four input tables by file name, for the best-selling products of the largest stores."""
    stores = sales.groupby("Store").SalesQuantity.sum().nlargest(n_stores).index
    brands = sales[sales.Store.isin(stores)].groupby("Brand").SalesQuantity.sum().nlargest(n_products).index
    days = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31", freq="D")
    demand, lead, costs, stock = [], [], [], []
    for store in sorted(stores):
        for brand in brands:
            s = sales[(sales.Store == store) & (sales.Brand == brand)]
            b = buys[(buys.Store == store) & (buys.Brand == brand)]
            sold = s.groupby("date").SalesQuantity.sum().reindex(days, fill_value=0)
            received = b.groupby("received").Quantity.sum().reindex(days, fill_value=0)
            on_hand = begin.get((store, brand), 0) + (received - sold).cumsum()
            if on_hand.iloc[-1] != end.get((store, brand), 0):
                raise ValueError(f"store {store}, product {brand}: opening stock + receipts - sales does not give the closing stock")
            keys = {"Plant": f"S{store}", "Material_Number": f"B{brand}"}
            # days without sales are left out, as in provided/data/, except the last day: the loader
            # ends the panel on the last day that every series has
            y = sold[(sold > 0) | (sold.index == days[-1])]
            demand.append(pd.DataFrame({**keys, "Billing_Date": [f"{d.month}/{d.day}/{d.year}" for d in y.index], "Sum of Demand": y.to_numpy()}))
            lead.append({**keys, "lead_time_mean_days": round(b.lead_time.mean(), 2), "lead_time_std_days": round(b.lead_time.std(), 2), "is_placeholder": "false"})
            unit_cost = round(b.PurchasePrice.mean(), 2)
            costs.append({**keys, "unit_cost": unit_cost, "holding_cost_rate_annual": HOLDING_RATE, "ordering_cost": ORDERING_COST,
                          "stockout_cost_per_unit": round(s.SalesPrice.mean() - unit_cost, 2), "is_placeholder": "true"})
            stock.append({**keys, "initial_inventory": int(on_hand[SIM_START - pd.Timedelta(days=1)])})
    return {"demand.csv": pd.concat(demand, ignore_index=True), "lead_times.csv": pd.DataFrame(lead),
            "inventory_costs.csv": pd.DataFrame(costs), "initial_inventory.csv": pd.DataFrame(stock)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="folder with the unzipped raw files")
    ap.add_argument("--stores", type=int, default=N_STORES)
    ap.add_argument("--products", type=int, default=N_PRODUCTS)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in convert(*load_raw(args.raw), args.stores, args.products).items():
        table.to_csv(args.out / name, index=False, encoding="utf-8-sig" if name == "demand.csv" else "utf-8")
        print(f"wrote {args.out / name} ({len(table):,} rows)")


if __name__ == "__main__":
    main()
