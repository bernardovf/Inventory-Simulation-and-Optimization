"""Load data/demand.csv into a dense daily panel (one column per plant/material)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMAND_CSV = REPO_ROOT / "data" / "demand.csv"


def load_demand(path: Path | str = DEMAND_CSV, end: str | None = None) -> pd.DataFrame:
    """Return a daily DataFrame indexed by date with one column per ``plant/material``.

    Calendar days with no row are filled with 0 (no billed demand). The panel runs from
    1 Jan of the first year to ``end``; by default ``end`` is the last date on which
    *every* series has data, so the extract's ragged last day is not read as zero demand.
    """
    raw = pd.read_csv(path, encoding="utf-8-sig")
    raw["date"] = pd.to_datetime(raw["Billing_Date"], format="%m/%d/%Y")
    raw["series"] = raw["Plant"] + "/" + raw["Material_Number"]
    panel = raw.pivot_table(index="date", columns="series", values="Sum of Demand", aggfunc="sum")
    if end is None:
        end = raw.groupby("series")["date"].max().min()
    start = pd.Timestamp(year=raw["date"].min().year, month=1, day=1)
    idx = pd.date_range(start, end, freq="D", name="date")
    return panel.reindex(idx).fillna(0.0).astype(float)
