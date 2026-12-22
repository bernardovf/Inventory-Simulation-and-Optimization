"""Load the demand file into a dense daily panel (one column per plant/material).

Which data set every script uses is set by ``DATASET`` below (one switch for the
forecasting, safety-stock, policy and MIP scripts).
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

# =============================================================================
# CONFIG: which data set to read.
#   "provided"   -> provided/: the real P1 demand at W1-W5
#   "synthetic"  -> synthetic/: one site per demand pattern (smooth, lumpy, ...), product P1
# Each folder has data/ (the inputs) and results/ (the outputs).
# See synthetic/data/PATTERNS.md for the patterns (python -m forecasting.synthetic).
# The environment variable DEMAND_DATASET, if set, overrides this value.
# =============================================================================
DATASET = "provided"
# Synthetic patterns that the two MIPs and the result tables cover. None = all 16, or any
# names from PATTERNS.md. The demand file, forecasts and scenarios always have all 16.
SYNTHETIC_SITES = ["erratic", "intermittent", "lumpy"]
# =============================================================================

DATASET = os.environ.get("DEMAND_DATASET", DATASET)
DATASET = {"real": "provided"}.get(DATASET, DATASET)  # "real" is the old name of "provided"
DEFAULT_SITES = SYNTHETIC_SITES if DATASET == "synthetic" else None  # None = every site
DATA_DIR = REPO_ROOT / DATASET / "data"
RESULTS_DIR = REPO_ROOT / DATASET / "results"  # results_model.csv, results_simulation_*.csv
DETAILS_DIR = RESULTS_DIR / "details"          # everything else: forecasts, policies, MIP plans, reports
if not (DATA_DIR / "demand.csv").exists():
    raise FileNotFoundError(f"DATASET={DATASET!r}: no {DATA_DIR / 'demand.csv'} (run python -m forecasting.synthetic?)")
DEMAND_CSV = DATA_DIR / "demand.csv"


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
