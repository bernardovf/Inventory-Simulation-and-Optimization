"""Safety stock and reorder point per plant/product from forecast errors and lead-time variability.

    python -m forecasting.safety_stock                     # uses <dataset>/data/lead_times.csv
    python -m forecasting.safety_stock --service-level 0.98 --model holt_winters

Inputs
------
* ``<dataset>/data/lead_times.csv``: mean and standard deviation of the replenishment lead
  time in days for each Plant/Material_Number. Edit it; rows flagged
  ``is_placeholder=true`` are reported as such.
* Forecast errors come from the 2022 rolling-origin validation of the chosen model
  (tuned on 2021 only), so they are out-of-sample.

Two safety-stock estimates are produced for a cycle service level ``p``
(probability of no stockout during a replenishment cycle):

1. **Normal approximation** (textbook):
   ``SS = z_p * sqrt(L * sigma_e^2 + f^2 * sigma_L^2)``
   with ``sigma_e`` the std of one-day-ahead forecast errors, ``f`` the current
   daily forecast, ``L`` / ``sigma_L`` the lead-time mean / std.
2. **Empirical Monte Carlo** (recommended): draw a lead time ``L ~ Gamma(mean, std)``
   rounded to whole days (at least 1), draw a 2022 forecast origin, and record
   ``shortfall = actual demand over the next L days - forecast over the mean lead
   time``. ``SS`` is the ``p``-quantile of that shortfall. This keeps the skew and
   day-to-day correlation of real demand that the normal formula ignores.

Reorder point = forecast over the mean lead time (from the latest data) + SS.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

if __package__ in (None, ""):  # run as a file (python forecasting/x.py, IDE "Run"): make package imports work
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "forecasting"

from . import evaluate as ev
from .data import DATA_DIR, load_demand
from .models import ALL_MODELS
from .run_validation import OUT_DIR, VALIDATION_START, _md

LEAD_TIMES_CSV = DATA_DIR / "lead_times.csv"
DEFAULT_MODEL = "combination"
SERVICE_LEVELS = (0.90, 0.95, 0.98, 0.99)
N_DRAWS = 20_000


def load_lead_times(path: Path | str = LEAD_TIMES_CSV) -> pd.DataFrame:
    lt = pd.read_csv(path)
    lt["series"] = lt["Plant"] + "/" + lt["Material_Number"]
    if (lt.lead_time_mean_days <= 0).any() or (lt.lead_time_std_days < 0).any():
        raise ValueError("lead_time_mean_days must be > 0 and lead_time_std_days >= 0")
    lt["is_placeholder"] = lt.get("is_placeholder", False).astype(str).str.lower().eq("true")
    return lt.set_index("series")


def sample_lead_times(mean: float, std: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """Whole-day lead times from a gamma with the given mean/std (deterministic if std=0)."""
    if std <= 0:
        draws = np.full(size, mean)
    else:
        shape = (mean / std) ** 2
        draws = rng.gamma(shape, std**2 / mean, size)
    return np.maximum(np.rint(draws), 1).astype(int)


def forecast_over(F: np.ndarray, days: float) -> np.ndarray:
    """Forecast demand over a (possibly fractional) number of days from rows of ``F``."""
    whole = int(np.floor(days))
    total = F[:, :whole].sum(axis=1)
    if days > whole:
        total = total + (days - whole) * F[:, whole]
    return total


def model_class(name: str):
    for cls in ALL_MODELS:
        if cls.name == name:
            return cls
    raise ValueError(f"unknown model {name!r}; choose from {[c.name for c in ALL_MODELS]}")


def safety_stock_for_series(y: pd.Series, mean_lt: float, std_lt: float, model: str, service_levels, rng):
    cls = model_class(model)
    dates, values = y.index, y.to_numpy(dtype=float)
    start = ev.split_index(dates, VALIDATION_START)
    max_lt = int(sample_lead_times(mean_lt, std_lt, 200_000, rng).max())
    horizon = max(max_lt, int(np.ceil(mean_lt)) + 1)

    m = cls().fit(values[:start], dates[:start])
    # Append one dummy day so the last row is the forecast made with all data (no look-ahead:
    # row i only uses values[:start + i]); targets beyond the data are never scored.
    ext_dates = pd.date_range(dates[0], periods=len(values) + 1, freq="D")
    F = np.clip(m.rolling_forecast(np.append(values, 0.0), ext_dates, start, horizon), 0, None)
    current, F = F[-1], F[:-1]  # forecast as of the last data day; 2022 validation rows

    # out-of-sample one-day-ahead error std (normal approximation input)
    sigma_e = float(np.std(values[start:] - F[:, 0], ddof=1))
    f_daily = float(forecast_over(current[None, :], mean_lt)[0] / mean_lt)

    # Monte Carlo over lead time and 2022 origins with a full window
    n_origins = len(values) - start
    L = sample_lead_times(mean_lt, std_lt, N_DRAWS, rng)
    origin = np.floor(rng.random(N_DRAWS) * (n_origins - L + 1)).astype(int)
    csum = np.concatenate([[0.0], np.cumsum(values[start:])])
    demand = csum[origin + L] - csum[origin]
    planned = forecast_over(F, mean_lt)[origin]
    shortfall = demand - planned

    rop_base = float(forecast_over(current[None, :], mean_lt)[0])
    rows = []
    for p in service_levels:
        z = stats.norm.ppf(p)
        ss_normal = z * np.sqrt(mean_lt * sigma_e**2 + f_daily**2 * std_lt**2)
        ss_emp = max(float(np.quantile(shortfall, p)), 0.0)
        rows.append(
            {
                "service_level": p,
                "lead_time_mean_days": mean_lt,
                "lead_time_std_days": std_lt,
                "daily_forecast": f_daily,
                "daily_error_std": sigma_e,
                "lead_time_demand_forecast": rop_base,
                "safety_stock_normal": ss_normal,
                "safety_stock_empirical": ss_emp,
                "reorder_point": rop_base + ss_emp,
                "safety_stock_days_of_cover": ss_emp / f_daily if f_daily > 0 else np.nan,
                "stockout_rate_2022_normal_ss": float(np.mean(shortfall > ss_normal)),
            }
        )
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lead-times", type=Path, default=LEAD_TIMES_CSV)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--service-level", type=float, action="append", help="repeatable; default 0.90 0.95 0.98 0.99")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    levels = tuple(args.service_level or SERVICE_LEVELS)
    rng = np.random.default_rng(args.seed)

    panel = load_demand()
    lt = load_lead_times(args.lead_times)
    missing = sorted(set(panel.columns) - set(lt.index))
    if missing:
        raise SystemExit(f"no lead time for {missing} in {args.lead_times}")

    frames = []
    for s in panel.columns:
        r = lt.loc[s]
        df = safety_stock_for_series(panel[s], float(r.lead_time_mean_days), float(r.lead_time_std_days), args.model, levels, rng)
        df.insert(0, "series", s)
        df.insert(1, "model", args.model)
        df["lead_time_is_placeholder"] = bool(r.is_placeholder)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    out.round(3).to_csv(args.out / "safety_stock.csv", index=False)

    main_level = 0.95 if 0.95 in levels else levels[0]
    t = out[out.service_level == main_level]
    table = pd.DataFrame(
        {
            "site": t.series,
            "lead time (days)": [f"{a:g} ± {b:g}" + (" (placeholder)" if ph else "") for a, b, ph in zip(t.lead_time_mean_days, t.lead_time_std_days, t.lead_time_is_placeholder)],
            "daily forecast": t.daily_forecast.map("{:,.0f}".format),
            "lead-time demand": t.lead_time_demand_forecast.map("{:,.0f}".format),
            "SS normal": t.safety_stock_normal.map("{:,.0f}".format),
            "SS empirical": t.safety_stock_empirical.map("{:,.0f}".format),
            "reorder point": t.reorder_point.map("{:,.0f}".format),
            "SS days of cover": t.safety_stock_days_of_cover.map("{:.1f}".format),
            "2022 stockout rate with SS normal": t.stockout_rate_2022_normal_ss.map("{:.1%}".format),
        }
    )
    by_level = out.pivot(index="series", columns="service_level", values="safety_stock_empirical")
    by_level.columns = [f"{c:.0%}" for c in by_level.columns]
    by_level = by_level.reset_index().rename(columns={"series": "site"})
    (args.out / "SAFETY_STOCK.md").write_text(
        "<!-- generated by python -m forecasting.safety_stock; do not edit -->\n"
        f"# Safety stock ({args.model} forecast, {main_level:.0%} cycle service level)\n\n"
        + _md(table)
        + "\n\n## Empirical safety stock by cycle service level (units)\n\n"
        + _md(by_level)
        + "\n"
    )
    pd.set_option("display.width", 220)
    print(table.to_string(index=False))
    print(by_level.round(0).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
