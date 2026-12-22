"""Fit every model on 2021 per plant/product, validate on 2022, write results and a report.

    python -m forecasting.run_validation            # writes <dataset>/results/details/forecasting/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # run as a file (python forecasting/x.py, IDE "Run"): make package imports work
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "forecasting"

from . import evaluate as ev
from .data import DETAILS_DIR, SIM_START, load_demand

OUT_DIR = DETAILS_DIR / "forecasting"
VALIDATION_START = SIM_START
SELECT_BY = "RMSE"  # point forecasts target the mean, and RMSE drives safety-stock sigma

GRAY, BLUE = "#9c9c9c", "#257de0"
TEXT, TEXT2 = "#1f1f1f", "#6b6b6b"


def evaluate_all(panel: pd.DataFrame):
    daily, lead, quant, params, fcs, totals = [], [], [], [], [], []
    for series in panel.columns:
        y = panel[series]
        start = ev.split_index(y.index, VALIDATION_START)
        fc, p = ev.run_series(y, VALIDATION_START)
        fc.insert(0, "series", series)
        tot = ev.lead_time_totals(fc.drop(columns="series"))
        tot.insert(0, "series", series)
        d = ev.daily_metrics(fc, ev.naive_scale(y.values[:start], 7))
        l_ = ev.lead_time_metrics(tot, ev.lead_time_scale(y.values[:start]))
        q = ev.error_quantiles(tot)
        for df in (d, l_, q):
            df.insert(0, "series", series)
        daily.append(d)
        lead.append(l_)
        quant.append(q)
        params += [{"series": series, "model": k, "params": v} for k, v in p.items()]
        fcs.append(fc)
        totals.append(tot)
    cat = lambda xs: pd.concat(xs, ignore_index=True)  # noqa: E731
    return cat(daily), cat(lead), cat(quant), pd.DataFrame(params), cat(fcs), cat(totals)


def add_skill(m: pd.DataFrame) -> pd.DataFrame:
    """RMSE skill vs the seasonal-naive baseline: 1 - RMSE_model / RMSE_seasonal_naive."""
    ref = m[m.model == "seasonal_naive"].set_index("series").RMSE
    m = m.copy()
    m["RMSE_skill_vs_seasonal_naive"] = 1 - m.RMSE / m.series.map(ref)
    m["rank"] = m.groupby("series")[SELECT_BY].rank(method="first").astype(int)
    return m


def pick_best(daily: pd.DataFrame, lead: pd.DataFrame) -> pd.DataFrame:
    """Best model per series by lead-time RMSE, plus the best baseline for comparison."""
    rows = []
    for s, g in lead.groupby("series"):
        best = g.sort_values(SELECT_BY).iloc[0]
        base = g[g.model.map(ev.is_baseline)].sort_values(SELECT_BY).iloc[0]
        dbest = daily[(daily.series == s) & (daily.model == best.model)].iloc[0]
        dbase = daily[(daily.series == s) & (daily.model == base.model)].iloc[0]
        rows.append(
            {
                "series": s,
                "best_model": best.model,
                "daily_RMSE": dbest.RMSE,
                "daily_WAPE": dbest.WAPE,
                "lead_RMSE": best.RMSE,
                "lead_WAPE": best.WAPE,
                "lead_bias_pct": best.bias_pct,
                "lead_error_std": best.error_std,
                "best_baseline": base.model,
                "baseline_daily_RMSE": dbase.RMSE,
                "baseline_lead_RMSE": base.RMSE,
                "lead_RMSE_improvement": 1 - best.RMSE / base.RMSE,
            }
        )
    return pd.DataFrame(rows)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d0d0d0")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_weekly(fcs: pd.DataFrame, best: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = list(best.series)
    fig, axes = plt.subplots(len(series), 1, figsize=(9, 2.1 * len(series)), sharex=True)
    for ax, s in zip(np.atleast_1d(axes), series):
        m = best.set_index("series").loc[s, "best_model"]
        d = fcs[(fcs.series == s) & (fcs.model == m) & (fcs.h == 1)].set_index("target_date")
        wk = d[["actual", "forecast"]].resample("W-SUN").sum()
        wk = wk[d.index.to_series().resample("W-SUN").size() == 7]  # full weeks only
        ax.plot(wk.index, wk.actual, color=GRAY, linewidth=2, label="Actual")
        ax.plot(wk.index, wk.forecast, color=BLUE, linewidth=2, label=f"Forecast ({m}, 1 day ahead)")
        _style(ax)
        ax.set_title(f"{s}", loc="left", fontsize=9, color=TEXT)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
        ax.set_ylim(bottom=0)
    np.atleast_1d(axes)[0].legend(loc="upper right", frameon=False, fontsize=8, ncol=2, labelcolor=TEXT)
    fig.suptitle("2022 weekly demand: actual vs forecast (units per week)", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lead_errors(totals: pd.DataFrame, best: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = list(best.series)
    fig, axes = plt.subplots(1, len(series), figsize=(2.3 * len(series), 2.6), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), series):
        m = best.set_index("series").loc[s, "best_model"]
        short = totals[(totals.series == s) & (totals.model == m)].eval("actual - forecast")
        ax.hist(short, bins=24, color=BLUE, edgecolor="white", linewidth=1)
        q95 = short.quantile(0.95)
        ax.axvline(q95, color=TEXT, linewidth=1, linestyle="--")
        ax.text(q95, ax.get_ylim()[1] * 0.95, f" p95 {q95 / 1000:.1f}k", fontsize=7, color=TEXT, va="top")
        ax.axvline(0, color="#d0d0d0", linewidth=1)
        _style(ax)
        ax.set_title(f"{s} ({m})", loc="left", fontsize=8, color=TEXT)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    np.atleast_1d(axes)[0].set_ylabel("origins (days)", fontsize=8, color=TEXT2)
    fig.suptitle("2022 7-day lead-time shortfall (actual - forecast, units)", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


RECOMMENDED_MODEL = "combination"


def full_horizon_table(panel: pd.DataFrame, fcs: pd.DataFrame, model: str = RECOMMENDED_MODEL) -> pd.DataFrame:
    """Site, Product, Date, Demand, Forecast over the whole history.

    Training period (before VALIDATION_START): Forecast = Demand. Validation period:
    the model's one-day-ahead forecast (made with actuals up to the previous day).
    """
    long = panel.rename_axis(index="Date", columns="series").stack().rename("Demand").reset_index()
    long[["Site", "Product"]] = long.series.str.split("/", expand=True)
    f = fcs[(fcs.model == model) & (fcs.h == 1)].set_index(["series", "target_date"]).forecast
    key = pd.MultiIndex.from_arrays([long.series, long.Date])
    long["Forecast"] = f.reindex(key).to_numpy()
    train = long.Date < pd.Timestamp(VALIDATION_START)
    long.loc[train, "Forecast"] = long.loc[train, "Demand"]
    assert long.Forecast.notna().all()
    long = long.sort_values(["Site", "Product", "Date"])[["Site", "Product", "Date", "Demand", "Forecast"]]
    long["Date"] = long.Date.dt.strftime("%Y-%m-%d")
    long["Demand"] = long.Demand.round().astype(int)
    return long.round({"Forecast": 1}).reset_index(drop=True)


def _md(df: pd.DataFrame, fmt: str = "{:,.0f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|"]
    for _, r in df.iterrows():
        cells = [r[c] if isinstance(r[c], str) else fmt.format(r[c]) for c in cols]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def model_table(metrics: pd.DataFrame, value: str, fmt: str) -> str:
    t = metrics.pivot(index="model", columns="series", values=value)
    t = t.loc[t.mean(axis=1).sort_values().index] if value != "bias_pct" else t
    return _md(t.reset_index(), fmt)


def write_tables(daily, lead, quant, best, path: Path):
    """Write the generated metric tables that REPORT.md quotes."""
    b = best.copy()
    pct = lambda v: f"{v:+.1%}"  # noqa: E731
    b_tbl = pd.DataFrame(
        {
            "site": b.series,
            "best model (7-day RMSE)": b.best_model,
            "daily RMSE": b.daily_RMSE.map("{:,.0f}".format),
            "daily WAPE": b.daily_WAPE.map("{:.0%}".format),
            "7-day RMSE": b.lead_RMSE.map("{:,.0f}".format),
            "7-day WAPE": b.lead_WAPE.map("{:.0%}".format),
            "7-day bias": b.lead_bias_pct.map(pct),
            "best baseline": b.best_baseline,
            "baseline 7-day RMSE": b.baseline_lead_RMSE.map("{:,.0f}".format),
            "RMSE gain vs baseline": b.lead_RMSE_improvement.map("{:.0%}".format),
        }
    )
    q = quant[quant.model == "combination"].drop(columns="model").rename(columns={"series": "site"})
    lt = lead[lead.model == "combination"].set_index("series").error_std
    q.insert(1, "error_std", q.site.map(lt))
    parts = [
        "## Best model per site\n\n" + _md(b_tbl),
        "## One-day-ahead RMSE, all models (units/day)\n\n" + model_table(daily, "RMSE", "{:,.0f}"),
        "## One-day-ahead MASE (scale: 2021 seasonal-naive MAE)\n\n" + model_table(daily, "MASE", "{:.3f}"),
        "## 7-day lead-time demand RMSE, all models (units/7 days)\n\n" + model_table(lead, "RMSE", "{:,.0f}"),
        "## 7-day lead-time WAPE\n\n" + model_table(lead, "WAPE", "{:.1%}"),
        "## 7-day lead-time bias (forecast - actual, % of actual)\n\n" + model_table(lead, "bias_pct", "{:+.1%}"),
        "## 7-day shortfall quantiles for the `combination` model (actual - forecast, units)\n\n" + _md(q),
    ]
    path.write_text("<!-- generated by python -m forecasting.run_validation; do not edit -->\n# Validation tables (train 2021, validate 2022)\n\n" + "\n\n".join(parts) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    panel = load_demand()
    daily, lead, quant, params, fcs, totals = evaluate_all(panel)
    daily, lead = add_skill(daily), add_skill(lead)
    best = pick_best(daily, lead)

    r = lambda df: df.round(4)  # noqa: E731
    r(daily).to_csv(args.out / "metrics_daily_h1.csv", index=False)
    r(lead).to_csv(args.out / "metrics_7day_lead_time.csv", index=False)
    r(quant).to_csv(args.out / "lead_time_shortfall_quantiles.csv", index=False)
    params.to_csv(args.out / "model_params.csv", index=False)
    r(best).to_csv(args.out / "best_model_per_site.csv", index=False)
    fcs[fcs.h == 1].drop(columns="h").round({"forecast": 2}).to_csv(args.out / "forecasts_2022_h1.csv", index=False)
    totals.round({"forecast": 2, "error": 2}).to_csv(args.out / "forecasts_2022_7day_totals.csv", index=False)
    full_horizon_table(panel, fcs).to_csv(args.out / "demand_forecast_full_horizon.csv", index=False)
    write_tables(daily, lead, quant, best, args.out / "TABLES.md")
    if not args.no_plots:
        plot_weekly(fcs, best, args.out / "weekly_actual_vs_forecast.png")
        plot_lead_errors(totals, best, args.out / "lead_time_error_distribution.png")

    pd.set_option("display.width", 200)
    print(best.round(3).to_string(index=False))
    return daily, lead, quant, best


if __name__ == "__main__":
    main()
