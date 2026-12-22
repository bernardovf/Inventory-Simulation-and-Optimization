"""Demand and lead-time scenarios for 2022, as input to a two-stage stochastic MIP (SAA).

    python -m forecasting.scenarios                     # dataset from forecasting/data.py
    DEMAND_DATASET=synthetic python -m forecasting.scenarios
    python -m forecasting.scenarios --n 50 --seed 7 --no-plots

What a scenario is
------------------
The demand history (2021) and the point forecast are **fixed**: every scenario shares
them. The point forecast is the ``combination`` model tuned on 2021 and projected at the
end of 31 Dec 2021 over all of 2022 (the forecast the "MIP whole year" uses). A scenario
is one *possible 2022 demand path* around that forecast, built from how far actual
demand strayed from the same model's forecasts during 2021. Scenarios are not
alternative forecasts.

The scenarios go to ``<dataset>/data/scenarios_training.csv`` (an input of
``simulation.stochastic_mip``), the charts and calibration tables to
``<dataset>/results/details/scenarios/``.

How a path is built (per series and scenario)
---------------------------------------------
Regular series (2021 ADI < 1.32)::

    demand_t = [(forecast_t + c) x error_t - c] x level_t x season_t

* ``error_t``: multiplicative error ratios (actual / forecast) from a rolling 2021
  backtest (origins from day 56, horizons 1-28). The path is filled with blocks of 7 or
  14 consecutive horizons taken from one backtest origin, so day-to-day correlation is
  kept. A block is drawn from origins whose target weekday matches the 2022 day
  (weekdays stay aligned), whose horizon is in the same bucket (1-7, 8-14, 15-28; longer
  horizons reuse 15-28) and whose 2021 target is in the same calendar quarter (season
  bucket).
* ``level_t``: slow drift of the level away from the fixed forecast, a log random walk
  (mean 1) whose daily variance is fitted to how the variance of 28-day log errors grows
  with the horizon in the same 2021 backtest (horizons up to ~300 days).
* ``season_t`` (only when ``SEASONAL_SHAPE`` is on): 2021's yearly swing (28-day level
  relative to a linear trend), shifted by -14..+14 days and scaled by 0.8-1.2 per
  scenario, relative to its value at the end of 2021 (where the forecast is anchored).

Intermittent / lumpy series (2021 ADI >= 1.32): each day has demand with the TSB
probability at the end of 2021; sizes are drawn from 2021's non-zero demands (the last
120 days when there are at least 15 of them), rescaled so the mean equals the TSB size,
and multiplied by ``level_t``.

Lead time: for every scenario and order day, a lead time drawn from the lead-time
distribution in ``lead_times.csv`` (gamma with its mean and std, whole days, at least 1).

Calibration: 2022 actuals are compared with the scenarios' 7-day totals (weeks from
1 Jan); about 90% of actual weeks should fall under the scenario P90.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # run as a file: make package imports work
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "forecasting"

from . import evaluate as ev
from .data import DATA_DIR, DATASET, DETAILS_DIR, SIM_END, SIM_START, load_demand
from .models import TSB, Combination
from .run_validation import VALIDATION_START, _md, _style
from .safety_stock import load_lead_times, sample_lead_times

# =============================================================================
# CONFIG
N_SCENARIOS = 50
SEED = 2022
SEASONAL_SHAPE = False      # apply 2021's yearly swing (shifted / rescaled) to 2022; see note
SHIFT_DAYS = 14             # peak shift drawn uniformly in -SHIFT_DAYS..+SHIFT_DAYS
AMPLITUDE = (0.8, 1.2)      # amplitude scale drawn uniformly in this range
# =============================================================================

OUT_DIR = DETAILS_DIR / "scenarios"  # fan charts and calibration
SCENARIOS_CSV = DATA_DIR / "scenarios_training.csv"  # the scenarios themselves: an input of the stochastic MIP
WARMUP = 56                 # first backtest origin (day index in 2021)
SHORT_H = 28                # horizons used for the daily error blocks
BUCKETS = ((0, 7), (7, 14), (14, 28))  # horizon buckets (0-based, end exclusive)
ADI_INTERMITTENT = 1.32
WINDOW = 28                 # days in the long-horizon level-error windows

BLUE, GRAY, TEXT, TEXT2 = "#257de0", "#9c9c9c", "#1f1f1f", "#6b6b6b"


# --------------------------------------------------------------------------- backtest


def backtest(y: np.ndarray, dates: pd.DatetimeIndex, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Rolling 2021 forecasts ``F[i, h]`` of day ``WARMUP + i + h`` made at the end of day ``WARMUP + i - 1``.

    The model is tuned on all of 2021 (in-sample parameters: only one year is available).
    Returns (F, A) with A the matching actuals (NaN past the end of 2021).
    """
    m = Combination().fit(y, dates)
    F = np.clip(m.rolling_forecast(y, dates, WARMUP, horizon), 0, None)
    tgt = np.arange(WARMUP, len(y))[:, None] + np.arange(horizon)[None, :]
    A = np.where(tgt < len(y), y[np.minimum(tgt, len(y) - 1)], np.nan)
    return F, A


def point_forecast(y: np.ndarray, dates: pd.DatetimeIndex, n: int) -> np.ndarray:
    """Forecast of the next ``n`` days made at the end of the last day of ``y`` (as the whole-year MIP)."""
    m = Combination().fit(y, dates)
    ext = pd.date_range(dates[0], periods=len(y) + 1, freq="D")
    return np.clip(m.rolling_forecast(np.append(y, 0.0), ext, len(y), n)[0], 0, None)


def yearly_swing(y: np.ndarray) -> np.ndarray:
    """2021's slow swing: centred 28-day mean relative to its linear trend, minus 1."""
    lvl = pd.Series(y).rolling(WINDOW, center=True, min_periods=WINDOW // 2).mean().to_numpy()
    t = np.arange(len(y))
    trend = np.polyval(np.polyfit(t, lvl, 1), t)
    return lvl / np.maximum(trend, 1e-9) - 1


def level_params(F: np.ndarray, A: np.ndarray, c: float, min_n: int | None = None) -> dict:
    """How far 28-day demand strays from the forecast in the 2021 backtest.

    For non-overlapping 28-day windows starting ``h0`` days after the origin (only windows
    with at least ``min_n`` origins; by default 100, or a third of them all when the
    training period is shorter than a year): ``var`` = mean variance of log(actual / forecast)
    over the windows, ``rho`` = correlation of that log error between consecutive windows
    of the same origin (how persistent a level error is), ``slope`` = growth of the
    variance per day of horizon (random-walk part, 0 if it does not grow).
    """
    min_n = min(100, F.shape[0] // 3) if min_n is None else min_n
    logs, h0s = [], []
    for h0 in range(0, F.shape[1] - WINDOW + 1, WINDOW):
        a, f = A[:, h0 : h0 + WINDOW].sum(axis=1), F[:, h0 : h0 + WINDOW].sum(axis=1)
        logs.append(np.log((a + WINDOW * c) / (f + WINDOW * c)))
        h0s.append(h0)
    L = np.array(logs)  # (windows, origins), NaN past 2021
    n = (~np.isnan(L)).sum(axis=1)
    keep = n >= min_n
    var = np.nanvar(L[keep], axis=1)
    corr = []
    for k in np.flatnonzero(keep)[:-1]:
        ok = ~np.isnan(L[k]) & ~np.isnan(L[k + 1])
        if ok.sum() >= min_n:
            corr.append(np.corrcoef(L[k, ok], L[k + 1, ok])[0, 1])
    slope = np.polyfit(np.array(h0s)[keep], var, 1)[0] if keep.sum() >= 3 else 0.0
    return {"var": float(var.mean()), "rho": float(np.clip(np.mean(corr) if corr else 0.5, 0.05, 0.95)),
            "slope": max(float(slope), 0.0)}


def window_log_var(base: np.ndarray, ref: np.ndarray, c: float) -> float:
    """Variance of log(28-day total of base paths / 28-day total of ref) over paths and windows."""
    w = base.shape[1] // WINDOW
    b = base[:, : w * WINDOW].reshape(base.shape[0], w, WINDOW).sum(axis=2)
    r = ref[: w * WINDOW].reshape(w, WINDOW).sum(axis=1)
    return float(np.var(np.log((b + WINDOW * c) / (r + WINDOW * c))))


# --------------------------------------------------------------------------- scenario pieces


def error_paths(F, A, dates21, dates22, c, n, rng) -> np.ndarray:
    """(n, len(dates22)) error ratios (actual + c) / (forecast + c), block-bootstrapped from the backtest.

    ``c`` (2% of mean daily demand) keeps the ratio finite on near-zero forecasts; a path is
    turned back into demand with ``ratio x (forecast + c) - c``, so a zero day stays zero.
    """
    R = (A[:, :SHORT_H] + c) / (F[:, :SHORT_H] + c)
    cap = np.nanquantile(R, 0.995)
    R = np.minimum(R, cap)
    R = R / np.nanmean(R)  # mean one, so the scenarios are centred on the point forecast
    n_orig = R.shape[0]
    o_idx = np.arange(n_orig)[:, None]
    tgt = WARMUP + o_idx + np.arange(SHORT_H)[None, :]  # target day index in 2021
    tgt_c = np.minimum(tgt, len(dates21) - 1)
    t_dow = dates21.dayofweek.values[tgt_c]
    t_q = dates21.quarter.values[tgt_c]
    valid = ~np.isnan(R)

    out = np.empty((n, len(dates22)))
    for s in range(n):
        d = 0
        while d < len(dates22):
            L = int(rng.choice((7, 14)))
            h = min(d, SHORT_H - 1)
            lo, hi = next(b for b in BUCKETS if b[0] <= h < b[1])
            hs_max = min(hi - 1, SHORT_H - L)
            hs_range = np.arange(lo, max(hs_max, lo) + 1)
            hs_range = hs_range[hs_range + L <= SHORT_H]
            if len(hs_range) == 0:
                hs_range = np.array([SHORT_H - L])
            cand = []
            for strict in (True, False):  # relax the season bucket if nothing matches
                for hs in hs_range:
                    ok = valid[:, hs + L - 1] & (t_dow[:, hs] == dates22[d].dayofweek)
                    if strict:
                        ok &= t_q[:, hs] == dates22[d].quarter
                    cand += [(o, hs) for o in np.flatnonzero(ok)]
                if cand:
                    break
            o, hs = cand[rng.integers(len(cand))]
            k = min(L, len(dates22) - d)
            out[s, d : d + k] = R[o, hs : hs + k]
            d += k
    return out


def level_paths(p: dict, extra_var: float, n_days: int, n: int, rng) -> np.ndarray:
    """Mean-one multiplicative level error: a stationary AR(1) in logs plus a random walk.

    The AR(1) keeps the persistence ``rho`` between consecutive 28-day windows; its
    variance is set so that, together with the daily error blocks, 28-day totals stray
    from the forecast as much as in the 2021 backtest (``extra_var`` = what is missing).
    """
    phi = p["rho"] ** (1 / WINDOW)
    i = np.arange(WINDOW)
    shrink = (phi ** np.abs(i[:, None] - i[None, :])).mean()  # variance kept by a 28-day mean
    s2 = max(extra_var, 0.0) / shrink
    x = np.empty((n, n_days))
    x[:, 0] = rng.normal(0, np.sqrt(s2), n)  # stationary start: the error exists from day 1
    eps = rng.normal(0, np.sqrt(s2 * (1 - phi**2)), (n, n_days))
    for t in range(1, n_days):
        x[:, t] = phi * x[:, t - 1] + eps[:, t]
    rw = np.cumsum(rng.normal(0, np.sqrt(p["slope"]), (n, n_days)), axis=1)
    t = np.arange(1, n_days + 1)
    return np.exp(x - s2 / 2 + rw - p["slope"] * t / 2)


def season_paths(swing21: np.ndarray, dates22: pd.DatetimeIndex, n: int, rng) -> np.ndarray:
    """2021 swing moved to 2022 with a random shift and amplitude, relative to its end-2021 value."""
    sw = pd.Series(swing21).ffill().bfill().to_numpy()
    anchor = 1 + sw[-14:].mean()
    doy = np.minimum(dates22.dayofyear.values - 1, len(sw) - 1)
    out = np.empty((n, len(dates22)))
    for s in range(n):
        shift = int(rng.integers(-SHIFT_DAYS, SHIFT_DAYS + 1))
        amp = rng.uniform(*AMPLITUDE)
        src = np.clip(doy - shift, 0, len(sw) - 1)
        out[s] = np.maximum(1 + amp * sw[src], 0.05) / anchor
    return out


def intermittent_paths(y: np.ndarray, dates21, n_days: int, n: int, rng) -> tuple[np.ndarray, dict]:
    m = TSB().fit(y, dates21)
    a, b = m.params["alpha"], m.params["beta"]
    z, p = m.z0, m.p0
    for v in y:  # TSB state at the end of 2021
        p += b * ((v > 0) - p)
        if v > 0:
            z += a * (v - z)
    nz_recent = y[-120:][y[-120:] > 0]
    pool = nz_recent if len(nz_recent) >= 15 else y[y > 0]
    sizes = rng.choice(pool, (n, n_days)) * (z / pool.mean())
    occur = rng.random((n, n_days)) < p
    return occur * sizes, {"tsb_p": p, "tsb_size": z, "size_pool": len(pool)}


# --------------------------------------------------------------------------- main per series


def scenarios_for_series(y21: pd.Series, dates22: pd.DatetimeIndex, n: int, rng, seasonal: bool):
    y, dates21 = y21.to_numpy(float), y21.index
    nd = len(dates22)
    fc = point_forecast(y, dates21, nd)
    c = 0.02 * max(y.mean(), 1e-9)
    F, A = backtest(y, dates21, horizon=len(y) - WARMUP)
    recent = y[-182:]
    adi = len(recent) / max((recent > 0).sum(), 1)  # last half of 2021, so a launch or phase-out counts
    lp = level_params(F, A, c)
    info = {"ADI_H2_2021": adi} | {f"level_{k}": v for k, v in lp.items()}
    if adi >= ADI_INTERMITTENT:
        base, extra = intermittent_paths(y, dates21, nd, n, rng)
        ref = np.full(nd, extra["tsb_p"] * extra["tsb_size"])
        info |= {"method": "intermittent (TSB Bernoulli x past sizes x level)"} | extra
    else:
        base = np.maximum(error_paths(F, A, dates21, dates22, c, n, rng) * (fc[None, :] + c) - c, 0)
        ref = fc
        info["method"] = "regular (forecast x error blocks x level)"
    if seasonal and adi < ADI_INTERMITTENT:
        base = base * season_paths(yearly_swing(y), dates22, n, rng)
        info["method"] += " x seasonal shape"
    vb = window_log_var(base, ref, c)
    info["blocks_28d_var"] = vb
    D = base * level_paths(lp, lp["var"] - vb, nd, n, rng)
    return fc, np.rint(np.maximum(D, 0)), info


def calibration(actual: pd.Series, D: np.ndarray, dates22: pd.DatetimeIndex) -> dict:
    """Coverage of 7-day actual totals by the scenario quantiles (weeks from 1 Jan, full weeks only)."""
    n_obs = int(actual.reindex(dates22).notna().sum())
    weeks = n_obs // 7
    if weeks == 0:
        return {}
    a = actual.reindex(dates22).to_numpy()[: weeks * 7].reshape(weeks, 7).sum(axis=1)
    s = D[:, : weeks * 7].reshape(D.shape[0], weeks, 7).sum(axis=2)
    q10, q50, q90 = np.quantile(s, [0.1, 0.5, 0.9], axis=0)
    return {
        "weeks": weeks,
        "share_below_P10": float((a < q10).mean()),
        "share_below_P50": float((a <= q50).mean()),
        "share_below_P90": float((a <= q90).mean()),
        "share_in_P10_P90": float(((a >= q10) & (a <= q90)).mean()),
    }


def plot_fan(series, dates22, fc, D, actual, path: Path, title_note: str = ""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wk_idx = np.arange(len(dates22)) // 7
    full = np.bincount(wk_idx) == 7
    wk = lambda v: np.bincount(wk_idx, weights=v)[full]  # noqa: E731
    S = np.array([wk(d) for d in D])
    x = dates22[::7][full]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    q = np.quantile(S, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    ax.fill_between(x, q[0], q[4], color=BLUE, alpha=0.15, linewidth=0, label="Scenarios P5-P95")
    ax.fill_between(x, q[1], q[3], color=BLUE, alpha=0.30, linewidth=0, label="Scenarios P25-P75")
    for k in range(3):
        ax.plot(x, S[k], color=BLUE, linewidth=0.7, alpha=0.6, label="Three scenario paths" if k == 0 else None)
    ax.plot(x, wk(fc), color=TEXT, linewidth=2, linestyle="--", label="Point forecast (fixed)")
    a = actual.reindex(dates22).to_numpy()
    aw = pd.Series(np.bincount(wk_idx, weights=np.nan_to_num(a))[full], index=x)
    have = np.bincount(wk_idx, weights=~np.isnan(a))[full] == 7
    ax.plot(x[have], aw[have], color=GRAY, linewidth=2, label="2022 actual")
    _style(ax)
    ax.set_ylim(bottom=0)
    ax.set_title(f"{series}: 2022 weekly demand, {D.shape[0]} scenarios{title_note}", loc="left", fontsize=10, color=TEXT)
    ax.set_ylabel("units / week", fontsize=8, color=TEXT2)
    ax.legend(loc="upper left", frameon=False, fontsize=7, ncol=3, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=N_SCENARIOS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--seasonal-shape", action=argparse.BooleanOptionalAction, default=SEASONAL_SHAPE)
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="folder for the charts and calibration tables")
    ap.add_argument("--scenarios", type=Path, default=SCENARIOS_CSV, help="where to write the scenario file")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    panel = load_demand()
    start = ev.split_index(panel.index, VALIDATION_START)
    dates22 = pd.date_range(SIM_START, SIM_END, freq="D")
    lt = load_lead_times()

    frames, info_rows = [], []
    for series in panel.columns:
        site, product = series.split("/")
        fc, D, info = scenarios_for_series(panel[series].iloc[:start], dates22, args.n, rng, args.seasonal_shape)
        L = sample_lead_times(lt.loc[series, "lead_time_mean_days"], lt.loc[series, "lead_time_std_days"], D.size, rng)
        frames.append(
            pd.DataFrame(
                {
                    "Site": site,
                    "Product": product,
                    "scenario": np.repeat(np.arange(1, args.n + 1), len(dates22)),
                    "date": np.tile(dates22.strftime("%Y-%m-%d"), args.n),
                    "demand": D.ravel().astype(int),
                    "lead_time_days": L,
                    "point_forecast": np.tile(fc.round(1), args.n),
                }
            )
        )
        actual = panel[series].iloc[start:]
        cal = calibration(actual, D, dates22)
        info_rows.append({"Site": site, "Product": product} | info | cal | {
            "forecast_2022_total": fc.sum(), "scenario_mean_total": D.sum(axis=1).mean(),
            "scenario_P10_total": np.quantile(D.sum(axis=1), 0.1), "scenario_P90_total": np.quantile(D.sum(axis=1), 0.9)})
        if not args.no_plots:
            (args.out / "fan_charts").mkdir(exist_ok=True)
            plot_fan(series, dates22, fc, D, actual, args.out / "fan_charts" / f"{site}_{product}.png")
        print(f"{series:32s} {info['method'][:12]:12s} P90 coverage {cal.get('share_below_P90', np.nan):.0%}", flush=True)

    long = pd.concat(frames, ignore_index=True)
    args.scenarios.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(args.scenarios, index=False)
    summary = pd.DataFrame(info_rows)
    summary.round(4).to_csv(args.out / "scenario_summary.csv", index=False)
    write_tables(summary, args, args.out / "TABLES.md")
    return long, summary


def write_tables(summary: pd.DataFrame, args, path: Path):
    t = pd.DataFrame(
        {
            "Site": summary.Site if summary.Site.is_unique else summary.Site + "/" + summary.Product,
            "method": summary.method.str.split(" ").str[0],
            "ADI H2 2021": summary.ADI_H2_2021.map("{:.2f}".format),
            "weeks checked": summary.get("weeks", pd.Series(0, index=summary.index)).fillna(0).astype(int).map(str),
            "actual < P10": summary.share_below_P10.map("{:.0%}".format),
            "actual <= P50": summary.share_below_P50.map("{:.0%}".format),
            "actual <= P90": summary.share_below_P90.map("{:.0%}".format),
            "2022 forecast": summary.forecast_2022_total.map("{:,.0f}".format),
            "scenario P10-P90 (year)": [f"{a:,.0f} - {b:,.0f}" for a, b in zip(summary.scenario_P10_total, summary.scenario_P90_total)],
        }
    )
    head = (f"<!-- generated by python -m forecasting.scenarios; do not edit -->\n# Scenario calibration ({DATASET} data, "
            f"{args.n} scenarios, seed {args.seed}, seasonal shape {'on' if args.seasonal_shape else 'off'})\n\n"
            "Share of 2022 7-day actual totals (weeks from 1 Jan) below each scenario quantile. "
            "Well calibrated: about 10% / 50% / 90%.\n\n")
    path.write_text(head + _md(t) + "\n")


if __name__ == "__main__":
    main()
