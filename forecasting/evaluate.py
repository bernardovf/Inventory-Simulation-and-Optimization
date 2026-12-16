"""Train-on-2021 / validate-on-2022 rolling-origin evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import ALL_MODELS, BASELINES

LEAD_TIME = 7  # days summed for the lead-time demand metrics


def split_index(dates: pd.DatetimeIndex, validation_start: str) -> int:
    return int(np.searchsorted(dates, pd.Timestamp(validation_start)))


def run_series(y: pd.Series, validation_start: str = "2022-01-01", horizon: int = LEAD_TIME, models=ALL_MODELS):
    """Fit every model on data before ``validation_start`` and forecast the rest rolling.

    Returns (forecasts, params): ``forecasts`` is a long DataFrame with one row per
    model, origin and horizon; ``params`` maps model name to its tuned parameters.
    """
    dates = y.index
    values = y.to_numpy(dtype=float)
    start = split_index(dates, validation_start)
    origins = dates[start:]
    frames, params = [], {}
    for cls in models:
        m = cls().fit(values[:start], dates[:start])
        F = np.clip(m.rolling_forecast(values, dates, start, horizon), 0.0, None)
        params[m.name] = m.describe()
        for h in range(horizon):
            tgt = np.arange(start, len(values)) + h
            ok = tgt < len(values)
            frames.append(
                pd.DataFrame(
                    {
                        "model": m.name,
                        "origin": origins[ok],
                        "h": h + 1,
                        "target_date": dates[tgt[ok]],
                        "forecast": F[ok, h],
                        "actual": values[tgt[ok]],
                    }
                )
            )
    return pd.concat(frames, ignore_index=True), params


def _scores(err: np.ndarray, actual: np.ndarray, scale: float) -> dict:
    mae = np.abs(err).mean()
    return {
        "MAE": mae,
        "RMSE": np.sqrt(np.mean(err**2)),
        "WAPE": np.abs(err).sum() / actual.sum(),
        "bias_pct": err.sum() / actual.sum(),
        "MASE": mae / scale,
    }


def daily_metrics(fc: pd.DataFrame, scale: float) -> pd.DataFrame:
    """One-day-ahead (h=1) accuracy per model. Error = forecast - actual."""
    d = fc[fc.h == 1]
    rows = []
    for name, g in d.groupby("model", sort=False):
        err = (g.forecast - g.actual).to_numpy()
        rows.append({"model": name, **_scores(err, g.actual.to_numpy(), scale)})
    return pd.DataFrame(rows)


def lead_time_totals(fc: pd.DataFrame, lead_time: int = LEAD_TIME) -> pd.DataFrame:
    """Sum forecasts and actuals over h = 1..lead_time for each origin with a full window."""
    d = fc[fc.h <= lead_time]
    g = d.groupby(["model", "origin"], sort=False).agg(forecast=("forecast", "sum"), actual=("actual", "sum"), n=("h", "size"))
    g = g[g.n == lead_time].drop(columns="n").reset_index()
    g["error"] = g.forecast - g.actual
    return g


def lead_time_metrics(totals: pd.DataFrame, scale: float) -> pd.DataFrame:
    rows = []
    for name, g in totals.groupby("model", sort=False):
        err = g.error.to_numpy()
        rows.append({"model": name, **_scores(err, g.actual.to_numpy(), scale), "error_std": err.std(ddof=1)})
    return pd.DataFrame(rows)


def error_quantiles(totals: pd.DataFrame, qs=(0.05, 0.1, 0.5, 0.9, 0.95, 0.99)) -> pd.DataFrame:
    """Quantiles of (actual - forecast) lead-time demand: the shortfall a buffer must cover."""
    short = totals.assign(shortfall=totals.actual - totals.forecast)
    out = short.groupby("model", sort=False).shortfall.quantile(list(qs)).unstack()
    out.columns = [f"q{int(round(q * 100)):02d}" for q in qs]
    return out.reset_index()


def naive_scale(y_train: np.ndarray, lag: int) -> float:
    """In-sample MAE of the lag-``lag`` naive forecast on training data (MASE denominator)."""
    return float(np.abs(y_train[lag:] - y_train[:-lag]).mean())


def lead_time_scale(y_train: np.ndarray, lead_time: int = LEAD_TIME) -> float:
    """MAE of 'next L days = last L days' on training data, the MASE scale for L-day totals."""
    s = np.convolve(y_train, np.ones(lead_time), mode="valid")
    return float(np.abs(s[lead_time:] - s[:-lead_time]).mean())


def is_baseline(name: str) -> bool:
    return name in BASELINES
