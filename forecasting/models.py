"""Forecasting models for daily, spiky demand.

Every model follows the same protocol:

* ``fit(y_train)`` tunes parameters on the training history only (grid search on
  one-step-ahead squared error, after a warm-up period).
* ``rolling_forecast(y, start, horizon)`` returns an array ``F`` of shape
  ``(len(y) - start, horizon)``. Row ``i`` is the forecast made at the end of day
  ``start + i - 1`` (using ``y[:start + i]`` only) for days ``start + i ... start + i + horizon - 1``.
  Parameters stay frozen; only the model state is updated with new actuals, which is how
  the model would run in production between re-tunings.

Forecasts are point forecasts of the mean and are clipped at zero.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

SEASON = 7  # weekly cycle
WARMUP = 28  # days ignored when scoring in-sample fits


def _sse(y: np.ndarray, f: np.ndarray) -> float:
    e = y[WARMUP:] - f[WARMUP:]
    return float(np.dot(e, e))


class Model:
    name: str = "model"
    params: dict

    def __init__(self) -> None:
        self.params = {}

    def fit(self, y: np.ndarray, dates: pd.DatetimeIndex) -> "Model":
        self.train_dates = dates
        return self

    def rolling_forecast(self, y: np.ndarray, dates: pd.DatetimeIndex, start: int, horizon: int) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> str:
        return ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in self.params.items())


# --------------------------------------------------------------------------- baselines


class Naive(Model):
    """Tomorrow (and every later day) equals the last observed day."""

    name = "naive"

    def rolling_forecast(self, y, dates, start, horizon):
        last = y[start - 1 : len(y) - 1]
        return np.repeat(last[:, None], horizon, axis=1)


class SeasonalNaive(Model):
    """Each day equals the same weekday last week."""

    name = "seasonal_naive"

    def rolling_forecast(self, y, dates, start, horizon):
        n = len(y) - start
        out = np.empty((n, horizon))
        for i in range(n):
            o = start + i
            for h in range(horizon):
                out[i, h] = y[o + h - SEASON * (1 + h // SEASON)]
        return out


class TrainMean(Model):
    """Flat forecast at the training-period average (never updated)."""

    name = "train_mean"

    def fit(self, y, dates):
        super().fit(y, dates)
        self.params = {"mean": float(y.mean())}
        return self

    def rolling_forecast(self, y, dates, start, horizon):
        return np.full((len(y) - start, horizon), self.params["mean"])


# --------------------------------------------------------------------------- smoothing models


class MovingAverage(Model):
    """Flat forecast at the mean of the last ``window`` days; window tuned on training data."""

    name = "moving_average"
    grid = (7, 14, 28, 56, 91)

    def _one_step(self, y, w):
        c = np.concatenate([[0.0], np.cumsum(y)])
        f = np.full(len(y), np.nan)
        idx = np.arange(1, len(y))
        lo = np.maximum(idx - w, 0)
        f[1:] = (c[idx] - c[lo]) / (idx - lo)
        f[0] = y[0]
        return f

    def fit(self, y, dates):
        super().fit(y, dates)
        best = min(self.grid, key=lambda w: _sse(y[max(self.grid):], self._one_step(y, w)[max(self.grid):]))
        self.params = {"window": int(best)}
        return self

    def rolling_forecast(self, y, dates, start, horizon):
        f = self._one_step(y, self.params["window"])
        return np.repeat(f[start:, None], horizon, axis=1)


class SeasonalMovingAverage(Model):
    """Each weekday forecast as the mean of that weekday over the last ``weeks`` weeks."""

    name = "seasonal_moving_average"
    grid = (2, 3, 4, 6, 8, 12)

    def _forecast_for(self, y, origin, target, weeks):
        # mean of y[target - 7k] for k = 1..weeks with index < origin
        k0 = int(np.ceil((target - origin + 1) / SEASON))
        idx = target - SEASON * np.arange(k0, k0 + weeks)
        idx = idx[idx >= 0]
        return y[idx].mean() if len(idx) else y[:origin].mean()

    def fit(self, y, dates):
        super().fit(y, dates)
        burn = SEASON * max(self.grid)

        def sse(w):
            f = np.array([self._forecast_for(y, t, t, w) for t in range(burn, len(y))])
            e = y[burn:] - f
            return float(np.dot(e, e))

        self.params = {"weeks": int(min(self.grid, key=sse))}
        return self

    def rolling_forecast(self, y, dates, start, horizon):
        n = len(y) - start
        w = self.params["weeks"]
        out = np.empty((n, horizon))
        for i in range(n):
            o = start + i
            for h in range(horizon):
                out[i, h] = self._forecast_for(y, o, o + h, w)
        return out


class SES(Model):
    """Simple exponential smoothing; alpha tuned on training data."""

    name = "ses"
    grid = tuple(np.round(np.arange(0.01, 0.51, 0.01), 2))

    @staticmethod
    def _levels(y, alpha, l0):
        # level[t] = level after observing y[t-1]; level[0] = l0
        lv = np.empty(len(y) + 1)
        lv[0] = l0
        for t, v in enumerate(y):
            lv[t + 1] = lv[t] + alpha * (v - lv[t])
        return lv

    def fit(self, y, dates):
        super().fit(y, dates)
        self.l0 = float(y[:WARMUP].mean())
        a = min(self.grid, key=lambda a: _sse(y, self._levels(y, a, self.l0)[:-1]))
        self.params = {"alpha": float(a)}
        return self

    def rolling_forecast(self, y, dates, start, horizon):
        lv = self._levels(y, self.params["alpha"], self.l0)
        return np.repeat(lv[start : len(y), None], horizon, axis=1)


class SeasonalSES(Model):
    """SES on demand divided by a fixed day-of-week profile estimated on training data.

    forecast = level x profile[weekday]. The profile is the training mean per weekday
    divided by the overall training mean (multiplicative weekly seasonality).
    """

    name = "ses_weekday_profile"
    grid = SES.grid

    def fit(self, y, dates):
        super().fit(y, dates)
        dow = dates.dayofweek.values
        self.profile = np.array([y[dow == d].mean() for d in range(7)]) / y.mean()
        z = y / self.profile[dow]
        self.l0 = float(z[:WARMUP].mean())
        a = min(self.grid, key=lambda a: _sse(y, SES._levels(z, a, self.l0)[:-1] * self.profile[dow]))
        self.params = {"alpha": float(a)}
        return self

    def rolling_forecast(self, y, dates, start, horizon):
        dow = dates.dayofweek.values
        z = y / self.profile[dow]
        lv = SES._levels(z, self.params["alpha"], self.l0)[start : len(y)]
        tgt_dow = (dow[start : len(y), None] + np.arange(horizon)[None, :]) % 7
        return lv[:, None] * self.profile[tgt_dow]


class HoltWintersAdditive(Model):
    """ETS(A,N,A): additive level + additive weekly seasonality, no trend.

    e_t = y_t - l_{t-1} - s_{t-7};  l_t = l_{t-1} + alpha e_t;  s_t = s_{t-7} + gamma e_t
    """

    name = "holt_winters"
    alphas = tuple(np.round(np.arange(0.01, 0.31, 0.01), 2))
    gammas = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)

    def _run(self, y, alpha, gamma):
        n = len(y)
        lv = np.empty(n + 1)
        seas = np.empty(n + SEASON)  # seas[t + 7] = seasonal state for day t after update
        lv[0] = self.l0
        seas[:SEASON] = self.s0
        f1 = np.empty(n)
        for t in range(n):
            s_prev = seas[t]
            f1[t] = lv[t] + s_prev
            e = y[t] - f1[t]
            lv[t + 1] = lv[t] + alpha * e
            seas[t + SEASON] = s_prev + gamma * e
        return lv, seas, f1

    def fit(self, y, dates):
        super().fit(y, dates)
        dow = dates.dayofweek.values
        first = y[: 4 * SEASON]
        self.l0 = float(first.mean())
        prof = np.array([y[: 8 * SEASON][dow[: 8 * SEASON] == d].mean() for d in range(7)]) - y[: 8 * SEASON].mean()
        # s0[k] is the seasonal state used for day k (k = 0..6), i.e. weekday dow[k]
        self.s0 = prof[dow[:SEASON]]
        a, g = min(itertools.product(self.alphas, self.gammas), key=lambda p: _sse(y, self._run(y, *p)[2]))
        self.params = {"alpha": float(a), "gamma": float(g)}
        return self

    def rolling_forecast(self, y, dates, start, horizon):
        lv, seas, _ = self._run(y, self.params["alpha"], self.params["gamma"])
        n = len(y) - start
        out = np.empty((n, horizon))
        for i in range(n):
            o = start + i  # forecasting day o + h with info up to o - 1
            for h in range(horizon):
                tgt = o + h
                s_idx = tgt - SEASON * (1 + h // SEASON)  # latest updated state for that weekday
                out[i, h] = lv[o] + seas[s_idx + SEASON]
        return out


# --------------------------------------------------------------------------- intermittent-demand models


class CrostonSBA(Model):
    """Croston's method with the Syntetos-Boylan bias correction."""

    name = "croston_sba"
    grid = tuple(np.round(np.arange(0.02, 0.52, 0.02), 2))

    @staticmethod
    def init_state(y):
        nz = y[y > 0]
        return (nz.mean() if len(nz) else 0.0, len(y) / max(len(nz), 1))

    def _run(self, y, alpha):
        z, p = self.z0, self.p0
        q = 1  # periods since last demand
        f = np.empty(len(y) + 1)
        for t, v in enumerate(y):
            f[t] = (1 - alpha / 2) * z / p
            if v > 0:
                z += alpha * (v - z)
                p += alpha * (q - p)
                q = 1
            else:
                q += 1
        f[len(y)] = (1 - alpha / 2) * z / p
        return f

    def fit(self, y, dates):
        super().fit(y, dates)
        self.z0, self.p0 = self.init_state(y[:WARMUP])
        a = min(self.grid, key=lambda a: _sse(y, self._run(y, a)[:-1]))
        self.params = {"alpha": float(a)}
        return self

    def rolling_forecast(self, y, dates, start, horizon):
        f = self._run(y, self.params["alpha"])
        return np.repeat(f[start : len(y), None], horizon, axis=1)


class TSB(Model):
    """Teunter-Syntetos-Babai: smooths demand probability every day, size on demand days."""

    name = "tsb"
    grid = tuple(np.round(np.arange(0.02, 0.42, 0.04), 2))

    def _run(self, y, alpha, beta):
        z, p = self.z0, self.p0
        f = np.empty(len(y) + 1)
        for t, v in enumerate(y):
            f[t] = p * z
            d = 1.0 if v > 0 else 0.0
            p += beta * (d - p)
            if v > 0:
                z += alpha * (v - z)
        f[len(y)] = p * z
        return f

    def fit(self, y, dates):
        super().fit(y, dates)
        head = y[:WARMUP]
        self.z0 = head[head > 0].mean() if (head > 0).any() else 0.0
        self.p0 = float((head > 0).mean())
        a, b = min(itertools.product(self.grid, self.grid), key=lambda ab: _sse(y, self._run(y, *ab)[:-1]))
        self.params = {"alpha": float(a), "beta": float(b)}
        return self

    def rolling_forecast(self, y, dates, start, horizon):
        f = self._run(y, self.params["alpha"], self.params["beta"])
        return np.repeat(f[start : len(y), None], horizon, axis=1)


# --------------------------------------------------------------------------- machine learning


class GradientBoosting(Model):
    """Direct multi-horizon gradient boosting on lag / rolling / calendar features.

    One model per series, trained on 2021 origins only, with the horizon as a feature.
    Features and target are divided by the trailing 91-day mean so the trees learn
    relative patterns (weekday shape, recent spikes) instead of absolute levels, which
    one year of data cannot cover; the prediction is scaled back by that mean.
    """

    name = "gradient_boosting"
    min_history = 91
    horizon = 7

    def _features(self, y, dates, origins, horizon):
        rows, meta, scales = [], [], []
        c = np.concatenate([[0.0], np.cumsum(y)])
        c2 = np.concatenate([[0.0], np.cumsum(y**2)])
        cz = np.concatenate([[0.0], np.cumsum(y == 0)])
        dow = dates.dayofweek.values
        for o in origins:
            def rmean(w):
                return (c[o] - c[o - w]) / w

            scale = max(rmean(91), 1.0)
            m28 = rmean(28)
            sd28 = np.sqrt(max((c2[o] - c2[o - 28]) / 28 - m28**2, 0.0))
            lags = [y[o - k] for k in range(1, 8)] + [y[o - 14]]
            base = [v / scale for v in lags + [rmean(7), m28, sd28]] + [(cz[o] - cz[o - 28]) / 28]
            for h in range(horizon):
                tgt = o + h
                tdow = (dow[o - 1] + 1 + h) % 7
                same_dow = [y[tgt - SEASON * k] / scale for k in range(1 + h // SEASON, 5 + h // SEASON)]
                rows.append(base + same_dow + [np.mean(same_dow), h, tdow])
                meta.append((o, h))
                scales.append(scale)
        return np.asarray(rows, dtype=float), meta, np.asarray(scales)

    def fit(self, y, dates):
        from sklearn.ensemble import HistGradientBoostingRegressor

        super().fit(y, dates)
        origins = range(self.min_history, len(y) - self.horizon + 1)
        X, meta, scale = self._features(y, dates, origins, self.horizon)
        target = np.array([y[o + h] for o, h in meta]) / scale
        self.model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.03,
            max_iter=200,
            max_depth=3,
            min_samples_leaf=40,
            l2_regularization=1.0,
            categorical_features=[X.shape[1] - 1],
            random_state=0,
        ).fit(X, target)
        self.params = {"train_rows": len(target)}
        return self

    def rolling_forecast(self, y, dates, start, horizon):
        assert horizon <= self.horizon
        origins = range(start, len(y))
        X, _, scale = self._features(y, dates, origins, horizon)
        return (self.model.predict(X) * scale).reshape(len(origins), horizon)


class Combination(Model):
    """Equal-weight average of complementary smoothing models (members fixed up front)."""

    name = "combination"
    members = None  # set below, after the member classes exist

    def fit(self, y, dates):
        super().fit(y, dates)
        self.fitted = [cls().fit(y, dates) for cls in self.members]
        self.params = {"members": "+".join(m.name for m in self.fitted)}
        return self

    def rolling_forecast(self, y, dates, start, horizon):
        return np.mean([m.rolling_forecast(y, dates, start, horizon) for m in self.fitted], axis=0)


Combination.members = (SES, HoltWintersAdditive, TSB, SeasonalMovingAverage)

ALL_MODELS = [
    Naive,
    SeasonalNaive,
    TrainMean,
    MovingAverage,
    SeasonalMovingAverage,
    SES,
    SeasonalSES,
    HoltWintersAdditive,
    CrostonSBA,
    TSB,
    GradientBoosting,
    Combination,
]
BASELINES = {"naive", "seasonal_naive", "train_mean"}
