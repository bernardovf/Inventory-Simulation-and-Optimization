import numpy as np
import pandas as pd

from forecasting import scenarios as sc


def _toy(seed=0, p_demand=0.95, n=365):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    weekly = np.array([1.2, 1.1, 1.2, 1.3, 0.7, 0.4, 0.8])[dates.dayofweek]
    y = rng.gamma(4.0, 250 * weekly) * (rng.random(n) < p_demand)
    return pd.Series(np.round(y), index=dates)


def test_scenarios_shape_and_centre():
    dates22 = pd.date_range("2022-01-01", "2022-12-31", freq="D")
    fc, D, info = sc.scenarios_for_series(_toy(), dates22, 20, np.random.default_rng(1), seasonal=False)
    assert D.shape == (20, 365) and fc.shape == (365,)
    assert (D >= 0).all() and np.allclose(D, np.rint(D))
    assert info["method"].startswith("regular")
    # paths vary, and their average stays near the fixed point forecast
    assert D.std(axis=0).mean() > 0
    assert abs(D.mean() / fc.mean() - 1) < 0.25


def test_intermittent_series_uses_bernoulli_occurrence():
    dates22 = pd.date_range("2022-01-01", "2022-03-31", freq="D")
    fc, D, info = sc.scenarios_for_series(_toy(p_demand=0.2), dates22, 30, np.random.default_rng(2), seasonal=False)
    assert info["method"].startswith("intermittent")
    assert 0.6 < (D == 0).mean() < 0.95


def test_level_paths_have_mean_one():
    p = {"var": 0.05, "rho": 0.7, "slope": 1e-4}
    L = sc.level_paths(p, 0.05, 365, 4000, np.random.default_rng(3))
    assert abs(L.mean() - 1) < 0.03


def test_calibration_counts_full_weeks_only():
    dates22 = pd.date_range("2022-01-01", periods=30, freq="D")
    actual = pd.Series(np.full(30, 10.0), index=dates22)
    D = np.tile(np.arange(1, 11)[:, None] * 2.0, (1, 30))  # paths at 2..20 per day
    cal = sc.calibration(actual, D, dates22)
    assert cal["weeks"] == 4
    assert cal["share_below_P90"] == 1.0 and cal["share_below_P10"] == 0.0
