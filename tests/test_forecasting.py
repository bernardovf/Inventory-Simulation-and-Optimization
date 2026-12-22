import numpy as np
import pandas as pd
import pytest

from forecasting import evaluate as ev
from forecasting.data import load_demand
from forecasting.models import ALL_MODELS, Naive, SeasonalNaive


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2021-01-01", periods=400, freq="D")
    weekly = np.array([1.2, 1.1, 1.2, 1.3, 0.7, 0.4, 0.8])[dates.dayofweek]
    y = rng.gamma(1.0, 1000 * weekly) * (rng.random(400) > 0.1)
    return pd.Series(y, index=dates)


def test_load_demand_is_dense_and_complete():
    p = load_demand()
    assert list(p.columns) == [f"W{i}/P1" for i in range(1, 6)]
    assert p.index.is_monotonic_increasing and p.index.freq == "D"
    assert p.index[0] == pd.Timestamp("2021-01-01")
    raw = pd.read_csv("provided/data/demand.csv", encoding="utf-8-sig")
    raw["date"] = pd.to_datetime(raw.Billing_Date, format="%m/%d/%Y")
    kept = raw[raw.date <= p.index[-1]]
    assert p.to_numpy().sum() == pytest.approx(kept["Sum of Demand"].sum())


@pytest.mark.parametrize("cls", ALL_MODELS, ids=lambda c: c.name)
def test_no_lookahead(cls, toy):
    """Changing values on/after a day must not change forecasts made before it."""
    y, d = toy.to_numpy(), toy.index
    start, horizon, cut = 300, 7, 350
    m = cls().fit(y[:start], d[:start])
    base = m.rolling_forecast(y, d, start, horizon)
    y2 = y.copy()
    y2[cut:] *= 5
    moved = m.rolling_forecast(y2, d, start, horizon)
    assert base.shape == (len(y) - start, horizon)
    rows = cut - start  # origins start..cut-1 only saw y[:origin] <= y[:cut]
    np.testing.assert_allclose(base[: rows + 1], moved[: rows + 1])


def test_baselines_are_exact(toy):
    y, d = toy.to_numpy(), toy.index
    F = Naive().fit(y[:300], d[:300]).rolling_forecast(y, d, 300, 3)
    np.testing.assert_allclose(F[:, 0], y[299:-1])
    S = SeasonalNaive().fit(y[:300], d[:300]).rolling_forecast(y, d, 300, 7)
    np.testing.assert_allclose(S[:, 0], y[293:-7])
    np.testing.assert_allclose(S[:, 6], y[299:-1])


def test_lead_time_totals_only_full_windows(toy):
    fc, _ = ev.run_series(toy, "2021-11-01", models=[Naive])
    tot = ev.lead_time_totals(fc)
    assert len(tot) == len(toy[toy.index >= "2021-11-01"]) - 6
    first = tot.iloc[0]
    assert first.actual == pytest.approx(toy["2021-11-01":"2021-11-07"].sum())


def test_lead_time_sampling_matches_moments():
    from forecasting.safety_stock import sample_lead_times

    rng = np.random.default_rng(1)
    L = sample_lead_times(10, 3, 200_000, rng)
    assert L.min() >= 1 and L.dtype.kind == "i"
    assert L.mean() == pytest.approx(10, abs=0.05)
    assert L.std() == pytest.approx(3, abs=0.1)
    assert (sample_lead_times(7, 0, 5, rng) == 7).all()


def test_safety_stock_grows_with_lead_time_variability():
    from forecasting.safety_stock import safety_stock_for_series

    y = load_demand()["W5/P1"]
    fixed = safety_stock_for_series(y, 7, 0, "ses", (0.95,), np.random.default_rng(0)).iloc[0]
    var = safety_stock_for_series(y, 7, 3, "ses", (0.95,), np.random.default_rng(0)).iloc[0]
    z = 1.6448536
    assert fixed.safety_stock_normal == pytest.approx(z * np.sqrt(7) * fixed.daily_error_std)
    assert var.safety_stock_normal > fixed.safety_stock_normal
    assert var.safety_stock_empirical > fixed.safety_stock_empirical
    assert var.reorder_point == pytest.approx(var.lead_time_demand_forecast + var.safety_stock_empirical)
