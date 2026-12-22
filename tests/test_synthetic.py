import numpy as np
import pandas as pd

from forecasting import synthetic as g


def test_draws_are_reproducible():
    dates = pd.date_range(g.START, g.END, freq="D")
    pat = next(p for p in g.PATTERNS if p.name == "lumpy")
    assert np.array_equal(g.draw(pat, dates), g.draw(pat, dates))
    assert not np.array_equal(g.draw(pat, dates), g.draw(pat, dates, seed=g.SEED + 1))


def test_syntetos_boylan_patterns_land_in_their_class():
    dates = pd.date_range(g.START, g.END, freq="D")
    for pat in g.PATTERNS[:4]:  # smooth, erratic, intermittent, lumpy
        for seed in range(5):
            adi, cv2 = g.adi_cv2(g.draw(pat, dates, seed))
            assert g.sb_class(adi, cv2) == pat.name, (pat.name, seed, adi, cv2)


def test_written_file_loads_like_the_real_one():
    from forecasting.data import load_demand

    raw = pd.read_csv(g.OUT_DIR / "demand.csv", encoding="utf-8-sig")
    assert list(raw.columns) == ["Plant", "Material_Number", "Billing_Date", "Sum of Demand"]
    assert set(raw.Plant) == {p.name for p in g.PATTERNS} and set(raw.Material_Number) == {"P1"}
    panel = load_demand(g.OUT_DIR / "demand.csv")
    assert panel.index[0] == pd.Timestamp(g.START) and panel.index[-1] == pd.Timestamp(g.END)
    for f in ("lead_times.csv", "inventory_costs.csv", "initial_inventory.csv"):
        side = pd.read_csv(g.OUT_DIR / f)
        assert set(side.Plant + "/" + side.Material_Number) == set(panel.columns)
