import numpy as np
import pandas as pd

from synthetic import generate as g


def test_draws_are_reproducible_and_independent_per_site():
    dates = pd.date_range(g.START, g.END, freq="D")
    pat = next(p for p in g.PATTERNS if p.name == "lumpy")
    a, b = g.draw(pat, "W1", dates), g.draw(pat, "W1", dates)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, g.draw(pat, "W2", dates))
    assert not np.array_equal(a, g.draw(pat, "W1", dates, seed=g.SEED + 1))


def test_syntetos_boylan_patterns_land_in_their_class():
    dates = pd.date_range(g.START, g.END, freq="D")
    for pat in g.PATTERNS[:4]:  # smooth, erratic, intermittent, lumpy
        for site in g.SITES:
            adi, cv2 = g.adi_cv2(g.draw(pat, site, dates))
            assert g.sb_class(adi, cv2) == pat.name, (pat.name, site, adi, cv2)


def test_written_files_load_like_the_real_one():
    from forecasting.data import load_demand

    for name in ("all_patterns", "slow_moving"):
        folder = g.OUT_DIR / name
        raw = pd.read_csv(folder / "demand.csv", encoding="utf-8-sig")
        assert list(raw.columns) == ["Plant", "Material_Number", "Billing_Date", "Sum of Demand"]
        panel = load_demand(folder / "demand.csv")
        assert panel.index[0] == pd.Timestamp(g.START) and panel.index[-1] == pd.Timestamp(g.END)
        for f in ("lead_times.csv", "inventory_costs.csv", "initial_inventory.csv"):
            side = pd.read_csv(folder / f)
            assert set(side.Plant + "/" + side.Material_Number) == set(panel.columns)
