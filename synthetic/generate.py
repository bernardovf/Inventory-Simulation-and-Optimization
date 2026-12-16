"""Generate synthetic daily demand files with very different demand patterns.

    python -m synthetic.generate              # writes data/synthetic/ (seed in CONFIG below)

Every file has the same format as ``data/demand.csv`` (Plant, Material_Number,
Billing_Date as M/D/YYYY, Sum of Demand; UTF-8 with BOM; days with no demand left
out), covers 1 Jan 2021 to 31 Dec 2022, and so runs through the whole pipeline:
2021 is the training year and 2022 the validation / simulation year.

Output, one folder per data set (pick one with ``DATASET`` in ``forecasting/data.py``):

* ``data/synthetic/<pattern>/``: one pattern at five sites ``W1``-``W5``, product ``P1``.
  The sites are independent random draws of the same pattern (each with its own size
  and, for event patterns, its own event dates), so the existing site lookups work.
* ``data/synthetic/all_patterns/``: every pattern in one file, the pattern name as the
  site (``Plant``) and ``P1`` as the product (the ``W1`` draw of each pattern).

Each folder also gets ``lead_times.csv`` and ``inventory_costs.csv`` (copied from the
real ones in ``data/``) and ``initial_inventory.csv`` with about 30 days of cover at
the Q4 2021 average demand of each series, so slow movers are not buried in stock.

``data/synthetic/PATTERNS.md`` and ``patterns.csv`` give ADI and CV^2 for every series
with its Syntetos-Boylan class (ADI cut-off 1.32, CV^2 cut-off 0.49), and
``patterns.png`` shows the W1 draw of each pattern.

The same ``SEED`` gives the same files on any machine.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

# =============================================================================
# CONFIG
# =============================================================================
SEED = 2024                          # change to get another draw of every pattern
START, END = "2021-01-01", "2022-12-31"
SITES = ["W1", "W2", "W3", "W4", "W5"]
PRODUCT = "P1"
OUT_DIR = REPO_ROOT / "data" / "synthetic"
COVER_DAYS = 30                      # initial inventory = this many days of Q4 2021 average demand
# =============================================================================

ADI_CUT, CV2_CUT = 1.32, 0.49        # Syntetos, Boylan & Croston (2005)
WEEKDAY = np.array([1.25, 1.15, 1.05, 1.0, 1.2, 0.55, 0.3])  # Mon..Sun


def gamma_noise(rng, n, cv):
    """Multiplicative noise with mean 1 and coefficient of variation ``cv``."""
    k = 1 / cv**2
    return rng.gamma(k, 1 / k, n)


def lognormal_sizes(rng, n, mean, cv):
    """Lognormal order sizes with a given mean and CV (CV^2 of the sizes = cv**2)."""
    s2 = np.log(1 + cv**2)
    return rng.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2), n)


def occurrences(rng, n, p):
    """Bernoulli demand occurrence (``p`` may be an array)."""
    return rng.random(n) < p


def t_years(dates):
    return (dates - dates[0]).days.to_numpy() / 365.0


def doy(dates):
    return dates.dayofyear.to_numpy()


# -- patterns: each returns expected-shape demand (float) for ``dates`` -----------------

def smooth(rng, d):
    """Regular demand every day, low variability (ADI ~ 1, CV^2 ~ 0.06)."""
    return 1000 * gamma_noise(rng, len(d), 0.25)


def erratic(rng, d):
    """Demand on almost every day but very variable sizes (ADI ~ 1.05, CV^2 ~ 1.2)."""
    n = len(d)
    return occurrences(rng, n, 0.95) * lognormal_sizes(rng, n, 900, 1.1)


def intermittent(rng, d):
    """Many zero days, fairly regular sizes when demand occurs (ADI ~ 3.5, CV^2 ~ 0.15)."""
    n = len(d)
    return occurrences(rng, n, 0.28) * 120 * gamma_noise(rng, n, 0.38)


def lumpy(rng, d):
    """Many zero days and very variable sizes (ADI ~ 4, CV^2 ~ 1.5)."""
    n = len(d)
    return occurrences(rng, n, 0.25) * lognormal_sizes(rng, n, 1500, 1.25)


def slow_moving(rng, d):
    """Low volume: a few units on some days (Poisson 0.5/day, ADI ~ 2.5)."""
    return rng.poisson(0.5, len(d)).astype(float)


def seasonal_weekly(rng, d):
    """Strong day-of-week cycle: busy Monday and Friday, quiet weekend."""
    return 900 * WEEKDAY[d.dayofweek] * gamma_noise(rng, len(d), 0.2)


def seasonal_yearly(rng, d):
    """Yearly cycle peaking in early December (x1.65) with a summer trough (x0.35)."""
    season = 1 + 0.65 * np.cos(2 * np.pi * (doy(d) - 340) / 365.25)
    return 800 * season * gamma_noise(rng, len(d), 0.22)


def seasonal_weekly_yearly(rng, d):
    """Weekly and yearly cycles together (multiplicative)."""
    season = 1 + 0.5 * np.cos(2 * np.pi * (doy(d) - 200) / 365.25)  # summer peak
    return 800 * season * WEEKDAY[d.dayofweek] * gamma_noise(rng, len(d), 0.2)


def trend_up(rng, d):
    """Linear growth from 400 to about 1,400 a day over the two years."""
    return (400 + 500 * t_years(d)) * gamma_noise(rng, len(d), 0.25)


def trend_down(rng, d):
    """Linear decline from 1,400 to about 400 a day over the two years."""
    return np.maximum(1400 - 500 * t_years(d), 50) * gamma_noise(rng, len(d), 0.25)


def random_walk(rng, d):
    """Level drifts as a random walk in logs (no fixed mean to return to)."""
    level = 800 * np.exp(np.cumsum(rng.normal(0, 0.03, len(d))))
    return level * gamma_noise(rng, len(d), 0.2)


def level_shift(rng, d):
    """Structural break: level jumps x1.8 on a date between March and May 2022."""
    br = pd.Timestamp("2022-03-01") + pd.Timedelta(days=int(rng.integers(0, 75)))
    level = np.where(d >= br, 1100, 600)
    return level * gamma_noise(rng, len(d), 0.25)


def level_drop(rng, d):
    """Structural break the other way: level halves on a date between March and May 2022 (e.g. a lost customer)."""
    br = pd.Timestamp("2022-03-01") + pd.Timedelta(days=int(rng.integers(0, 75)))
    level = np.where(d >= br, 450, 1000)
    return level * gamma_noise(rng, len(d), 0.25)


def promo_spikes(rng, d):
    """Steady base with ~8 promotions a year: 3-7 days at x3-x6, then a 7-day dip to x0.6."""
    n = len(d)
    mult = np.ones(n)
    for start in np.sort(rng.choice(np.arange(10, n - 20), size=16, replace=False)):
        length, lift = int(rng.integers(3, 8)), rng.uniform(3, 6)
        mult[start : start + length] = lift
        mult[start + length : start + length + 7] = np.minimum(mult[start + length : start + length + 7], 0.6)
    return 500 * mult * gamma_noise(rng, n, 0.2)


def new_product(rng, d):
    """No demand until a launch in spring 2021, sporadic at first, then an S-curve to ~1,000 a day."""
    launch = pd.Timestamp("2021-03-15") + pd.Timedelta(days=int(rng.integers(0, 45)))
    age = (d - launch).days.to_numpy().astype(float)
    rate = np.where(age < 0, 0.0, 1000 / (1 + np.exp(-(age - 180) / 45)))
    p_order = np.where(age < 0, 0.0, np.clip(rate / 60, 0.05, 1))  # orders are rare while volume is small
    return occurrences(rng, len(d), p_order) * rate / np.maximum(p_order, 1e-9) * gamma_noise(rng, len(d), 0.35)


def end_of_life(rng, d):
    """Steady ~900 a day, then from autumn 2021 an exponential phase-out (half-life ~60 days) that turns intermittent."""
    phase_out = pd.Timestamp("2021-09-15") + pd.Timedelta(days=int(rng.integers(0, 45)))
    age = np.maximum((d - phase_out).days.to_numpy(), 0)
    rate = 900 * 0.5 ** (age / 60)
    p_order = np.clip(rate / 300, 0.02, 1)  # orders get rarer as volume falls
    return occurrences(rng, len(d), p_order) * rate / p_order * gamma_noise(rng, len(d), 0.35)


@dataclass(frozen=True)
class Pattern:
    name: str
    family: str
    fn: Callable


PATTERNS = [
    Pattern("smooth", "Syntetos-Boylan", smooth),
    Pattern("erratic", "Syntetos-Boylan", erratic),
    Pattern("intermittent", "Syntetos-Boylan", intermittent),
    Pattern("lumpy", "Syntetos-Boylan", lumpy),
    Pattern("slow_moving", "Low volume", slow_moving),
    Pattern("seasonal_weekly", "Seasonal", seasonal_weekly),
    Pattern("seasonal_yearly", "Seasonal", seasonal_yearly),
    Pattern("seasonal_weekly_yearly", "Seasonal", seasonal_weekly_yearly),
    Pattern("trend_up", "Trend", trend_up),
    Pattern("trend_down", "Trend", trend_down),
    Pattern("random_walk", "Trend", random_walk),
    Pattern("level_shift", "Structural break", level_shift),
    Pattern("level_drop", "Structural break", level_drop),
    Pattern("promo_spikes", "Events", promo_spikes),
    Pattern("new_product", "Life cycle", new_product),
    Pattern("end_of_life", "Life cycle", end_of_life),
]


def series_rng(seed: int, pattern: str, site: str) -> np.random.Generator:
    """Independent, reproducible stream per (seed, pattern, site); adding a pattern changes no other."""
    h = hashlib.sha256(f"{seed}/{pattern}/{site}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def draw(pattern: Pattern, site: str, dates: pd.DatetimeIndex, seed: int = SEED) -> np.ndarray:
    rng = series_rng(seed, pattern.name, site)
    scale = 1.0 if site == SITES[0] else rng.uniform(0.6, 1.4)  # sites differ in size; W1 is the reference
    return np.rint(np.clip(pattern.fn(rng, dates) * scale, 0, None)).astype(int)


def adi_cv2(y: np.ndarray) -> tuple[float, float]:
    """ADI = days / days with demand; CV^2 = squared CV of the non-zero demand sizes."""
    nz = y[y > 0]
    if len(nz) == 0:
        return np.inf, np.nan
    return len(y) / len(nz), float((nz.std() / nz.mean()) ** 2) if len(nz) > 1 else 0.0


def sb_class(adi: float, cv2: float) -> str:
    if adi < ADI_CUT:
        return "smooth" if cv2 < CV2_CUT else "erratic"
    return "intermittent" if cv2 < CV2_CUT else "lumpy"


def to_demand_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write long rows (Plant, Material_Number, date, demand) like data/demand.csv.

    Zero days are left out, as in the real file, except each series' last day, which is
    always written so the loader sees every series running to the end of the period.
    """
    last = frame.groupby("Plant").date.transform("max") == frame.date
    out = frame[(frame.demand > 0) | last].copy()
    out["Billing_Date"] = out.date.dt.month.astype(str) + "/" + out.date.dt.day.astype(str) + "/" + out.date.dt.year.astype(str)
    out = out.rename(columns={"demand": "Sum of Demand"})[["Plant", "Material_Number", "Billing_Date", "Sum of Demand"]]
    out.to_csv(path, index=False, encoding="utf-8-sig")


def side_files(plants: list[str], q4_mean: dict[str, float], folder: Path) -> None:
    for name in ("lead_times.csv", "inventory_costs.csv"):
        real = pd.read_csv(REPO_ROOT / "data" / name)
        row = real.iloc[0].to_dict()  # the real files use one value for every site
        pd.DataFrame([{**row, "Plant": p, "Material_Number": PRODUCT} for p in plants]).to_csv(folder / name, index=False)
    inv = [{"Plant": p, "Material_Number": PRODUCT, "initial_inventory": int(max(10, round(COVER_DAYS * q4_mean[p])))} for p in plants]
    pd.DataFrame(inv).to_csv(folder / "initial_inventory.csv", index=False)


def write_dataset(folder: Path, columns: dict[str, np.ndarray], dates: pd.DatetimeIndex) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.concat(
        [pd.DataFrame({"Plant": p, "Material_Number": PRODUCT, "date": dates, "demand": y}) for p, y in columns.items()],
        ignore_index=True,
    )
    to_demand_csv(frame, folder / "demand.csv")
    q4 = (dates >= "2021-10-01") & (dates <= "2021-12-31")
    side_files(list(columns), {p: float(y[q4].mean()) for p, y in columns.items()}, folder)


def plot_patterns(draws: dict[str, np.ndarray], dates: pd.DatetimeIndex, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(PATTERNS)
    fig, axes = plt.subplots((n + 1) // 2, 2, figsize=(12, 1.45 * ((n + 1) // 2)), sharex=True)
    weekly = pd.DataFrame(draws, index=dates).resample("W-SUN").mean()
    for ax, pat in zip(axes.flat, PATTERNS):
        ax.bar(dates, draws[pat.name], width=1.0, color="#c7c7c7", linewidth=0)
        ax.plot(weekly.index, weekly[pat.name], color="#257de0", lw=1.4)
        ax.axvline(pd.Timestamp("2022-01-01"), color="#6b6b6b", lw=0.8, ls="--")
        ax.set_title(pat.name, loc="left", fontsize=9, color="#1f1f1f", pad=2)
        ax.tick_params(labelsize=7, colors="#6b6b6b")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.suptitle("Synthetic demand, site W1 (bars: daily, line: weekly average; dashed: start of 2022)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(seed: int = SEED) -> pd.DataFrame:
    dates = pd.date_range(START, END, freq="D")
    stats, w1 = [], {}
    for pat in PATTERNS:
        cols = {site: draw(pat, site, dates, seed) for site in SITES}
        write_dataset(OUT_DIR / pat.name, cols, dates)
        w1[pat.name] = cols[SITES[0]]
        for site, y in cols.items():
            for period, mask in (("2021-2022", slice(None)), ("2021", dates.year == 2021), ("2022", dates.year == 2022)):
                adi, cv2 = adi_cv2(y[mask])
                stats.append({"pattern": pat.name, "family": pat.family, "site": site, "period": period,
                              "mean_daily": y[mask].mean(), "ADI": adi, "CV2": cv2, "SB_class": sb_class(adi, cv2)})
    write_dataset(OUT_DIR / "all_patterns", w1, dates)
    plot_patterns(w1, dates, OUT_DIR / "patterns.png")

    st = pd.DataFrame(stats)
    st.round(3).to_csv(OUT_DIR / "patterns.csv", index=False)
    write_report(st)
    return st


def write_report(st: pd.DataFrame) -> None:
    full = st[st.period == "2021-2022"]
    agg = full.groupby("pattern", sort=False).agg(
        family=("family", "first"), mean_daily=("mean_daily", "mean"),
        ADI_min=("ADI", "min"), ADI_max=("ADI", "max"), CV2_min=("CV2", "min"), CV2_max=("CV2", "max"),
        classes=("SB_class", lambda c: ", ".join(f"{k} x{v}" if v > 1 else k for k, v in c.value_counts().items())),
    )
    w1 = full[full.site == SITES[0]].set_index("pattern")
    y22 = st[st.period == "2022"].groupby("pattern").SB_class.agg(lambda c: ", ".join(f"{k} x{v}" if v > 1 else k for k, v in c.value_counts().items()))
    rows = ["| Pattern | Family | What it is | Mean/day (W1) | ADI (W1) | CV² (W1) | ADI range W1-W5 | CV² range W1-W5 | Class (W1-W5) | Class in 2022 only |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |"]
    for pat in PATTERNS:
        a, r = agg.loc[pat.name], w1.loc[pat.name]
        doc = " ".join(pat.fn.__doc__.split())
        rows.append(f"| `{pat.name}` | {a.family} | {doc} | {r.mean_daily:,.1f} | {r.ADI:.2f} | {r.CV2:.2f} | "
                    f"{a.ADI_min:.2f}-{a.ADI_max:.2f} | {a.CV2_min:.2f}-{a.CV2_max:.2f} | {a.classes} | {y22[pat.name]} |")
    text = f"""# Synthetic demand patterns

Generated by `python -m synthetic.generate` (seed {SEED}, {START} to {END}, daily).
Each folder under `data/synthetic/` is a drop-in replacement for `data/`: set
`DATASET = "synthetic/<pattern>"` (or `"synthetic/all_patterns"`) in `forecasting/data.py`,
or `DEMAND_DATASET=synthetic/lumpy python -m simulation.mip_planner`. Results then go to
`results/synthetic/<pattern>/` instead of `results/`.

**ADI** (average demand interval) = days / days with demand. **CV²** = squared
coefficient of variation of the non-zero demand sizes. Syntetos-Boylan classes:
smooth (ADI < {ADI_CUT}, CV² < {CV2_CUT}), erratic (ADI < {ADI_CUT}, CV² ≥ {CV2_CUT}),
intermittent (ADI ≥ {ADI_CUT}, CV² < {CV2_CUT}), lumpy (ADI ≥ {ADI_CUT}, CV² ≥ {CV2_CUT}).
Values below are over both years; `patterns.csv` also has 2021 and 2022 alone. Trend,
seasonal and break patterns are about the shape over time, which ADI and CV² do not
capture, so their class is mostly "smooth" or "erratic" (the level change itself inflates CV²).

{chr(10).join(rows)}

![patterns](patterns.png)

Every folder also has `lead_times.csv` and `inventory_costs.csv` (same values as the
real ones in `data/`) and `initial_inventory.csv` = {COVER_DAYS} days of the Q4 2021
average demand of each site (at least 10 units).
"""
    (OUT_DIR / "PATTERNS.md").write_text(text)


if __name__ == "__main__":
    st = main()
    full = st[(st.period == "2021-2022") & (st.site == SITES[0])]
    print(full[["pattern", "mean_daily", "ADI", "CV2", "SB_class"]].round(2).to_string(index=False))
    print(f"\nWrote {OUT_DIR}")
