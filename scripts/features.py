"""Feature table for the final paper: one row per collection t with a target 14 days later (t+2).

Every feature is known on Monday t+1, the decision day:
    counts up to collection t (total, species groups), the season's threshold (set by the three previous
    seasons), climatology from earlier seasons, weather on days 1-21 before t+1, and the daily mosquito
    activity index (OA-13285) on days 1-14 before t+1.

The labels follow the EDA paper exactly (thresholds, targets, 14-day pairing); `check_against_eda`
asserts this. 2026 rows are built only when `include_test=True`; model_val.py never asks for them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
DMS_FILE = ROOT / "data" / "raw" / "OA-13285" / "mosquito_index_daily.csv"
TEST = 2026
MIN_SENSORS = 100      # as in eda.py: a citywide daily temperature needs at least this many sensors
DMS_FROM = "2020-04-14"  # the index switched to the 0-100 scale with three area types on this day
SPECIES = ["culex_pipiens", "culex_tritaeniorhynchus", "anopheles", "aedes_albopictus"]

COUNT_FEATS = ["gap", "gap_prev", "delta", "clim_gap", "clim5_gap", "level", "woy_sin", "woy_cos"]
# season phase: where the latest count sits relative to the season's peak so far (for run ends)
PHASE_FEATS = ["below_max", "since_max", "lthr"]
SPECIES_FEATS = [f"ls_{s}" for s in SPECIES]
WEATHER_FEATS = ["rain1", "rain2", "rain3", "temp1", "temp2", "temp3"]
DMS_FEATS = ["dms1", "dms_trend"]


def _clim(past, woy_col="woy"):
    """Week-of-year mean log count over `past`, interpolated over weeks 1-53."""
    c = past.groupby(woy_col).ly.mean().reindex(range(1, 54))
    return c.interpolate().bfill().ffill()


def load_counts(include_test=False):
    m = pd.read_csv(PROC / "mosquito_weekly.csv", parse_dates=["date"])
    if not include_test:
        m = m[m.year < TEST]
    m = m.copy()
    m["ly"] = np.log1p(m.total)
    m["woy"] = m.date.dt.isocalendar().week.astype(int)
    years = sorted(m.year.unique())
    thr = {y: m[m.year.between(y - 3, y - 1)].total.quantile(0.75) for y in years if y >= 2011}
    m["thr"] = m.year.map(thr)
    m["lthr"] = np.log1p(m.thr)
    m["high"] = (m.total >= m.thr).where(m.thr.notna())
    by_date = m.set_index("date")
    t2 = m.date + pd.Timedelta(days=14)
    same = (t2.dt.year == m.year).values
    m["t2"] = t2
    m["y"] = np.where(same, by_date.ly.reindex(t2).values, np.nan)
    m["y_high"] = np.where(same, by_date.high.reindex(t2).values, np.nan)
    m["woy2"] = t2.dt.isocalendar().week.astype(int)
    m["exact"] = m.date_rule != "approx"
    return m


def count_features(m):
    """Features from counts only. For season y they use seasons < y and collections <= t of season y."""
    m = m.copy()
    m["ly_prev"] = m.groupby("year").ly.shift(1)
    m["gap"] = m.ly - m.lthr                 # distance of the latest count from the threshold
    m["gap_prev"] = m.ly_prev - m.lthr
    m["delta"] = m.ly - m.ly_prev
    m["woy_sin"] = np.sin(2 * np.pi * m.woy2 / 52)
    m["woy_cos"] = np.cos(2 * np.pi * m.woy2 / 52)
    for s in SPECIES:
        m[f"ls_{s}"] = np.log1p(m[s])
    clim, clim5, level = (pd.Series(np.nan, index=m.index) for _ in range(3))
    for y in sorted(m.year.unique()):
        if y < 2011:
            continue
        cur = m.year == y
        c_all = _clim(m[m.year < y])                      # all earlier seasons (from 2008)
        c_5 = _clim(m[m.year.between(y - 5, y - 1)])      # recent seasons only (E2: the season shifted)
        c_3 = _clim(m[m.year.between(y - 3, y - 1)])      # the seasons that set this season's threshold
        clim[cur] = m.loc[cur, "woy2"].map(c_all)
        clim5[cur] = m.loc[cur, "woy2"].map(c_5)
        # E3: the season's level so far relative to the three threshold seasons, at the same weeks
        dev = m.loc[cur, "ly"] - m.loc[cur, "woy"].map(c_3)
        level[cur] = dev.expanding().mean()
    # running peak of the season up to t: log distance below it and collections since it
    cmax = m.groupby("year").ly.cummax()
    m["below_max"] = m.ly - cmax
    is_max = (m.ly >= cmax).astype(int)
    m["since_max"] = m.groupby([m.year, is_max.groupby(m.year).cumsum()]).cumcount()
    m["clim2"] = clim
    m["clim_gap"] = clim - m.lthr
    m["clim5_gap"] = clim5 - m.lthr
    m["level"] = level
    return m


def load_daily():
    rain = pd.read_csv(PROC / "rain_daily.csv", parse_dates=["date"]).set_index("date")
    temp = pd.read_csv(PROC / "temp_daily.csv", parse_dates=["date"]).set_index("date")
    temp.loc[temp.n_sensors < MIN_SENSORS, ["tmean", "tmax"]] = np.nan
    return rain.join(temp, how="outer")


def _window(series, dates, lo, hi, min_days=4):
    """Mean of `series` over days lo..hi before each date (needs >= min_days values)."""
    out = []
    for d in dates:
        x = series.loc[d - pd.Timedelta(days=hi): d - pd.Timedelta(days=lo)].dropna()
        out.append(x.mean() if len(x) >= min_days else np.nan)
    return np.array(out)


def weather_features(m, day):
    d1 = m.date + pd.Timedelta(days=7)  # Monday t+1
    for k, (lo, hi) in {"1": (1, 7), "2": (8, 14), "3": (15, 21)}.items():
        m[f"rain{k}"] = _window(day.rain_mean, d1, lo, hi)
        m[f"temp{k}"] = _window(day.tmean, d1, lo, hi)
    m.loc[m.year < 2020, WEATHER_FEATS] = np.nan
    return m


def load_dms():
    if not DMS_FILE.exists():
        return None
    d = pd.read_csv(DMS_FILE, parse_dates=["date"]).set_index("date").sort_index()
    d = d[d.index >= DMS_FROM]
    # the waterside index sits at its cap of 100 on most summer days (63% of 2020-2025 days), so the
    # citywide value is the mean of the residential and park indices, which rarely reach the cap
    d["dms"] = d[["house", "park"]].mean(axis=1)
    return d


def dms_features(m, dms):
    """Activity index on days 1-7 before t+1 (the week after collection t) and its log change from days 8-14."""
    if dms is None:
        m[DMS_FEATS] = np.nan
        return m
    d1 = m.date + pd.Timedelta(days=7)
    w1 = _window(dms.dms, d1, 1, 7)
    w2 = _window(dms.dms, d1, 8, 14)
    m["dms1"] = w1
    m["dms_trend"] = np.log1p(w1) - np.log1p(w2)
    return m


def build(include_test=False):
    """All target rows from 2011 (2026 only if include_test)."""
    m = count_features(load_counts(include_test))
    m = weather_features(m, load_daily())
    m = dms_features(m, load_dms())
    rows = m[(m.year >= 2011) & m.y_high.notna()].copy()
    rows["y_high"] = rows.y_high.astype(int)
    rows["high"] = rows.high.astype(int)
    rows["transition"] = rows.high != rows.y_high
    return rows.reset_index(drop=True)


def check_against_eda(rows):
    """The labels and baseline inputs must match eda.py."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import eda
    e, _, _ = eda.load()
    e = e[e.year >= 2011].dropna(subset=["y_high"]).reset_index(drop=True)
    r = rows[rows.year < TEST].reset_index(drop=True)
    assert len(e) == len(r), (len(e), len(r))
    assert (e.date.values == r.date.values).all()
    assert (e.y_high.astype(int).values == r.y_high.values).all()
    assert np.allclose(e.y.values, r.y.values)
    return len(r)


if __name__ == "__main__":
    rows = build()
    print(f"{check_against_eda(rows)} target rows 2011-2025 match eda.py")
    print(rows.groupby("year")[COUNT_FEATS + WEATHER_FEATS + DMS_FEATS].count().to_string())
