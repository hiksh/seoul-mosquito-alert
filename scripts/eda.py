"""Every number, figure, and table in the Stage 2 (Related Work + EDA) paper.

Needs data/processed/{mosquito_weekly,rain_daily,rain_gauge_daily,temp_daily}.csv (see build_*.py)
and the gauge location file in data/raw/OA-1168.

Outputs
    eda/figs/fig_season.pdf    season x week heatmap of log(1+catch) with high weeks marked
    eda/figs/fig_acf_wx.pdf    (a) within-season autocorrelation, (b) weather vs. target correlations
    eda/table_baselines.tex    baselines per validation season with week-block bootstrap CIs
    eda/numbers.txt            every number quoted in the text (same as stdout)

2026 is the test season: only its row count is used here; no 2026 count, label, or weather value
enters any statistic below.
"""
import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "eda"
FIGS = OUT / "figs"
SEED = 20261119
N_BOOT = 5000
VAL = (2023, 2024, 2025)
MIN_SENSORS = 100  # a citywide daily temperature needs at least this many sensors

# palette: categorical slots 1-3 (blue, orange, aqua) and a blue sequential ramp, light -> dark
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#0b0b0b", "#898781"
SEQ = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
MISSING = "#bdbcb8"  # cells without a collection
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": INK, "ytick.color": INK, "font.family": "serif",
                     "pdf.fonttype": 42})

_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _lines.append(s)


def section(t):
    say(f"\n== {t}")


# ---------------------------------------------------------------- data
def load():
    m = pd.read_csv(PROC / "mosquito_weekly.csv", parse_dates=["date"])
    d26 = m[m.year == 2026].date
    n_test = (int(len(d26)), int((d26 + pd.Timedelta(days=14)).isin(d26).sum()))  # collections, target rows
    m = m[m.year <= 2025].copy()
    m["ly"] = np.log1p(m.total)
    m["woy"] = m.date.dt.isocalendar().week.astype(int)
    thr = {y: m[m.year.between(y - 3, y - 1)].total.quantile(0.75) for y in range(2011, 2026)}
    m["thr"] = m.year.map(thr)
    m["high"] = (m.total >= m.thr).where(m.thr.notna())
    # target: the collection exactly 14 days after t, in the same season
    by_date = m.set_index("date")
    t2 = m.date + pd.Timedelta(days=14)
    same = (t2.dt.year == m.year).values
    m["t2"] = t2
    m["y"] = np.where(same, by_date.ly.reindex(t2).values, np.nan)
    m["y_high"] = np.where(same, by_date.high.reindex(t2).values, np.nan)
    m["woy2"] = t2.dt.isocalendar().week.astype(int)
    return m, n_test, thr


def weather_windows(m, day):
    """Rain and temperature averaged over days 1-7, 8-14, 15-21 before Monday t+1 (= t + 7 days)."""
    w = m[m.year >= 2020].copy()
    feats = []
    for k, (lo, hi) in {"1": (1, 7), "2": (8, 14), "3": (15, 21)}.items():
        for col, name in (("rain_mean", "rain"), ("tmean", "temp")):
            vals = []
            for t in w.date:
                d1 = t + pd.Timedelta(days=7)
                x = day.loc[d1 - pd.Timedelta(days=hi): d1 - pd.Timedelta(days=lo), col].dropna()
                vals.append(x.mean() if len(x) >= 4 else np.nan)  # need >= 4 of 7 days
            w[f"{name}{k}"] = vals
            feats.append(f"{name}{k}")
    return w, feats


# ---------------------------------------------------------------- preprocessing facts
def preprocessing(m, n_test, day, rain_g):
    section("data and preprocessing")
    say(f"mosquito collections 2008-2025: {len(m)}; 2026 (test, not analysed): {n_test[0]} collections, "
        f"{n_test[1]} target rows (dates only); total {len(m) + n_test[0]}")
    gap = m.groupby("year").date.diff().dt.days
    say(f"within-season spacing (days): {gap.value_counts().to_dict()}  -> missing collections: {(gap == 14).sum()}")
    say(f"collections per season: min {m.groupby('year').size().min()}, median "
        f"{m.groupby('year').size().median():.0f}, max {m.groupby('year').size().max()}")
    say(f"season start {m.groupby('year').date.min().dt.strftime('%m-%d').agg(['min', 'max']).tolist()}, "
        f"end {m.groupby('year').date.max().dt.strftime('%m-%d').agg(['min', 'max']).tolist()}")
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_mosquito import week_monday
    ap = m[m.date_rule == "approx"]
    raw = pd.Series([week_monday(y, mo, w, "first_thursday") for y, mo, w in zip(ap.year, ap.month, ap.week_of_month)],
                    index=ap.index)
    say(f"approx seasons: max shift from the first-Thursday date {int((ap.date - raw).dt.days.abs().max())} days, "
        f"rows shifted {int(((ap.date - raw).dt.days != 0).sum())} of {len(ap)}")
    say("date rule:", m.groupby("year").date_rule.first().value_counts().to_dict(),
        "| 2020-2025:", m[m.year >= 2020].groupby("year").date_rule.first().to_dict())
    four = m[["culex_pipiens", "culex_tritaeniorhynchus", "anopheles", "aedes_albopictus"]].sum(axis=1)
    share4 = four.groupby(m.year).sum() / m.groupby("year").total.sum()
    say(f"four species groups' share of the total catch per season: {share4.min():.2f}-{share4.max():.2f}")
    dev = m[m.year >= 2011]
    tr = dev.dropna(subset=["y_high"])
    say(f"target rows 2011-2025: {len(tr)} of {len(dev)}; 2020-2025: {len(tr[tr.year >= 2020])}; "
        f"validation rows per season: {tr[tr.year.isin(VAL)].groupby('year').size().to_dict()}")
    say(f"raw mosquito files: {len(list((ROOT / 'data' / 'raw' / 'OA-22301').glob('*.xlsx')))}")

    season = day[(day.index.month >= 4) & (day.index.month <= 11) & (day.index.year <= 2025)]
    say(f"rain: season days 2020-2025 {len(season)}, days without a citywide value "
        f"{season.rain_mean.isna().sum()} ({season.rain_mean.isna().mean():.1%}); "
        f"median gauges per day {season.n_gauges.median():.0f}")
    say(f"temperature days below {MIN_SENSORS} sensors (set missing): {season.low_sensors.sum()}")
    t = season.tmean
    run = (t.isna() != t.isna().shift()).cumsum()
    longest = t.isna().groupby(run).sum().max()
    say(f"temperature: season days 2020-2025 {t.notna().sum()} with data, missing {t.isna().sum()} "
        f"({t.isna().mean():.1%}), longest gap {longest} days; sensors per day median "
        f"{season.n_sensors.median():.0f}, 5th-95th pct {season.n_sensors.quantile(0.05):.0f}-"
        f"{season.n_sensors.quantile(0.95):.0f}")


# ---------------------------------------------------------------- EDA
def target_distribution(m):
    section("target distribution")
    q = m.total.quantile([0.25, 0.5, 0.75])
    say(f"weekly total 2008-2025: median {q[0.5]:.0f}, IQR {q[0.25]:.0f}-{q[0.75]:.0f}, max {m.total.max():.0f}, "
        f"zeros {(m.total == 0).sum()}, skewness raw {m.total.skew():.2f}, log1p {m.ly.skew():.2f}")
    early = m[m.date.dt.month == 4]
    say(f"April collections: median total {early.total.median():.0f}; share of weeks with log1p < 3 that fall in "
        f"April-May: {m[m.ly < 3].date.dt.month.isin([4, 5]).mean():.2f}")


def time_patterns(m, thr):
    section("patterns over time")
    late = m[m.month >= 9].groupby("year").total.sum() / m.groupby("year").total.sum()
    for a, b in ((2008, 2016), (2017, 2025)):
        say(f"share of catch from September, {a}-{b}: median {late.loc[a:b].median():.2f} "
            f"(range {late.loc[a:b].min():.2f}-{late.loc[a:b].max():.2f})")
    # control for unequal season coverage: mean catch per Sep-Oct collection / mean per May-Oct collection
    mo = m[m.month.between(5, 10)]
    ratio = mo[mo.month >= 9].groupby("year").total.mean() / mo.groupby("year").total.mean()
    say(f"mean Sep-Oct catch / mean May-Oct catch per collection: median 2008-2016 {ratio.loc[:2016].median():.2f}, "
        f"2017-2025 {ratio.loc[2017:].median():.2f}")
    pk = m.loc[m.groupby("year").total.idxmax()].set_index("year").date
    say("peak-week month 2008-2016:", pk.loc[:2016].dt.month.tolist(), " 2017-2025:", pk.loc[2017:].dt.month.tolist())
    say("season total catch:", m.groupby("year").total.sum().astype(int).to_dict())
    # shares are over target rows (collections with a target 14 days later), as in the proposal
    tr = m[m.year >= 2011].dropna(subset=["y_high"])
    hs = tr.groupby("year").y_high.mean()
    say("thresholds:", {y: round(v) for y, v in thr.items()})
    say("high-target share per season:", hs.round(2).to_dict())
    say(f"  range 2011-2025: {hs.min():.2f} ({hs.idxmin()}) - {hs.max():.2f} ({hs.idxmax()})")
    for a, b in ((2011, 2019), (2020, 2022), (2023, 2025)):
        say(f"  pooled high-target share {a}-{b}: {tr[tr.year.between(a, b)].y_high.mean():.2f}")
    # the base rate follows the season's level relative to the three seasons that set its threshold
    lvl = m.groupby("year").ly.mean()
    shift = pd.Series({y: lvl[y] - lvl.loc[y - 3:y - 1].mean() for y in range(2011, 2026)}, dtype=float)
    r = np.corrcoef(shift.values, hs.loc[shift.index].values.astype(float))[0, 1]
    say(f"corr(season mean log catch minus previous-3-season mean, high share), 2011-2025: {r:.2f}; "
        f"shift 2024 {shift[2024]:+.2f}, 2025 {shift[2025]:+.2f}")
    sp = m.groupby("year")[["anopheles", "aedes_albopictus"]].sum()
    say(f"Ae. albopictus per season 2011-2020: {int(sp.loc[2011:2020].aedes_albopictus.min())}-"
        f"{int(sp.loc[2011:2020].aedes_albopictus.max())}; 2021-2025: "
        f"{sp.loc[2021:2025].aedes_albopictus.astype(int).tolist()}")


def acf_within(m, col, k, years):
    parts = []
    for _, g in m[m.year.isin(years)].groupby("year"):
        s = g.set_index("date")[col].astype(float)
        parts.append(pd.DataFrame({"a": s.values, "b": s.reindex(s.index + pd.Timedelta(weeks=k)).values}))
    z = pd.concat(parts).dropna()
    return z.corr().iloc[0, 1]


def dependence(m):
    section("dependence over weeks (block length)")
    clim = m[m.year <= 2019].groupby("woy").ly.mean()
    m["anom"] = m.ly - m.woy.map(clim)
    lags = range(1, 9)
    years = range(2011, 2026)
    acf = {c: [acf_within(m, c, k, years) for k in lags] for c in ("ly", "anom", "high")}
    for c, v in acf.items():
        say(f"ACF {c:5s} lags 1-8: {[round(x, 2) for x in v]}")
    # block length: the last lag at which both the anomaly and the high-week indicator keep ACF >= 0.3
    L = max(k for k in lags if acf["anom"][k - 1] >= 0.3 and acf["high"][k - 1] >= 0.3
            and all(acf["anom"][j - 1] >= 0.3 and acf["high"][j - 1] >= 0.3 for j in range(1, k)))
    say(f"block length L = {L} weeks")
    tr = m[(m.year >= 2011)].dropna(subset=["y_high"])
    tab = pd.crosstab(tr.high.astype(bool), tr.y_high.astype(bool))
    say("high at t (rows) vs high at t+2 (cols), 2011-2025:", tab.values.tolist())
    for a, b in ((2011, 2019), (2020, 2025), (2023, 2025)):
        q = tr[tr.year.between(a, b)]
        say(f"  {a}-{b}: P(high t+2 | high t) {q[q.high == 1].y_high.mean():.2f}, "
            f"P(high t+2 | not high t) {q[q.high == 0].y_high.mean():.2f}")
    # where persistence misses: transitions into high weeks by month of t+2
    q = tr[tr.year.between(2020, 2025)]
    onset = q[(q.high == 0) & (q.y_high == 1)]
    say(f"  2020-2025 transitions not-high -> high: {len(onset)}, month of t+2: "
        f"{onset.t2.dt.month.value_counts().sort_index().to_dict()}")
    # sensitivity: seasons whose dates are approximate (+-1 week) vs exact
    tr["exact"] = tr.date_rule != "approx"
    for nm, q in (("exact-date seasons", tr[tr.exact]), ("approximate-date seasons", tr[~tr.exact]),
                  ("exact-date seasons 2011-2019", tr[tr.exact & (tr.year <= 2019)])):
        say(f"  {nm} ({q.year.nunique()} seasons, {len(q)} rows): P(high t+2 | high t) "
            f"{q[q.high == 1].y_high.mean():.2f}, P(high t+2 | not high t) {q[q.high == 0].y_high.mean():.2f}")
    # does the effect of the count at t depend on the season phase? slope of target on log count at t
    d = m[m.year >= 2011].dropna(subset=["y"]).copy()
    d["phase"] = pd.cut(d.woy2, [0, 26, 35, 60], labels=["Apr-Jun", "Jul-Aug", "Sep-Nov"])
    rng = np.random.default_rng(SEED)
    for ph, g in d.groupby("phase", observed=True):
        yrs = g.year.unique()
        bs = []
        for _ in range(2000):  # resample whole seasons
            gg = pd.concat([g[g.year == y] for y in rng.choice(yrs, len(yrs))])
            bs.append(np.polyfit(gg.ly, gg.y, 1)[0])
        say(f"  slope of target on log count at t, target in {ph} (n={len(g)}): {np.polyfit(g.ly, g.y, 1)[0]:.2f} "
            f"[{np.quantile(bs, 0.025):.2f}, {np.quantile(bs, 0.975):.2f}] (season bootstrap)")
    # do species groups at t carry information beyond the total at t and the week of year?
    clim = m[m.year <= 2019].groupby("woy").ly.mean()
    z = m[m.year >= 2011].dropna(subset=["y"]).assign(clim2=lambda d: d.woy2.map(clim)).dropna(subset=["clim2"])
    A = np.c_[np.ones(len(z)), z.ly, z.clim2]
    z["res"] = z.y - A @ np.linalg.lstsq(A, z.y, rcond=None)[0]
    sp = ["culex_pipiens", "culex_tritaeniorhynchus", "anopheles", "aedes_albopictus"]
    r = {c: z[[c, "res"]].assign(**{c: np.log1p(z[c])}).corr(method="spearman").iloc[0, 1] for c in sp}
    say(f"species log count at t vs residual of target (2011-2025, n={len(z)}): "
        + ", ".join(f"{c} {v:+.2f}" for c, v in r.items()))
    say("  rows with a nonzero count at t: " + ", ".join(
        f"{c} {int((z[c] > 0).sum())} (seasons {sorted(z.loc[z[c] > 0, 'year'].unique().tolist())})"
        if (z[c] > 0).sum() < 60 else f"{c} {int((z[c] > 0).sum())}" for c in sp))
    return acf, L


def weather(m, day, L):
    section("weather vs. target (2020-2025)")
    w, feats = weather_windows(m, day)
    clim = m[m.year <= 2019].groupby("woy").ly.mean()
    w["clim2"] = w.woy2.map(clim)
    z = w.dropna(subset=["y", "ly", "clim2"] + feats).copy()
    A = np.c_[np.ones(len(z)), z.ly, z.clim2]
    beta = np.linalg.lstsq(A, z.y, rcond=None)[0]
    z["res"] = z.y - A @ beta
    say(f"rows with complete windows and a target: {len(z)}; residual = target minus OLS on "
        f"(log count at t, climatology of t+2), coefficients {np.round(beta, 2).tolist()}")
    rho = z[feats + ["y", "res"]].corr(method="spearman").loc[feats, ["y", "res"]]
    say("Spearman rho with target (y) and with residual (res):")
    say(rho.round(2).to_string())
    say(f"Spearman log count at t vs target: {z[['ly', 'y']].corr(method='spearman').iloc[0, 1]:.2f}; "
        f"temp3 vs log count at t: {z[['temp3', 'ly']].corr(method='spearman').iloc[0, 1]:.2f}")
    # 95% intervals from a moving-block bootstrap within seasons (rows are weekly and autocorrelated);
    # the residual model is refitted in every draw
    rng = np.random.default_rng(SEED)
    z = z.sort_values("date")
    idx = np.hstack([np.flatnonzero(z.year.values == y)[block_indices((z.year == y).sum(), L, 2000, rng)]
                     for y in sorted(z.year.unique())])
    draws = {f: {"y": [], "res": []} for f in feats}
    for b in idx:
        q = z.iloc[b]
        A = np.c_[np.ones(len(q)), q.ly, q.clim2]
        res = q.y.values - A @ np.linalg.lstsq(A, q.y.values, rcond=None)[0]
        r = pd.DataFrame({**{f: q[f].values for f in feats}, "y": q.y.values, "res": res}).rank()
        c = np.corrcoef(r.values.T)
        for i, f in enumerate(feats):
            draws[f]["y"].append(c[i, len(feats)])
            draws[f]["res"].append(c[i, len(feats) + 1])
    for col in ("y", "res"):
        rho[f"{col}_lo"] = [np.quantile(draws[f][col], 0.025) for f in feats]
        rho[f"{col}_hi"] = [np.quantile(draws[f][col], 0.975) for f in feats]
    for y in VAL:
        say(f"fold {y}: weather-complete training rows 2020-{y - 1}: {(z.year < y).sum()}, "
            f"validation rows with complete weather: {(z.year == y).sum()}")
    say(f"block-bootstrap 95% intervals ({L}-week blocks, 2000 draws):")
    say(rho.round(2).to_string())
    return rho


def space(day, rain_g):
    section("patterns over space (weather)")
    g = rain_g[rain_g.date.dt.month.between(4, 11) & (rain_g.date.dt.year <= 2025)]
    piv = g.pivot(index="date", columns="gauge", values="rain")
    mean, med = piv.mean(axis=1), piv.median(axis=1)
    wet = piv[mean >= 1]
    say(f"season days 2020-2025 with gauge data: {len(piv)}; days with citywide mean >= 1 mm: {len(wet)}")
    say(f"  on those days: median CV across gauges {(wet.std(axis=1) / wet.mean(axis=1)).median():.2f}, "
        f"median ratio wettest gauge / mean {(wet.max(axis=1) / wet.mean(axis=1)).median():.2f}")
    say(f"  days with mean > 0 but median gauge = 0: {((med == 0) & (mean > 0)).sum()} of {(mean > 0).sum()}")
    loc = pd.read_csv(ROOT / "data" / "raw" / "OA-1168" / "서울시 강우량계 위치정보(베셀(bessel) 좌표계).csv",
                      encoding="cp949")
    loc = loc.set_axis(["gauge", "name", "gu", "gu_name", "addr", "x", "y"], axis=1).set_index("gauge")
    wk = piv.resample("W-SUN").sum(min_count=5)
    rows = []
    for a, b in itertools.combinations([c for c in piv.columns if c in loc.index], 2):
        km = np.hypot(loc.x[a] - loc.x[b], loc.y[a] - loc.y[b]) / 1e5  # coordinates are in 0.01 m
        rows.append((km, piv[[a, b]].dropna().corr().iloc[0, 1], wk[[a, b]].dropna().corr().iloc[0, 1]))
    r = pd.DataFrame(rows, columns=["km", "daily", "weekly"])
    r["bin"] = pd.cut(r.km, [0, 5, 20, 40], include_lowest=True)
    say(f"  gauge pairs {len(r)}, distance up to {r.km.max():.0f} km; median correlation by distance:")
    say(r.groupby("bin", observed=True)[["daily", "weekly"]].median().round(2).to_string())
    t = day[(day.index.month >= 4) & (day.index.month <= 11) & (day.index.year <= 2025)].dropna(subset=["tmean"])
    if "tmean_q25" not in t:
        raise SystemExit("temp_daily.csv lacks tmean_q25/tmean_q75: rerun scripts/build_temp.py")
    iqr = t.tmean_q75 - t.tmean_q25
    say(f"temperature: median inter-sensor IQR of daily mean {iqr.median():.2f} C (90th pct {iqr.quantile(0.9):.2f}); "
        f"seasonal range of citywide daily mean (5th-95th pct) {t.tmean.quantile(0.05):.1f}-{t.tmean.quantile(0.95):.1f} C")
    wkt = t.tmean.resample("W-SUN").mean()
    say(f"  median |week-to-week change| of citywide weekly mean temperature: {wkt.diff().abs().median():.2f} C")


# ---------------------------------------------------------------- baselines with block bootstrap
def baseline_predictions(m):
    """Alert decisions of the three baselines for every validation target row."""
    rows = []
    m = m.assign(ly_prev=m.groupby("year").ly.shift(1))  # previous collection in the same season
    for y in VAL:
        past = m[m.year < y]
        clim = past.groupby("woy").ly.mean().reindex(range(1, 54)).interpolate().bfill().ffill()
        # calibrated variant: share of past seasons (2011..y-1) in which that week was high
        rate = past[past.year >= 2011].assign(h=lambda d: d.high.astype(float)).groupby("woy").h.mean().reindex(range(1, 54)).interpolate().bfill().ffill()
        v = m[(m.year == y)].dropna(subset=["y_high"]).sort_values("date")
        lthr = np.log1p(v.thr)
        rows.append(pd.DataFrame({
            "year": y, "date": v.date.values, "truth": v.y_high.astype(bool).values,
            "persistence": (v.ly >= lthr).values,
            "persistence (t-1)": (v.ly_prev >= lthr).values,
            "climatology": (v.woy2.map(clim) >= lthr).values,
            "climatology (high rate)": (v.woy2.map(rate) >= 0.5).values,
            "always alert": True,
        }))
    return pd.concat(rows, ignore_index=True)


def f1_counts(truth, pred):
    tp = np.sum(truth & pred, axis=-1)
    fp = np.sum(~truth & pred, axis=-1)
    fn = np.sum(truth & ~pred, axis=-1)
    return tp, fp, fn


def block_indices(n, L, n_boot, rng):
    """Moving-block bootstrap indices for one season of n consecutive target rows."""
    k = int(np.ceil(n / L))
    starts = rng.integers(0, n - L + 1, size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(n_boot, -1)[:, :n]
    return idx


def evaluate(p, L, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    models = [c for c in p.columns if c not in ("year", "date", "truth")]
    idx = {y: block_indices((p.year == y).sum(), L, n_boot, rng) for y in VAL}
    out, boot = [], {}
    for name in models:
        pooled = np.zeros((3, n_boot))
        for y in VAL:
            g = p[p.year == y]
            t, d = g.truth.values, g[name].values.astype(bool)
            tp, fp, fn = f1_counts(t, d)
            bt, bf, bn = f1_counts(t[idx[y]], d[idx[y]])
            pooled += np.vstack([bt, bf, bn])
            f1b = 2 * bt / np.maximum(2 * bt + bf + bn, 1)
            boot[(name, y)] = f1b
            out.append(dict(model=name, season=str(y), n=len(g), high=int(t.sum()), alerts=int(d.sum()),
                            recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                            f1=2 * tp / max(2 * tp + fp + fn, 1),
                            lo=np.quantile(f1b, 0.025), hi=np.quantile(f1b, 0.975)))
        g = p
        t, d = g.truth.values, g[name].values.astype(bool)
        tp, fp, fn = f1_counts(t, d)
        f1b = 2 * pooled[0] / np.maximum(2 * pooled[0] + pooled[1] + pooled[2], 1)
        boot[name] = f1b
        out.append(dict(model=name, season="2023-25", n=len(g), high=int(t.sum()), alerts=int(d.sum()),
                        recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                        f1=2 * tp / max(2 * tp + fp + fn, 1),
                        lo=np.quantile(f1b, 0.025), hi=np.quantile(f1b, 0.975)))
    res = pd.DataFrame(out)
    res.attrs["boot"] = boot  # pooled bootstrap F1 per model; the same resampled weeks for every model
    return res


def baselines(m, L):
    section(f"baselines on validation seasons, moving-block bootstrap (L={L}, {N_BOOT} draws)")
    p = baseline_predictions(m)
    res = evaluate(p, L)
    say(res.round(2).to_string(index=False))
    for Ls in (2, 6):
        r = evaluate(p, Ls)
        say(f"sensitivity L={Ls}: " + "; ".join(
            f"{a.model}/{a.season} [{a.lo:.2f}, {a.hi:.2f}]" for a in r.itertuples() if a.season == "2023-25"))
    boot, pooled = res.attrs["boot"], res[res.season == "2023-25"].set_index("model").f1
    for y in VAL:
        d = boot[("persistence", y)] - boot[("always alert", y)]
        f = res[res.season == str(y)].set_index("model").f1
        say(f"paired difference persistence - always alert, {y}: {f['persistence'] - f['always alert']:+.2f} "
            f"[{np.quantile(d, 0.025):+.2f}, {np.quantile(d, 0.975):+.2f}]")
    for other in ("always alert", "climatology", "climatology (high rate)", "persistence (t-1)"):
        d = boot["persistence"] - boot[other]
        say(f"paired difference persistence - {other}, pooled F1: {pooled['persistence'] - pooled[other]:+.2f} "
            f"[{np.quantile(d, 0.025):+.2f}, {np.quantile(d, 0.975):+.2f}], CI width {np.ptp(np.quantile(d, [0.025, 0.975])):.2f}")
    w = res.assign(width=res.hi - res.lo)
    say("pooled CI width per model:", w[w.season == "2023-25"].set_index("model").width.round(2).to_dict())
    say(f"median CI width, single season: {w[w.season != '2023-25'].width.median():.2f}; "
        f"pooled: {w[w.season == '2023-25'].width.median():.2f}")
    # persistence errors by month
    pe = p[p.persistence != p.truth]
    say("persistence errors by month of target (2023-25):",
        (pd.to_datetime(pe.date) + pd.Timedelta(days=14)).dt.month.value_counts().sort_index().to_dict(),
        "misses", int((p.truth & ~p.persistence).sum()), "false alerts", int((~p.truth & p.persistence).sum()))
    write_table(res[res.model.isin(["persistence", "climatology", "always alert"])], L)
    # training rows per validation fold
    tr = m.dropna(subset=["y_high"])
    for y in VAL:
        say(f"fold {y}: counts-only training rows from 2011 {len(tr[tr.year.between(2011, y - 1)])}, "
            f"from 2020 {len(tr[tr.year.between(2020, y - 1)])}")
    return res


def write_table(res, L):
    """Wide table: one row per season, one column block per baseline."""
    models = list(dict.fromkeys(res.model))
    head = " & ".join(rf"\multicolumn{{4}}{{c}}{{{m.capitalize()}}}" for m in models)
    rules = "".join(rf"\cmidrule(lr){{{3 + 4 * i}-{6 + 4 * i}}}" for i in range(len(models)))
    sub = " & ".join([r"Alerts & Rec. & Prec. & F1 [95\% CI]"] * len(models))
    lines = [r"\begin{tabular}{@{}ll" + "rrrl" * len(models) + "@{}}", r"\toprule",
             rf" & & {head} \\", rules, rf"Season & High & {sub} \\", r"\midrule"]
    for season, g in res.groupby("season", sort=False):
        g = g.set_index("model")
        lab = r"\textbf{2023--25}" if season == "2023-25" else season
        if season == "2023-25":
            lines.append(r"\midrule")
        prec = {m: "--" if g.loc[m, "alerts"] == 0 else f"{g.loc[m, 'precision']:.2f}" for m in models}
        cells = [f"{g.loc[m, 'alerts']} & {g.loc[m, 'recall']:.2f} & {prec[m]} & "
                 f"{g.loc[m, 'f1']:.2f} [{g.loc[m, 'lo']:.2f}, {g.loc[m, 'hi']:.2f}]" for m in models]
        first = g.iloc[0]
        lines.append(f"{lab} & {first['high']}/{first['n']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_baselines.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- figures
def fig_season(m):
    years = sorted(m.year.unique())
    weeks = range(13, 49)
    grid = m.pivot_table(index="year", columns="woy", values="ly").reindex(index=years, columns=weeks)
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    ax.set_facecolor(MISSING)
    im = ax.imshow(grid.values, aspect="auto", cmap=SEQ, vmin=0, vmax=np.log1p(1600),
                   extent=(12.5, 48.5, len(years) - 0.5, -0.5), interpolation="nearest")
    hi = m[m.high == 1]
    ax.scatter(hi.woy, [years.index(y) for y in hi.year], s=4.5, c="white", edgecolors=INK, linewidths=0.35,
               label="high week (from 2011)")
    pk = m.loc[m.groupby("year").total.idxmax()]
    ax.scatter(pk.woy, [years.index(y) for y in pk.year], s=9, marker="D", c=C2, edgecolors=INK, linewidths=0.4,
               label="season peak")
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels([str(y) for y in years], fontsize=7)
    month_start = pd.to_datetime([f"2021-{k:02d}-01" for k in range(4, 12)]).isocalendar().week.values
    ax.set_xticks(month_start)
    ax.set_xticklabels(["Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov"])
    ax.set_xlabel("Collection week (ISO week; month starts marked)")
    ax.set_ylabel("Season")
    ax.tick_params(length=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.05)
    ticks = [0, 10, 50, 200, 500, 1500]
    cb.set_ticks(np.log1p(ticks))
    cb.set_ticklabels([str(t) for t in ticks])
    cb.set_label("Mosquitoes", fontsize=7.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2)
    from matplotlib.patches import Patch
    h, _ = ax.get_legend_handles_labels()
    ax.legend(h + [Patch(color=MISSING)], ["high week (from 2011)", "season peak", "no collection"],
              loc="lower left", bbox_to_anchor=(-0.16, 1.0), frameon=False, handletextpad=0.2, borderaxespad=0.2,
              ncol=3, columnspacing=0.6, handlelength=1.4, fontsize=7.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "fig_season.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_acf_wx(acf, L, rho):
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.85), gridspec_kw={"width_ratios": [1, 1.05]})
    lags = np.arange(1, 9)
    for key, c, mk, ls, lab in (("ly", C1, "o", "-", "log catch"),
                                ("anom", C2, "s", "--", "anomaly"),
                                ("high", C3, "^", ":", "high-week label")):
        a.plot(lags, acf[key], color=c, marker=mk, ms=3.2, lw=1.1, ls=ls, label=lab)
    a.axhline(0.3, color=MUTED, lw=0.6)
    a.axvspan(0.5, L + 0.5, color="#f0efec", zorder=0)
    a.text((L + 1) / 2, 0.02, f"block: {L} wk", ha="center", va="bottom", fontsize=7.5, color=INK)
    a.set_xlim(0.5, 8.5)
    a.set_ylim(0, 1.18)
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    a.set_xticks(lags)
    a.set_xlabel("Lag (weeks)")
    a.set_ylabel("Autocorrelation")
    a.legend(frameon=False, loc="upper right", fontsize=7.2, handlelength=1.8, borderaxespad=0.1, labelspacing=0.2)
    a.set_title("(a) 2011–2025", fontsize=8)
    names = ["rain1", "rain2", "rain3", "temp1", "temp2", "temp3"]
    x = np.array([0, 1.6, 3.2, 5.1, 6.7, 8.3])
    bw = 0.45
    r = rho.loc[names]
    err = dict(ecolor=INK, elinewidth=0.6, capsize=1.2)
    b.bar(x - bw / 2, r.y, bw, color=C1, label="target",
          yerr=[r.y - r.y_lo, r.y_hi - r.y], error_kw=err)
    b.bar(x + bw / 2, r.res, bw, color=C2, hatch="//////", edgecolor="white", linewidth=0, label="residual",
          yerr=[r.res - r.res_lo, r.res_hi - r.res], error_kw=err)
    b.axhline(0, color=INK, lw=0.6)
    b.set_xticks(x)
    b.set_xticklabels(["W1", "W2", "W3"] * 2, fontsize=7.5)
    for xc, lab in ((1.6, "Rainfall"), (6.7, "Temperature")):
        b.annotate(lab, (xc, 0), xycoords=("data", "axes fraction"), xytext=(0, -14),
                   textcoords="offset points", ha="center", va="top", fontsize=7.5)
    b.set_ylabel("Spearman correlation")
    b.set_ylim(-0.4, 0.75)
    b.legend(frameon=False, loc="upper left", fontsize=7.2, handlelength=1.2, borderaxespad=0.1, ncol=2,
             columnspacing=0.8)
    b.set_title("(b) 2020–2025", fontsize=8)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(FIGS / "fig_acf_wx.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    FIGS.mkdir(parents=True, exist_ok=True)
    m, n_test, thr = load()
    rain = pd.read_csv(PROC / "rain_daily.csv", parse_dates=["date"]).set_index("date")
    temp = pd.read_csv(PROC / "temp_daily.csv", parse_dates=["date"]).set_index("date")
    temp["low_sensors"] = temp.n_sensors < MIN_SENSORS
    temp.loc[temp.low_sensors, ["tmean", "tmax"]] = np.nan
    day = rain.join(temp, how="outer")
    rain_g = pd.read_csv(PROC / "rain_gauge_daily.csv", parse_dates=["date"])

    preprocessing(m, n_test, day, rain_g)
    target_distribution(m)
    time_patterns(m, thr)
    acf, L = dependence(m)
    rho = weather(m, day, L)
    space(day, rain_g)
    baselines(m, L)
    fig_season(m)
    fig_acf_wx(acf, L, rho)
    (OUT / "numbers.txt").write_text("\n".join(_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
