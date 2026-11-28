"""Models vs. baselines on the validation seasons 2023-2025 (expanding window by season).

For validation season y, every model is fit on seasons < y. Hyperparameters and the alert cut-off are
chosen by an inner expanding window on seasons y-3..y-1 (each predicted by a fit on the seasons before
it), so season y is never used to choose anything about its own predictions. 2026 is never loaded.

Outputs: final/numbers_val.txt (every number, same as stdout), final/val_predictions.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eda  # noqa: E402
import features as F  # noqa: E402

OUT = ROOT / "final"
VAL = eda.VAL
SEED, N_BOOT, L = eda.SEED, eda.N_BOOT, 4
GBM_SEEDS = range(10)
COST_RATIOS = (0.5, 1, 2, 3, 5)

_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _lines.append(s)


# ---------------------------------------------------------------- data
def prepare():
    r = F.build(include_test=False)
    assert r.year.max() < F.TEST
    F.check_against_eda(r)
    return fill_first(r)


def fill_first(r):
    """Model inputs for the first collection of a season, which has no previous count."""
    r = r.copy()
    first = r.gap_prev.isna()  # first collection of a season: no previous count
    r.loc[first, "gap_prev"] = r.loc[first, "gap"]
    r.loc[first, "delta"] = 0.0
    r["ly_prev_f"] = r.gap_prev + r.lthr
    r["clim5"] = r.clim5_gap + r.lthr
    return r


TRAIN_SETS = {
    "all": lambda d: d.year >= 2011,
    "exact": lambda d: d.exact,          # drops the seven 2011-2019 seasons with +-1-week dates
    "2020+": lambda d: d.year >= 2020,
}
RIDGE_FEATS = ["ly", "ly_prev_f", "delta", "clim2", "clim5", "level", "woy_sin", "woy_cos"]


# ---------------------------------------------------------------- models
class Spec:
    def __init__(self, name, kind, feats, train="all", min_train=None, state_cut=False):
        self.name, self.kind, self.feats, self.train = name, kind, feats, train
        # state_cut: separate cut-offs for weeks that are high at t (continue an alert) and weeks that are
        # not (start one), because persistence fails exactly where the state changes
        self.state_cut = state_cut
        # an inner season is used for tuning only if enough rows precede it (2020+ sets are small)
        self.min_train = min_train if min_train is not None else (20 if train == "2020+" else 60)

    @property
    def grid(self):
        return {"logit": [0.03, 0.1, 0.3, 1.0, 3.0], "ridge": [0.3, 1.0, 3.0, 10.0, 30.0],
                "gbm": [1, 2, 3]}[self.kind]

    @property
    def cutoffs(self):
        if self.kind == "ridge":  # predicted log count minus the log threshold
            return np.round(np.arange(-0.8, 0.801, 0.05), 2)
        return np.round(np.arange(0.05, 0.951, 0.05), 2)  # predicted probability of a high week

    def train_rows(self, d):
        return d[TRAIN_SETS[self.train](d)].dropna(subset=self.feats)

    def fit_score(self, hp, train, test):
        X, Xt = train[self.feats].values, test[self.feats].values
        if self.kind == "logit":
            mdl = make_pipeline(StandardScaler(), LogisticRegression(C=hp, max_iter=2000))
            return mdl.fit(X, train.y_high).predict_proba(Xt)[:, 1]
        if self.kind == "ridge":
            mdl = make_pipeline(StandardScaler(), Ridge(alpha=hp))
            return mdl.fit(X, train.y).predict(Xt) - test.lthr.values
        # small boosted trees; probabilities averaged over seeds (subsampling makes each seed differ)
        return np.mean([self._gbm(hp, s).fit(X, train.y_high).predict_proba(Xt)[:, 1] for s in GBM_SEEDS], axis=0)

    def _gbm(self, depth, seed):
        return GradientBoostingClassifier(n_estimators=150, max_depth=depth, learning_rate=0.05, subsample=0.8,
                                          min_samples_leaf=10, random_state=seed)

    def gbm_seed_scores(self, hp, train, test):
        X, Xt = train[self.feats].values, test[self.feats].values
        return [self._gbm(hp, s).fit(X, train.y_high).predict_proba(Xt)[:, 1] for s in GBM_SEEDS]


def f1(truth, alert):
    tp = np.sum(truth & alert)
    return 2 * tp / max(2 * tp + np.sum(~truth & alert) + np.sum(truth & ~alert), 1)


_INNER = {}


def inner_scores(spec, d, y):
    """Scores on inner seasons y-3..y-1 for every hyperparameter (each season predicted by a fit on the
    seasons before it). Cached, so cut-offs for several objectives reuse the same fits."""
    # the key fingerprints the rows of d (two subsets can have the same length)
    cols = ["date", "y", "y_high", *dict.fromkeys(getattr(spec, "required", spec.feats))]
    rows_id = int(pd.util.hash_pandas_object(d[cols], index=False).sum())
    key = (type(spec).__name__, spec.kind, tuple(spec.feats), spec.train, spec.min_train, rows_id, y)
    if key not in _INNER:
        out = {}
        for hp in spec.grid:
            sc, tr, st = [], [], []
            for s in range(y - 3, y):
                train = spec.train_rows(d[d.year < s])
                test = d[(d.year == s)].dropna(subset=getattr(spec, "required", spec.feats))
                if len(train) < spec.min_train or len(test) == 0:
                    continue
                sc.append(spec.fit_score(hp, train, test))
                tr.append(test.y_high.values.astype(bool))
                st.append(test.high.values.astype(bool))
            out[hp] = (np.concatenate(sc), np.concatenate(tr), np.concatenate(st))
        _INNER[key] = out
    return _INNER[key]


def cost(truth, alert, r):
    return np.sum(~truth & alert) + r * np.sum(truth & ~alert)


def apply_cut(score, state, c):
    """Alert decision; c is one cut-off or (cut-off when not high at t, cut-off when high at t)."""
    if isinstance(c, tuple):
        return np.where(state, score >= c[1], score >= c[0])
    return score >= c


def tune(spec, d, y, r=None):
    """(hyperparameter, cut-off) maximizing inner F1, or minimizing inner cost FP + r*FN if r is given."""
    best = None
    cuts = ([(a, b) for a in spec.cutoffs for b in spec.cutoffs] if spec.state_cut else spec.cutoffs)
    for hp, (sc, tr, st) in inner_scores(spec, d, y).items():
        for c in cuts:
            a = apply_cut(sc, st, c)
            val = f1(tr, a) if r is None else -cost(tr, a, r)
            if best is None or val > best[0] + 1e-12:
                best = (val, hp, c)
    return best[1], best[2]


def run(spec, d, rows=None, r=None):
    """Validation predictions of one model; `rows` restricts the evaluated rows (default: all with features)."""
    out = []
    for y in VAL:
        hp, c = tune(spec, d, y, r)
        train = spec.train_rows(d[d.year < y])
        test = d[d.year == y].dropna(subset=spec.feats) if rows is None else rows[rows.year == y]
        s = spec.fit_score(hp, train, test)
        out.append(pd.DataFrame({"date": test.date.values, "score": s,
                                 "alert": apply_cut(s, test.high.values.astype(bool), c), "hp": hp,
                                 "cut": str(c), "n_train": len(train)}))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- evaluation
def boot_idx(p):
    """Moving-block bootstrap indices per season; identical draws to eda.evaluate for the same rows."""
    rng = np.random.default_rng(SEED)
    return {y: np.flatnonzero(p.year.values == y)[eda.block_indices((p.year == y).sum(), L, N_BOOT, rng)]
            for y in VAL}


def f1_boot(t, a):
    tp = (t & a).sum(-1)
    return 2 * tp / np.maximum(2 * tp + (~t & a).sum(-1) + (t & ~a).sum(-1), 1)


def ci(x):
    return np.quantile(x, 0.025), np.quantile(x, 0.975)


def compare(p, models, ref="persistence", title=""):
    """F1 per season and pooled with block-bootstrap CIs, and the paired difference from `ref`."""
    say(f"\n-- {title} (n={len(p)}; {L}-week blocks, {N_BOOT} draws; diff = model - {ref})")
    idx = boot_idx(p)
    t = p.truth.values
    out = []
    for name in models:
        a, r = p[name].values.astype(bool), p[ref].values.astype(bool)
        for season in [*VAL, "pooled"]:
            ys = VAL if season == "pooled" else [season]
            sel = p.year.isin(ys).values
            ii = np.hstack([idx[y] for y in ys])  # (draws, rows): one block draw per season, side by side
            fb, rfb = f1_boot(t[ii], a[ii]), f1_boot(t[ii], r[ii])
            tt, aa = t[sel], a[sel]
            tp = (tt & aa).sum()
            row = dict(model=name, season=str(season), n=int(sel.sum()), high=int(tt.sum()), alerts=int(aa.sum()),
                       recall=tp / max(tt.sum(), 1), precision=tp / max(aa.sum(), 1), f1=f1(tt, aa),
                       f1_lo=ci(fb)[0], f1_hi=ci(fb)[1],
                       diff=f1(tt, aa) - f1(tt, r[sel]), d_lo=ci(fb - rfb)[0], d_hi=ci(fb - rfb)[1])
            out.append(row)
    res = pd.DataFrame(out)
    for r in res.itertuples():
        say(f"  {r.model:28s} {r.season:7s} n={r.n:3d} high={r.high:2d} alerts={r.alerts:2d} "
            f"rec {r.recall:.2f} prec {r.precision:.2f} F1 {r.f1:.2f} [{r.f1_lo:.2f}, {r.f1_hi:.2f}]  "
            f"diff {r.diff:+.2f} [{r.d_lo:+.2f}, {r.d_hi:+.2f}]")
    return res


def transitions(p, models, title=""):
    """Persistence is wrong exactly on transition rows (high at t != high at t+2). A model beats it only by
    fixing more transitions (onsets it alerts, offsets it skips) than it breaks stable rows."""
    say(f"\n-- transition decomposition: {title}")
    onset = (p.high == 0) & (p.truth == 1)
    offset = (p.high == 1) & (p.truth == 0)
    stable = ~(onset | offset)
    idx = boot_idx(p)
    for name in models:
        a = p[name].values.astype(bool)
        for season in [*VAL, "pooled"]:
            sel = p.year.isin(VAL if season == "pooled" else [season]).values
            fo = int((onset & a)[sel].sum())
            ff = int((offset & ~a)[sel].sum())
            br = int((stable & (a != p.truth.astype(bool)))[sel].sum())
            msg = (f"  {name:28s} {str(season):7s} onsets {fo}/{int(onset[sel].sum())} fixed, offsets "
                   f"{ff}/{int(offset[sel].sum())} fixed, stable broken {br}/{int(stable[sel].sum())}, net {fo + ff - br:+d}")
            if season == "pooled":
                ii = np.hstack([idx[y] for y in VAL])
                o, f_, s_ = onset.values[ii], offset.values[ii], stable.values[ii]
                aa, tt = a[ii], p.truth.values.astype(bool)[ii]
                net = (o & aa).sum(-1) + (f_ & ~aa).sum(-1) - (s_ & (aa != tt)).sum(-1)
                msg += f" [{np.quantile(net, 0.025):+.0f}, {np.quantile(net, 0.975):+.0f}]"
            say(msg)


def costs(p, models, title=""):
    """Cost of a season's decisions in units of one needless alert-week: FP + r * FN."""
    say(f"\n-- cost FP + r*FN (one false alert = 1), pooled over {list(VAL)}, diff vs persistence: {title}")
    t = p.truth.values.astype(bool)
    idx = boot_idx(p)
    ii = np.hstack([idx[y] for y in VAL])
    for r in COST_RATIOS:
        parts = []
        for name in models:
            a = p[name].values.astype(bool)
            c = cost(t, a, r)
            cp = cost(t, p.persistence.values, r)
            ab, pb, tb = a[ii], p.persistence.values[ii], t[ii]
            d = ((~tb & ab).sum(-1) + r * (tb & ~ab).sum(-1)) - ((~tb & pb).sum(-1) + r * (tb & ~pb).sum(-1))
            parts.append(f"{name} {c:.1f} ({c - cp:+.1f} [{np.quantile(d, 0.025):+.1f}, {np.quantile(d, 0.975):+.1f}])")
        say(f"  r={r}: " + "; ".join(parts))


# ---------------------------------------------------------------- main
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore", category=UserWarning)
    OUT.mkdir(exist_ok=True)
    d = prepare()
    say("== data")
    say(f"target rows 2011-2025: {len(d)}; validation rows per season: {d[d.year.isin(VAL)].groupby('year').size().to_dict()}")
    say(f"DMS index rows (complete): {d.dropna(subset=F.DMS_FEATS).groupby('year').size().to_dict()}")

    # baselines exactly as in the EDA paper
    m_eda, _, _ = eda.load()
    base = eda.baseline_predictions(m_eda)
    v = d[d.year.isin(VAL)].sort_values("date").reset_index(drop=True)
    p = v[["year", "date", "high", "t2"]].assign(truth=v.y_high.astype(bool))
    p = p.merge(base.drop(columns=["year", "truth"]), on="date", validate="1:1")

    # ---- main candidates: counts-only features, three model kinds x three training sets
    specs = []
    for tr in TRAIN_SETS:
        specs += [Spec(f"logit/{tr}", "logit", F.COUNT_FEATS, tr), Spec(f"ridge/{tr}", "ridge", RIDGE_FEATS, tr),
                  Spec(f"gbm/{tr}", "gbm", F.COUNT_FEATS, tr)]
    say("\n== counts-only candidates (hyperparameter, cut-off and training rows per fold)")
    preds = {}
    for s in specs:
        r = run(s, d)
        preds[s.name] = r
        p = p.merge(r[["date", "alert"]].rename(columns={"alert": s.name}), on="date", validate="1:1")
        p[f"score:{s.name}"] = r.score.values
        say(f"  {s.name:12s} " + "; ".join(f"{y}: hp={g.hp.iloc[0]}, cut={g.cut.iloc[0]}, n_train={g.n_train.iloc[0]}"
                                          for y, g in r.groupby(pd.to_datetime(r.date).dt.year)))
    baselines = ["persistence", "persistence (t-1)", "climatology", "always alert"]
    res = compare(p, baselines + [s.name for s in specs], title="counts-only models and baselines")
    pooled = res[res.season == "pooled"].set_index("model")
    per = res[res.season != "pooled"].pivot(index="model", columns="season", values="diff")
    ok = per[(per >= -1e-9).all(axis=1)].index
    say("\nselection rule (EDA paper): highest pooled F1 among models whose point estimate matches or beats "
        "persistence in every validation season")
    say("  models passing the per-season check:", [m for m in ok if m not in baselines] or "none")
    cand = [s.name for s in specs]
    best = max(cand, key=lambda m: (m in ok, pooled.loc[m, "f1"]))
    say(f"  chosen: {best} (pooled F1 {pooled.loc[best, 'f1']:.2f}, passes check: {best in ok})")
    transitions(p, ["persistence", "always alert", *cand], "counts-only")
    costs(p, ["always alert", "climatology", best], "counts-only, F1-tuned cut-off")

    # cost-aware rule: the chosen model with its cut-off tuned on inner seasons to minimize FP + r*FN
    spec = next(x for x in specs if x.name == best)
    say(f"\n-- {best} with the cut-off tuned for each cost ratio r (inner seasons), vs persistence")
    t = p.truth.values
    ii = np.hstack([v for v in boot_idx(p).values()])
    for r in COST_RATIOS:
        rr = run(spec, d, r=r)
        a = rr.alert.values
        pe = p.persistence.values
        dc = cost(t, a, r) - cost(t, pe, r)
        db = [cost(t[i], a[i], r) - cost(t[i], pe[i], r) for i in ii]
        cuts = rr.groupby(pd.to_datetime(rr.date).dt.year).cut.first().to_dict()
        say(f"  r={r}: cut-offs {cuts}, alerts {int(a.sum())}, misses {int((t & ~a).sum())}, false alerts "
            f"{int((~t & a).sum())}, F1 {f1(t, a):.2f}; cost {cost(t, a, r):.1f} vs persistence "
            f"{cost(t, pe, r):.1f}: {dc:+.1f} [{np.quantile(db, 0.025):+.1f}, {np.quantile(db, 0.975):+.1f}]")
        p[f"{best}@r={r}"] = a

    say(f"\n-- errors by month of the target week (2023-25): misses / false alerts")
    mon = pd.to_datetime(p.t2).dt.month
    for name in ("persistence", best):
        a = p[name].values.astype(bool)
        mi = pd.Series(t & ~a).groupby(mon.values).sum().to_dict()
        fa = pd.Series(~t & a).groupby(mon.values).sum().to_dict()
        say(f"  {name}: misses {mi}; false alerts {fa}")
    for y in VAL:
        q = p[p.year == y]
        a = q[best].values.astype(bool)
        say(f"  {best} {y}: false alerts by month {pd.Series(~q.truth.values & a).groupby(pd.to_datetime(q.t2).dt.month.values).sum().to_dict()}")

    if spec.kind == "gbm":
        say(f"\n-- {best}: impurity importance (mean over folds and seeds)")
        imp = []
        for y in VAL:
            hp, _ = tune(spec, d, y)
            train = spec.train_rows(d[d.year < y])
            for sd in GBM_SEEDS:
                imp.append(spec._gbm(hp, sd).fit(train[spec.feats].values, train.y_high).feature_importances_)
        say("  " + ", ".join(f"{f} {v:.2f}" for f, v in sorted(zip(spec.feats, np.mean(imp, 0)), key=lambda z: -z[1])))

    # GBM variability over seeds (each seed alone, cut-off tuned with the seed-averaged model)
    say("\n-- GBM single-seed variability (pooled F1 over seeds, fold settings of the seed-averaged model)")
    for tr in TRAIN_SETS:
        s = next(x for x in specs if x.name == f"gbm/{tr}")
        g = preds[s.name]
        f1s = []
        for k in range(len(GBM_SEEDS)):
            al = []
            for y in VAL:
                gy = g[pd.to_datetime(g.date).dt.year == y]
                train = s.train_rows(d[d.year < y])
                test = d[d.year == y]
                al.append(s.gbm_seed_scores(gy.hp.iloc[0], train, test)[k] >= float(gy.cut.iloc[0]))
            f1s.append(f1(p.truth.values, np.concatenate(al)))
        say(f"  {s.name}: mean {np.mean(f1s):.2f}, range {min(f1s):.2f}-{max(f1s):.2f}")

    # ---- additions on 2020+ rows with complete features (EDA E5, E7; reviewer suggestion: DMS index)
    say("\n== additions (training and validation on 2020+ rows with the added features)")
    for tag, extra in (("weather", F.WEATHER_FEATS), ("species", F.SPECIES_FEATS), ("dms", F.DMS_FEATS),
                       ("temp", ["temp1", "temp2", "temp3"])):
        need = F.COUNT_FEATS + extra
        rows = d[d.year.isin(VAL)].dropna(subset=need).sort_values("date")
        if len(rows) == 0 or any((rows.year == y).sum() == 0 for y in VAL):
            say(f"  {tag}: no validation rows, skipped")
            continue
        sub_d = d.dropna(subset=need)
        q = p[p.date.isin(rows.date)].reset_index(drop=True)
        names = []
        cfg = []
        for kind in ("logit", "gbm"):
            cfg += [(f"{kind}/all (on {tag} rows)", Spec(f"{kind}/all", kind, F.COUNT_FEATS, "all"), d),
                    (f"{kind}/exact (on {tag} rows)", Spec(f"{kind}/exact", kind, F.COUNT_FEATS, "exact"), d),
                    (f"{kind} counts, {tag} rows 2020+", Spec(f"{kind}-c-{tag}", kind, F.COUNT_FEATS, "2020+", 20), sub_d),
                    (f"{kind} +{tag}, 2020+", Spec(f"{kind}+{tag}", kind, need, "2020+", 20), sub_d)]
        for nm, sp, dd in cfg:
            r = run(sp, dd, rows=rows)
            q = q.merge(r[["date", "alert"]].rename(columns={"alert": nm}), on="date", validate="1:1")
            names.append(nm)
        say(f"  {tag}: validation rows {q.groupby('year').size().to_dict()}")
        compare(q, ["persistence", *names], title=f"+{tag}")
        transitions(q, names, f"+{tag}")
        q.to_csv(OUT / f"val_additions_{tag}.csv", index=False)  # for the additions table (final_figs.py)

    p.to_csv(OUT / "val_predictions.csv", index=False)
    (OUT / "numbers_val.txt").write_text("\n".join(_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
