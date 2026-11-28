"""Round 3 of validation: one pre-specified ensemble, and weather added without shrinking the training set.

(1) Ensemble: the mean of the high-week probabilities of logit/exact, ridge/exact and gbm/exact
    (round 1). Each component keeps the hyperparameter its own inner tuning chose for the fold; the
    ridge prediction becomes a probability through a normal error with the training residual SD. The
    ensemble's cut-off is tuned on the inner seasons. Rule fixed before the run: it replaces gbm/exact
    only if its pooled F1 is higher and it matches or beats persistence in every validation season.
(2) Weather: in round 1, weather models could only be trained on 2020+ rows. Here a histogram boosted
    tree, which handles missing values natively, is trained on the exact-date seasons with weather
    missing before 2020, with and without the six weather windows (otherwise identical); the temperature
    and rain windows are also added alone, to see which carries any gain (an ablation, not a candidate).

Output: final/numbers_val_ens.txt
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eda  # noqa: E402
import features as F  # noqa: E402
import model_val as mv  # noqa: E402

OUT = ROOT / "final"
COMPONENTS = [mv.Spec("logit/exact", "logit", F.COUNT_FEATS, "exact"),
              mv.Spec("ridge/exact", "ridge", mv.RIDGE_FEATS, "exact"),
              mv.Spec("gbm/exact", "gbm", F.COUNT_FEATS, "exact")]


def ridge_prob(hp, train, test):
    mdl = make_pipeline(StandardScaler(), Ridge(alpha=hp)).fit(train[mv.RIDGE_FEATS].values, train.y)
    sd = np.std(train.y.values - mdl.predict(train[mv.RIDGE_FEATS].values), ddof=len(mv.RIDGE_FEATS) + 1)
    return norm.cdf((mdl.predict(test[mv.RIDGE_FEATS].values) - test.lthr.values) / sd)


def ens_prob(hps, train, test):
    ps = []
    for c, hp in zip(COMPONENTS, hps):
        ps.append(ridge_prob(hp, train, test) if c.kind == "ridge" else c.fit_score(hp, train, test))
    return np.mean(ps, axis=0)


class HGB(mv.Spec):
    """Histogram boosted trees; missing weather is routed by the trees. Averaged over seeds."""
    required = F.COUNT_FEATS  # rows need the count features; weather may be missing
    @staticmethod
    def _model(depth, seed):
        return HistGradientBoostingClassifier(max_depth=depth, learning_rate=0.05, max_iter=150,
                                              min_samples_leaf=10, max_features=0.8, random_state=seed)

    def fit_score(self, hp, train, test):
        X, Xt = train[self.feats].values, test[self.feats].values
        return np.mean([self._model(hp, s).fit(X, train.y_high).predict_proba(Xt)[:, 1] for s in mv.GBM_SEEDS],
                       axis=0)

    @property
    def grid(self):
        return [1, 2, 3]

    def train_rows(self, d):  # do not drop rows with missing weather
        return d[mv.TRAIN_SETS[self.train](d)].dropna(subset=F.COUNT_FEATS)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore", category=UserWarning)
    d = mv.prepare()
    m_eda, _, _ = eda.load()
    base = eda.baseline_predictions(m_eda)
    v = d[d.year.isin(mv.VAL)].sort_values("date").reset_index(drop=True)
    p = v[["year", "date", "high", "t2"]].assign(truth=v.y_high.astype(bool))
    p = p.merge(base.drop(columns=["year", "truth"]), on="date", validate="1:1")
    r1 = pd.read_csv(OUT / "val_predictions.csv", parse_dates=["date"])
    p = p.merge(r1[["date", "gbm/exact"]], on="date", validate="1:1")

    mv.say("== (1) ensemble of logit/exact, ridge/exact, gbm/exact")
    rows = []
    for y in mv.VAL:
        hps = [mv.tune(c, d, y)[0] for c in COMPONENTS]
        sc, tr = [], []
        for s in range(y - 3, y):
            train = COMPONENTS[0].train_rows(d[d.year < s])
            if len(train) < 60:
                continue
            test = d[d.year == s]
            sc.append(ens_prob(hps, train, test))
            tr.append(test.y_high.values.astype(bool))
        sc, tr = np.concatenate(sc), np.concatenate(tr)
        cut = max(COMPONENTS[0].cutoffs, key=lambda c: (mv.f1(tr, sc >= c), -abs(c - 0.5)))
        train = COMPONENTS[0].train_rows(d[d.year < y])
        test = d[d.year == y]
        pr = ens_prob(hps, train, test)
        mv.say(f"  {y}: component hyperparameters {hps}, cut-off {cut}, inner F1 {mv.f1(tr, sc >= cut):.2f}")
        rows.append(pd.DataFrame({"date": test.date.values, "ensemble": pr >= cut, "p_ens": pr}))
    p = p.merge(pd.concat(rows), on="date", validate="1:1")

    mv.say("\n== (2) weather added to a NaN-aware boosted tree, exact-date seasons (weather missing before 2020)")
    for nm, feats in (("hgb/exact counts", F.COUNT_FEATS), ("hgb/exact +weather", F.COUNT_FEATS + F.WEATHER_FEATS),
                      ("hgb/exact +temp", F.COUNT_FEATS + ["temp1", "temp2", "temp3"]),
                      ("hgb/exact +rain", F.COUNT_FEATS + ["rain1", "rain2", "rain3"])):
        s = HGB(nm, "gbm", feats, "exact")
        r = mv.run(s, d, rows=d[d.year.isin(mv.VAL)])
        p = p.merge(r[["date", "alert"]].rename(columns={"alert": nm}), on="date", validate="1:1")
        mv.say(f"  {nm:20s} " + "; ".join(f"{y}: depth={g.hp.iloc[0]}, cut={g.cut.iloc[0]}, n_train={g.n_train.iloc[0]}"
                                          for y, g in r.groupby(pd.to_datetime(r.date).dt.year)))
    names = ["gbm/exact", "ensemble", "hgb/exact counts", "hgb/exact +weather", "hgb/exact +temp", "hgb/exact +rain"]
    res = mv.compare(p, ["persistence", *names], title="round 3")
    per = res[res.season != "pooled"].pivot(index="model", columns="season", values="diff")
    pooled = res[res.season == "pooled"].set_index("model")
    ok = bool((per.loc["ensemble"] >= -1e-9).all())
    adopt = ok and pooled.loc["ensemble", "f1"] > pooled.loc["gbm/exact", "f1"] + 1e-9
    mv.say(f"\nensemble: pooled F1 {pooled.loc['ensemble', 'f1']:.2f} vs gbm/exact {pooled.loc['gbm/exact', 'f1']:.2f}, "
           f"passes per-season check {ok} -> {'adopt ensemble' if adopt else 'keep gbm/exact'}")
    mv.transitions(p, names, "round 3")
    mv.costs(p, names, "round 3")
    p.to_csv(OUT / "val_predictions_ens.csv", index=False)
    (OUT / "numbers_val_ens.txt").write_text("\n".join(mv._lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
