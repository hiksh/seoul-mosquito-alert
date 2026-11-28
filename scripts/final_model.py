"""The two frozen models as fitted objects (used by freeze_model.py, model_test.py and the app).

primary   : ensemble = mean high-week probability of logit/exact, ridge/exact and gbm/exact
secondary : hgb/exact +weather = histogram boosted trees on the count features and six weather windows

The constructors are the ones used in validation (model_val.py, model_val_ens.py), so a frozen model
gives the same predictions as the validation code for the same training rows; `check_same` asserts it.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import features as F  # noqa: E402
import model_val as mv  # noqa: E402
import model_val_ens as ens  # noqa: E402

HGB_FEATS = F.COUNT_FEATS + F.WEATHER_FEATS


def fit(cfg, train):
    """cfg: {'logit_C', 'ridge_alpha', 'gbm_depth', 'hgb_depth'}; train: exact-date rows up to 2025."""
    Xc = train[F.COUNT_FEATS].values
    Xr = train[mv.RIDGE_FEATS].values
    logit = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["logit_C"], max_iter=2000)).fit(Xc, train.y_high)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=cfg["ridge_alpha"])).fit(Xr, train.y)
    sd = np.std(train.y.values - ridge.predict(Xr), ddof=len(mv.RIDGE_FEATS) + 1)
    gbm = [ens.COMPONENTS[2]._gbm(cfg["gbm_depth"], s).fit(Xc, train.y_high) for s in mv.GBM_SEEDS]
    hgb = [ens.HGB._model(cfg["hgb_depth"], s).fit(train[HGB_FEATS].values, train.y_high) for s in mv.GBM_SEEDS]
    return {"logit": logit, "ridge": ridge, "ridge_sd": sd, "gbm": gbm, "hgb": hgb}


def predict(models, rows):
    """Probabilities: each ensemble component, the ensemble, and the secondary model."""
    Xc = rows[F.COUNT_FEATS].values
    out = {
        "p_logit": models["logit"].predict_proba(Xc)[:, 1],
        "p_ridge": norm.cdf((models["ridge"].predict(rows[mv.RIDGE_FEATS].values) - rows.lthr.values)
                            / models["ridge_sd"]),
        "p_gbm": np.mean([g.predict_proba(Xc)[:, 1] for g in models["gbm"]], axis=0),
        "p_hgb": np.mean([h.predict_proba(rows[HGB_FEATS].values)[:, 1] for h in models["hgb"]], axis=0),
    }
    out["p_ens"] = (out["p_logit"] + out["p_ridge"] + out["p_gbm"]) / 3
    return out


def check_same(d, cfg):
    """Frozen-object predictions equal the validation code's for one split (train < 2025, predict 2025)."""
    train = ens.COMPONENTS[0].train_rows(d[d.year < 2025])
    test = d[d.year == 2025]
    got = predict(fit(cfg, train), test)
    want_ens = ens.ens_prob([cfg["logit_C"], cfg["ridge_alpha"], cfg["gbm_depth"]], train, test)
    hgb = ens.HGB("hgb", "gbm", HGB_FEATS, "exact")
    want_hgb = hgb.fit_score(cfg["hgb_depth"], hgb.train_rows(d[d.year < 2025]), test)
    assert np.allclose(got["p_ens"], want_ens) and np.allclose(got["p_hgb"], want_hgb)
