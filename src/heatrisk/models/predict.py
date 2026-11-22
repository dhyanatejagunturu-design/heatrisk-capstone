"""Predictive comparison: four ways to forecast weekly deaths in held-out weeks.

All models train on 2015-2024 and predict summer 2025 (main test) and June 2026.

- naive:     mean of the same ISO week over the previous five years
- seasonal:  quasi-Poisson per region, Fourier seasonality + linear trend + COVID-year
             dummies, no temperature (the expected-deaths baseline)
- glm_temp:  the seasonal model plus natural splines of temperature at lags 0-2
- lgbm:      one LightGBM model for all regions (Poisson objective, log-population offset)

The forecasting models use smooth, repeating seasonality (they must extrapolate in time);
the flexible-time model in quasi_poisson.py is for estimating risk curves, not forecasting.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from heatrisk.models.baseline import naive_baseline
from heatrisk.models.features import FOURIER_K, LAG_COLS

SEASON = " + ".join(f"s{i} + c{i}" for i in range(1, FOURIER_K + 1))
SEASONAL_FORMULA = f"deaths ~ {SEASON} + time + C(covid_year, levels=['none','2020','2021','2022'])"
TEMP_TERMS = " + ".join(f"cr({c}, df={d}, constraints='center')"
                        for c, d in zip(LAG_COLS, (4, 3, 3), strict=True))
GLM_TEMP_FORMULA = f"{SEASONAL_FORMULA} + {TEMP_TERMS}"

LGBM_FEATURES = [*LAG_COLS, "tx_max", "s1", "c1", "s2", "c2", "week", "time", "covid",
                 "share_65plus", "log_pop", "geo", "country"]
LGBM_PARAMS = {
    "objective": "poisson", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 50,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "verbose": -1, "seed": 42,
}


def split(mf: pd.DataFrame, train_years=(2015, 2024), test_year: int = 2025):
    """Train rows, plus the test rows: summer of `test_year` and June 2026."""
    ok = mf.dropna(subset=["deaths", *LAG_COLS])
    train = ok[ok["year"].between(*train_years)]
    test = ok[((ok["year"] == test_year) & ok["summer"])
              | ((ok["year"] == 2026) & (ok["week_start"].dt.month == 6))].copy()
    test["test_set"] = np.where(test["year"] == test_year, f"summer_{test_year}", "june_2026")
    return train, test


def _glm_predict(formula: str, train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=test.index)
    for geo, tr in train.groupby("geo"):
        te = test[test["geo"] == geo]
        if te.empty:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = smf.glm(formula, data=tr, family=sm.families.Poisson()).fit(scale="X2")
            out.loc[te.index] = res.predict(te).to_numpy()
        except Exception:  # noqa: BLE001 - a failed region stays NaN and is counted
            continue
    return out


def predict_seasonal(train, test):
    return _glm_predict(SEASONAL_FORMULA, train, test)


def predict_glm_temp(train, test):
    return _glm_predict(GLM_TEMP_FORMULA, train, test)


def _lgbm_matrix(df: pd.DataFrame, categories: dict) -> pd.DataFrame:
    x = df[LGBM_FEATURES].copy()
    for c, cats in categories.items():
        x[c] = pd.Categorical(x[c], categories=cats)
    x["covid"] = x["covid"].astype(int)
    return x


def predict_lgbm(train, test, valid_year: int = 2024):
    """Early-stop on the last training year, then refit on all training years."""
    import lightgbm as lgb  # heavy optional dependency, only needed here

    cats = {c: sorted(train[c].unique()) for c in ("geo", "country")}
    offset = lambda d: (d["log_pop"] - np.log(1e5)).to_numpy()  # noqa: E731

    fit, val = train[train["year"] < valid_year], train[train["year"] == valid_year]
    d_fit = lgb.Dataset(_lgbm_matrix(fit, cats), fit["deaths"], init_score=offset(fit))
    d_val = lgb.Dataset(_lgbm_matrix(val, cats), val["deaths"], init_score=offset(val))
    probe = lgb.train(LGBM_PARAMS, d_fit, num_boost_round=3000, valid_sets=[d_val],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    n_rounds = probe.best_iteration

    d_all = lgb.Dataset(_lgbm_matrix(train, cats), train["deaths"], init_score=offset(train))
    model = lgb.train(LGBM_PARAMS, d_all, num_boost_round=n_rounds)
    raw = model.predict(_lgbm_matrix(test, cats), raw_score=True)
    return pd.Series(np.exp(raw + offset(test)), index=test.index), model, n_rounds


def predict_naive(mf: pd.DataFrame, test: pd.DataFrame, years: int = 5) -> pd.Series:
    hist = mf.dropna(subset=["deaths"])[["geo", "year", "week", "deaths"]]
    expected = naive_baseline(hist, years=years)
    lookup = hist.assign(pred=expected).set_index(["geo", "year", "week"])["pred"]
    idx = pd.MultiIndex.from_frame(test[["geo", "year", "week"]])
    return pd.Series(lookup.reindex(idx).to_numpy(), index=test.index)


def metrics(y: pd.Series, pred: pd.Series) -> dict:
    ok = y.notna() & pred.notna()
    err = pred[ok] - y[ok]
    return {"mae": float(err.abs().mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "bias": float(err.mean()), "n": int(ok.sum()),
            # weighted absolute percentage error: total absolute error / total deaths
            "wape": float(err.abs().sum() / y[ok].sum() * 100)}
