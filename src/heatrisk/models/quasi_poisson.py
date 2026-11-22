"""Lagged quasi-Poisson regression of weekly deaths on temperature.

A simplified distributed-lag non-linear model, fitted separately for each region:

    log E[deaths] = f0(T_week) + f1(T_week-1) + f2(T_week-2) + g(time)

f0..f2 are natural cubic splines of weekly mean temperature; their sum is the cumulative
temperature effect over three weeks. g(time) is a flexible spline of time (6 df per year)
that absorbs seasonality, long-term trend, influenza seasons and COVID-19 waves.
Overdispersion is handled by quasi-Poisson scaling (Pearson chi-square / df).

From the fitted curve each region gets:
- MMT: minimum-mortality temperature, searched between the 1st and 99th percentile
- heat threshold: the lowest temperature above the MMT from which the 95% CI of the
  relative risk stays above 1 up to the 99th percentile
- RR at the 99th percentile versus the MMT
- heat-attributable deaths per week
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf

from heatrisk.models.features import LAG_COLS

TEMP_DF = (4, 3, 3)          # spline df for lag 0, 1, 2
TIME_DF_PER_YEAR = 6
GRID_POINTS = 120
Z95 = 1.959964


def curve_formula(n_years: float, time_df_per_year: int = TIME_DF_PER_YEAR) -> str:
    temp = " + ".join(f"cr({c}, df={d}, constraints='center')"
                      for c, d in zip(LAG_COLS, TEMP_DF, strict=True))
    time_df = max(4, int(round(n_years * time_df_per_year)))
    return f"deaths ~ {temp} + cr(time, df={time_df}, constraints='center')"


@dataclass
class CurveFit:
    geo: str
    result: object               # statsmodels GLMResults
    temps: np.ndarray            # grid of weekly mean temperature
    log_rr: np.ndarray           # cumulative log RR vs MMT
    se: np.ndarray
    mmt: float
    p01: float
    p99: float


def _lag_rows(result, lag_values: pd.DataFrame, time: float) -> np.ndarray:
    """Design rows for given lag temperatures at a fixed time (time terms cancel in RR)."""
    new = lag_values.copy()
    new["time"] = time
    return np.asarray(patsy.build_design_matrices([result.model.data.model_spec], new)[0])


def fit_region(df: pd.DataFrame, geo: str, formula: str | None = None) -> CurveFit:
    """Fit the curve model for one region's weekly rows (deaths + lags + time)."""
    d = df.dropna(subset=["deaths", *LAG_COLS]).copy()
    n_years = (d["time"].max() - d["time"].min())
    formula = formula or curve_formula(n_years)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.glm(formula, data=d, family=sm.families.Poisson()).fit(scale="X2")

    p01, p99 = np.percentile(d["tg_l0"], [1, 99])
    temps = np.linspace(p01, p99, GRID_POINTS)
    t_mid = float(d["time"].median())
    grid = pd.DataFrame({c: temps for c in LAG_COLS})
    x = _lag_rows(res, grid, t_mid)
    beta = res.params.to_numpy()
    eta = x @ beta
    i_min = int(np.argmin(eta))
    diff = x - x[i_min]
    cov = res.cov_params().to_numpy()
    log_rr = diff @ beta
    se = np.sqrt(np.einsum("ij,jk,ik->i", diff, cov, diff).clip(min=0))
    return CurveFit(geo, res, temps, log_rr, se, float(temps[i_min]), float(p01), float(p99))


def heat_threshold(temps: np.ndarray, log_rr_lo: np.ndarray, mmt: float) -> float:
    """Lowest grid temperature above the MMT from which the lower CI of RR stays above 1.

    Returns NaN if the lower bound is not above 1 at the hottest grid point.
    """
    above = temps > mmt
    sig = log_rr_lo > 0
    if not (above & sig).any() or not sig[-1]:
        return float("nan")
    # walk down from the hottest point while the effect stays significant
    i = len(temps) - 1
    while i > 0 and above[i - 1] and sig[i - 1]:
        i -= 1
    return float(temps[i])


def summarise(fit: CurveFit) -> dict:
    lo = fit.log_rr - Z95 * fit.se
    hi = fit.log_rr + Z95 * fit.se
    return {
        "geo": fit.geo,
        "mmt": fit.mmt,
        "heat_threshold": heat_threshold(fit.temps, lo, fit.mmt),
        "rr_p99": float(np.exp(fit.log_rr[-1])),
        "rr_p99_lo": float(np.exp(lo[-1])),
        "rr_p99_hi": float(np.exp(hi[-1])),
        "temp_p01": fit.p01,
        "temp_p99": fit.p99,
        "dispersion": float(fit.result.scale),
        "n_weeks": int(fit.result.nobs),
    }


def curve_table(fit: CurveFit) -> pd.DataFrame:
    return pd.DataFrame({
        "geo": fit.geo, "temp": fit.temps, "rr": np.exp(fit.log_rr),
        "rr_lo": np.exp(fit.log_rr - Z95 * fit.se), "rr_hi": np.exp(fit.log_rr + Z95 * fit.se),
    })


def attributable_deaths(fit: CurveFit, df: pd.DataFrame) -> pd.DataFrame:
    """Heat-attributable deaths per week: deaths x (1 - 1/RR), for weeks hotter than the MMT.

    RR combines the observed temperatures of the week and the two before it, each compared
    with the MMT. Only the heat side is counted (weeks with T_week above the MMT and RR > 1).
    """
    d = df.dropna(subset=["deaths", *LAG_COLS]).copy()
    t_mid = float(fit.result.model.data.frame["time"].median())
    x_obs = _lag_rows(fit.result, d[LAG_COLS], t_mid)
    x_ref = _lag_rows(fit.result, pd.DataFrame({c: [fit.mmt] for c in LAG_COLS}), t_mid)
    log_rr = (x_obs - x_ref) @ fit.result.params.to_numpy()
    heat = (d["tg_l0"].to_numpy() > fit.mmt) & (log_rr > 0)
    d["rr"] = np.exp(log_rr)
    d["heat_deaths"] = np.where(heat, d["deaths"] * (1 - np.exp(-log_rr)), 0.0)
    return d[["geo", "iso_week", "year", "deaths", "tg_l0", "rr", "heat_deaths"]]
