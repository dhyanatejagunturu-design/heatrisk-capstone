"""Sprint 4: pool regional heat-risk curves within each country (multivariate meta-analysis).

Single-region curves are noisy: small regions get extreme minimum-mortality temperatures
(MMT) and steep heat slopes by chance, which inflates heat-attributable deaths. This module
borrows strength across regions of the same country, following the two-stage design of
Gasparrini et al. (2015, Lancet):

1. Reduce. Each region's cumulative curve (lags 0-2, constant exposure) is evaluated on the
   region's own temperature percentiles 1..99, centred at the 50th percentile, and projected
   on a common natural-spline basis in percentile space (4 coefficients). The coefficient
   covariance follows from the GLM covariance.
2. Pool. Per country, a multivariate random-effects model theta_i ~ N(mu, Psi + V_i) is
   fitted by maximum likelihood (EM algorithm).
3. Shrink. Each region gets its best linear unbiased prediction (BLUP): the region curve
   pulled towards the country mean, the more so the noisier the region.

Heat-attributable deaths use the forward perspective (Gasparrini & Leone 2014): a week whose
temperature is above the MMT percentile contributes AF = 1 - 1/RR times the mean deaths of
that week and the two following weeks. Temperatures outside the 1st-99th percentile are
capped at the edge. Empirical 95% intervals come from Monte Carlo draws of the BLUPs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import patsy

from heatrisk.models.features import LAG_COLS
from heatrisk.models.quasi_poisson import Z95, _lag_rows, fit_region, heat_threshold

PCT_GRID = np.arange(1.0, 100.0)            # 1..99
PCT_REF = 50.0
BASIS_DF = 4
_BASIS = patsy.dmatrix(f"cr(p, df={BASIS_DF}, constraints='center') - 1",
                       {"p": PCT_GRID}).design_info


def pct_basis(p: np.ndarray) -> np.ndarray:
    """Natural-spline basis in percentile space, zero at the 50th percentile."""
    p = np.clip(np.asarray(p, dtype=float), PCT_GRID[0], PCT_GRID[-1])
    b = np.asarray(patsy.build_design_matrices([_BASIS], {"p": p})[0])
    ref = np.asarray(patsy.build_design_matrices([_BASIS], {"p": [PCT_REF]})[0])
    return b - ref


B_GRID = pct_basis(PCT_GRID)
_PROJ = np.linalg.pinv(B_GRID)              # least-squares projection, 4 x 99


@dataclass
class Reduced:
    geo: str
    theta: np.ndarray        # 4 coefficients
    vcov: np.ndarray         # 4 x 4
    quantiles: np.ndarray    # region temperature at percentiles 1..99
    fit_r2: float            # how well the basis reproduces the region curve


def reduce_region(df: pd.DataFrame, geo: str) -> Reduced:
    """Fit the Sprint 2 curve model for one region and reduce it to percentile coefficients."""
    fit = fit_region(df, geo)
    temps = df.dropna(subset=["deaths", *LAG_COLS])["tg_l0"].to_numpy()
    q = np.percentile(temps, PCT_GRID)
    t_mid = float(fit.result.model.data.frame["time"].median())
    x = _lag_rows(fit.result, pd.DataFrame({c: q for c in LAG_COLS}), t_mid)
    x_ref = _lag_rows(fit.result, pd.DataFrame({c: [np.percentile(temps, PCT_REF)]
                                                for c in LAG_COLS}), t_mid)
    d = x - x_ref
    curve = d @ fit.result.params.to_numpy()
    cov = d @ fit.result.cov_params().to_numpy() @ d.T
    theta = _PROJ @ curve
    vcov = _PROJ @ cov @ _PROJ.T
    resid = curve - B_GRID @ theta
    r2 = 1 - resid.var() / curve.var() if curve.var() > 0 else 1.0
    return Reduced(geo, theta, (vcov + vcov.T) / 2, q, float(r2))


# ---------------------------------------------------------------- meta-analysis
@dataclass
class MetaFit:
    mu: np.ndarray
    mu_vcov: np.ndarray
    psi: np.ndarray
    blup: np.ndarray         # n x k
    blup_vcov: np.ndarray    # n x k x k
    q_stat: float
    q_df: int
    i2: float
    n_iter: int


def random_effects(theta: np.ndarray, vcov: np.ndarray, max_iter: int = 5000,
                   tol: float = 1e-9) -> MetaFit:
    """Multivariate random-effects meta-analysis by maximum likelihood (EM), plus BLUPs.

    theta: n x k estimates, vcov: n x k x k within-region covariances.
    """
    n, k = theta.shape
    w_fixed = np.linalg.inv(vcov)
    mu_fe = np.linalg.solve(w_fixed.sum(0), np.einsum("nij,nj->i", w_fixed, theta))
    r = theta - mu_fe
    q_stat = float(np.einsum("ni,nij,nj->", r, w_fixed, r))
    q_df = (n - 1) * k
    i2 = max(0.0, (q_stat - q_df) / q_stat) if q_stat > 0 else 0.0

    psi = np.cov(theta.T) if n > 1 else np.eye(k) * 1e-6
    psi = np.atleast_2d(psi) * 0.5 + np.eye(k) * 1e-8
    mu = mu_fe
    n_iter = 0
    for _ in range(max_iter):
        n_iter += 1
        s_inv = np.linalg.inv(psi[None] + vcov)
        mu = np.linalg.solve(s_inv.sum(0), np.einsum("nij,nj->i", s_inv, theta))
        gain = psi[None] @ s_inv                         # B_i = Psi (Psi + V_i)^-1
        u = np.einsum("nij,nj->ni", gain, theta - mu)
        post = psi[None] - gain @ psi[None]
        psi_new = (np.einsum("ni,nj->ij", u, u) + post.sum(0)) / n
        psi_new = (psi_new + psi_new.T) / 2
        done = np.abs(psi_new - psi).max() < tol
        psi = psi_new
        if done:
            break

    s_inv = np.linalg.inv(psi[None] + vcov)
    mu_vcov = np.linalg.inv(s_inv.sum(0))
    mu = mu_vcov @ np.einsum("nij,nj->i", s_inv, theta)
    gain = psi[None] @ s_inv
    blup = mu + np.einsum("nij,nj->ni", gain, theta - mu)
    resid_gain = np.eye(k)[None] - gain
    blup_vcov = (psi[None] - gain @ psi[None]
                 + resid_gain @ mu_vcov[None] @ resid_gain.transpose(0, 2, 1))
    return MetaFit(mu, mu_vcov, psi, blup, blup_vcov, q_stat, q_df, i2, n_iter)


# ---------------------------------------------------------------- curves and summaries
def curve_from_theta(theta: np.ndarray, vcov: np.ndarray, quantiles: np.ndarray) -> dict:
    """RR curve vs the MMT on the percentile grid, threshold and RR at the 99th percentile."""
    eta = B_GRID @ theta
    i_min = int(np.argmin(eta))
    d = B_GRID - B_GRID[i_min]
    log_rr = d @ theta
    se = np.sqrt(np.einsum("ij,jk,ik->i", d, vcov, d).clip(min=0))
    lo, hi = log_rr - Z95 * se, log_rr + Z95 * se
    return {"pct": PCT_GRID, "temp": quantiles, "log_rr": log_rr, "se": se,
            "rr": np.exp(log_rr), "rr_lo": np.exp(lo), "rr_hi": np.exp(hi),
            "mmt_pct": float(PCT_GRID[i_min]), "mmt": float(quantiles[i_min]),
            "heat_threshold": heat_threshold(quantiles, lo, float(quantiles[i_min])),
            "rr_p99": float(np.exp(log_rr[-1])), "rr_p99_lo": float(np.exp(lo[-1])),
            "rr_p99_hi": float(np.exp(hi[-1]))}


def week_percentile(temp: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    return np.interp(temp, quantiles, PCT_GRID)          # capped at 1 and 99


def forward_deaths(rows: pd.DataFrame, max_lag: int = 2) -> np.ndarray:
    """Mean deaths of week t and the following max_lag weeks (matched by date)."""
    d = rows[["week_start", "deaths"]].set_index("week_start")["deaths"]
    future = [d.reindex(d.index + pd.Timedelta(weeks=lag)).to_numpy()
              for lag in range(max_lag + 1)]
    return np.nanmean(np.vstack(future), axis=0)


def attributable_forward(theta: np.ndarray, mmt_pct: float, pct: np.ndarray,
                         fwd_deaths: np.ndarray) -> np.ndarray:
    """Forward heat-attributable deaths per week for one coefficient vector (or n_sim x k)."""
    theta = np.atleast_2d(theta)
    lrr = (pct_basis(pct) - pct_basis([mmt_pct])) @ theta.T     # weeks x sims
    heat = (pct > mmt_pct)[:, None] & (lrr > 0)
    return np.where(heat, (1 - np.exp(-lrr)) * fwd_deaths[:, None], 0.0)
