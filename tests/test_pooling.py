"""Tests for Sprint 4 pooling (meta-analysis, BLUP, forward attribution) with known answers."""

import numpy as np
import pandas as pd
from test_models import synthetic_region

from heatrisk.models import pooling as PL


def test_basis_is_zero_at_reference_and_capped():
    b = PL.pct_basis([50.0, 0.0, 1.0, 99.0, 120.0])
    assert np.allclose(b[0], 0)
    assert np.allclose(b[1], b[2]) and np.allclose(b[3], b[4])     # capped at 1 and 99


def test_random_effects_recovers_mean_and_shrinks():
    rng = np.random.default_rng(0)
    k, n = 4, 60
    mu = np.array([0.1, -0.05, 0.2, 0.3])
    psi = np.diag([0.01, 0.01, 0.02, 0.02])
    true = rng.multivariate_normal(mu, psi, n)
    vcov = np.stack([np.eye(k) * rng.uniform(0.005, 0.05) for _ in range(n)])
    theta = np.vstack([rng.multivariate_normal(t, v) for t, v in zip(true, vcov, strict=True)])
    m = PL.random_effects(theta, vcov)
    assert np.abs(m.mu - mu).max() < 0.06
    assert np.all(np.diag(m.psi) > 0)
    # BLUPs are closer to the truth than the raw estimates, on average
    assert ((m.blup - true) ** 2).sum() < ((theta - true) ** 2).sum()
    # every BLUP is more precise than its raw estimate
    assert all(np.trace(b) < np.trace(v) for b, v in zip(m.blup_vcov, vcov, strict=True))


def test_no_heterogeneity_pools_to_common_mean():
    rng = np.random.default_rng(1)
    mu = np.array([0.2, 0.1, -0.1, 0.05])
    vcov = np.stack([np.eye(4) * 0.01] * 40)
    theta = mu + rng.normal(0, 0.1, (40, 4))
    m = PL.random_effects(theta, vcov)
    assert m.i2 < 0.3
    assert np.abs(m.blup - m.mu).max() < np.abs(theta - m.mu).max() / 2


def test_reduce_region_and_forward_attribution():
    df = synthetic_region()
    df["week_start"] = pd.to_datetime(df["iso_week"] + "-1", format="%G-W%V-%u")
    red = PL.reduce_region(df, "X1")
    assert red.fit_r2 > 0.9
    c = PL.curve_from_theta(red.theta, red.vcov, red.quantiles)
    assert abs(c["mmt"] - 18.0) < 3.0
    assert c["rr_p99_lo"] > 1.0
    d = df.dropna(subset=["tg_l0"])
    pct = PL.week_percentile(d["tg_l0"].to_numpy(), red.quantiles)
    an = PL.attributable_forward(red.theta, c["mmt_pct"], pct, PL.forward_deaths(d))[:, 0]
    assert (an >= 0).all()
    assert an[pct <= c["mmt_pct"]].sum() == 0
    assert 0 < an.sum() < d["deaths"].sum()
