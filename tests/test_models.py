"""Tests for Sprint 2 model code on synthetic data with a known answer."""

import numpy as np
import pandas as pd
import pytest

from heatrisk.models.features import fourier_terms, temperature_lags
from heatrisk.models.predict import metrics
from heatrisk.models.quasi_poisson import attributable_deaths, fit_region, heat_threshold, summarise


def synthetic_region(true_mmt=18.0, years=9, seed=1):
    """Weekly deaths with a J-shaped temperature effect, minimum at `true_mmt`."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2015-01-05", periods=52 * years, freq="W-MON")
    doy = weeks.day_of_year.to_numpy()
    temp = 12 - 10 * np.cos(2 * np.pi * doy / 365.25) + rng.normal(0, 3, len(weeks))
    effect = np.where(temp > true_mmt, 0.04 * (temp - true_mmt), 0.012 * (true_mmt - temp))
    season = 0.08 * np.cos(2 * np.pi * doy / 365.25)
    deaths = rng.poisson(np.exp(np.log(200) + season + effect))
    df = pd.DataFrame({"geo": "X1", "iso_week": weeks.strftime("%G-W%V"), "year": weeks.year,
                       "deaths": deaths, "tg_l0": temp,
                       "time": (weeks - weeks[0]).days / 365.25})
    df["tg_l1"] = df["tg_l0"].shift(1)
    df["tg_l2"] = df["tg_l0"].shift(2)
    return df


def test_curve_recovers_known_minimum_and_heat_effect():
    df = synthetic_region()
    fit = fit_region(df, "X1")
    s = summarise(fit)
    assert abs(s["mmt"] - 18.0) < 3.0
    assert s["heat_threshold"] > s["mmt"]
    assert s["rr_p99_lo"] > 1.0                       # significant heat effect
    a = attributable_deaths(fit, df)
    assert (a["heat_deaths"] >= 0).all()
    assert a.loc[a["tg_l0"] <= s["mmt"], "heat_deaths"].eq(0).all()


def test_no_heat_effect_gives_no_threshold():
    rng = np.random.default_rng(3)
    df = synthetic_region()
    df["deaths"] = rng.poisson(200, len(df))          # deaths unrelated to temperature
    s = summarise(fit_region(df, "X1"))
    assert np.isnan(s["heat_threshold"])


def test_heat_threshold_rule():
    temps = np.arange(10, 31, dtype=float)
    lo = np.full_like(temps, -0.1)
    lo[temps >= 24] = 0.05                            # significant from 24 C upward
    assert heat_threshold(temps, lo, mmt=18) == 24
    lo[-1] = -0.01                                    # not significant at the hottest point
    assert np.isnan(heat_threshold(temps, lo, mmt=18))
    lo2 = np.full_like(temps, 0.05)                   # significant everywhere above MMT
    assert heat_threshold(temps, lo2, mmt=18) == 19


def test_temperature_lags_respect_gaps():
    t = pd.DataFrame({"geo": "A", "iso_week": ["2024-W01", "2024-W02", "2024-W04"],
                      "tg_mean": [1.0, 2.0, 4.0], "tx_max": [5.0, 6.0, 8.0]})
    lags = temperature_lags(t).set_index("iso_week")
    assert lags.loc["2024-W02", "tg_l1"] == 1.0
    assert np.isnan(lags.loc["2024-W04", "tg_l1"])    # W03 missing, not W02
    assert lags.loc["2024-W04", "tg_l2"] == 2.0


def test_fourier_terms_repeat_yearly():
    d = pd.Series(pd.to_datetime(["2023-03-01", "2024-02-29"]))
    f = fourier_terms(d)
    assert f.shape == (2, 6)
    assert f.iloc[0]["s1"] == pytest.approx(f.iloc[1]["s1"], abs=0.02)


def test_metrics():
    m = metrics(pd.Series([10, 20, np.nan]), pd.Series([12, 16, 5]))
    assert m == {"mae": 3.0, "rmse": pytest.approx(np.sqrt(10)), "bias": -1.0, "n": 2,
                 "wape": pytest.approx(20.0)}
