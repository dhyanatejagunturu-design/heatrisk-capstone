"""Model features built from the Sprint 1 panel: temperature lags, seasonality, time."""

from __future__ import annotations

import numpy as np
import pandas as pd

from heatrisk.config import data_path, load_settings

LAG_COLS = ["tg_l0", "tg_l1", "tg_l2"]
FOURIER_K = 3


def week_start(iso_week: pd.Series) -> pd.Series:
    return pd.to_datetime(iso_week + "-1", format="%G-W%V-%u")


def temperature_lags(temp_weekly: pd.DataFrame, max_lag: int = 2) -> pd.DataFrame:
    """Weekly mean temperature at lag 0..max_lag weeks, matched by date (gaps stay NaN)."""
    t = temp_weekly[["geo", "iso_week", "tg_mean", "tx_max"]].copy()
    t["week_start"] = week_start(t["iso_week"])
    base = t.rename(columns={"tg_mean": "tg_l0"})
    for lag in range(1, max_lag + 1):
        shifted = t[["geo", "week_start", "tg_mean"]].copy()
        shifted["week_start"] = shifted["week_start"] + pd.Timedelta(weeks=lag)
        base = base.merge(shifted.rename(columns={"tg_mean": f"tg_l{lag}"}),
                          on=["geo", "week_start"], how="left")
    return base.drop(columns="week_start")


def fourier_terms(dates: pd.Series, k: int = FOURIER_K) -> pd.DataFrame:
    """Sine/cosine pairs of the day of year: smooth seasonality that repeats every year."""
    angle = 2 * np.pi * dates.dt.day_of_year.to_numpy() / 365.25
    cols = {}
    for i in range(1, k + 1):
        cols[f"s{i}"] = np.sin(i * angle)
        cols[f"c{i}"] = np.cos(i * angle)
    return pd.DataFrame(cols, index=dates.index)


def model_frame(panel: pd.DataFrame | None = None,
                temp_weekly: pd.DataFrame | None = None) -> pd.DataFrame:
    """Panel rows from 2010 with temperature lags, Fourier terms, time and COVID labels."""
    if panel is None:
        panel = pd.read_parquet(data_path("processed") / "panel_weekly.parquet")
    if temp_weekly is None:
        temp_weekly = pd.read_parquet(data_path("processed") / "temperature_weekly.parquet")
    s = load_settings()["period"]

    df = panel.drop(columns=[c for c in ("tx_max",) if c in panel.columns])
    df = df.merge(temperature_lags(temp_weekly), on=["geo", "iso_week"], how="left")
    df = pd.concat([df, fourier_terms(df["week_start"])], axis=1)
    df["time"] = (df["week_start"] - pd.Timestamp(f"{s['train_start']}-01-01")).dt.days / 365.25
    df["covid_year"] = np.where(df["year"].isin(s["covid_years"]), df["year"].astype(str), "none")
    df["log_pop"] = np.log(df["pop_total"])
    return df.sort_values(["geo", "week_start"]).reset_index(drop=True)
