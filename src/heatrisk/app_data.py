"""Export the slim tables the dashboard needs to app/data (committed, for Streamlit Cloud).

Run after the pipeline:  python -m heatrisk.app_data
Only aggregated, published-source data goes here (Eurostat weekly deaths by region,
E-OBS-derived regional temperature, model outputs). Total size is a few MB.
"""

from __future__ import annotations

import shutil

import pandas as pd

from heatrisk.config import PROJECT_ROOT, data_path

APP_DATA = PROJECT_ROOT / "app" / "data"


def _f32(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype({c: "float32" for c in df.select_dtypes("float64").columns})


def export() -> list[str]:
    src = data_path("processed")
    APP_DATA.mkdir(parents=True, exist_ok=True)
    read = lambda n: pd.read_parquet(src / f"{n}.parquet")  # noqa: E731
    tables = {
        "panel_weekly": read("panel_weekly")[["geo", "country", "iso_week", "week_start", "year",
                                              "deaths", "tg_mean"]],
        "region_risk": read("region_risk"),
        "region_risk_pooled": read("region_risk_pooled"),
        "risk_curves_pooled": read("risk_curves_pooled"),
        "country_curves": read("country_curves"),
        "heat_deaths_summary": read("heat_deaths_summary"),
        "validation_s4": read("validation_s4"),
        "predictions_test": read("predictions_test"),
        "city_hvi": read("city_hvi"),
    }
    hw = read("heat_attributable_pooled")
    hw["month"] = pd.to_datetime(hw["iso_week"] + "-1", format="%G-W%V-%u").dt.month
    tables["heat_attributable_pooled"] = hw.loc[hw["month"].isin([6, 7, 8]),
                                                ["geo", "iso_week", "year", "heat_deaths",
                                                 "heat_deaths_own"]]
    written = []
    for name, df in tables.items():
        out = APP_DATA / f"{name}.parquet"
        _f32(df).to_parquet(out, index=False, compression="zstd")
        written.append(f"{out.name}: {out.stat().st_size / 1e6:.2f} MB")
    shutil.copy(src / "regions_simplified.geojson", APP_DATA / "regions_simplified.geojson")
    shap = PROJECT_ROOT / "reports" / "figures" / "s3_shap.png"
    if shap.exists():
        shutil.copy(shap, APP_DATA / "s3_shap.png")
    return written


if __name__ == "__main__":
    for line in export():
        print(line)
