"""Sprint 2 figures: city risk curves and a map of regional heat thresholds."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from heatrisk.config import PROJECT_ROOT  # noqa: E402

FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def city_curves(curves: pd.DataFrame, risk: pd.DataFrame, cities: dict[str, str]) -> Path:
    fig, axes = plt.subplots(1, len(cities), figsize=(3.1 * len(cities), 3.2), sharey=True)
    for ax, (geo, name) in zip(axes, cities.items(), strict=True):
        c = curves[curves["geo"] == geo]
        r = risk[risk["geo"] == geo].iloc[0]
        ax.fill_between(c["temp"], c["rr_lo"], c["rr_hi"], color="#9db8d9", alpha=0.5, lw=0)
        ax.plot(c["temp"], c["rr"], color="#1f4e8c", lw=2)
        ax.axhline(1, color="#888", lw=0.8)
        ax.axvline(r["mmt"], color="#888", lw=0.8, ls=":")
        if pd.notna(r["heat_threshold"]):
            ax.axvline(r["heat_threshold"], color="#c0392b", lw=1, ls="--")
            ax.text(r["heat_threshold"], ax.get_ylim()[1] if ax.get_ylim()[1] < 3 else 2.2,
                    f" {r['heat_threshold']:.1f} °C", color="#c0392b", fontsize=8, va="top")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Weekly mean temperature (°C)", fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Relative risk of death (vs MMT)", fontsize=8)
    fig.suptitle("Cumulative heat-mortality curves (lags 0–2 weeks, 95% CI); red dashed = "
                 "heat threshold, dotted = MMT", fontsize=9)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "s2_city_risk_curves.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def threshold_map(risk: pd.DataFrame) -> Path:
    from heatrisk.exposure.weights import study_regions

    regions = study_regions().merge(risk[["geo", "heat_threshold"]], on="geo", how="left")
    regions = regions.cx[2.4e6:6.6e6, 1.4e6:3.6e6]  # mainland Europe view (drops Canaries)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    regions[regions["heat_threshold"].isna()].plot(ax=ax, color="#dddddd", edgecolor="white",
                                                   lw=0.2)
    regions.dropna(subset=["heat_threshold"]).plot(
        ax=ax, column="heat_threshold", cmap="YlOrRd", edgecolor="white", lw=0.2, legend=True,
        legend_kwds={"label": "Heat threshold, weekly mean temperature (°C)", "shrink": 0.6})
    ax.set_axis_off()
    ax.set_title("Heat threshold by region, 2015–2025\n(grey: no statistically significant "
                 "heat effect)", fontsize=10)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "s2_threshold_map.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out
