"""Sprint 2 figures: threshold map, city risk curves, forecast error, heat-attributable deaths.

Each figure is saved as a 300 dpi PNG and a vector PDF in reports/figures/.
Run on its own to regenerate all four from data/processed:
    python -m heatrisk.models.figures
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from heatrisk.config import PROJECT_ROOT, data_path  # noqa: E402

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
DPI = 300
ACCENT, ACCENT_LIGHT, GREY, GREY_LIGHT = "#1f5fbf", "#a9c4ea", "#9a9a92", "#d6d6cf"
COUNTRY_COLOURS = {"DE": "#2f6fd0", "EL": "#e8794a", "ES": "#3aaf84", "FR": "#2b4d7e",
                   "IT": "#d9628f"}
COUNTRY_NAMES = {"DE": "Germany", "EL": "Greece", "ES": "Spain", "FR": "France", "IT": "Italy"}
MODEL_NAMES = {"lgbm": "LightGBM", "glm_temp": "Quasi-Poisson + temperature",
               "seasonal": "Seasonal baseline", "naive": "Naive (5-year mean)"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{name}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def city_curves(curves: pd.DataFrame, risk: pd.DataFrame, cities: dict[str, str]) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharey=True)
    axes = axes.ravel()
    for ax, (geo, name) in zip(axes, cities.items(), strict=False):
        c = curves[curves["geo"] == geo]
        r = risk[risk["geo"] == geo].iloc[0]
        ax.fill_between(c["temp"], c["rr_lo"], c["rr_hi"], color=ACCENT_LIGHT, alpha=0.6, lw=0)
        ax.plot(c["temp"], c["rr"], color=ACCENT, lw=2.2)
        ax.axhline(1, color=GREY, lw=0.8)
        ax.axvline(r["mmt"], color=GREY, lw=1, ls=":")
        if pd.notna(r["heat_threshold"]):
            ax.axvline(r["heat_threshold"], color="#c0392b", lw=1.2, ls="--")
            ax.text(r["heat_threshold"] + 0.4, 2.05, f"threshold\n{r['heat_threshold']:.1f} °C",
                    color="#c0392b", fontsize=9, va="top")
            sub = f"RR at 99th pct: {r['rr_p99']:.2f} ({r['rr_p99_lo']:.2f}–{r['rr_p99_hi']:.2f})"
        else:
            sub = "no significant heat effect"
        ax.set_title(f"{name}\n", fontsize=11)
        ax.text(0.5, 1.02, sub, transform=ax.transAxes, ha="center", fontsize=8.5, color="#555")
        ax.set_xlabel("Weekly mean temperature (°C)")
        ax.grid(axis="y", color="#eee")
        ax.set_ylim(0.85, 2.1)
    axes[0].set_ylabel("Relative risk of death (vs MMT)")
    axes[3].set_ylabel("Relative risk of death (vs MMT)")
    legend = axes[5]
    legend.axis("off")
    legend.plot([], [], color=ACCENT, lw=2.2, label="Relative risk")
    legend.fill_between([], [], [], color=ACCENT_LIGHT, alpha=0.6, label="95% confidence band")
    legend.plot([], [], color=GREY, ls=":", label="Minimum-mortality temperature")
    legend.plot([], [], color="#c0392b", ls="--", label="Heat threshold")
    legend.legend(loc="center", frameon=False, fontsize=10)
    fig.suptitle("Temperature–mortality curves for the five city regions, 2015–2025\n"
                 "cumulative effect of the current and two previous weeks", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, "s2_city_risk_curves")


def threshold_map(risk: pd.DataFrame) -> Path:
    from heatrisk.exposure.weights import study_regions

    regions = study_regions().merge(risk[["geo", "heat_threshold"]], on="geo", how="left")
    regions = regions.cx[2.6e6:6.5e6, 1.45e6:3.6e6]  # mainland Europe view (drops Canaries)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    regions[regions["heat_threshold"].isna()].plot(ax=ax, color="#dddddd", edgecolor="white",
                                                   lw=0.25)
    regions.dropna(subset=["heat_threshold"]).plot(
        ax=ax, column="heat_threshold", cmap="YlOrRd", edgecolor="white", lw=0.25, legend=True,
        legend_kwds={"label": "Heat threshold, weekly mean temperature (°C)", "shrink": 0.7,
                     "pad": 0.01})
    ax.set_axis_off()
    ax.set_title("Heat thresholds rise from about 18 °C in Germany to 26–28 °C in the south\n"
                 "grey: no statistically significant heat effect · Canary Islands not shown",
                 fontsize=11)
    fig.tight_layout()
    return _save(fig, "s2_threshold_map")


def forecast_error(preds: pd.DataFrame) -> Path:
    common = preds.dropna(subset=list(MODEL_NAMES))
    sets = {"summer_2025": "Summer 2025", "june_2026": "June 2026"}
    wape = {(m, s): (g[m] - g["deaths"]).abs().sum() / g["deaths"].sum() * 100
            for s, g in common.groupby("test_set") for m in MODEL_NAMES}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(MODEL_NAMES))[::-1]
    h = 0.36
    for i, (s, label) in enumerate(sets.items()):
        vals = [wape[(m, s)] for m in MODEL_NAMES]
        colours = [(ACCENT if i == 0 else ACCENT_LIGHT) if m == "lgbm"
                   else (GREY if i == 0 else GREY_LIGHT) for m in MODEL_NAMES]
        bars = ax.barh(y + (h / 2 if i == 0 else -h / 2), vals, height=h, color=colours,
                       label=label)
        for b, v in zip(bars, vals, strict=True):
            ax.text(v + 0.12, b.get_y() + h / 2, f"{v:.1f}%", va="center", fontsize=9.5)
    ax.set_yticks(y, list(MODEL_NAMES.values()))
    ax.set_xlabel("Weighted absolute percentage error of weekly deaths per region (%)")
    ax.set_xlim(0, 13.5)
    ax.grid(axis="x", color="#eee")
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1,
                                                                      color=GREY_LIGHT)]
    ax.legend(handles, list(sets.values()), loc="upper right", frameon=False)
    ax.set_title("LightGBM has the lowest forecast error on both test sets\n"
                 "trained on 2015–2024 · same region-weeks for all models · lower is better",
                 fontsize=11, loc="left")
    fig.tight_layout()
    return _save(fig, "s2_forecast_error")


def heat_deaths(attrib: pd.DataFrame, pop: pd.DataFrame) -> Path:
    a = attrib.merge(pop[["geo", "country"]], on="geo")
    a["month"] = pd.to_datetime(a["iso_week"] + "-1", format="%G-W%V-%u").dt.month
    t = (a[a["month"].isin([6, 7, 8])]
         .pivot_table(index="year", columns="country", values="heat_deaths", aggfunc="sum")
         .reindex(columns=list(COUNTRY_NAMES)))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    bottom = np.zeros(len(t))
    for c in COUNTRY_NAMES:
        alpha = [0.45 if yr == t.index.max() else 0.9 for yr in t.index]
        for x, (v, b, al) in enumerate(zip(t[c], bottom, alpha, strict=True)):
            ax.bar(x, v, bottom=b, color=COUNTRY_COLOURS[c], alpha=al, width=0.68,
                   label=COUNTRY_NAMES[c] if x == 0 else None)
        bottom += t[c].to_numpy()
    for x, total in enumerate(bottom):
        ax.text(x, total + 600, f"{total / 1000:.1f}k", ha="center", fontsize=9)
    labels = [str(y) if y != t.index.max() else f"{y}\n(June only)" for y in t.index]
    ax.set_xticks(range(len(t)), labels)
    ax.set_ylabel("Heat-attributable deaths, June–August")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    ax.grid(axis="y", color="#eee")
    ax.set_axisbelow(True)
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], loc="upper left", bbox_to_anchor=(1.0, 1.0),
              frameon=False)
    peak = t.sum(axis=1).idxmax()
    ax.set_title(f"Estimated summer heat deaths peaked in {peak} at about "
                 f"{t.sum(axis=1).max() / 1000:.0f},000 across the five countries\n"
                 "from each region's risk curve, by country", fontsize=11, loc="left")
    fig.tight_layout()
    return _save(fig, "s2_heat_deaths")


def export_all() -> list[Path]:
    from heatrisk.models.run_sprint2 import CITY_REGIONS

    p = data_path("processed")
    risk, curves = pd.read_parquet(p / "region_risk.parquet"), pd.read_parquet(
        p / "risk_curves.parquet")
    return [threshold_map(risk), city_curves(curves, risk, CITY_REGIONS),
            forecast_error(pd.read_parquet(p / "predictions_test.parquet")),
            heat_deaths(pd.read_parquet(p / "heat_attributable_weekly.parquet"),
                        pd.read_parquet(p / "region_population.parquet"))]


if __name__ == "__main__":
    for f in export_all():
        print(f)


def city_vulnerability_maps() -> Path:
    """Per city: surface temperature, share 65+, HVI fifth and hot-spot clusters (1 km cells)."""
    from matplotlib.colors import ListedColormap

    from heatrisk.config import load_settings

    cities = load_settings()["cities"]
    hvi = pd.read_parquet(data_path("processed") / "city_hvi.parquet")
    fig, axes = plt.subplots(len(cities), 4, figsize=(13, 3.4 * len(cities)))
    cl_colours = {"HH": "#b2182b", "LL": "#2166ac", "HL": "#f4a582", "LH": "#92c5de",
                  "ns": "#eeeeee"}
    cl_codes = {k: i for i, k in enumerate(cl_colours)}
    for r, (key, c) in enumerate(cities.items()):
        cells = pd.read_parquet(data_path("processed") / f"city_cells_{key}.parquet")
        n = int(cells["row"].max()) + 1
        d = cells.merge(hvi[hvi["city"] == key][["GRD_ID", "share_65plus", "hvi_class",
                                                  "cluster"]], on="GRD_ID", how="left")

        def grid(col, data=d, size=n):
            a = np.full((size, size), np.nan)
            a[data["row"], data["col"]] = data[col]
            return a

        panels = [
            (grid("lst_c"), "inferno", "Summer surface temperature (°C)"),
            (grid("share_65plus") * 100, "Purples", "Residents aged 65+ (%)"),
            (grid("hvi_class"), ListedColormap(["#ffffcc", "#fed976", "#fd8d3c", "#e31a1c",
                                                "#800026"]), "Vulnerability fifth (5 = most)"),
        ]
        for i, (ax, (arr, cmap, title)) in enumerate(zip(axes[r][:3], panels, strict=True)):
            im = ax.imshow(arr, cmap=cmap, vmin=0.5 if i == 2 else None,
                           vmax=5.5 if i == 2 else None)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            if i == 2:
                cb.set_ticks([1, 2, 3, 4, 5])
            cb.ax.tick_params(labelsize=8)
            ax.set_title(title if r == 0 else "", fontsize=10)
        cl = d["cluster"].map(cl_codes).where(d["cluster"].notna())
        arr = np.full((n, n), np.nan)
        arr[d["row"], d["col"]] = cl
        axes[r][3].imshow(arr, cmap=ListedColormap(list(cl_colours.values())), vmin=0,
                          vmax=len(cl_colours) - 1)
        if r == 0:
            axes[r][3].set_title("Hot spots (Local Moran's I, p<0.05)", fontsize=10)
        axes[r][0].set_ylabel(c["name"], fontsize=13, fontweight="bold")
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in cl_colours.values()]
    fig.legend(handles, ["High-high (hot spot)", "Low-low (cool spot)", "High among low",
                         "Low among high", "Not significant"], loc="lower center", ncol=5,
               frameon=False, fontsize=10)
    fig.suptitle("Heat vulnerability on the 1 km grid, 30 × 30 km around each city centre\n"
                 "white: no data or fewer than 50 residents", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    return _save(fig, "s3_city_vulnerability")


# ---------------------------------------------------------------- Sprint 4
def pooled_country_curves(country_curves: pd.DataFrame) -> Path:
    """Country mean curves on the percentile scale (relative risk vs each country's MMT)."""
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ends = {}
    for c, g in country_curves.groupby("country"):
        ax.fill_between(g["pct"], g["rr_lo"], g["rr_hi"], color=COUNTRY_COLOURS[c], alpha=0.12,
                        lw=0)
        ax.plot(g["pct"], g["rr"], color=COUNTRY_COLOURS[c], lw=2.2)
        ends[c] = float(g["rr"].iloc[-1])
    placed: list[float] = []
    for c, v in sorted(ends.items(), key=lambda kv: kv[1]):     # nudge labels apart
        y = max(v, placed[-1] + 0.018) if placed else v
        placed.append(y)
        ax.text(100.5, y, f"{COUNTRY_NAMES[c]}  {v:.2f}", va="center",
                color=COUNTRY_COLOURS[c], fontsize=9.5, fontweight="bold")
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_xlim(1, 99)
    ax.set_xlabel("Weekly mean temperature, percentile of each region's own range")
    ax.set_ylabel("Relative risk of death (vs MMT)")
    ax.grid(axis="y", color="#eee")
    ax.set_title("Pooled country curves: heat risk is steepest in Greece, flattest in France\n"
                 "multivariate meta-analysis of regional curves · lags 0–2 · 95% CI",
                 fontsize=11, loc="left")
    fig.tight_layout()
    return _save(fig, "s4_pooled_country_curves")


def city_pooled_curves(curves: pd.DataFrame, risk: pd.DataFrame,
                       cities: dict[str, str]) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharey=True)
    axes = axes.ravel()
    for ax, (geo, name) in zip(axes, cities.items(), strict=False):
        c = curves[curves["geo"] == geo]
        r = risk[risk["geo"] == geo].iloc[0]
        ax.plot(c["temp"], c["rr_own"], color=GREY, lw=1.5, ls="--")
        ax.fill_between(c["temp"], c["rr_lo"], c["rr_hi"], color=ACCENT_LIGHT, alpha=0.6, lw=0)
        ax.plot(c["temp"], c["rr"], color=ACCENT, lw=2.2)
        ax.axhline(1, color=GREY, lw=0.8)
        if pd.notna(r["heat_threshold"]):
            ax.axvline(r["heat_threshold"], color="#c0392b", lw=1.2, ls="--")
            ax.text(r["heat_threshold"] - 0.4, 2.05, f"threshold\n{r['heat_threshold']:.1f} °C",
                    color="#c0392b", fontsize=9, va="top", ha="right")
        ax.set_title(f"{name}\n", fontsize=11)
        ax.text(0.5, 1.02, f"RR at 99th pct: {r['rr_p99']:.2f} "
                f"({r['rr_p99_lo']:.2f}–{r['rr_p99_hi']:.2f})", transform=ax.transAxes,
                ha="center", fontsize=8.5, color="#555")
        ax.set_xlabel("Weekly mean temperature (°C)")
        ax.grid(axis="y", color="#eee")
        ax.set_ylim(0.85, 2.1)
    axes[0].set_ylabel("Relative risk of death (vs MMT)")
    axes[3].set_ylabel("Relative risk of death (vs MMT)")
    legend = axes[5]
    legend.axis("off")
    legend.plot([], [], color=ACCENT, lw=2.2, label="Pooled (shrunk to country)")
    legend.fill_between([], [], [], color=ACCENT_LIGHT, alpha=0.6, label="95% confidence band")
    legend.plot([], [], color=GREY, ls="--", label="Region on its own (Sprint 2)")
    legend.plot([], [], color="#c0392b", ls="--", label="Pooled heat threshold")
    legend.legend(loc="center", frameon=False, fontsize=10)
    fig.suptitle("City regions before and after pooling within country, 2015–2025",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "s4_city_pooled_curves")


def validation_bars(val: pd.DataFrame) -> Path:
    """Model vs peer-reviewed study estimates (left) and national agencies (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [3, 1.1]})
    series = [("official", "Reference estimate", "#333333"),
              ("s3_region", "Sprint 3 (regional curves)", GREY_LIGHT),
              ("pooled", "Sprint 4 pooled", ACCENT)]
    for ax, kind, title in ((axes[0], "study", "Peer-reviewed studies (Nature Medicine)"),
                            (axes[1], "agency", "National agencies")):
        v = val[val["kind"] == kind].sort_values(["year", "country"]).reset_index(drop=True)
        x = np.arange(len(v))
        w = 0.27
        for i, (col, name, colour) in enumerate(series):
            pos = x + (i - 1) * w
            ax.bar(pos, v[col], width=w, color=colour, label=name)
            if col == "pooled":
                ax.errorbar(pos, v[col], yerr=[v[col] - v["pooled_lo"], v["pooled_hi"] - v[col]],
                            fmt="none", ecolor="#333", lw=0.9, capsize=2)
            if col == "official" and "lo" in v and v["lo"].notna().any():
                ok = v["lo"].notna()
                ax.errorbar(pos[ok], v.loc[ok, col], yerr=[v.loc[ok, col] - v.loc[ok, "lo"],
                                                           v.loc[ok, "hi"] - v.loc[ok, col]],
                            fmt="none", ecolor="#888", lw=0.9, capsize=2)
        ax.set_xticks(x, [f"{c}\n{y}" for c, y in zip(v["country"], v["year"], strict=True)],
                      fontsize=9)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda q, _:
                                                                     f"{q/1000:.0f}k"))
        ax.grid(axis="y", color="#eee")
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=11, loc="left")
    axes[0].set_ylabel("Heat-attributable deaths in the reference period")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("Pooled estimates track peer-reviewed studies; agencies count fewer deaths",
                 fontsize=12, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, "s4_validation")


def summer_heat_deaths(summ: pd.DataFrame) -> Path:
    s = summ[(summ["variant"] == "all") & summ["period"].str.startswith("JJA")].copy()
    s["year"] = s["period"].str[4:].astype(int)
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6), sharex=True)
    for ax, c in zip(axes, COUNTRY_NAMES, strict=True):
        g = s[s["country"] == c].sort_values("year")
        full = g[g["year"] < g["year"].max()]
        ax.fill_between(full["year"], full["lo"], full["hi"], color=COUNTRY_COLOURS[c],
                        alpha=0.18, lw=0)
        ax.plot(full["year"], full["estimate"], color=COUNTRY_COLOURS[c], lw=2, marker="o",
                ms=3.5)
        ax.set_title(COUNTRY_NAMES[c], fontsize=11)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#eee")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].set_ylabel("Heat deaths, June–August")
    fig.suptitle("Heat-attributable deaths each summer, pooled curves, 95% interval "
                 "(2015–2025)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "s4_summer_heat_deaths")
