"""Heat Risk EU dashboard.

Run:  streamlit run app/streamlit_app.py
Reads small precomputed tables from data/processed when the pipeline has been run locally,
otherwise from the committed bundle in app/data (python -m heatrisk.app_data).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))      # works without `pip install -e .` (Streamlit Cloud)
from heatrisk.config import PROJECT_ROOT, data_path, load_settings  # noqa: E402

st.set_page_config(page_title="Heat Risk EU", page_icon="🌡️", layout="wide")
SETTINGS = load_settings()
COUNTRY_NAMES = SETTINGS["countries"]
LOCAL = data_path("processed")
PROCESSED = LOCAL if (LOCAL / "region_risk_pooled.parquet").exists() else ROOT / "app" / "data"
MODELS = {"naive": "Naive (5-yr mean)", "seasonal": "Seasonal baseline",
          "glm_temp": "Quasi-Poisson + temperature", "lgbm": "LightGBM"}


# ------------------------------------------------------------------ data
@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")


@st.cache_data
def region_shapes() -> dict:
    """Simplified region outlines in lon/lat for the map (cached to a GeoJSON file)."""
    path = PROCESSED / "regions_simplified.geojson"
    if not path.exists():
        from heatrisk.exposure.weights import study_regions

        g = study_regions()
        g["geometry"] = g.geometry.simplify(1500)
        g.to_crs("EPSG:4326")[["geo", "name", "geometry"]].to_file(path, driver="GeoJSON")
    return json.loads(path.read_text())


try:
    panel, risk_s2, preds = load("panel_weekly"), load("region_risk"), load("predictions_test")
    pooled, curves = load("region_risk_pooled"), load("risk_curves_pooled")
    attrib, summ = load("heat_attributable_pooled"), load("heat_deaths_summary")
    val, country_curves = load("validation_s4"), load("country_curves")
except FileNotFoundError as e:
    st.error(f"Missing pipeline output: {e.filename}. Run the commands in the README first.")
    st.stop()

risk = pooled.merge(risk_s2[["geo", "heat_threshold_nocovid", "rr_p99_lo", "rr_p99_hi"]]
                    .rename(columns={"rr_p99_lo": "rr_p99_lo_own", "rr_p99_hi": "rr_p99_hi_own"}),
                    on="geo", how="left")
risk["country_name"] = risk["country"].map(COUNTRY_NAMES)
label = dict(zip(risk["geo"], risk["name"] + " (" + risk["geo"] + ")", strict=True))

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🌡️ Heat Risk EU")
country = st.sidebar.selectbox("Country", ["All", *COUNTRY_NAMES],
                               format_func=lambda c: "All five countries" if c == "All"
                               else COUNTRY_NAMES[c])
in_scope = risk if country == "All" else risk[risk["country"] == country]
default_geo = {"All": "ES300", "DE": "DE3", "FR": "FR101", "IT": "ITI43", "ES": "ES300",
               "EL": "EL303"}[country]
geos = in_scope.sort_values("name")["geo"].tolist()
geo = st.sidebar.selectbox("Region", geos, index=geos.index(default_geo),
                           format_func=lambda g: label[g])
use_pooled = st.sidebar.radio(
    "Risk curves", ["Pooled within country (final)", "Region on its own (Sprint 2)"],
    help="Pooled curves borrow strength from other regions of the same country "
         "(multivariate meta-analysis). They are less noisy and are the final estimates.",
) .startswith("Pooled")
sfx = "" if use_pooled else "_own"
st.sidebar.markdown("---")
st.sidebar.caption("Results describe places, not individuals. 2026 data is provisional; "
                   "temperature ends 30 June 2026. Germany is modelled by federal state.")

st.title("Heat Risk EU")
st.caption("Heat-related mortality in Germany, France, Italy, Spain and Greece · "
           "final version (Sprint 4): pooled regional risk curves, city vulnerability, "
           "validation")

tabs = st.tabs(["Overview", "Heat thresholds", "Risk curve", "Model comparison",
                "Heat-attributable deaths", "City vulnerability", "Validation & SHAP",
                "About & limitations"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    p = panel if country == "All" else panel[panel["country"] == country]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Regions", f"{p['geo'].nunique()}")
    c2.metric("Region-weeks", f"{len(p):,}")
    c3.metric("Years", f"{p['year'].min()}–{p['year'].max()}",
              help=f"{p['iso_week'].min()} to {p['iso_week'].max()}")
    c4.metric("Heat threshold found",
              f"{in_scope['heat_threshold' + sfx].notna().sum()}/{len(in_scope)}",
              help="Regions with a statistically significant heat threshold")

    st.subheader(f"Weekly deaths and temperature · {label[geo]}")
    r = panel[panel["geo"] == geo].sort_values("week_start")
    years = st.slider("Years", 2010, 2026, (2019, 2026))
    r = r[r["year"].between(*years)]
    fig = go.Figure()
    fig.add_bar(x=r["week_start"], y=r["deaths"], name="Deaths per week",
                marker_color="#9aa5b1")
    fig.add_scatter(x=r["week_start"], y=r["tg_mean"], name="Weekly mean temperature (°C)",
                    yaxis="y2", line={"color": "#d9480f", "width": 1.5})
    fig.update_layout(height=380, margin={"t": 10, "b": 10},
                      yaxis={"title": "Deaths per week"},
                      yaxis2={"title": "°C", "overlaying": "y", "side": "right"},
                      legend={"orientation": "h", "y": 1.1})
    st.plotly_chart(fig, use_container_width=True)

    cov = (p.groupby("country").agg(regions=("geo", "nunique"), first=("iso_week", "min"),
                                    last=("iso_week", "max"))
           .assign(country=lambda d: d.index.map(COUNTRY_NAMES)).reset_index(drop=True))
    st.caption("Data coverage by country")
    st.dataframe(cov[["country", "regions", "first", "last"]], hide_index=True)

# ------------------------------------------------------------------ thresholds map
with tabs[1]:
    st.subheader("Weekly mean temperature at which heat deaths start to rise")
    shapes = region_shapes()
    m = in_scope.assign(threshold=in_scope["heat_threshold" + sfx].round(1),
                        mmt=in_scope["mmt" + sfx], rr_p99=in_scope["rr_p99" + sfx],
                        status=np.where(in_scope["heat_threshold" + sfx].notna(),
                                        "significant", "no significant heat effect"))
    centre = {"All": (44.5, 10.0, 3.3), "DE": (51.2, 10.4, 4.6), "FR": (46.5, 2.5, 4.6),
              "IT": (42.0, 12.5, 4.6), "ES": (39.8, -3.5, 4.6), "EL": (38.6, 23.5, 5.2)}[country]
    fig = px.choropleth_map(
        m, geojson=shapes, locations="geo", featureidkey="properties.geo", color="threshold",
        color_continuous_scale="YlOrRd", range_color=(17, 29), hover_name="name",
        hover_data={"geo": True, "mmt": ":.1f", "threshold": True, "rr_p99": ":.2f",
                    "status": True},
        labels={"threshold": "Threshold (°C)", "mmt": "MMT (°C)", "rr_p99": "RR at 99th pct"},
        map_style="carto-positron", center={"lat": centre[0], "lon": centre[1]},
        zoom=centre[2], opacity=0.85, height=620)
    grey = m[m["threshold"].isna()]
    fig.add_trace(go.Choroplethmap(geojson=shapes, locations=grey["geo"],
                                   featureidkey="properties.geo", z=np.zeros(len(grey)),
                                   colorscale=[[0, "#cfcfcf"], [1, "#cfcfcf"]],
                                   showscale=False, marker_opacity=0.7, hovertext=grey["name"],
                                   hoverinfo="text", name="no significant effect"))
    fig.update_layout(margin={"t": 0, "b": 0, "l": 0, "r": 0})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Grey: no statistically significant heat effect. Hover a region for its "
               "minimum-mortality temperature (MMT) and relative risk at its 99th percentile.")

    summary = (m.groupby("country_name")
               .agg(regions=("geo", "size"),
                    significant=("threshold", lambda s: int(s.notna().sum())),
                    median_mmt=("mmt", "median"), median_threshold=("threshold", "median"),
                    median_rr_p99=("rr_p99", "median"))
               .round(2).reset_index().rename(columns={"country_name": "country"}))
    st.dataframe(summary, hide_index=True)

# ------------------------------------------------------------------ risk curve
with tabs[2]:
    r = risk[risk["geo"] == geo].iloc[0]
    c = curves[curves["geo"] == geo]
    st.subheader(f"Temperature–mortality curve · {label[geo]}")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Minimum-mortality temperature", f"{r['mmt' + sfx]:.1f} °C",
              help=f"{r['mmt_pct' + sfx]:.0f}th percentile of this region's weekly temperatures")
    thr = r["heat_threshold" + sfx]
    k2.metric("Heat threshold", "none significant" if pd.isna(thr) else f"{thr:.1f} °C")
    lo, hi = ((r["rr_p99_lo"], r["rr_p99_hi"]) if use_pooled
              else (r["rr_p99_lo_own"], r["rr_p99_hi_own"]))
    k3.metric("Extra risk at 99th percentile", f"{(r['rr_p99' + sfx] - 1) * 100:+.0f}%",
              help=f"95% CI {lo:.2f}–{hi:.2f}")
    k4.metric("Pulled towards country mean", f"{r['shrinkage'] * 100:.0f}%",
              help="Share of this region's own uncertainty removed by pooling (1 − trace of "
                   "pooled variance / trace of own variance)")
    fig = go.Figure()
    fig.add_scatter(x=pd.concat([c["temp"], c["temp"][::-1]]),
                    y=pd.concat([c["rr_hi"], c["rr_lo"][::-1]]), fill="toself",
                    fillcolor="rgba(31,78,140,0.18)", line={"width": 0},
                    name="95% CI (pooled)", hoverinfo="skip")
    fig.add_scatter(x=c["temp"], y=c["rr"], line={"color": "#1f4e8c", "width": 3},
                    name="Pooled within country",
                    hovertemplate="%{x:.1f} °C: RR %{y:.3f}<extra></extra>")
    fig.add_scatter(x=c["temp"], y=c["rr_own"], line={"color": "#888", "width": 1.6,
                                                       "dash": "dash"},
                    name="Region on its own",
                    hovertemplate="%{x:.1f} °C: RR %{y:.3f}<extra></extra>")
    fig.add_hline(y=1, line_color="#888", line_width=1)
    fig.add_vline(x=r["mmt" + sfx], line_dash="dot", line_color="#888",
                  annotation_text="MMT", annotation_position="bottom right")
    if pd.notna(thr):
        fig.add_vline(x=thr, line_dash="dash", line_color="#c0392b",
                      annotation_text="heat threshold", annotation_position="top left")
    fig.update_layout(height=430, margin={"t": 10}, legend={"orientation": "h", "y": 1.08},
                      xaxis_title="Weekly mean temperature, population-weighted (°C)",
                      yaxis_title="Relative risk of death vs MMT (lags 0–2 weeks)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Quasi-Poisson model per region, 2015–2025 (natural splines of temperature at "
               "lags 0–2 weeks, flexible time trend), then pooled within country by "
               "multivariate random-effects meta-analysis. MMT and threshold follow the curve "
               "chosen in the sidebar.")

    st.subheader("Country curves on a common scale")
    cc = country_curves.assign(country_name=lambda d: d["country"].map(COUNTRY_NAMES))
    fig = px.line(cc, x="pct", y="rr", color="country_name", height=360,
                  labels={"pct": "Percentile of each region's own weekly temperatures",
                          "rr": "Relative risk vs MMT", "country_name": "Country"})
    fig.add_hline(y=1, line_color="#888", line_width=1)
    fig.update_layout(margin={"t": 10})
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ model comparison
with tabs[3]:
    st.subheader("Forecast accuracy on held-out weeks (trained on 2015–2024)")
    common = preds.dropna(subset=list(MODELS))
    if country != "All":
        common = common[common["country"] == country]
    rows = []
    for ts, g in common.groupby("test_set"):
        for m_, name in MODELS.items():
            err = g[m_] - g["deaths"]
            rows.append({"Test set": ts.replace("_", " "), "Model": name,
                         "WAPE (%)": err.abs().sum() / g["deaths"].sum() * 100,
                         "MAE (deaths/week)": err.abs().mean(), "Bias": err.mean()})
    res = pd.DataFrame(rows)
    fig = px.bar(res, x="Model", y="WAPE (%)", color="Test set", barmode="group",
                 text_auto=".1f", color_discrete_sequence=["#1f4e8c", "#9db8d9"], height=380)
    fig.update_layout(margin={"t": 10}, yaxis_title="Weighted absolute % error (lower is better)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(res.round(2), hide_index=True)

    st.subheader(f"Actual vs predicted · {label[geo]}")
    g = preds[preds["geo"] == geo].sort_values("iso_week")
    long = g.melt(id_vars=["iso_week", "test_set"], value_vars=["deaths", *MODELS],
                  var_name="series", value_name="value")
    long["series"] = long["series"].map({"deaths": "Actual deaths", **MODELS})
    fig = px.line(long, x="iso_week", y="value", color="series", markers=True, height=380,
                  color_discrete_map={"Actual deaths": "#111"})
    fig.update_layout(margin={"t": 10}, xaxis_title="ISO week", yaxis_title="Deaths per week")
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ attributable deaths
with tabs[4]:
    st.subheader("Heat-attributable deaths, June–August")
    sm = summ[(summ["variant"] == "all") & summ["period"].str.startswith("JJA")].copy()
    sm["year"] = sm["period"].str[4:].astype(int)
    sm = sm[sm["year"] < 2026]
    if country != "All":
        sm = sm[sm["country"] == country]
    sm["country_name"] = sm["country"].map(COUNTRY_NAMES)
    col = "estimate" if use_pooled else "own_curves"
    fig = px.bar(sm, x="year", y=col, color="country_name", height=420,
                 error_y=(sm["hi"] - sm["estimate"]) if use_pooled and country != "All" else None,
                 error_y_minus=(sm["estimate"] - sm["lo"]) if use_pooled and country != "All"
                 else None,
                 labels={col: "Heat-attributable deaths", "year": "Summer",
                         "country_name": "Country"})
    fig.update_layout(margin={"t": 10})
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(sm.pivot(index="year", columns="country_name", values="estimate").round(0),
                 use_container_width=True)
    st.caption("Forward perspective: a week warmer than the region's MMT contributes "
               "(1 − 1/RR) × mean deaths of that week and the next two. 95% intervals from "
               "1,000 Monte Carlo draws of the pooled curves (pick one country to see them on the "
               "chart). 2026 is left out (temperature ends 30 June 2026).")

    st.subheader(f"Summer heat deaths by year · {label[geo]}")
    a = attrib[attrib["geo"] == geo].groupby("year", as_index=False)[["heat_deaths",
                                                                     "heat_deaths_own"]].sum()
    a = a[a["year"] < 2026].rename(columns={"heat_deaths": "Pooled",
                                            "heat_deaths_own": "Region on its own"})
    fig = px.bar(a.melt(id_vars="year", var_name="Curve", value_name="deaths"), x="year",
                 y="deaths", color="Curve", barmode="group", height=320,
                 color_discrete_sequence=["#1f4e8c", "#bbbbbb"],
                 labels={"deaths": "Heat-attributable deaths", "year": "Summer"})
    fig.update_layout(margin={"t": 10})
    st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------ city vulnerability (Sprint 3)
@st.cache_data
def city_geojson(city: str, cells: pd.DataFrame) -> dict:
    from pyproj import Transformer

    t = Transformer.from_crs(3035, 4326, always_xy=True)
    feats = []
    for r in cells.itertuples():
        xs = [r.x - 500, r.x + 500, r.x + 500, r.x - 500, r.x - 500]
        ys = [r.y - 500, r.y - 500, r.y + 500, r.y + 500, r.y - 500]
        lon, lat = t.transform(xs, ys)
        ring = [list(pt) for pt in zip(lon, lat, strict=True)]
        feats.append({"type": "Feature", "id": r.GRD_ID,
                      "geometry": {"type": "Polygon", "coordinates": [ring]}})
    return {"type": "FeatureCollection", "features": feats}


with tabs[5]:
    try:
        hvi = load("city_hvi")
    except FileNotFoundError:
        st.info("Run `python -m heatrisk.vulnerability.hvi` first.")
        st.stop()
    cities = SETTINGS["cities"]
    ckey = st.selectbox("City", list(cities), format_func=lambda k: cities[k]["name"])
    d = hvi[hvi["city"] == ckey].copy()
    hh = d[d["cluster"] == "HH"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Populated 1 km cells", f"{len(d):,}")
    c2.metric("Residents", f"{int(d['pop'].sum()):,}")
    c3.metric("Hot-spot cells", f"{len(hh):,}")
    c4.metric("Residents in hot spots", f"{int(hh['pop'].sum()):,}")
    layer = st.radio("Show", ["Vulnerability fifth", "Hot spots", "Surface temperature (°C)",
                              "Vegetation (NDVI)", "Tree cover (%)", "Aged 65+ (%)"],
                     horizontal=True)
    d["Surface temperature (°C)"] = d["lst_c"].round(1)
    d["Vegetation (NDVI)"] = d["ndvi"].round(2)
    d["Tree cover (%)"] = (d["tree_frac"] * 100).round(0)
    d["Aged 65+ (%)"] = (d["share_65plus"] * 100).round(1)
    d["Vulnerability fifth"] = d["hvi_class"].astype(str)
    names = {"HH": "Hot spot", "LL": "Cool spot", "HL": "High among low",
             "LH": "Low among high", "ns": "Not significant"}
    d["Hot spots"] = d["cluster"].map(names)
    gj = city_geojson(ckey, d[["GRD_ID", "x", "y"]])
    common = {"geojson": gj, "locations": "GRD_ID", "map_style": "carto-positron",
              "center": {"lat": cities[ckey]["lat"], "lon": cities[ckey]["lon"]}, "zoom": 9,
              "opacity": 0.75, "height": 620,
              "hover_data": {"GRD_ID": False, "pop": True, "Surface temperature (°C)": True,
                             "Aged 65+ (%)": True, "Tree cover (%)": True,
                             "Vulnerability fifth": True}}
    if layer == "Vulnerability fifth":
        fig = px.choropleth_map(d.sort_values("hvi_class"), color=layer, **common,
                                color_discrete_sequence=["#ffffcc", "#fed976", "#fd8d3c",
                                                         "#e31a1c", "#800026"])
    elif layer == "Hot spots":
        fig = px.choropleth_map(d, color=layer, **common, color_discrete_map={
            "Hot spot": "#b2182b", "Cool spot": "#2166ac", "High among low": "#f4a582",
            "Low among high": "#92c5de", "Not significant": "#dddddd"})
    else:
        scale = {"Surface temperature (°C)": "Inferno", "Vegetation (NDVI)": "Greens",
                 "Tree cover (%)": "Greens", "Aged 65+ (%)": "Purples"}[layer]
        fig = px.choropleth_map(d, color=layer, color_continuous_scale=scale, **common)
    fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("1 km census cells with at least 50 residents, 30 × 30 km around the centre. "
               "Vulnerability = mean of an exposure index (PCA of surface temperature, built-up, "
               "vegetation, tree cover) and the share aged 65+. Hot spots: Local Moran's I, "
               "p < 0.05.")

# ------------------------------------------------------------------ validation
with tabs[6]:
    st.subheader("Do our heat-death estimates agree with others?")
    v = val.copy()
    v["label"] = v["country"].map(COUNTRY_NAMES) + " " + v["year"].astype(str)
    v["ratio"] = v["pooled"] / v["official"]
    kind = st.radio("Compare with", ["Peer-reviewed studies", "National agencies"],
                    horizontal=True)
    v = v[v["kind"] == ("study" if kind.startswith("Peer") else "agency")]
    long = v.melt(id_vars=["label", "agency"], value_vars=["official", "s3_region", "pooled"],
                  var_name="series", value_name="deaths")
    long["series"] = long["series"].map({"official": "Reference estimate",
                                         "s3_region": "Sprint 3 (regional curves)",
                                         "pooled": "Sprint 4 pooled"})
    fig = px.bar(long, x="label", y="deaths", color="series", barmode="group", height=420,
                 hover_data=["agency"],
                 color_discrete_sequence=["#333333", "#cfcfc8", "#1f5fbf"],
                 labels={"label": "", "deaths": "Heat-attributable deaths", "series": ""})
    fig.update_layout(margin={"t": 10}, legend={"orientation": "h", "y": 1.08})
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.metric("Median ratio, pooled ÷ reference", f"{v['ratio'].median():.2f}")
    if len(v) > 2:
        c2.metric("Correlation across country-years",
                  f"{np.corrcoef(v['pooled'], v['official'])[0, 1]:.2f}")
    st.caption("Peer-reviewed: Ballester et al. 2023 (summer 2022), Gallo et al. 2024 (2023), "
               "ISGlobal/Nature Medicine 2025 (summer 2024), all from Eurostat weekly deaths "
               "with temperature–mortality curves, like ours. Agencies (RKI, Santé publique "
               "France, MoMo) use their own methods and often count heatwave episodes only. "
               "France is underestimated by our model (weak weekly signal; see About).")

    path = PROJECT_ROOT / "docs" / "berlin_atlas_s3.md"
    if path.exists():
        st.markdown(path.read_text().replace("# ", "### ", 1))
    shap_png = next((f for f in (PROJECT_ROOT / "reports" / "figures" / "s3_shap.png",
                                 ROOT / "app" / "data" / "s3_shap.png") if f.exists()), None)
    if shap_png:
        st.subheader("What drives the LightGBM forecasts (SHAP)")
        st.image(str(shap_png))

# ------------------------------------------------------------------ about
with tabs[7]:
    path = PROJECT_ROOT / "docs" / "limitations.md"
    if path.exists():
        st.markdown(path.read_text())
