"""Sprint 4: pooled heat-risk curves, heat-attributable deaths with 95% intervals, validation.

Run:  python -m heatrisk.models.run_sprint4
Outputs (data/processed):
  region_risk_pooled.parquet         per region: MMT, threshold, RR p99 (own and pooled)
  risk_curves_pooled.parquet         pooled (BLUP) RR curve with 95% CI per region
  country_curves.parquet             country mean curve on the percentile scale
  heat_attributable_pooled.parquet   forward heat-attributable deaths per region-week
  heat_deaths_summary.parquet        country x summer totals with 95% empirical CI
  validation_s4.parquet              model versions vs official estimates
Report: docs/pooled_results_s4.md   MLflow experiment "heatrisk-sprint4"
"""

from __future__ import annotations

import time

import mlflow
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from heatrisk.config import PROJECT_ROOT, data_path, load_settings
from heatrisk.models import figures as F
from heatrisk.models import pooling as PL
from heatrisk.models.features import model_frame
from heatrisk.models.run_sprint2 import CITY_REGIONS, _md_table
from heatrisk.validation.official import OFFICIAL

BENCHMARK = PROJECT_ROOT / "config" / "benchmark_heat_deaths.csv"

EXPERIMENT = "heatrisk-sprint4"
N_SIM = 1000
SEED = 2026


def _reduce(geo, rows):
    try:
        return PL.reduce_region(rows, geo)
    except Exception:  # noqa: BLE001 - region left out, counted in the report
        return None


def references() -> pd.DataFrame:
    """Agency estimates and peer-reviewed study estimates in one table, with a period key."""
    off = pd.read_csv(OFFICIAL, parse_dates=["period_start", "period_end"]).assign(kind="agency")
    ben = pd.read_csv(BENCHMARK, parse_dates=["period_start", "period_end"]).assign(kind="study")
    ref = pd.concat([off, ben], ignore_index=True)
    ref["key"] = ref["kind"] + " " + ref["year"].astype(str)
    return ref


def period_keys(week_start: pd.Series, official: pd.DataFrame, country: str) -> list[list[str]]:
    """For each week: the summary periods it belongs to (summer JJA and reference periods)."""
    keys = [[f"JJA {d.year}"] if d.month in (6, 7, 8) else [] for d in week_start]
    for r in official[official["country"] == country].itertuples():
        inside = week_start.between(r.period_start, r.period_end).to_numpy()
        for i in np.flatnonzero(inside):
            keys[i].append(r.key)
    return keys


def _val_table(v: pd.DataFrame, label: str) -> str:
    return _md_table(v[["country", "year", "agency", "official", "Pooled", "Threshold",
                        "ratio_s3", "ratio_own", "ratio_pooled", "ratio_thr"]]
                     .rename(columns={"country": "Country", "year": "Year", "agency": label,
                                      "official": "Reference", "Pooled": "Pooled (95% CI)",
                                      "Threshold": "Pooled, above threshold (95% CI)",
                                      "ratio_s3": "S3", "ratio_own": "own",
                                      "ratio_pooled": "pooled", "ratio_thr": "threshold"}),
                     floatfmt="{:.2f}")


def main() -> None:
    t0 = time.time()
    s = load_settings()
    p = s["period"]
    out = data_path("processed")
    pop = pd.read_parquet(out / "region_population.parquet")
    official = references()
    mf = model_frame()
    rows = mf[mf["year"] >= p["train_start"]].copy()
    fit_rows = rows[rows["year"] <= p["train_end"]]
    geos = sorted(fit_rows["geo"].unique())

    reduced = Parallel(n_jobs=-1)(delayed(_reduce)(g, fit_rows[fit_rows["geo"] == g])
                                  for g in geos)
    reduced = {r.geo: r for r in reduced if r is not None}
    country_of = pop.set_index("geo")["country"]

    # ---- pool within country
    region_rows, curve_rows, country_curve_rows, meta_rows = [], [], [], []
    pooled = {}
    for c in sorted(country_of[list(reduced)].unique()):
        members = [g for g in reduced if country_of[g] == c]
        theta = np.vstack([reduced[g].theta for g in members])
        vcov = np.stack([reduced[g].vcov for g in members])
        m = PL.random_effects(theta, vcov)
        meta_rows.append({"Country": c, "Regions": len(members), "Cochran Q": m.q_stat,
                          "df": m.q_df, "I² (%)": 100 * m.i2, "EM iterations": m.n_iter})
        q_med = np.median(np.vstack([reduced[g].quantiles for g in members]), axis=0)
        cc = PL.curve_from_theta(m.mu, m.mu_vcov, q_med)
        country_curve_rows.append(pd.DataFrame({k: cc[k] for k in
                                                ("pct", "temp", "rr", "rr_lo", "rr_hi")})
                                  .assign(country=c, mmt_pct=cc["mmt_pct"]))
        for i, g in enumerate(members):
            red = reduced[g]
            own = PL.curve_from_theta(red.theta, red.vcov, red.quantiles)
            blup = PL.curve_from_theta(m.blup[i], m.blup_vcov[i], red.quantiles)
            pooled[g] = (m.blup[i], m.blup_vcov[i], blup)
            shrink = 1 - (np.trace(m.blup_vcov[i]) / np.trace(red.vcov))
            region_rows.append({
                "geo": g, "country": c, "basis_r2": red.fit_r2, "shrinkage": shrink,
                **{f"{k}_own": own[k] for k in ("mmt", "mmt_pct", "heat_threshold", "rr_p99")},
                **{k: blup[k] for k in ("mmt", "mmt_pct", "heat_threshold", "rr_p99",
                                        "rr_p99_lo", "rr_p99_hi")}})
            curve_rows.append(pd.DataFrame({k: blup[k] for k in
                                            ("pct", "temp", "rr", "rr_lo", "rr_hi")})
                              .assign(geo=g, rr_own=own["rr"]))
    risk = pd.DataFrame(region_rows).merge(pop[["geo", "name"]], on="geo", how="left")
    curves = pd.concat(curve_rows, ignore_index=True)
    country_curves = pd.concat(country_curve_rows, ignore_index=True)
    meta = pd.DataFrame(meta_rows)

    # ---- heat-attributable deaths (forward perspective), own vs pooled, with MC intervals
    rng = np.random.default_rng(SEED)
    totals: dict[tuple, np.ndarray] = {}
    weekly = []
    for g, (theta, vcov, blup) in pooled.items():
        r = rows[rows["geo"] == g].dropna(subset=["deaths", "tg_l0"]).sort_values("week_start")
        red = reduced[g]
        pct = PL.week_percentile(r["tg_l0"].to_numpy(), red.quantiles)
        fwd = PL.forward_deaths(r)
        an = PL.attributable_forward(theta, blup["mmt_pct"], pct, fwd)[:, 0]
        own_mmt = float(PL.PCT_GRID[np.argmin(PL.B_GRID @ red.theta)])
        an_own = PL.attributable_forward(red.theta, own_mmt, pct, fwd)[:, 0]
        above = (r["tg_l0"] >= blup["heat_threshold"]).to_numpy()
        sims = PL.attributable_forward(rng.multivariate_normal(theta, vcov, N_SIM),
                                       blup["mmt_pct"], pct, fwd)      # weeks x sims
        c = country_of[g]
        for i, keys in enumerate(period_keys(r["week_start"].reset_index(drop=True),
                                             official, c)):
            for k in keys:
                for variant, use in (("all", True), ("threshold", above[i])):
                    key = (c, k, variant)
                    if key not in totals:
                        totals[key] = np.zeros(N_SIM + 2)
                    if use:
                        totals[key][:N_SIM] += sims[i]
                        totals[key][N_SIM] += an[i]
                    if variant == "all":
                        totals[key][N_SIM + 1] += an_own[i]
        weekly.append(pd.DataFrame({"geo": g, "iso_week": r["iso_week"].to_numpy(),
                                    "year": r["year"].to_numpy(), "deaths": r["deaths"].to_numpy(),
                                    "tg_l0": r["tg_l0"].to_numpy(), "pct": pct,
                                    "heat_deaths": an, "heat_deaths_own": an_own,
                                    "above_threshold": above}))
    weekly = pd.concat(weekly, ignore_index=True)
    summ = pd.DataFrame([{"country": c, "period": k, "variant": v, "estimate": a[N_SIM],
                          "lo": np.percentile(a[:N_SIM], 2.5),
                          "hi": np.percentile(a[:N_SIM], 97.5), "own_curves": a[N_SIM + 1]}
                         for (c, k, v), a in totals.items()])

    # ---- validation vs official (Sprint 3 backward estimate kept for comparison)
    s3 = pd.read_parquet(out / "heat_attributable_weekly.parquet").merge(
        pop[["geo", "country"]], on="geo")
    s3["week_start"] = pd.to_datetime(s3["iso_week"] + "-1", format="%G-W%V-%u")
    val_rows = []
    for o in official.itertuples():
        key = o.key
        a = summ[(summ["country"] == o.country) & (summ["period"] == key)].set_index("variant")
        sel = s3[(s3["country"] == o.country) & s3["week_start"].between(o.period_start,
                                                                          o.period_end)]
        val_rows.append({"kind": o.kind, "country": o.country, "year": o.year,
                         "agency": o.agency,
                         "official": o.estimate, "s3_region": float(sel["heat_deaths"].sum()),
                         "own_forward": a.loc["all", "own_curves"],
                         "pooled": a.loc["all", "estimate"], "pooled_lo": a.loc["all", "lo"],
                         "pooled_hi": a.loc["all", "hi"],
                         "lo": getattr(o, "lo", np.nan), "hi": getattr(o, "hi", np.nan),
                         "pooled_threshold": a.loc["threshold", "estimate"],
                         "pooled_threshold_lo": a.loc["threshold", "lo"],
                         "pooled_threshold_hi": a.loc["threshold", "hi"]})
    val = pd.DataFrame(val_rows)

    for name, df in (("region_risk_pooled", risk), ("risk_curves_pooled", curves),
                     ("country_curves", country_curves), ("heat_attributable_pooled", weekly),
                     ("heat_deaths_summary", summ), ("validation_s4", val)):
        df.to_parquet(out / f"{name}.parquet", index=False)

    # ---- MLflow
    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)
    figs = [F.pooled_country_curves(country_curves), F.city_pooled_curves(curves, risk,
                                                                          CITY_REGIONS),
            F.validation_bars(val), F.summer_heat_deaths(summ)]
    with mlflow.start_run(run_name="pooled_curves"):
        mlflow.log_params({"basis": f"natural spline in percentile, df={PL.BASIS_DF}",
                           "pooling": "multivariate random effects (ML, EM) by country",
                           "attribution": "forward, lags 0-2, capped at p1-p99",
                           "n_sim": N_SIM})
        mlflow.log_metrics({"regions": len(risk),
                            "regions_with_threshold_own": int(risk["heat_threshold_own"]
                                                              .notna().sum()),
                            "regions_with_threshold_pooled": int(risk["heat_threshold"]
                                                                 .notna().sum()),
                            "median_basis_r2": float(risk["basis_r2"].median())})
        for v in val.itertuples():
            mlflow.log_metric(f"ratio_pooled_{v.kind}_{v.country}_{v.year}",
                              v.pooled / v.official)
        for f in figs:
            mlflow.log_artifact(str(f))

    # ---- report
    g = risk.groupby("country")
    by_country = pd.DataFrame({
        "Regions": g.size(),
        "Threshold (own)": g["heat_threshold_own"].apply(lambda x: x.notna().sum()),
        "Threshold (pooled)": g["heat_threshold"].apply(lambda x: x.notna().sum()),
        "MMT pct, own (median)": g["mmt_pct_own"].median(),
        "MMT pct, pooled (median)": g["mmt_pct"].median(),
        "MMT spread own (IQR °C)": g["mmt_own"].apply(lambda x: x.quantile(.75) - x.quantile(.25)),
        "MMT spread pooled (IQR °C)": g["mmt"].apply(lambda x: x.quantile(.75) - x.quantile(.25)),
        "RR p99 pooled (median)": g["rr_p99"].median(),
    }).reset_index().rename(columns={"country": "Country"})
    cc = country_curves.groupby("country").agg(mmt_pct=("mmt_pct", "first"),
                                               rr_p99=("rr", "last"), lo=("rr_lo", "last"),
                                               hi=("rr_hi", "last")).reset_index()
    cities = risk[risk["geo"].isin(CITY_REGIONS)].assign(City=lambda d: d["geo"].map(CITY_REGIONS))
    vt = val.assign(
        Pooled=lambda d: [f"{a:,.0f} ({lo:,.0f}–{hi:,.0f})" for a, lo, hi in
                          zip(d.pooled, d.pooled_lo, d.pooled_hi, strict=True)],
        Threshold=lambda d: [f"{a:,.0f} ({lo:,.0f}–{hi:,.0f})" for a, lo, hi in
                             zip(d.pooled_threshold, d.pooled_threshold_lo,
                                 d.pooled_threshold_hi, strict=True)],
        ratio_s3=lambda d: d.s3_region / d.official, ratio_own=lambda d: d.own_forward / d.official,
        ratio_pooled=lambda d: d.pooled / d.official,
        ratio_thr=lambda d: d.pooled_threshold / d.official)
    st = vt[vt["kind"] == "study"]
    study_corr = float(np.corrcoef(st["pooled"], st["official"])[0, 1])
    summer = (summ[(summ["variant"] == "all") & summ["period"].str.startswith("JJA")]
              .assign(Value=lambda d: [f"{a:,.0f} ({lo:,.0f}–{hi:,.0f})" for a, lo, hi in
                                       zip(d.estimate, d.lo, d.hi, strict=True)])
              .pivot(index="period", columns="country", values="Value").reset_index()
              .rename(columns={"period": "Summer"}))
    report = [
        "# Sprint 4: pooled heat-risk curves and validation\n",
        f"Generated by `python -m heatrisk.models.run_sprint4` on {pd.Timestamp.today():%Y-%m-%d}"
        f" (runtime {time.time() - t0:.0f} s). MLflow experiment `{EXPERIMENT}`.\n",
        "## Method\n",
        "Each region's Sprint 2 curve (cumulative over lags 0–2) is re-expressed on its own "
        f"temperature percentiles with a {PL.BASIS_DF}-df natural spline (median basis fit "
        f"R² = {risk['basis_r2'].median():.3f}), pooled per country by multivariate "
        "random-effects meta-analysis, and shrunk back to each region (BLUP). "
        "Heat-attributable deaths use the forward perspective with temperatures capped at the "
        f"1st–99th percentile; 95% empirical intervals from {N_SIM} Monte Carlo draws.\n",
        "## Heterogeneity between regions\n",
        _md_table(meta, floatfmt="{:.1f}"),
        "\n## Effect of pooling on regional estimates\n",
        _md_table(by_country, floatfmt="{:.2f}"),
        "\n### Country mean curves\n",
        _md_table(cc.rename(columns={"country": "Country", "mmt_pct": "MMT percentile",
                                     "rr_p99": "RR at 99th pct", "lo": "95% CI low",
                                     "hi": "95% CI high"})),
        "\n### City regions (pooled)\n",
        _md_table(cities[["City", "geo", "mmt_own", "mmt", "heat_threshold_own",
                          "heat_threshold", "rr_p99_own", "rr_p99", "rr_p99_lo", "rr_p99_hi",
                          "shrinkage"]]
                  .rename(columns={"geo": "Region", "mmt_own": "MMT own", "mmt": "MMT pooled",
                                   "heat_threshold_own": "Threshold own",
                                   "heat_threshold": "Threshold pooled",
                                   "rr_p99_own": "RR p99 own", "rr_p99": "RR p99 pooled",
                                   "rr_p99_lo": "low", "rr_p99_hi": "high"})),
        "\n## Validation\n",
        "Ratios are model / reference. *S3* = Sprint 3 regional curves (backward perspective); "
        "*own* = regional curves, forward perspective; *pooled* = pooled curves, forward; "
        "*threshold* = pooled, only weeks at or above the pooled heat threshold. Sums cover ISO "
        "weeks whose Monday falls in the reference period.\n",
        "### Peer-reviewed estimates (same family of method: Eurostat weekly deaths + "
        "temperature–mortality curves)\n",
        _val_table(vt[vt["kind"] == "study"], "Study"),
        f"\nMedian ratio, pooled: {vt.loc[vt['kind'] == 'study', 'ratio_pooled'].median():.2f}; "
        f"S3: {vt.loc[vt['kind'] == 'study', 'ratio_s3'].median():.2f}. "
        f"Correlation across country-years (pooled vs study): {study_corr:.2f}.\n",
        "### National agency estimates (own methods, often counting heatwave episodes only)\n",
        _val_table(vt[vt["kind"] == "agency"], "Agency"),
        "\n## Heat-attributable deaths, June–August (pooled, 95% CI)\n",
        "2026 covers June only (temperature ends 30 June 2026).\n",
        _md_table(summer),
    ]
    text = "\n".join(report) + "\n"
    (PROJECT_ROOT / "docs" / "pooled_results_s4.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
