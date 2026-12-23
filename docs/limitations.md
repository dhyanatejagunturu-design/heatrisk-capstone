# About this project, data versions and limitations

**Heat Risk EU** estimates how hot weeks raise deaths in 330 regions of Germany, France, Italy,
Spain and Greece (2015–2025), and maps where heat vulnerability concentrates inside Berlin,
Paris, Rome, Madrid and Athens. MSc Data Science capstone, University of Europe for Applied
Sciences, Potsdam, by Dhyana Teja Gunturu and Sai Vamshi Pakala, 2026.

Results describe places, not individuals. They are research estimates, not official statistics.

## Data versions

| Data | Source | Version / date | Use |
|---|---|---|---|
| Weekly deaths by region, sex, age | Eurostat `demo_r_mwk3_20` | downloaded Nov 2026 (to 2026-W24/W28) | outcome |
| Regions | GISCO NUTS 2021, 1:1M | 2021 | regions, maps |
| Daily temperature | E-OBS v34.0e (ECA&D), 0.1° | released 27 Oct 2026, ends 2026-06-30 | exposure |
| Population grid | GISCO Census 2021 1 km grid | V3, June 2026 | population weights, share 65+ |
| Land surface temperature | Landsat 8/9 Collection 2 Level 2 (Planetary Computer) | summers 2022–2026 | city exposure |
| Vegetation | Sentinel-2 L2A NDVI (Planetary Computer) | summer 2025 | city exposure |
| Land cover | ESA WorldCover 10 m | v200 (2021) | tree cover, built-up share |
| Berlin climate map | Umweltatlas Berlin, Klimabewertung 2022 (WFS) | 2022 | city validation |
| Official heat deaths | RKI, Santé publique France, MoMo (ISCIII) | summers 2024–2025 | validation |
| Peer-reviewed heat deaths | Ballester et al. 2023; Gallo et al. 2024; Nature Medicine 2025 | 2022–2024 | validation |

All downloads are listed with date and URL in `data_log.csv`; settings in `config/settings.yaml`.
Code: Python 3.12, environment pinned in `environment.lock.yml`. Model runs are logged in MLflow
(`mlflow.db`, experiments `heatrisk-sprint2` and `heatrisk-sprint4`).

## Final model configuration

- Region curves: quasi-Poisson GLM per region, weekly deaths 2015–2025, natural splines of
  population-weighted weekly mean temperature at lags 0, 1, 2 weeks (4/3/3 df), time spline
  6 df per year. COVID-19 years kept (sensitivity without them in `docs/model_results_s2.md`).
- Pooling (final): curves re-expressed on each region's temperature percentiles (4-df spline),
  multivariate random-effects meta-analysis by country (maximum likelihood), BLUP per region.
- Heat threshold: lowest temperature above the MMT from which the lower 95% bound of RR stays
  above 1 up to the 99th percentile.
- Heat-attributable deaths: forward perspective, temperatures capped at the 1st–99th
  percentile, 95% intervals from 1,000 Monte Carlo draws.
- Forecasting: LightGBM (Poisson, log-population offset), trained 2015–2024, tested summer 2025.
- City vulnerability: 1 km cells with ≥ 50 residents; HVI = mean of an exposure index (PCA of
  surface temperature, built-up, NDVI, tree cover) and the share aged 65+; hot spots by Local
  Moran's I (distance 1.5 km, 999 permutations, p < 0.05).

## Limitations

1. **Weekly, not daily, data.** Eurostat publishes deaths by week. Short heatwaves are averaged
   with cooler days, which weakens and smooths effects. Daily-data studies find somewhat higher
   risks; the 2025 Nature Medicine study revised its own weekly-data estimates upwards.
2. **France is underestimated.** Only 10 of 96 French départements show a significant heat
   effect, and our estimates are 0.4× the peer-reviewed ones. The French signal is sensitive to
   the seasonal control (with a 4-df-per-year time spline, 54% of départements become
   significant; quasi-AIC still prefers 6–10 df). Treat French numbers as a lower bound.
3. **Spain and Greece are overestimated** against peer-reviewed estimates (about 1.3–1.8×),
   and Germany slightly (1.1–1.3×). National agencies count far fewer deaths than either: RKI,
   MoMo and others use their own methods and often count heatwave episodes only.
4. **Germany is modelled by federal state** (NUTS 1): Eurostat has no finer weekly deaths.
5. **Summer 2026 is incomplete.** Temperature ends 30 June 2026 (E-OBS v34.0e). Summer 2025
   is the main test period.
6. **Surface ≠ air temperature.** Landsat measures surface temperature on clear days around
   10:30 local time. In Athens and Madrid, the most vulnerable fifth is not the hottest by
   surface temperature, because dense older neighbourhoods are cooler at the surface than
   bare or industrial land.
7. **No building height or Urban Atlas.** ESA WorldCover replaces Urban Atlas (needs a CLMS
   account); building height is left out.
8. **Ecological design.** Associations are between places and weeks, not people. Air
   pollution, humidity and holidays are not modelled.
9. **Reference figures** for 2023 (whole-year) and 2024 (period assumed June–September) come
   from summaries of the papers. Check the original tables before quoting them.
