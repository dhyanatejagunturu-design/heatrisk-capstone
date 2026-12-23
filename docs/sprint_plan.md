# Sprint plan

| Sprint | Checkpoint | Focus | Deliverable |
|---|---|---|---|
| S1 | 10 Nov 2026 | Data access and pipeline foundation | Clean weekly deaths-and-temperature panel, all NUTS 3, 2015–2026 |
| S2 | 24 Nov 2026 | Regional mortality model | Heat threshold and risk curve per region, first model comparison |
| S3 | 8 Dec 2026 | City vulnerability and validation | Five city HVI maps and a validation report |
| S4 | 22 Dec 2026 | Dashboard and handover | Documented dashboard and final report |

## S1 checklist

- [x] Repository, environment, CI
- [ ] Accounts: Copernicus CDS, USGS EarthExplorer, Copernicus Data Space
- [x] Download Eurostat deaths, NUTS boundaries, E-OBS, 1 km census grid
- [x] Document schemas, missing weeks, region-code changes; start data log
      (`docs/data_quality_s1.md`, `docs/decisions.md`, `data_log.csv`)
- [x] Population-weighted weekly temperature per region (NUTS 3; NUTS 1 for DE)
- [x] First pytest data checks on real data (`tests/test_data_panel.py`)
- [ ] Confirm with supervisor: Germany at NUTS 1; summer 2025 as main test

**Deliverable:** `data/processed/panel_weekly.parquet`: 330 regions, 2010-W01 to
2026-W28, 250,087 region-weeks (temperature to 2026-06-30).

## S2 checklist

- [x] Expected-deaths baseline with seasonality and trend (`seasonal` model)
- [x] Lagged quasi-Poisson model; thresholds and risk curves (330 regions, 183 significant)
- [x] LightGBM and naive baseline (LightGBM best: WAPE 6.4% vs 8.4% naive, summer 2025)
- [x] COVID-19 indicators and sensitivity check (fit without 2020–2022)
- [x] All runs in MLflow (`mlflow.db`, experiment `heatrisk-sprint2`)
- [ ] Confirm with supervisor: test on summer 2025; pooling regions in Sprint 3

**Deliverable:** `region_risk.parquet`, `risk_curves.parquet`, `predictions_test.parquet`,
`heat_attributable_weekly.parquet`; report `docs/model_results_s2.md`.

## S3 checklist

- [x] Median summer LST (Landsat 8/9, June–August 2022–2026) for five cities
- [x] Sentinel-2 NDVI (summer 2025), tree cover and built-up share (ESA WorldCover instead
      of Urban Atlas), share 65+ — building height deferred
- [x] HVI (exposure PCA + age domain) and Local Moran's I hot spots
- [x] Validate vs RKI, Santé publique France, MoMo (`docs/validation_s3.md`); SHAP
      (`docs/shap_results_s3.md`)
- [x] Berlin HVI vs Environmental Atlas (`docs/berlin_atlas_s3.md`)
- [x] Pool regional curves within countries (done in Sprint 4)
- [ ] Urban Atlas building height (needs CLMS account)

**Deliverable:** `city_hvi.parquet` (5 cities, 1 km cells), `reports/figures/s3_*`,
results in `docs/hvi_results_s3.md`.

## S4 checklist

- [x] Pooled curves within country: multivariate meta-analysis + BLUP
      (`src/heatrisk/models/pooling.py`, `run_sprint4.py`)
- [x] Heat-attributable deaths with 95% Monte Carlo intervals; validation against
      peer-reviewed estimates (median ratio 1.21, r = 0.90) and agencies
- [x] Streamlit dashboard: maps, risk curves (pooled vs own), heat deaths with intervals,
      model comparison, city vulnerability, validation, drivers (SHAP), about & limitations
- [x] Complete tests and CI (pooling tests, dashboard smoke test; ruff on app)
- [x] Deployable bundle (`app/data`, `app/requirements.txt`); deployment needs the
      repository owner to sign in to Streamlit Community Cloud
- [x] Limitations, data versions, final configuration (`docs/limitations.md`)
- [x] Final report and presentation

**Deliverable:** `docs/pooled_results_s4.md`, figures `reports/figures/s4_*`, dashboard.
