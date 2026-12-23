# Heat Risk EU

Predicting heat-related mortality and mapping urban heat vulnerability in five
European countries: Germany, France, Italy, Spain and Greece.

MSc Data Science capstone, University of Europe for Applied Sciences, Potsdam.
Authors: Dhyana Teja Gunturu and Sai Vamshi Pakala.

## What it does

The project works at two levels:

- **Regional (330 regions).** Weekly Eurostat deaths (2015–2025) are linked with
  population-weighted E-OBS temperature. A lagged quasi-Poisson model gives each region a
  temperature–mortality curve; curves are then pooled within each country (multivariate
  meta-analysis) to estimate heat thresholds, relative risks and heat-attributable deaths
  with 95% intervals. LightGBM, a seasonal model and a naive baseline are compared as
  forecasters on summer 2025.
- **City (1 km grid).** A Heat Vulnerability Index for Berlin, Paris, Rome, Madrid and
  Athens combines Landsat surface temperature, Sentinel-2 NDVI, ESA WorldCover tree cover and
  built-up share, and the share of residents aged 65+. Local Moran's I finds hot spots.

A Streamlit dashboard shows maps, risk curves, heat deaths, city vulnerability and validation.

## Main results

| | |
|---|---|
| Regions with a significant heat threshold (pooled) | 241 of 330 |
| Relative risk at the 99th percentile vs MMT (country mean) | Greece 1.34 · Italy 1.21 · Spain 1.20 · Germany 1.07 · France 1.02 |
| Agreement with peer-reviewed heat-death estimates, 2022–2024 | median ratio 1.21, correlation 0.90 (14 country-years) |
| Best forecaster, summer 2025 | LightGBM, WAPE 6.4% (naive 8.4%) |
| Berlin exposure index vs Environmental Atlas | Spearman ρ = 0.84 (633 cells) |

Details: `docs/pooled_results_s4.md`, `docs/model_results_s2.md`, `docs/hvi_results_s3.md`;
limitations and data versions: `docs/limitations.md`.

## Repository layout

```
config/            settings.yaml: countries, cities, years, CRS, paths
data/              raw/ interim/ processed/ external/ (contents not in git)
data_log.csv       source, version and download date of every data file
docs/              data sources, sprint plan, decisions
notebooks/         exploration notebooks (numbered, e.g. 01_eurostat_deaths.ipynb)
src/heatrisk/
  data/            download + cleaning (Eurostat, E-OBS, GISCO) and panel builder
  exposure/        census cells -> regions, population-weighted temperature
  models/          naive baseline, quasi-Poisson, LightGBM, pooling (meta-analysis)
  vulnerability/   Landsat LST, NDVI, HVI (PCA), hot spots
  validation/      official estimates, Berlin atlas, SHAP
  app_data.py      exports the dashboard data bundle to app/data
  checks.py        data-quality checks used by pipeline and tests
  datalog.py       helper to append to data_log.csv
app/               Streamlit dashboard (+ data/ bundle, requirements.txt)
tests/             pytest data checks and unit tests
scripts/macos/     one-time macOS setup helpers (Colima signing)
reports/           figures and final report material
```

## Setup

```bash
conda env create -f environment.yml
conda activate heatrisk
pip install -e .
```

On macOS, if you want Docker through Colima, run the one-time steps noted in
`environment.yml`, then `colima start`.

### Data access accounts

| Service | Used for | Setup |
|---|---|---|
| Copernicus Climate Data Store | E-OBS, ERA5-Land | Register, accept the dataset licence, put your key in `~/.cdsapirc` |
| USGS EarthExplorer | Landsat fallback | Register |
| Copernicus Data Space Ecosystem | Sentinel-2 | Register |

Eurostat and GISCO need no account.

## Running

Rebuild the Sprint 1 panel from the public sources, in order:

```bash
python -m heatrisk.data.eurostat_deaths     # weekly deaths by region, sex, age (~4 min)
python -m heatrisk.data.gisco               # NUTS 2021 boundaries + 1 km census grid (~600 MB)
python -m heatrisk.data.eobs --delete-full  # E-OBS tg/tx v34.0e (~9.4 GB download, subset kept)
python -m heatrisk.exposure.weights         # link census cells to regions
python -m heatrisk.exposure.temperature     # population-weighted daily/weekly temperature
python -m heatrisk.data.panel               # panel_weekly.parquet + docs/data_quality_s1.md
python -m heatrisk.models.run_sprint2       # risk curves, model comparison, MLflow (~30 s)
python -m heatrisk.vulnerability.satellite  # Landsat, Sentinel-2, WorldCover per city (~3 min)
python -m heatrisk.vulnerability.hvi        # Heat Vulnerability Index + hot spots
python -m heatrisk.validation.explain       # SHAP for LightGBM
python -m heatrisk.validation.official      # Sprint 3 comparison with RKI / SpF / MoMo
python -m heatrisk.validation.berlin_atlas  # comparison with Berlin Environmental Atlas
python -m heatrisk.models.run_sprint4       # pooled curves, heat deaths with CIs, validation
python -m heatrisk.models.figures           # Sprint 2 report figures
python -m heatrisk.app_data                 # refresh the dashboard bundle in app/data
```

View experiment runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

Other commands:

```bash
pytest                                   # data checks and unit tests
streamlit run app/streamlit_app.py       # dashboard
```

### Deploying the dashboard

The dashboard runs from the small bundle in `app/data`, so it needs no pipeline run:

1. Sign in at share.streamlit.io with the GitHub account that owns this repository.
2. Create app → repository `heatrisk-capstone`, branch `main`, main file
   `app/streamlit_app.py`. Dependencies come from `app/requirements.txt`.

Study regions: NUTS 3 for FR, IT, ES, EL and NUTS 1 for DE (Eurostat has no finer
weekly deaths for Germany). See `docs/decisions.md`.

## Data notes

2026 mortality figures are provisional. Every downloaded file is recorded in
`data_log.csv` so results can be traced to a data version. Results describe
places, not individuals.

## Licence

Code: MIT (see `LICENSE`). Data remains under its providers' terms.
