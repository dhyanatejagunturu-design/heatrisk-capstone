# Decisions log

Choices that change the plan in the proposal, or that a reader of the results needs to know.

## 2026-11-08 · Germany modelled at NUTS 1 (federal states)

**Finding.** Eurostat's weekly deaths tables (`demo_r_mwk3_t`, `demo_r_mwk3_20`) contain
Germany only at NUTS 1 (16 states). No NUTS 2 or NUTS 3 weekly deaths are published for
Germany, and Destatis' own weekly series is also by state.

**Decision.** Study regions are NUTS 3 for France, Italy, Spain and Greece (314 regions)
and NUTS 1 for Germany (16 states): 330 regions in total. German thresholds are therefore
state averages and less local than elsewhere; this is stated as a limitation. Berlin is a
state, so the Berlin city analysis is unaffected.

**To confirm with supervisor.**

## 2026-11-08 · Deaths table with age groups

Use `demo_r_mwk3_20` (deaths by week, sex, 20-year age group) instead of
`demo_r_mwk3_t`. It contains the totals as well, and the age groups (especially 80+)
are needed for the LightGBM features and for checking that heat effects concentrate in
older ages.

## 2026-11-08 · Region-code harmonisation

- Sardinia: Eurostat publishes both the old provinces (ITG25–ITG2C, ending 2020-W44) and
  the NUTS 2021 provinces (ITG2D–ITG2H, back-filled from 2015). Keep only NUTS 2021 codes
  to avoid double counting.
- Drop "not specified" (`..XXX`, `DEX`) and "extra-regio" (`..ZZZ`) codes.
- Drop French overseas regions (FRY10–FRY50): outside the E-OBS grid and a different
  climate from the rest of the study.
- All other regions match NUTS 2021 exactly.

## 2026-11-08 · E-OBS from ECA&D, release v34.0e

E-OBS is downloaded from the open ECA&D/KNMI distribution instead of the Copernicus CDS
(same product, no account, newer release available). v34.0e (27 Oct 2026) is the first
release that includes summer 2026. Full-period files are cut to 2010 onwards and the
study bounding box; the full files can be deleted after subsetting.

## 2026-11-08 · Census grid V3

GISCO Census 2021 grid V3 (June 2026) replaces V2.2 linked from the GISCO page. It has
total population and the 65+ age band per 1 km cell. Cells with confidential 65+ values
(-8888) are excluded from the 65+ share only.

## 2026-11-08 · Summer 2026 test data is partial

As of 8 Nov 2026:
- Eurostat weekly deaths end at 2026-W24 for Germany and 2026-W27/W28 elsewhere.
- E-OBS v34.0e ends on 2026-06-30; the next release (expected around April 2027) is too
  late for this project.

Weeks with both deaths and temperature in summer 2026: 4 per country (June), 2 for
Germany. That is too little for a reliable test on its own.

**Proposed.** Following the proposal's risk plan, use **summer 2025 as the main
held-out test** (train 2015–2024) and report June 2026 as an additional out-of-sample
check. To cover July–August 2026, ERA5 / ERA5-Land from the Copernicus CDS (needs an
account; ~5-day delay) could fill the temperature gap, checked against E-OBS on
overlapping dates. Re-download Eurostat deaths before submission to pick up later weeks.

**To confirm with supervisor.**

## 2026-11-08 · Coastal and island populations

About 40 regions had part of their population on 1 km cells that fall on E-OBS sea /
no-data cells (worst: Trieste, Tenerife/La Palma, Dodecanese, Corfu). Those cells are
assigned to the nearest E-OBS cell with data within 25 km. After this, every region has
full population coverage on normal days. E-OBS has one missing day for Greece
(2025-09-12); weeks with 6 of 7 days are kept.

## 2026-11-08 · Small-island weeks without deaths

El Hierro (ES703, 24 weeks) and La Gomera (ES706, 7 weeks) have blank weeks in the
Eurostat table, most likely weeks with zero or very few deaths. They are left missing
rather than filled with zeros; the models use the weeks that exist.

## 2026-11-22 · Two model families: curves for estimation, smooth seasonality for forecasting

- **Risk curves** (`models/quasi_poisson.py`): per-region quasi-Poisson with natural splines
  of weekly mean temperature at lags 0, 1 and 2 weeks (df 4/3/3) and a spline of time with
  6 df per year, fitted on 2015–2025. The flexible time term absorbs seasonality, trend,
  influenza seasons and COVID-19 waves, so no COVID dummies are needed here. This model
  cannot forecast (the time spline does not extrapolate), so it is only used for MMT,
  thresholds, relative risks and heat-attributable deaths.
- **Forecasting models** (`models/predict.py`): train 2015–2024, test summer 2025 and June
  2026. Seasonal baseline (Fourier terms + linear trend + COVID-year dummies), the same plus
  temperature splines, LightGBM (one model for all regions, Poisson objective, log-population
  offset) and the naive five-year mean.
- **Heat threshold** = lowest temperature above the MMT from which the lower 95% bound of
  the cumulative RR stays above 1 up to the region's 99th percentile.

## 2026-11-22 · Weak per-region signal in France; Paris shows no heat effect

Only 12 of 96 French départements have a significant heat threshold (Greece 38/52, Spain
43/59, Italy 75/107, Germany 15/16). Weekly data and ~100 deaths per département per week
give little power. For Paris (FR101) the curve has no minimum: deaths in its hottest weeks
(279–335) barely exceed a typical summer week (296), consistent with residents leaving the
city in July–August. **Proposed for Sprint 3:** pool regions within each country
(multivariate meta-analysis of the spline coefficients, as in two-stage DLNM studies) so that
small regions borrow strength; report Paris as a known limitation.

## 2026-11-22 · COVID-19 sensitivity

Refitting the curves without 2020–2022 changes the MMT by a median 1.7 °C and the heat
threshold by a median 1.0 °C; RR at the 99th percentile correlates 0.70 between the two fits,
and 171 instead of 183 regions keep a significant threshold. Main results use all years.

## 2026-12-07 · Satellite data from Microsoft Planetary Computer; WorldCover instead of Urban Atlas

Landsat 8/9 Collection 2 Level-2, Sentinel-2 L2A and ESA WorldCover 2021 are read from
Microsoft Planetary Computer (anonymous SAS tokens, no account), only for each city's window.
Urban Atlas 2021 needs a Copernicus Land Monitoring Service login that is not yet set up, so
tree cover and built-up share come from **ESA WorldCover 2021** (10 m) instead. Building
height is not yet included (candidate for Sprint 4: GHSL built height or Urban Atlas).

City areas are 30 × 30 km squares around each centre on the 1 km census grid; cells with at
least 50 residents enter the index.

## 2026-12-07 · HVI built from two domains, not one PCA over all indicators

A single PCA over all five indicators gave the share aged 65+ a negative loading in Berlin
(−0.34) and Paris (−0.18): older residents live mostly in greener, cooler outer districts.
That index would rate cells with more older residents as less vulnerable. The HVI therefore
averages (1) an environmental exposure index (PCA of surface temperature, built-up share,
NDVI and tree cover) and (2) the share aged 65+. Rankings are stable when any one
environmental indicator is dropped (Spearman ρ ≥ 0.94) and when exposure is weighted 2/3
(ρ ≥ 0.83).

## 2026-12-07 · Daytime surface temperature in Mediterranean cities

In Athens and Madrid the most vulnerable fifth of cells is not hotter by Landsat surface
temperature than the least vulnerable fifth (−0.9 °C and +0.8 °C). At the ~10:30 satellite
overpass, dry bare and grassy land at the city edge heats faster than the dense, shaded centre.
Surface temperature is not air temperature; the exposure index therefore also uses built-up
share and vegetation. Stated as a limitation.

## 2026-12-07 · Validation results

- **Berlin Environmental Atlas (Klimabewertung 2022):** our exposure index correlates
  ρ = 0.84 with the atlas's bioclimatic rating of residential areas (surface temperature alone
  0.80); the full HVI 0.21, because the atlas rates heat only and older Berliners live in
  cooler areas (ρ = −0.60).
- **National estimates, summer 2025:** model heat-attributable deaths are 2.7× the RKI
  estimate (Germany), 0.7× Santé publique France (France) and 4.3× MoMo (Spain); the Spain
  2024 → 2025 increase has the same direction (+26% model, +88% MoMo). Counting only weeks
  above each region's heat threshold changes Germany and Spain little (2.4×, 3.5×).
  **Interpretation:** right direction, but magnitude too high outside France. Candidate causes
  for Sprint 4: weekly instead of daily data, low MMTs (attribution starts at mild weeks),
  per-region fits without pooling. Agencies also use different methods and periods.

## 2026-12-23 · Sprint 4: pooled curves are the final estimates

**Problem.** Region-by-region curves overestimated heat deaths and gave noisy minimum-mortality
temperatures (MMT IQR up to 6.3 °C within Greece).

**Decision.** Pool curves within country by multivariate random-effects meta-analysis on a
common percentile scale (Gasparrini et al. 2015), shrink each region to its BLUP, and count
heat-attributable deaths in the forward perspective with Monte Carlo 95% intervals. Pooling
reduces MMT spread (e.g., Greece IQR 6.3 → 2.5 °C) and moves estimates closer to
peer-reviewed studies (median ratio 1.43 → 1.21).

**Validation reference.** Peer-reviewed estimates that use the same data and family of method
(Ballester et al. 2023; Gallo et al. 2024; Nature Medicine 2025) are the main benchmark. Agency
figures stay in the report but are not like-for-like. We do **not** rescale our numbers to
match any reference: that would make the validation circular.

**Time spline.** Kept at 6 df per year. Quasi-AIC prefers 8–10 df in most regions, so a
smaller df (which strengthens the French signal) is not justified by the data.
