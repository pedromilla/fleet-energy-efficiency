# EnergyLens — whom to coach and which cars to electrify, with route, weather and vehicle taken out

[![CI](https://github.com/pedromilla/fleet-energy-efficiency/actions/workflows/ci.yml/badge.svg)](https://github.com/pedromilla/fleet-energy-efficiency/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-0E5A5C)
![License: MIT](https://img.shields.io/badge/license-MIT-A4521B)

*[Versión en español](README.es.md)*

> **Personal cars, not a commercial fleet.** The Vehicle Energy Dataset follows 384 private cars
> in Ann Arbor (Michigan) for a year. The method carries over to a fleet; the electrification
> numbers do not (a delivery van drives longer, more regular days). No individual GPS trace is
> shown anywhere: only areas with 5+ trips of 3+ cars.

![Animated demo: the app maps fuel use by area, explains one trip's expected consumption step by step, ranks the cars whose driving adds fuel, and recomputes which cars an EV could replace as range and prices change.](reports/figures/demo.gif)

## TL;DR

<!-- results:tldr:start -->
- **Pain:** a car's fuel use depends on route, traffic, weather and the vehicle, not only on the driver; raw L/100 km blames whoever drives the hard routes and says nothing about which cars to electrify.
- **Model:** quantile LightGBM of each trip's expected consumption from physical features (VED, 32,552 trips of 384 cars). On later trips (Sep-Nov 2018) it is off by **0.88 L/100 km**, against 1.42 for the car's own average (38% less; 95% CI of the difference −0.63 to −0.46). SHAP splits each trip into route, weather, driving and vehicle.
- **Decision:** coach the 39 of 158 cars whose driving adds consumption with 95% confidence. Range is not the limit for these personal cars (median rated range needed: 83 km); an EV saves 44 USD per 1,000 km against a gasoline car but 7.7 against a hybrid, and on Michigan's 2018 grid would emit more CO2 than 34 of 77 hybrids: electrify gasoline cars first.
<!-- results:tldr:end -->

## Live demo

- **App (Streamlit Community Cloud):** https://energylens.streamlit.app/
- **Static backup (Quarto report on GitHub Pages):**
  https://pedromilla.github.io/fleet-energy-efficiency/

Both read precomputed results from `data/app/` (under 1 MB) and never train; the interface is in
Spanish. Deployment steps (in Spanish): [`docs/deploy.md`](docs/deploy.md).

### Using the demo (5 minutes, no expertise needed)

1. Read the **«Guía rápida»** (quick guide): the problem, why the approach pays off, key words.
2. **1. Dónde se gasta más** (where fuel goes): an H3 map of Ann Arbor by consumption, speed,
   idling or trips.
3. **2. Por qué este viaje** (why this trip): a waterfall from the fleet's expected consumption,
   through route, weather, driving and vehicle, to this trip's expected value and the actual one.
4. **3. A quién capacitar** (whom to coach): cars whose driving adds consumption, with 95%
   intervals.
5. **4. Qué autos electrificar** (which cars to electrify): change the EV's range, prices and the
   grid's emission factor; bubbles and savings are recomputed.
6. **5–6. Results and a commercial fleet:** the comparison with baselines, and how the method
   would apply to a real fleet.

## Data and license

| Source | License | Use |
|---|---|---|
| [Vehicle Energy Dataset (VED)](https://github.com/gsoh/VED), commit `6baa496` (G. S. Oh, D. J. LeBlanc, H. Peng, University of Michigan) | Apache 2.0 | Trip time series (speed every second, GPS, engine and battery signals, outside temperature); static vehicle data |
| EPA (fueleconomy.gov, GHG of a typical vehicle, eGRID2018), EIA (via FRED), BLS | U.S. public data | Assumptions of the electric replacement, each one cited |

Nov 2017 to Nov 2018: 384 cars (264 gasoline, 93 hybrids, 24 plug-in hybrids, 3 EVs), 32,552
trips and 167,954 km after the authors' de-identification. Files are pinned to their SHA-256.
Sources, checksums, physics, privacy and dictionary: [`data/README.md`](data/README.md). Paper:
Oh, LeBlanc and Peng, *IEEE Transactions on Intelligent Transportation Systems* (2020),
arXiv:1905.02081.

## Approach

```mermaid
flowchart LR
  A[VED samples<br/>per trip] --> B[Physics per trip: fuel from MAF,<br/>kinetic energy, idle, stops, temperature]
  A --> C[Privacy: 300 m trim,<br/>H3 cells with 5+ trips and 3+ cars]
  B --> D[Quantile LightGBM P10/P50/P90<br/>vs car average and linear]
  D --> E[Train Nov-Aug, test Sep-Nov;<br/>GroupKFold by car]
  E --> F[SHAP: route, weather,<br/>driving, vehicle]
  F --> G[Whom to coach]
  B --> H[Daily distance and cold factor<br/>vs EV range, prices, grid CO2]
  H --> I[Which cars to electrify]
```

1. **Physics** (`physics.py`): fuel per trip from the fuel rate or, when missing, from the mass
   air flow and fuel trims (the paper's Algorithm 1); positive kinetic energy per km with each
   car's weight; idle share, stops, outside temperature; quality filters.
2. **Privacy** (`privacy.py`): 300 m trimmed at both ends of every trip, H3 resolution 9 cells,
   published only with 5+ trips of 3+ cars.
3. **Model** (`model.py`): quantile LightGBM (P10, P50, P90) of L/100 km; trained on Nov-Aug,
   tested once on Sep-Nov; GroupKFold by car for unseen cars; TreeSHAP of P50 grouped into route
   and traffic, weather and time, driving, vehicle.
4. **Electrification** (`electrify.py`): share of each car's driving days that a 2018 Nissan
   Leaf covers, with a cold factor measured on VED's EVs; savings and CO2 per 1,000 km and per year.

## Results vs baseline

<!-- results:tables:start -->
### Later trips of known cars (3,157 trips, 201 cars, Sep-Nov 2018)

| Model | MAE (L/100 km) | MAPE | P10-P90 coverage (target 80%) | Interval width |
|---|--:|--:|--:|--:|
| **LightGBM quantile (P10/P50/P90)** | 0.88 | 10.9% | 74.1% | 2.59 |
| LightGBM, interval widened on Jul-Aug (conformal) | 0.88 | 10.9% | 84.9% | 3.20 |
| Baseline: the car's own average | 1.42 | 17.0% | 79.8% | 4.33 |
| Baseline: linear (distance, temperature, type) | 2.03 | 24.8% | 83.8% | 7.17 |

### Cars never seen (5-fold GroupKFold by car, training period)

| Model | MAE (L/100 km) | MAPE | P10-P90 coverage (target 80%) | Interval width |
|---|--:|--:|--:|--:|
| **LightGBM quantile (P10/P50/P90)** | 1.19 | 13.2% | 63.3% | 2.65 |
| Baseline: vehicle-type average | 2.32 | 25.6% | 79.9% | 6.98 |
| Baseline: linear (distance, temperature, type) | 2.29 | 25.3% | 79.8% | 7.17 |

### Electric replacement (medians, default assumptions, scaled distances)

| Type | Cars | Suitable (95% of days) | Saving, USD/1,000 km | CO2 avoided, kg/1,000 km | EV emits more CO2 |
|---|--:|--:|--:|--:|--:|
| Gasoline (ICE) | 165 | 164 | 44.1 | 129.4 | 0 |
| Hybrid (HEV) | 77 | 77 | 7.7 | 5.1 | 34 |
<!-- results:tables:end -->

Full reports: [`reports/model.md`](reports/model.md),
[`reports/electrification.md`](reports/electrification.md) and the
[model card](reports/model_card.md).

**What the numbers mean.** The model beats the car's own average because it knows the route,
the weather and the driving of each trip; for a car it never saw it still halves the error of the
simple baselines. The raw P10-P90 interval covered fewer trips than promised (74%); widening it
with a margin calibrated on July and August brings it to 85%. That margin was added after seeing
the test result, and both figures are reported.

## Reproduce

```bash
make setup     # Python 3.11/3.12
make data      # download VED (~176 MB, checksums) and build the trip table (~3 GB extracted)
make features  # physics per trip and the private H3 cells
make train     # quantile model, baselines and SHAP
make evaluate  # electric replacement, app tables and generated docs
make figures   # PNG charts for the README (needs Chrome or Chromium)
make report    # static Quarto backup in report/_site (needs Quarto)
make app       # Streamlit app on data/app/
make test lint
```

`make all` runs data, features, train and evaluate. Seeds are fixed (42).

## Limitations, bias and ethics

- **Personal cars, one city:** short urban days and an Ann Arbor geofence; trips outside it are
  missing, so the share of days an EV covers is an upper bound.
- **Driver vs car:** VED does not say who drives; "driving" is measured per car and also reflects
  traffic. Coaching decisions need driver-level data and a before/after measurement.
- **Trimmed distances:** de-identification removed about 70% of the paper's mileage; annual
  savings at observed distances are a floor, which is why savings are also given per 1,000 km.
- **Assumptions:** 2018 prices and grid factors for Michigan; usable range and decision
  thresholds are labelled assumptions, and all of them are editable in the app.
- **Privacy:** GPS traces are personal data even when de-identified; the app and the reports
  publish only aggregated H3 cells; the versioned trip table holds no coordinates, only date and hour.

## Next steps

- Driver-level attribution and a before/after test of coaching on a real fleet.
- Route-level electrification for fleets with fixed routes, plus total cost of ownership.
- Clusters of driving style (HDBSCAN) to target coaching content.

Code under the [MIT License](LICENSE) © Pedro Milla. Data keeps its original license
(VED: Apache 2.0).
