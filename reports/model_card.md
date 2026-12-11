# Model card — EnergyLens

## Intended use

- **User:** a fleet manager.
- **Decision supported:** which vehicles' driving to coach (driving adds consumption beyond what
  route, traffic, weather and the vehicle explain) and which vehicles an EV could replace.
- **Out of scope:** judging individual people (VED does not identify drivers), predicting the
  consumption of a single future trip for billing, or electrification decisions for a commercial
  fleet without its own daily distances and costs.

## Data

- **Source:** Vehicle Energy Dataset (VED, University of Michigan, Apache 2.0), pinned commit and
  SHA-256; see [`data/README.md`](../data/README.md).
- **Period and coverage:** Nov 2017 to Nov 2018; 384 personal cars in Ann Arbor, mostly gasoline
  and hybrids; trips trimmed by the authors' de-identification (a geofence and fogged ends).
- **Target:** L/100 km per trip, from the fuel rate or from the mass air flow and fuel trims
  (Algorithm 1 of the VED paper); quality filters in `data/README.md`.
- **Synthetic components:** none. Assumptions of the electric replacement are cited or labelled.

## Evaluation

- **Validation scheme:** train on trips up to 31 Aug 2018 and test once on Sep-Nov 2018
  (temporal); 5-fold GroupKFold by car on the training period for unseen cars. Features describe
  the trip itself and the car's static data; no target encoding of the car.
- **Baselines:** the car's own average L/100 km in training; the vehicle-type average (unseen
  cars); a linear model on distance, temperature and type.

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

Produced by `make train` and `make evaluate`; the paired difference with the car's average uses a
bootstrap over cars.

## Explanations

TreeSHAP of the P50 model, grouped into route and traffic, weather and time, driving and vehicle.
Base value plus contributions equals the P50 of each trip. The driving contribution per car (mean
over its test trips, with a standard error) is the coaching signal; it is flagged only when its
95% interval is above zero.

## Limitations

- The P10-P90 interval covered 74% of test trips before a conformal margin calibrated on July and
  August (85% after); the margin was chosen after seeing the test result.
- "Driving" mixes driving style with traffic (accelerations), and a car may have several drivers.
- Personal cars in one city: electrification results (range is never the limit) do not transfer
  to commercial fleets; trips outside the geofence are missing.
- Fuel from MAF depends on an assumed E10 density (0.745 kg/L, a labelled assumption).

## Bias and ethics

- No driver identity is available or inferred; outputs are per car.
- GPS traces are personal data: only H3 cells with 5+ trips of 3+ cars are published, after
  trimming 300 m at both ends of each trip; versioned tables hold no coordinates of trips.
- Coaching should be offered as support with a before/after measurement, not used to sanction.
