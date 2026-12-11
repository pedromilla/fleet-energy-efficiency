# Data

## Layout

| Folder | In git | Content |
|---|---|---|
| `raw/` | no | The four VED files as downloaded (about 176 MB), each checked against its SHA-256. |
| `interim/` | no | Weekly CSVs extracted from the archives (3.2 GB) and `samples.parquet`: every sample **with GPS coordinates**. Never versioned or published. |
| `processed/` | no | `trips.parquet` and `vehicles.parquet` (`make data`), features, H3 cells, predictions and electrification tables: no coordinates. |
| `app/` | **yes** (0.66 MB) | Tables the app and the static report read (`make evaluate`); see below. |

## Source and license

| Dataset | Source | License |
|---|---|---|
| VED — Vehicle Energy Dataset (G. S. Oh, D. J. LeBlanc, H. Peng, University of Michigan) | <https://github.com/gsoh/VED>, commit `6baa4963782d515a67d32a5490bd5d11f5d9bf0d` (2022-01-26) | Apache License 2.0 |

Paper: G. S. Oh, D. J. LeBlanc and H. Peng, "Vehicle Energy Dataset (VED), A Large-scale Dataset
for Vehicle Energy Consumption Research", *IEEE Transactions on Intelligent Transportation
Systems* (2020), <https://doi.org/10.1109/TITS.2020.3035596>; preprint arXiv:1905.02081.

### Files and checksums

The repository publishes no checksums: the files are downloaded from the pinned commit and their
SHA-256 (computed on the first download, 2026-12-10) are pinned in `src/energylens/ingest.py`;
`make data` fails on a mismatch.

| File | Size | SHA-256 |
|---|--:|---|
| `VED_DynamicData_Part1.7z` (22 weekly CSVs, 2017-11-01 to 2018-04-03) | 82.7 MB | `44d53754fd39e196171ec09f123604375d0248d5c06a97d6695ef0e22a948c61` |
| `VED_DynamicData_Part2.7z` (32 weekly CSVs, 2018-04-04 to 2018-11-13) | 93.7 MB | `a235c894e619a9e06b6c28c6e68593e26f4b168265cd2c45a0f3a43e646bc701` |
| `VED_Static_Data_ICE&HEV.xlsx` | 21 KB | `addb23d937ef7d943620755f478cc5a24316a7d61dee232ffbfd9b6e50986dae` |
| `VED_Static_Data_PHEV&EV.xlsx` | 10 KB | `e0f2b4d7a360074c17fd00068d8d8bf898f0e650f0cdda43c7e10883f6bf9340` |

## Attribution

Data: Vehicle Energy Dataset by G. S. Oh, D. J. LeBlanc and H. Peng (University of Michigan),
Apache License 2.0. This project converts the CSVs to Parquet, renames columns to snake_case and
aggregates samples into trips; it does not change any recorded value.

## What the data is (and is not)

- **Personal cars, not a commercial fleet:** 384 privately owned vehicles in Ann Arbor, Michigan,
  driving from November 2017 to November 2018, recorded by OBD-II loggers.
- **Already de-identified by the authors** (paper, Section III): random masking of the start and
  end of each trip, a rectangular geofence around Ann Arbor, and trimming every trip to the
  stretch between its first and last major intersection. Vehicle make, model, year and exact
  weight are suppressed or generalized.
- **Sampling** (paper, Table II): speed every 1 s, GPS 3 s, engine RPM and MAF 2 s, fuel rate and
  absolute load 5 s, outside air temperature 60 s, battery current 1 s and voltage 5 s. Fuel rate
  is almost never available for ICE vehicles and HEVs (0.3 %); MAF is; battery signals exist only
  for PHEVs and EVs (not for HEVs).

Counts after `make data`:

| Vehicle type | Vehicles | Trips | Distance (km) |
|---|--:|--:|--:|
| ICE | 264 | 18,936 | 95,382 |
| HEV | 93 | 9,507 | 49,571 |
| PHEV | 24 | 3,605 | 20,660 |
| EV | 3 | 504 | 2,342 |
| **Total** | **384** | **32,552** | **167,954** (104,362 miles) |

**Differences with the paper.** The paper reports 383 vehicles (92 HEVs), 32,940 trips and
373,964 miles. The published static files list 384 vehicles (93 HEVs) with no duplicated id. The
published trips are much shorter (mean 5.2 km against 11.4 miles in the paper's Fig. 2) because
of the de-identification trimming, so the distance here covers about 28 % of the paper's figure,
which describes the data before trimming. Distances in this project are those of the published
trajectories.

## Per-trip table

Distance integrates speed over time with the trapezoidal rule between consecutive samples with a
speed value; steps longer than 10 s (0.17 % of steps, logger dropouts) are not integrated and are
counted in `gaps` (integrating them would add 5 % to the total distance).

## Physical features per trip (`make features`)

`src/energylens/physics.py` computes, for every trip, from the samples:

| Feature | Method |
|---|---|
| Fuel (g) | The paper's Algorithm 1 (Section II-C): Fuel Rate when reported, else MAF × (1 + STFT/100 + LTFT/100) / AFR, else MAF estimated as absolute load/100 × air density × displacement × RPM/120. One source per trip, chosen in that order, so engine samples of a MAF trip are never counted twice. Fuel trims average the two banks and are carried forward within the trip. |
| Battery energy (kWh) | Consumption = −voltage × current (current < 0 when discharging; voltage carried forward between its 5 s samples): gross discharge, regeneration and net energy. |
| Positive kinetic energy (kJ/km) | Σ ½ m (v²ᵢ₊₁ − v²ᵢ)⁺ per km, m from the generalized weight (class median for the 16 vehicles without it, flagged); speed smoothed over 3 samples because it has 1 km/h resolution. Also `pke_per_km`, the same without mass. |
| Idle share | Time at 0 km/h over integrated time. |
| Stops per km | Times the vehicle reached 0 km/h after moving at 10 km/h or more. |
| Outside temperature (°C) | The vehicle's own mean; otherwise the median of all reporting vehicles in the same hour (`fleet_hour`) or day (`fleet_day`). |

Every signal is integrated over the time to its next sample; steps longer than 10 s are not.

### Constants and assumptions (`src/energylens/constants.py`)

| Value | Source |
|---|---|
| Air-fuel ratio 14.08 (E10) | Oh et al. 2020, Section II-C |
| Air density 1.225 kg/m³ | U.S. Standard Atmosphere 1976, sea level, 15 °C; only for the load-and-RPM method |
| **Assumption:** E10 density 0.745 kg/L | No official source found; non-official references give 0.73 to 0.76 kg/L. Only turns Fuel Rate (L/h, PHEV trips) into mass and grams into L/100 km for display; fuel mass from MAF does not use it. A density 2 % off scales every L/100 km figure by 2 % and changes no comparison between trips. |
| Gasoline/E10 lower heating value 112,114–116,090 Btu/gal; electricity 3,414 Btu/kWh | U.S. DOE Alternative Fuels Data Center, Fuel Properties Comparison (GREET 2019); used in step 6.5 |

### Quality flags

| Flag | Condition |
|---|---|
| `valid_base` | ≥ 1 km, ≥ 120 s, speed integrated over ≥ 80 % of the duration |
| `valid_fuel` | `valid_base`, ICE or HEV, fuel signal over ≥ 80 % of the duration, 1 to 40 L/100 km |
| `valid_elec` | `valid_base`, EV, battery signal over ≥ 80 % of the duration, 5 to 60 kWh/100 km |

PHEVs mix fuel and electricity in the same trip; they are analyzed in step 6.5.

| Type | Trips | `valid_base` | Valid target | Median |
|---|--:|--:|--:|--:|
| ICE | 18,936 | 16,429 | 15,275 (fuel) | 10.5 L/100 km (22.4 mpg) |
| HEV | 9,507 | 6,915 | 6,868 (fuel) | 5.6 L/100 km (42.2 mpg) |
| PHEV | 3,605 | 3,186 | — | — |
| EV | 504 | 433 | 426 (electricity) | 14.7 kWh/100 km |

Fuel sources: MAF 26,286 trips, load and RPM 3,079, Fuel Rate 1,357, none 1,830 (EVs and trips
without engine signals). Temperature: own 17,835, fleet hour 10,152, fleet day 4,565.

### Checks against the paper

- **Temperature:** median mpg of valid ICE and HEV trips with their own temperature is lowest at
  −10 to −5 °C (25.0) and highest at 15 to 25 °C (30.2), and falls again above 30 °C; the paper
  finds its minimum at −8 °C and maximum at 20 °C (Fig. 8).
- **Speed:** ICE consumption falls from 17.8 L/100 km (mean speed 10–20 km/h) to about 8.3 L/100 km
  (70–80 km/h), the urban-versus-highway pattern of the paper (Section IV-A).
- **HEV vs ICE:** 42.2 against 22.4 mpg per trip (1.9 times); the paper reports 2.9 times on an
  urban road near signals, a harder setting for ICE vehicles.
- **Method bias:** ICE trips estimated from load and RPM have a higher median (12.2 L/100 km) than
  MAF trips (10.2) at similar speeds. Each vehicle uses one method, so method and vehicle cannot
  be separated; `fuel_source` is kept as a model input.

`processed/trip_features.parquet` adds to the trip table: `fuel_source`, `fuel_g`,
`fuel_g_per_km`, `fuel_l_100km`, `fuel_coverage`; `elec_out_kwh`, `elec_regen_kwh`,
`elec_net_kwh`, `elec_kwh_100km`, `elec_coverage`, `hvac_kw_mean`; `mass_kg`, `weight_imputed`,
`pke_per_km`, `kinetic_kj_per_km`, `moving_time_s`, `idle_share`, `stops`, `stops_per_km`,
`speed_coverage`; `oat_c`, `oat_source`; `valid_base`, `valid_fuel`, `valid_elec`.

## Expected consumption model (`make train`)

`src/energylens/model.py`, full results in [`reports/model.md`](../reports/model.md). Target:
L/100 km of valid ICE and HEV trips. Inputs, in four groups: route and traffic (distance, mean
speed, stops per km, idle share), weather and time (outside temperature, hour, weekday), driving
dynamics (kinetic energy per km, its mass-free version, top speed) and vehicle (type, class,
mass, displacement, fuel source). Test: trips from 2018-09-01 (3,157 trips, 201 vehicles),
trained on 18,986 earlier ones.

| Model | MAE (L/100 km) | P10–P90 coverage |
|---|--:|--:|
| LightGBM quantile | 0.88 | 74.1 % (raw), 84.9 % (conformal) |
| Baseline: vehicle average | 1.42 | 79.8 % |
| Baseline: linear (distance, temperature, type) | 2.03 | 83.8 % |

`processed/predictions_test.parquet`: test trips with the actual `fuel_l_100km`, `p10`, `p50`,
`p90` (conformal interval), the SHAP base value (`shap_base`), group contributions
(`shap_route_traffic`, `shap_weather_time`, `shap_driving`, `shap_vehicle`) and per-feature
contributions (`shapf_*`); base + contributions = `p50`.
`processed/vehicle_efficiency.parquet`: vehicles with 5+ test trips: actual and expected mean,
`excess` (actual − expected), `driving` (mean driving-dynamics contribution) with its standard
error, and `review` (driving contribution above zero with 95 % confidence).

## Electric replacement (`make evaluate`)

`src/energylens/electrify.py` asks, for each ICE and HEV vehicle with 20+ driving days and 5+
valid fuel trips (242 vehicles), on what share of its days a reference EV would have
had enough range, and what it would save. A driving day is the sum of the vehicle's published trip
distances on a calendar date. A day is covered when its distance fits in the EV's effective
range: rated range × usable share, divided by the cold factor when that is above 1.

| Assumption | Value | Source |
|---|--:|---|
| Reference EV range | 243 km (151 mi) | U.S. EPA via fueleconomy.gov, 2018 Nissan Leaf (the VED EVs are 2013 Leafs) |
| EV consumption from the wall | 18.6 kWh/100 km (30 kWh/100 mi) | Same |
| Usable share of the range | 80 % | **Assumption** (buffer and battery ageing) |
| Gasoline | 2.596 USD/gal | EIA, regular, PADD II Midwest, 2018 average (FRED `GASREGMWA`) |
| Electricity | 0.150 USD/kWh | U.S. BLS, Average Energy Prices, Detroit area, November 2018 |
| Gasoline CO2 | 8,887 g/gal | U.S. EPA, tailpipe emissions of a typical passenger vehicle |
| Grid CO2 | 1,312.6 lb/MWh + 4.88 % losses | U.S. EPA eGRID2018, subregion RFCM (RFC Michigan), total output rate |
| Suitable / occasional charging | 95 % / 80 % of days | **Assumption** (decision rule) |

All of them are fields of `Assumptions`; the app (step 6.6) changes them and calls `evaluate()`
on the stored tables, without retraining anything.

- **Cold factor** from VED's three EVs: median kWh/100 km per 5 °C bin over the overall median (bins
  with 15+ trips), interpolated between bin centres and flat beyond them. It goes from 1.73 at -10
  to -5 °C to about 0.8 above 20 °C. It scales the EV's energy every day and shortens its range on
  cold days.

- **Two distance scenarios.** De-identification trimmed the published trips: the paper's mileage
  (Table I) is 3.60× the published one for ICE and
  3.58× for HEV. Coverage is computed with distances as published and
  scaled by that ratio. Both still overstate it: VED only keeps driving inside Ann Arbor, so the
  long trips that would exhaust a battery are not in the data.
- **Savings per 1,000 km** depend only on each vehicle's measured median L/100 km and the
  assumptions; **per year** they also depend on the distance, and VED's observed distance
  (median 1,850 km/year: only Ann Arbor, only logged days) is a lower bound.
  `annual_km` replaces it. Purchase, maintenance and charger costs are left out.

Result: the median share of days covered is 100 % in both scenarios; 241 of 242 vehicles are suitable
with scaled distances (242 with published ones). The rated range that would cover 95 % of days has a
median of 83 km (90th percentile 127 km). For these personal cars range does not decide; consumption
does: median savings of 44.1 USD and 129 kg CO2 per 1,000 km for ICE, but 7.7 USD and 5 kg for HEV,
and on the 2018 Michigan grid an EV would emit more CO2 than 34 of the 77 hybrids. Full table:
`reports/electrification.md`.

`processed/vehicle_days.parquet`: `veh_id`, `vehicle_type`, `date`, `km` (published), `trips`,
`oat_c` (mean over the day's trips). `processed/vehicle_fuel.parquet`: ICE/HEV vehicles with
`fuel_trips` and median `l_100km`. `processed/electrification.parquet`: one row per evaluated
vehicle: `days`, `span_days`, `km` (scenario), `coverage`, `coverage_published`, `p95_day_km`,
`range_needed_km`, costs and CO2 per 1,000 km (`fuel_usd_1000km`, `ev_usd_1000km`,
`co2_fuel_kg_1000km`, `co2_ev_kg_1000km`, `savings_usd_1000km`, `co2_saved_kg_1000km`),
`km_year`, `savings_usd_year`, `co2_saved_kg_year` and `category`.

## Privacy

Even after the authors' de-identification, GPS traces are personal data. In this project:

- coordinates exist only in `data/raw/` and `data/interim/` (both git-ignored); the trip tables
  have none;
- `make features` writes the only spatial table, `processed/h3_cells.parquet`
  (`src/energylens/privacy.py`):
  1. **Trim:** the first and last 300 m of every trip are dropped (distance from integrated
     speed); 32,026 of 32,552 trips keep samples and 88 % of the distance remains.
  2. **Aggregate:** the remaining samples go into H3 hexagons of resolution 9 (edges about
     200 m, shorter than the trim, so the cells where trips start and end drop out).
  3. **Suppress:** a cell is published only with at least **5 trips from at least 3 vehicles**
     (the spec asks for 5 trips; the vehicle minimum keeps one car's repeated route out); its
     fuel figure needs the same minimums among trips with a valid fuel target.
- Result: 925 of 1,078 cells published (99.9 % of the remaining distance), 864 with a fuel
  figure; the median cell has 357 trips from 74 vehicles. The contract
  (`schemas.cells_schema`) rejects any cell below the minimums.
- The table has the H3 index and the hexagon's center, never a sample's position or time; no
  individual trace is ever shown.

`processed/h3_cells.parquet`: one row per published cell.

| Column | Type | Unit | Description |
|---|---|---|---|
| `cell` | str | — | H3 index, resolution 9. |
| `lat`, `lon` | float | degrees | Center of the hexagon. |
| `trips`, `vehicles` | int | count | Distinct trips and vehicles with samples in the cell (after trimming). |
| `distance_km`, `time_h` | float | km, h | Distance and time driven in the cell. |
| `speed_kmh` | float | km/h | `distance_km / time_h`. |
| `idle_share` | float | share | Time at 0 km/h. |
| `fuel_trips`, `fuel_vehicles` | int | count | Trips and vehicles with a valid fuel target in the cell. |
| `fuel_l_100km` | float | L/100 km | Fuel of those trips in the cell over their distance in the cell (assumed density); null below the minimums. |

## Data dictionary

`processed/vehicles.parquet`: one row per vehicle.

| Column | Type | Description |
|---|---|---|
| `veh_id` | int | Anonymous vehicle id. |
| `vehicle_type` | str | `ICE`, `HEV`, `PHEV` or `EV`. |
| `vehicle_class` | str | Generalized class (`Car`, `SUV`, `Pick-up Truck`, …). |
| `engine` | str | Engine configuration and displacement as published (e.g. `4-FI 2.0L T/C`). |
| `transmission`, `drive_wheels` | str | As published; null where the source says `NO DATA`. |
| `weight_lb` | float | Generalized weight in pounds (rounded by the authors); null for 16 vehicles with `NO DATA`. |
| `displacement_l` | float | Engine displacement parsed from `engine` (liters); null for the 3 EVs. |

`processed/trips.parquet`: one row per (`veh_id`, `trip`).

| Column | Type | Unit | Description |
|---|---|---|---|
| `veh_id`, `trip` | int | — | Vehicle and trip ids (unique pair). |
| `start_day` | float | days | VED `DayNum` of the first sample (1 = 2017-11-01 00:00). |
| `start_time` | datetime | — | `start_day` as a timestamp (local time, as published). |
| `duration_s` | float | s | Last minus first timestamp. |
| `samples` | int | rows | Samples in the trip. |
| `distance_km` | float | km | Integrated speed (see above). |
| `speed_mean_kmh`, `speed_max_kmh` | float | km/h | Over samples with a speed value. |
| `gaps` | int | count | Speed steps longer than 10 s, not integrated. |
| `has_fuel_rate`, `has_maf`, `has_hv` | float | share | Share of samples with fuel rate, MAF, and battery current and voltage. |
| `oat_mean_c` | float | °C | Mean outside air temperature (null when not reported). |
| `vehicle_type`, `vehicle_class`, `weight_lb`, `displacement_l` | — | — | From `vehicles.parquet`. |

`interim/samples.parquet` (not versioned): every VED column with snake_case names: `day_num`,
`veh_id`, `trip`, `timestamp_ms`, `lat`, `lon`, `speed_kmh`, `maf_gs`, `rpm`, `abs_load_pct`,
`oat_c`, `fuel_rate_lh`, `ac_power_kw`, `ac_power_w`, `heater_power_w`, `hv_current_a` (positive
charging, negative discharging), `hv_soc_pct`, `hv_voltage_v`, `stft_b1`, `stft_b2`, `ltft_b1`,
`ltft_b2`.

`app/` (versioned, written by `src/energylens/app_data.py`; the app never trains):

| File | Rows | Content |
|---|--:|---|
| `cells.parquet` | 925 | The published H3 cells (`processed/h3_cells.parquet`, checked against the privacy contract) plus `boundary_lat` and `boundary_lon`, the hexagon outline for the static map. |
| `trips.parquet` | 3,157 | Test trips: `trip_id` (1 to n by start time), `date`, `hour`, `veh_id`, type and class, `distance_km`, `oat_c`, `speed_mean_kmh`, `stops_per_km`, `idle_share`, `kinetic_kj_per_km`, actual `fuel_l_100km`, `p10`, `p50`, `p90` and every `shap_*` and `shapf_*` column. No coordinates and no exact start time. |
| `coaching.parquet` | 158 | `processed/vehicle_efficiency.parquet`. |
| `vehicle_days.parquet`, `vehicle_fuel.parquet` | 24,033 and 301 | As in `processed/`; the app recomputes the electric replacement from them. |
| `metrics.json` | — | Data counts, model metrics, electrification report, privacy rules, SHAP groups and the default assumptions. |

Contracts live in `src/energylens/schemas.py` (pandera on Polars).

## Synthetic data and assumptions

- No synthetic data.
- The electrification assumptions without a source (usable share of the range, suitability
  thresholds) are labelled **Assumption** above and editable.
