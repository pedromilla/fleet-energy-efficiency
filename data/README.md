# Data

## Layout

| Folder | In git | Content |
|---|---|---|
| `raw/` | no | The four VED files as downloaded (about 176 MB), each checked against its SHA-256. |
| `interim/` | no | Weekly CSVs extracted from the archives (3.2 GB) and `samples.parquet`: every sample **with GPS coordinates**. Never versioned or published. |
| `processed/` | no | `trips.parquet` and `vehicles.parquet` (`make data`): no coordinates. |
| `app/` | **yes** (< 5 MB total) | Precomputed artifacts the app reads (step 6.6). |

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

## Privacy

Even after the authors' de-identification, GPS traces are personal data. In this project:

- coordinates exist only in `data/raw/` and `data/interim/` (both git-ignored);
- `processed/trips.parquet` and every published artifact have no coordinates;
- step 6.3 trims a further 300 m at the start and end of every trip and aggregates positions into
  H3 hexagons with at least 5 trips; no individual trace is ever shown.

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

Contracts live in `src/energylens/schemas.py` (pandera on Polars).

## Synthetic data and assumptions

- No synthetic data; `app/demo.parquet` is the template's demo table until step 6.6.
