"""Download and read the Vehicle Energy Dataset (VED, Apache 2.0) into a per-trip table (step 6.1).

Files come from github.com/gsoh/VED at a pinned commit; their SHA-256 were computed on the first
download (the authors publish none). The weekly CSVs (3.2 GB) are extracted from the two .7z
archives with py7zr and read lazily with Polars.

Privacy: the samples keep latitude and longitude, so they stay in data/interim/ (not versioned).
The trip table written to data/processed/ has no coordinates.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import polars as pl

from energylens.config import INTERIM, PROCESSED, RAW
from energylens.io import download

log = logging.getLogger(__name__)

COMMIT = "6baa4963782d515a67d32a5490bd5d11f5d9bf0d"
BASE_URL = f"https://raw.githubusercontent.com/gsoh/VED/{COMMIT}/Data/"
FILES = {
    "VED_Static_Data_ICE&HEV.xlsx": "addb23d937ef7d943620755f478cc5a24316a7d61dee232ffbfd9b6e50986dae",
    "VED_Static_Data_PHEV&EV.xlsx": "e0f2b4d7a360074c17fd00068d8d8bf898f0e650f0cdda43c7e10883f6bf9340",
    "VED_DynamicData_Part1.7z": "44d53754fd39e196171ec09f123604375d0248d5c06a97d6695ef0e22a948c61",
    "VED_DynamicData_Part2.7z": "a235c894e619a9e06b6c28c6e68593e26f4b168265cd2c45a0f3a43e646bc701",
}
DAY_ONE = datetime(2017, 11, 1)  # DayNum 1 = 2017-11-01 00:00 (VED README)
SAMPLES_FILE = "samples.parquet"
TRIPS_FILE = "trips.parquet"
VEHICLES_FILE = "vehicles.parquet"
MAX_GAP_S = 10.0  # speed is sampled every second; longer gaps are not integrated

COLUMNS = {
    "DayNum": ("day_num", pl.Float64),
    "VehId": ("veh_id", pl.Int32),
    "Trip": ("trip", pl.Int32),
    "Timestamp(ms)": ("timestamp_ms", pl.Int64),
    "Latitude[deg]": ("lat", pl.Float64),
    "Longitude[deg]": ("lon", pl.Float64),
    "Vehicle Speed[km/h]": ("speed_kmh", pl.Float32),
    "MAF[g/sec]": ("maf_gs", pl.Float32),
    "Engine RPM[RPM]": ("rpm", pl.Float32),
    "Absolute Load[%]": ("abs_load_pct", pl.Float32),
    "OAT[DegC]": ("oat_c", pl.Float32),
    "Fuel Rate[L/hr]": ("fuel_rate_lh", pl.Float32),
    "Air Conditioning Power[kW]": ("ac_power_kw", pl.Float32),
    "Air Conditioning Power[Watts]": ("ac_power_w", pl.Float32),
    "Heater Power[Watts]": ("heater_power_w", pl.Float32),
    "HV Battery Current[A]": ("hv_current_a", pl.Float32),
    "HV Battery SOC[%]": ("hv_soc_pct", pl.Float32),
    "HV Battery Voltage[V]": ("hv_voltage_v", pl.Float32),
    "Short Term Fuel Trim Bank 1[%]": ("stft_b1", pl.Float32),
    "Short Term Fuel Trim Bank 2[%]": ("stft_b2", pl.Float32),
    "Long Term Fuel Trim Bank 1[%]": ("ltft_b1", pl.Float32),
    "Long Term Fuel Trim Bank 2[%]": ("ltft_b2", pl.Float32),
}


def fetch(raw_dir: Path = RAW) -> dict[str, Path]:
    """Download the four files (or reuse them when the checksum matches)."""
    return {
        name: download(
            BASE_URL + name.replace("&", "%26"), raw_dir / name, sha256=sha, timeout=1800
        )
        for name, sha in FILES.items()
    }


def extract(archives: list[Path], out_dir: Path) -> list[Path]:
    """Extract the weekly CSVs (skipped when every file is already there)."""
    import py7zr

    out_dir.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        with py7zr.SevenZipFile(archive) as z:
            names = z.getnames()
            if all((out_dir / n).exists() for n in names):
                continue
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(out_dir)
    return sorted(out_dir.glob("VED_*_week.csv"))


def scan_samples(csvs: list[Path]) -> pl.LazyFrame:
    """All weekly CSVs as one typed lazy frame with snake_case columns."""
    schema = {raw: dtype for raw, (_, dtype) in COLUMNS.items()}
    lf = pl.scan_csv(csvs, schema_overrides=schema, null_values=["NaN", ""])
    return lf.select([pl.col(raw).alias(name) for raw, (name, _) in COLUMNS.items()]).with_columns(
        [pl.col(name).fill_nan(None) for raw, (name, dtype) in COLUMNS.items() if dtype.is_float()]
    )


def parse_displacement(engine: pl.Expr) -> pl.Expr:
    """Engine displacement in liters from texts such as '4-FI 2.0L T/C' (null for electric)."""
    return engine.str.extract(r"(\d+(?:\.\d+)?)\s*L\b", 1).cast(pl.Float32)


def read_vehicles(ice_hev: Path, phev_ev: Path) -> pl.DataFrame:
    """Static data of the fleet: type, class, engine, displacement and generalized weight."""
    import pandas as pd

    frames = []
    for path in (ice_hev, phev_ev):
        df = pd.read_excel(path).rename(columns={"EngineType": "Vehicle Type"})
        frames.append(pl.from_pandas(df.astype({c: str for c in df.columns if c != "VehId"})))
    raw = pl.concat(frames)
    return (
        raw.select(
            pl.col("VehId").cast(pl.Int32).alias("veh_id"),
            pl.col("Vehicle Type").str.strip_chars().alias("vehicle_type"),
            pl.col("Vehicle Class").str.strip_chars().alias("vehicle_class"),
            pl.col("Engine Configuration & Displacement").str.strip_chars().alias("engine"),
            pl.col("Transmission").str.strip_chars().replace("NO DATA", None).alias("transmission"),
            pl.col("Drive Wheels").str.strip_chars().replace("NO DATA", None).alias("drive_wheels"),
            pl.col("Generalized_Weight")
            .cast(pl.String)
            .str.strip_chars()
            .cast(pl.Float32, strict=False)
            .alias("weight_lb"),
        )
        .with_columns(displacement_l=parse_displacement(pl.col("engine")))
        .unique("veh_id", keep="first")
        .sort("veh_id")
    )


def trip_table(samples: pl.LazyFrame, vehicles: pl.DataFrame) -> pl.DataFrame:
    """One row per (vehicle, trip): time, duration, distance by integrating speed, signal
    availability and the vehicle's static data. No coordinates."""
    speed = (
        samples.filter(pl.col("speed_kmh").is_not_null())
        .select("veh_id", "trip", "timestamp_ms", "speed_kmh")
        .sort("veh_id", "trip", "timestamp_ms")
    )
    dt = pl.col("timestamp_ms").diff().over("veh_id", "trip") / 1000.0
    v_mean = (pl.col("speed_kmh") + pl.col("speed_kmh").shift(1).over("veh_id", "trip")) / 2
    step = speed.with_columns(dt=dt, v_mean=v_mean).with_columns(
        dist_km=pl.when(pl.col("dt") <= MAX_GAP_S).then(pl.col("v_mean") * pl.col("dt") / 3600.0),
        gap=(pl.col("dt") > MAX_GAP_S),
    )
    motion = step.group_by("veh_id", "trip").agg(
        distance_km=pl.col("dist_km").sum(),
        speed_mean_kmh=pl.col("speed_kmh").mean(),
        speed_max_kmh=pl.col("speed_kmh").max(),
        gaps=pl.col("gap").sum().cast(pl.Int32),
    )
    base = samples.group_by("veh_id", "trip").agg(
        start_day=pl.col("day_num").min(),
        duration_s=(pl.col("timestamp_ms").max() - pl.col("timestamp_ms").min()) / 1000.0,
        samples=pl.len().cast(pl.Int32),
        has_fuel_rate=pl.col("fuel_rate_lh").is_not_null().mean(),
        has_maf=pl.col("maf_gs").is_not_null().mean(),
        has_hv=(pl.col("hv_current_a").is_not_null() & pl.col("hv_voltage_v").is_not_null()).mean(),
        oat_mean_c=pl.col("oat_c").mean(),
    )
    trips = base.join(motion, on=["veh_id", "trip"], how="left").collect(engine="streaming")
    start = pl.lit(DAY_ONE) + pl.duration(
        milliseconds=((pl.col("start_day") - 1) * 86_400_000).round().cast(pl.Int64)
    )
    return (
        trips.with_columns(start_time=start)
        .join(
            vehicles.select(
                "veh_id", "vehicle_type", "vehicle_class", "weight_lb", "displacement_l"
            ),
            on="veh_id",
            how="left",
        )
        .sort("veh_id", "trip")
    )


def summarize(trips: pl.DataFrame, vehicles: pl.DataFrame) -> dict[str, object]:
    by_type = (
        trips.group_by("vehicle_type")
        .agg(vehicles=pl.col("veh_id").n_unique(), trips=pl.len(), km=pl.col("distance_km").sum())
        .sort("vehicle_type")
    )
    return {
        "vehicles_static": vehicles.height,
        "vehicles_with_trips": trips["veh_id"].n_unique(),
        "trips": trips.height,
        "distance_km": float(trips["distance_km"].sum()),
        "distance_miles": float(trips["distance_km"].sum() / 1.609344),
        "first_trip": str(trips["start_time"].min()),
        "last_trip": str(trips["start_time"].max()),
        "by_type": {
            r["vehicle_type"]: {k: r[k] for k in ("vehicles", "trips", "km")}
            for r in by_type.iter_rows(named=True)
        },
    }


def run(raw_dir: Path = RAW, interim_dir: Path = INTERIM, processed_dir: Path = PROCESSED) -> dict:
    """Download, extract, write samples (interim, with GPS) and the trip table (processed)."""
    from energylens.schemas import TRIPS_SCHEMA, VEHICLES_SCHEMA

    paths = fetch(raw_dir)
    csvs = extract(
        [paths["VED_DynamicData_Part1.7z"], paths["VED_DynamicData_Part2.7z"]], interim_dir / "ved"
    )
    samples_path = interim_dir / SAMPLES_FILE
    scan_samples(csvs).sink_parquet(samples_path)
    vehicles = VEHICLES_SCHEMA.validate(
        read_vehicles(paths["VED_Static_Data_ICE&HEV.xlsx"], paths["VED_Static_Data_PHEV&EV.xlsx"])
    )
    trips = TRIPS_SCHEMA.validate(trip_table(pl.scan_parquet(samples_path), vehicles))
    processed_dir.mkdir(parents=True, exist_ok=True)
    vehicles.write_parquet(processed_dir / VEHICLES_FILE)
    trips.write_parquet(processed_dir / TRIPS_FILE)
    summary = summarize(trips, vehicles)
    log.info("VED: %s", summary)
    return summary
