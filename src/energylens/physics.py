"""Physical features per trip from the VED samples (step 6.2).

- Fuel (ICE, HEV, PHEV): the paper's Algorithm 1 (Oh et al. 2020, Section II-C): Fuel Rate when
  the vehicle reports it, else MAF x (1 + STFT/100 + LTFT/100) / AFR, else MAF estimated from
  absolute load x air density x displacement x RPM / 120. One source per trip (the first
  available in that order), so engine samples of a MAF trip are never counted twice. Fuel trims
  average the two banks when bank 2 exists and are carried forward within the trip.
- Electricity (PHEV, EV): battery power = voltage x current (current < 0 when discharging), so
  consumption = -V x I; integrated into gross discharge, regeneration and net energy.
- Driving: positive kinetic energy per km, sum of 1/2 m (v_i^2 - v_{i-1}^2)^+ with the vehicle's
  generalized weight (speed smoothed over 3 samples: it has 1 km/h resolution), idle share
  (time at 0 km/h), stops per km (stopped after reaching 10 km/h), outside temperature.

Every signal is integrated over the time to its next sample in the trip; steps longer than
10 s (logger dropouts) are not integrated. Quality flags mark trips usable for each target.
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from energylens.config import INTERIM, PROCESSED
from energylens.constants import AFR_E10, AIR_DENSITY_KG_M3, FUEL_DENSITY_KG_L, LB_TO_KG
from energylens.ingest import MAX_GAP_S, SAMPLES_FILE, TRIPS_FILE, VEHICLES_FILE

log = logging.getLogger(__name__)

KEY = ["veh_id", "trip"]
MOVING_KMH = 10.0
FEATURES_FILE = "trip_features.parquet"
QUALITY = {
    "min_km": 1.0,
    "min_duration_s": 120.0,
    "min_speed_coverage": 0.8,
    "min_signal_coverage": 0.8,
    "fuel_l_100km": (1.0, 40.0),
    "elec_kwh_100km": (5.0, 60.0),
}


def _dt_next(order: str = "timestamp_ms") -> pl.Expr:
    """Seconds to the next row of the same trip, null beyond MAX_GAP_S or at the last row."""
    dt = (pl.col(order).shift(-1).over(KEY) - pl.col(order)) / 1000.0
    return pl.when(dt <= MAX_GAP_S).then(dt)


def driving_metrics(samples: pl.LazyFrame, vehicles: pl.DataFrame) -> pl.LazyFrame:
    """Kinetic energy, idle time and stops from the speed signal."""
    mass = vehicles.select(
        "veh_id",
        (
            pl.col("weight_lb").fill_null(pl.col("weight_lb").median().over("vehicle_class"))
            * LB_TO_KG
        ).alias("mass_kg"),
        pl.col("weight_lb").is_null().alias("weight_imputed"),
    )
    s = (
        samples.filter(pl.col("speed_kmh").is_not_null())
        .select(*KEY, "timestamp_ms", "speed_kmh")
        .sort(*KEY, "timestamp_ms")
        .with_columns(
            v=(pl.col("speed_kmh").rolling_mean(3, center=True, min_samples=1).over(KEY) / 3.6),
            dt=_dt_next(),
            state=pl.when(pl.col("speed_kmh") >= MOVING_KMH)
            .then(1)
            .when(pl.col("speed_kmh") == 0)
            .then(0)
            .forward_fill()
            .over(KEY),
        )
        .with_columns(
            dv2=(pl.col("v").shift(-1).over(KEY) ** 2 - pl.col("v") ** 2).clip(lower_bound=0),
            stop=(pl.col("state") == 0) & (pl.col("state").shift(1).over(KEY) == 1),
        )
    )
    return (
        s.group_by(KEY)
        .agg(
            pke_m2s2=pl.col("dv2").filter(pl.col("dt").is_not_null()).sum(),
            moving_time_s=pl.col("dt").sum(),
            idle_time_s=pl.col("dt").filter(pl.col("speed_kmh") == 0).sum(),
            stops=pl.col("stop").sum().cast(pl.Int32),
        )
        .join(mass.lazy(), on="veh_id", how="left")
        .with_columns(kinetic_j=0.5 * pl.col("mass_kg") * pl.col("pke_m2s2"))
    )


def fuel_steps(samples: pl.LazyFrame, vehicles: pl.DataFrame) -> pl.LazyFrame:
    """Fuel samples with the paper's Algorithm 1 (one source per trip): rate, dt and grams."""
    disp = vehicles.select("veh_id", "displacement_l").lazy()
    s = samples.select(
        *KEY,
        "timestamp_ms",
        "fuel_rate_lh",
        "maf_gs",
        "abs_load_pct",
        "rpm",
        "stft_b1",
        "stft_b2",
        "ltft_b1",
        "ltft_b2",
    ).sort(*KEY, "timestamp_ms")
    trip_src = s.group_by(KEY).agg(
        has_fr=pl.col("fuel_rate_lh").is_not_null().any(),
        has_maf=pl.col("maf_gs").is_not_null().any(),
        has_load_rpm=pl.col("abs_load_pct").is_not_null().any() & pl.col("rpm").is_not_null().any(),
    )
    trim = lambda a, b: pl.mean_horizontal(a, b).forward_fill().backward_fill().over(KEY)  # noqa: E731
    s = (
        s.join(trip_src, on=KEY)
        .join(disp, on="veh_id", how="left")
        .sort(*KEY, "timestamp_ms")  # joins do not keep row order; fills and dt need it
        .with_columns(
            stft=trim("stft_b1", "stft_b2").fill_null(0.0),
            ltft=trim("ltft_b1", "ltft_b2").fill_null(0.0),
            load_ff=pl.col("abs_load_pct").forward_fill().over(KEY),
            source=pl.when(pl.col("has_fr"))
            .then(pl.lit("fuel_rate"))
            .when(pl.col("has_maf"))
            .then(pl.lit("maf"))
            .when(pl.col("has_load_rpm") & pl.col("displacement_l").is_not_null())
            .then(pl.lit("load_rpm")),
        )
        .with_columns(correction=(1 + pl.col("stft") / 100 + pl.col("ltft") / 100) / AFR_E10)
        .with_columns(
            fcr_g_s=pl.when(pl.col("source") == "fuel_rate")
            .then(pl.col("fuel_rate_lh") * FUEL_DENSITY_KG_L * 1000 / 3600)
            .when(pl.col("source") == "maf")
            .then(pl.col("maf_gs") * pl.col("correction"))
            .when(pl.col("source") == "load_rpm")
            .then(
                pl.col("load_ff")
                / 100
                * AIR_DENSITY_KG_M3
                * pl.col("displacement_l")
                * pl.col("rpm")
                / 120
                * pl.col("correction")
            )
        )
        .filter(pl.col("fcr_g_s").is_not_null())
        .sort(*KEY, "timestamp_ms")
        .with_columns(dt=_dt_next())
        .with_columns(fuel_g=pl.col("fcr_g_s").clip(lower_bound=0) * pl.col("dt"))
    )
    return s.select(*KEY, "timestamp_ms", "source", "fcr_g_s", "dt", "fuel_g")


def fuel_metrics(samples: pl.LazyFrame, vehicles: pl.DataFrame) -> pl.LazyFrame:
    """Fuel mass per trip with the paper's Algorithm 1 and one source per trip."""
    return (
        fuel_steps(samples, vehicles)
        .group_by(KEY)
        .agg(
            fuel_source=pl.col("source").first(),
            fuel_g=pl.col("fuel_g").sum(),
            fuel_time_s=pl.col("dt").sum(),
        )
    )


def electric_metrics(samples: pl.LazyFrame) -> pl.LazyFrame:
    """Battery energy: consumption = -V x I (current < 0 when discharging)."""
    s = (
        samples.select(
            *KEY,
            "timestamp_ms",
            "hv_current_a",
            "hv_voltage_v",
            "ac_power_kw",
            "ac_power_w",
            "heater_power_w",
        )
        .sort(*KEY, "timestamp_ms")
        .with_columns(volt=pl.col("hv_voltage_v").forward_fill().backward_fill().over(KEY))
    )
    hvac = (
        s.with_columns(
            hvac_kw=pl.when(
                pl.any_horizontal(
                    pl.col("ac_power_kw", "ac_power_w", "heater_power_w").is_not_null()
                )
            ).then(
                pl.coalesce("ac_power_kw", pl.col("ac_power_w") / 1000, pl.lit(0.0))
                + pl.col("heater_power_w").fill_null(0.0) / 1000
            )
        )
        .group_by(KEY)
        .agg(hvac_kw_mean=pl.col("hvac_kw").mean())
    )
    batt = (
        s.filter(pl.col("hv_current_a").is_not_null() & pl.col("volt").is_not_null())
        .sort(*KEY, "timestamp_ms")
        .with_columns(p_kw=-pl.col("hv_current_a") * pl.col("volt") / 1000, dt=_dt_next())
        .group_by(KEY)
        .agg(
            elec_out_kwh=(pl.col("p_kw").clip(lower_bound=0) * pl.col("dt")).sum() / 3600,
            elec_regen_kwh=((-pl.col("p_kw")).clip(lower_bound=0) * pl.col("dt")).sum() / 3600,
            elec_time_s=pl.col("dt").sum(),
        )
    )
    return batt.join(hvac, on=KEY, how="full", coalesce=True)


def fleet_temperature(samples: pl.LazyFrame, unit: str) -> pl.LazyFrame:
    """Median outside temperature of all reporting vehicles per hour or per day (fills OAT)."""
    scale = 24 if unit == "hour" else 1
    return (
        samples.filter(pl.col("oat_c").is_not_null())
        .with_columns((pl.col("day_num") * scale).floor().cast(pl.Int32).alias(unit))
        .group_by(unit)
        .agg(pl.col("oat_c").median().alias(f"oat_fleet_{unit}_c"))
    )


def trip_features(
    samples: pl.LazyFrame, trips: pl.DataFrame, vehicles: pl.DataFrame
) -> pl.DataFrame:
    """The trip table with fuel, electricity, driving and temperature features and quality flags."""
    q = QUALITY
    lf = (
        trips.lazy()
        .with_columns(
            hour=(pl.col("start_day") * 24).floor().cast(pl.Int32),
            day=pl.col("start_day").floor().cast(pl.Int32),
        )
        .join(driving_metrics(samples, vehicles), on=KEY, how="left")
        .join(fuel_metrics(samples, vehicles), on=KEY, how="left")
        .join(electric_metrics(samples), on=KEY, how="left")
        .join(fleet_temperature(samples, "hour"), on="hour", how="left")
        .join(fleet_temperature(samples, "day"), on="day", how="left")
    )
    km = pl.col("distance_km")
    df = (
        lf.collect(engine="streaming")
        .with_columns(
            pke_per_km=pl.col("pke_m2s2") / (km * 1000),
            kinetic_kj_per_km=pl.col("kinetic_j") / 1000 / km,
            idle_share=pl.col("idle_time_s") / pl.col("moving_time_s"),
            stops_per_km=pl.col("stops") / km,
            speed_coverage=pl.col("moving_time_s") / pl.col("duration_s"),
            fuel_coverage=pl.col("fuel_time_s") / pl.col("duration_s"),
            elec_coverage=pl.col("elec_time_s") / pl.col("duration_s"),
            fuel_g_per_km=pl.col("fuel_g") / km,
            fuel_l_100km=pl.col("fuel_g") / (FUEL_DENSITY_KG_L * 1000) / km * 100,
            elec_net_kwh=pl.col("elec_out_kwh") - pl.col("elec_regen_kwh"),
            oat_c=pl.coalesce("oat_mean_c", "oat_fleet_hour_c", "oat_fleet_day_c"),
            oat_source=pl.when(pl.col("oat_mean_c").is_not_null())
            .then(pl.lit("own"))
            .when(pl.col("oat_fleet_hour_c").is_not_null())
            .then(pl.lit("fleet_hour"))
            .when(pl.col("oat_fleet_day_c").is_not_null())
            .then(pl.lit("fleet_day")),
        )
        .with_columns(
            elec_kwh_100km=pl.col("elec_net_kwh") / km * 100,
        )
    )
    base_ok = (
        (km >= q["min_km"])
        & (pl.col("duration_s") >= q["min_duration_s"])
        & (pl.col("speed_coverage") >= q["min_speed_coverage"])
    )
    fuel_ok = (
        base_ok
        & pl.col("vehicle_type").is_in(["ICE", "HEV"])
        & (pl.col("fuel_coverage") >= q["min_signal_coverage"])
        & pl.col("fuel_l_100km").is_between(*q["fuel_l_100km"])
    )
    elec_ok = (
        base_ok
        & (pl.col("vehicle_type") == "EV")
        & (pl.col("elec_coverage") >= q["min_signal_coverage"])
        & pl.col("elec_kwh_100km").is_between(*q["elec_kwh_100km"])
    )
    df = df.with_columns(
        valid_base=base_ok.fill_null(False),
        valid_fuel=fuel_ok.fill_null(False),
        valid_elec=elec_ok.fill_null(False),
    )
    drop = [
        "hour",
        "day",
        "oat_fleet_hour_c",
        "oat_fleet_day_c",
        "pke_m2s2",
        "kinetic_j",
        "idle_time_s",
        "fuel_time_s",
        "elec_time_s",
    ]
    return df.drop(drop).sort(KEY)


def summarize(f: pl.DataFrame) -> dict[str, object]:
    by_type = (
        f.group_by("vehicle_type")
        .agg(
            trips=pl.len(),
            valid_base=pl.col("valid_base").sum(),
            valid_fuel=pl.col("valid_fuel").sum(),
            valid_elec=pl.col("valid_elec").sum(),
            fuel_l_100km_median=pl.col("fuel_l_100km").filter(pl.col("valid_fuel")).median(),
            elec_kwh_100km_median=pl.col("elec_kwh_100km").filter(pl.col("valid_elec")).median(),
        )
        .sort("vehicle_type")
    )
    sources = f.group_by("fuel_source").len().sort("fuel_source")
    return {
        "trips": f.height,
        "by_type": {
            r["vehicle_type"]: {k: v for k, v in r.items() if k != "vehicle_type"}
            for r in by_type.iter_rows(named=True)
        },
        "fuel_sources": dict(sources.iter_rows()),
        "oat_sources": dict(f.group_by("oat_source").len().sort("oat_source").iter_rows()),
    }


def run(interim_dir: Path = INTERIM, processed_dir: Path = PROCESSED) -> dict[str, object]:
    from energylens.schemas import FEATURES_SCHEMA

    samples = pl.scan_parquet(interim_dir / SAMPLES_FILE)
    trips = pl.read_parquet(processed_dir / TRIPS_FILE)
    vehicles = pl.read_parquet(processed_dir / VEHICLES_FILE)
    features = FEATURES_SCHEMA.validate(trip_features(samples, trips, vehicles))
    features.write_parquet(processed_dir / FEATURES_FILE)
    summary = summarize(features)
    log.info("trip features: %s", summary)
    return summary
