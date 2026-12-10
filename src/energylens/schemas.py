"""Data contracts (pandera) for the project tables."""

from __future__ import annotations

import pandera.pandas as pa
import pandera.polars as pap
import polars as pl

# Template demo table, read by the placeholder app until step 6.6.
DEMO_SCHEMA = pa.DataFrameSchema(
    {
        "asset_id": pa.Column(str, pa.Check.str_matches(r"^A\d{2}$")),
        "period": pa.Column("datetime64[ns]"),
        "value": pa.Column(float, pa.Check.ge(0)),
    },
    unique=["asset_id", "period"],
    strict=True,
    coerce=True,
)


TYPES = ["ICE", "HEV", "PHEV", "EV"]

VEHICLES_SCHEMA = pap.DataFrameSchema(
    {
        "veh_id": pap.Column(pl.Int32, pap.Check.ge(0), unique=True),
        "vehicle_type": pap.Column(pl.String, pap.Check.isin(TYPES)),
        "vehicle_class": pap.Column(pl.String, nullable=True),
        "engine": pap.Column(pl.String, nullable=True),
        "transmission": pap.Column(pl.String, nullable=True),
        "drive_wheels": pap.Column(pl.String, nullable=True),
        "weight_lb": pap.Column(pl.Float32, pap.Check.in_range(1000, 10000), nullable=True),
        "displacement_l": pap.Column(pl.Float32, pap.Check.in_range(0.5, 8.0), nullable=True),
    },
    strict=True,
)

TRIPS_SCHEMA = pap.DataFrameSchema(
    {
        "veh_id": pap.Column(pl.Int32),
        "trip": pap.Column(pl.Int32),
        "start_day": pap.Column(pl.Float64, pap.Check.ge(1)),
        "duration_s": pap.Column(pl.Float64, pap.Check.ge(0)),
        "samples": pap.Column(pl.Int32, pap.Check.ge(1)),
        "has_fuel_rate": pap.Column(pl.Float64, pap.Check.in_range(0, 1)),
        "has_maf": pap.Column(pl.Float64, pap.Check.in_range(0, 1)),
        "has_hv": pap.Column(pl.Float64, pap.Check.in_range(0, 1)),
        "oat_mean_c": pap.Column(pl.Float32, pap.Check.in_range(-40, 60), nullable=True),
        "distance_km": pap.Column(pl.Float64, pap.Check.ge(0), nullable=True),
        "speed_mean_kmh": pap.Column(pl.Float32, pap.Check.in_range(0, 250), nullable=True),
        "speed_max_kmh": pap.Column(pl.Float32, pap.Check.in_range(0, 250), nullable=True),
        "gaps": pap.Column(pl.Int32, pap.Check.ge(0), nullable=True),
        "start_time": pap.Column(pl.Datetime("us")),
        "vehicle_type": pap.Column(pl.String, pap.Check.isin(TYPES), nullable=True),
        "vehicle_class": pap.Column(pl.String, nullable=True),
        "weight_lb": pap.Column(pl.Float32, nullable=True),
        "displacement_l": pap.Column(pl.Float32, nullable=True),
    },
    unique=["veh_id", "trip"],
    strict=True,
)

_SHARE = pap.Check.in_range(0, 1)
_NONNEG = pap.Check.ge(0)

FEATURES_SCHEMA = pap.DataFrameSchema(
    {
        "veh_id": pap.Column(pl.Int32),
        "trip": pap.Column(pl.Int32),
        "distance_km": pap.Column(pl.Float64, _NONNEG, nullable=True),
        "fuel_source": pap.Column(
            pl.String, pap.Check.isin(["fuel_rate", "maf", "load_rpm"]), nullable=True
        ),
        "fuel_g": pap.Column(pl.Float64, _NONNEG, nullable=True),
        "elec_out_kwh": pap.Column(pl.Float64, _NONNEG, nullable=True),
        "elec_regen_kwh": pap.Column(pl.Float64, _NONNEG, nullable=True),
        "pke_per_km": pap.Column(pl.Float64, _NONNEG, nullable=True),
        "kinetic_kj_per_km": pap.Column(pl.Float64, _NONNEG, nullable=True),
        "idle_share": pap.Column(pl.Float64, _SHARE, nullable=True),
        "stops_per_km": pap.Column(pl.Float64, _NONNEG, nullable=True),
        "speed_coverage": pap.Column(pl.Float64, pap.Check.in_range(0, 1.0001), nullable=True),
        "fuel_coverage": pap.Column(pl.Float64, pap.Check.in_range(0, 1.0001), nullable=True),
        "elec_coverage": pap.Column(pl.Float64, pap.Check.in_range(0, 1.0001), nullable=True),
        "oat_c": pap.Column(pl.Float32, pap.Check.in_range(-40, 60), nullable=True),
        "oat_source": pap.Column(
            pl.String, pap.Check.isin(["own", "fleet_hour", "fleet_day"]), nullable=True
        ),
        "valid_base": pap.Column(pl.Boolean),
        "valid_fuel": pap.Column(pl.Boolean),
        "valid_elec": pap.Column(pl.Boolean),
    },
    unique=["veh_id", "trip"],
)


def cells_schema(min_trips: int, min_vehicles: int) -> pap.DataFrameSchema:
    """Published H3 cells: privacy minimums are part of the contract."""
    import h3

    valid_cell = pap.Check(
        lambda data: data.lazyframe.select(
            pl.col(data.key).map_elements(h3.is_valid_cell, return_dtype=pl.Boolean)
        ),
        name="valid_h3_cell",
    )
    return pap.DataFrameSchema(
        {
            "cell": pap.Column(pl.String, valid_cell, unique=True),
            "lat": pap.Column(pl.Float64, pap.Check.in_range(-90, 90)),
            "lon": pap.Column(pl.Float64, pap.Check.in_range(-180, 180)),
            "trips": pap.Column(pl.Int32, pap.Check.ge(min_trips)),
            "vehicles": pap.Column(pl.Int32, pap.Check.ge(min_vehicles)),
            "distance_km": pap.Column(pl.Float64, pap.Check.ge(0)),
            "time_h": pap.Column(pl.Float64, pap.Check.ge(0)),
            "speed_kmh": pap.Column(pl.Float64, pap.Check.in_range(0, 250), nullable=True),
            "idle_share": pap.Column(pl.Float64, pap.Check.in_range(0, 1), nullable=True),
            "fuel_trips": pap.Column(pl.Int32, nullable=True),
            "fuel_vehicles": pap.Column(pl.Int32, nullable=True),
            "fuel_l_100km": pap.Column(pl.Float64, pap.Check.gt(0), nullable=True),
        },
        strict=True,
    )
