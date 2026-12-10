"""Privacy-preserving spatial aggregates (step 6.3): no individual trace ever leaves this step.

1. Trim: the first and last 300 m of every trip are dropped (distance from integrated speed), on
   top of the authors' own de-identification; trips shorter than 600 m drop out entirely.
2. Aggregate: the remaining samples are assigned to H3 hexagons (resolution 9, edges about
   200 m, shorter than the trim, so the cells where trips start and end drop out) and summed per
   cell: distance, time, idle time, and fuel of trips with a valid fuel target.
3. Suppress: a cell is published only with at least 5 trips from at least 3 different vehicles
   (the spec asks for 5 trips; the vehicle minimum keeps one car's repeated route out). Fuel
   figures of a cell need the same minimums among trips with a valid fuel target.

The output has the H3 index and the hexagon's center, never a sample's coordinates.
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from energylens.config import INTERIM, PROCESSED
from energylens.constants import FUEL_DENSITY_KG_L
from energylens.ingest import MAX_GAP_S, SAMPLES_FILE, VEHICLES_FILE
from energylens.physics import FEATURES_FILE, KEY, fuel_steps

log = logging.getLogger(__name__)

TRIM_M = 300.0
H3_RESOLUTION = 9  # edges about 200 m; the 300 m trim is longer than an edge
MIN_TRIPS = 5
MIN_VEHICLES = 3
CELLS_FILE = "h3_cells.parquet"


def speed_steps(samples: pl.LazyFrame) -> pl.LazyFrame:
    """Speed samples with the time and distance to the next sample of the trip (trapezoid)."""
    s = (
        samples.filter(pl.col("speed_kmh").is_not_null())
        .select(*KEY, "timestamp_ms", "speed_kmh", "lat", "lon")
        .sort(*KEY, "timestamp_ms")
    )
    dt = (pl.col("timestamp_ms").shift(-1).over(KEY) - pl.col("timestamp_ms")) / 1000.0
    v_next = pl.col("speed_kmh").shift(-1).over(KEY)
    return s.with_columns(dt=pl.when(dt <= MAX_GAP_S).then(dt)).with_columns(
        dist_m=((pl.col("speed_kmh") + v_next) / 2 / 3.6 * pl.col("dt")).fill_null(0.0)
    )


def trim_windows(steps: pl.LazyFrame, trim_m: float = TRIM_M) -> pl.LazyFrame:
    """Per trip, the time window that is more than trim_m from both ends (none if too short)."""
    s = steps.with_columns(
        before=pl.col("dist_m").cum_sum().over(KEY) - pl.col("dist_m"),
        total=pl.col("dist_m").sum().over(KEY),
    ).with_columns(after=pl.col("total") - pl.col("before") - pl.col("dist_m"))
    kept = s.filter((pl.col("before") >= trim_m) & (pl.col("after") >= trim_m))
    return kept.group_by(KEY).agg(
        t_from=pl.col("timestamp_ms").min(), t_to=pl.col("timestamp_ms").max()
    )


def h3_cells(lat: pl.Series, lon: pl.Series, resolution: int = H3_RESOLUTION) -> pl.Series:
    """H3 index of each point, computed once per distinct coordinate."""
    import h3

    pts = pl.DataFrame({"lat": lat, "lon": lon}).unique()
    cells = [
        h3.latlng_to_cell(a, b, resolution) for a, b in zip(pts["lat"], pts["lon"], strict=True)
    ]
    lookup = pts.with_columns(cell=pl.Series(cells, dtype=pl.String))
    return pl.DataFrame({"lat": lat, "lon": lon}).join(lookup, on=["lat", "lon"], how="left")[
        "cell"
    ]


def cell_table(
    samples: pl.LazyFrame,
    vehicles: pl.DataFrame,
    features: pl.DataFrame,
    trim_m: float = TRIM_M,
    resolution: int = H3_RESOLUTION,
    min_trips: int = MIN_TRIPS,
    min_vehicles: int = MIN_VEHICLES,
) -> tuple[pl.DataFrame, dict]:
    """Aggregates per H3 cell after trimming and with suppression of small cells."""
    steps = speed_steps(samples)
    windows = trim_windows(steps, trim_m)
    inside = (pl.col("timestamp_ms") >= pl.col("t_from")) & (
        pl.col("timestamp_ms") <= pl.col("t_to")
    )
    moves = steps.join(windows, on=KEY).filter(inside).collect(engine="streaming")
    moves = moves.with_columns(cell=h3_cells(moves["lat"], moves["lon"], resolution))
    valid = features.filter(pl.col("valid_fuel")).select(KEY)
    # Fuel steps take the position of the speed sample just before them.
    fuel = (
        fuel_steps(samples, vehicles)
        .join(valid.lazy(), on=KEY, how="semi")
        .join(windows, on=KEY)
        .filter(inside)
        .sort("timestamp_ms")
        .collect(engine="streaming")
        .join_asof(
            moves.select(*KEY, "timestamp_ms", "cell").sort("timestamp_ms"),
            on="timestamp_ms",
            by=KEY,
            strategy="backward",
        )
        .group_by("cell")
        .agg(fuel_g=pl.col("fuel_g").sum())
    )
    fuel_trip = moves.join(valid, on=KEY, how="semi")
    agg = moves.group_by("cell").agg(
        trips=pl.struct(KEY).n_unique().cast(pl.Int32),
        vehicles=pl.col("veh_id").n_unique().cast(pl.Int32),
        distance_km=pl.col("dist_m").sum() / 1000,
        time_h=pl.col("dt").sum() / 3600,
        idle_h=pl.col("dt").filter(pl.col("speed_kmh") == 0).sum() / 3600,
    )
    fagg = fuel_trip.group_by("cell").agg(
        fuel_trips=pl.struct(KEY).n_unique().cast(pl.Int32),
        fuel_vehicles=pl.col("veh_id").n_unique().cast(pl.Int32),
        fuel_distance_km=pl.col("dist_m").sum() / 1000,
    )
    cells = agg.join(fagg, on="cell", how="left").join(fuel, on="cell", how="left")
    enough_fuel = (pl.col("fuel_trips") >= min_trips) & (pl.col("fuel_vehicles") >= min_vehicles)
    cells = cells.with_columns(
        speed_kmh=pl.col("distance_km") / pl.col("time_h"),
        idle_share=pl.col("idle_h") / pl.col("time_h"),
        fuel_l_100km=pl.when(enough_fuel & (pl.col("fuel_distance_km") > 0)).then(
            pl.col("fuel_g") / (FUEL_DENSITY_KG_L * 1000) / pl.col("fuel_distance_km") * 100
        ),
    )
    published = cells.filter((pl.col("trips") >= min_trips) & (pl.col("vehicles") >= min_vehicles))
    published = (
        add_centers(published)
        .select(
            "cell",
            "lat",
            "lon",
            "trips",
            "vehicles",
            "distance_km",
            "time_h",
            "speed_kmh",
            "idle_share",
            "fuel_trips",
            "fuel_vehicles",
            "fuel_l_100km",
        )
        .sort("cell")
    )
    total_m = steps.select(pl.col("dist_m").sum()).collect().item()
    summary = {
        "trim_m": trim_m,
        "resolution": resolution,
        "min_trips": min_trips,
        "min_vehicles": min_vehicles,
        "trips_with_samples_left": int(windows.select(pl.len()).collect().item()),
        "distance_kept_share": float(moves["dist_m"].sum() / total_m),
        "cells_total": cells.height,
        "cells_published": published.height,
        "cells_with_fuel": int(published["fuel_l_100km"].is_not_null().sum()),
        "distance_published_share": float(
            published["distance_km"].sum() * 1000 / moves["dist_m"].sum()
        ),
    }
    return published, summary


def add_centers(cells: pl.DataFrame) -> pl.DataFrame:
    """The hexagon's center (not any sample's position)."""
    import h3

    centers = [h3.cell_to_latlng(c) for c in cells["cell"]]
    return cells.with_columns(
        lat=pl.Series([c[0] for c in centers], dtype=pl.Float64),
        lon=pl.Series([c[1] for c in centers], dtype=pl.Float64),
    )


def run(interim_dir: Path = INTERIM, processed_dir: Path = PROCESSED) -> dict[str, object]:
    from energylens.schemas import cells_schema

    samples = pl.scan_parquet(interim_dir / SAMPLES_FILE)
    vehicles = pl.read_parquet(processed_dir / VEHICLES_FILE)
    features = pl.read_parquet(processed_dir / FEATURES_FILE)
    cells, summary = cell_table(samples, vehicles, features)
    cells = cells_schema(MIN_TRIPS, MIN_VEHICLES).validate(cells)
    cells.write_parquet(processed_dir / CELLS_FILE)
    log.info("h3 cells: %s", summary)
    return summary
