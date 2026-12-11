"""Precomputed tables the app reads from data/app/ (versioned, under 5 MB). The app never trains.

- cells: the published H3 cells (5+ trips and 3+ vehicles each) with their hexagon outline; the
  only spatial table, and it holds no trip;
- trips: test trips (Sep to Nov 2018) with the actual consumption, the P10-P50-P90 interval and
  the SHAP contributions, without coordinates or start time (date and hour only);
- coaching: vehicles with 5+ test trips and the mean contribution of their driving;
- vehicle_days and vehicle_fuel: what electrify.evaluate() needs to recompute the electric
  replacement with other assumptions;
- metrics.json: headline figures of the model, the electrification and the privacy rules.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import polars as pl

from energylens import electrify, model, privacy
from energylens.config import APP_DATA, MAX_VERSIONED_MB, PROCESSED, REPORTS
from energylens.ingest import TRIPS_FILE, VEHICLES_FILE
from energylens.schemas import cells_schema

log = logging.getLogger(__name__)

FILES = ("cells", "trips", "coaching", "vehicle_days", "vehicle_fuel")
TRIP_COLUMNS = (
    "veh_id", "vehicle_type", "vehicle_class", "distance_km", "oat_c", "speed_mean_kmh",
    "stops_per_km", "idle_share", "kinetic_kj_per_km", "fuel_l_100km", "p10", "p50", "p90",
)  # fmt: skip


def cells_table(processed_dir: Path = PROCESSED) -> pl.DataFrame:
    """Published cells, checked against the privacy contract, plus their outline."""
    import h3

    cells = pl.read_parquet(processed_dir / privacy.CELLS_FILE)
    cells_schema(privacy.MIN_TRIPS, privacy.MIN_VEHICLES).validate(cells)
    rings = [h3.cell_to_boundary(c) for c in cells["cell"]]
    return cells.with_columns(
        boundary_lat=pl.Series([[round(p[0], 6) for p in r] for r in rings]),
        boundary_lon=pl.Series([[round(p[1], 6) for p in r] for r in rings]),
    )


def trips_table(processed_dir: Path = PROCESSED) -> pl.DataFrame:
    """Test trips with interval and contributions; date and hour instead of the start time."""
    t = pl.read_parquet(processed_dir / "predictions_test.parquet")
    shap = [c for c in t.columns if c.startswith("shap")]
    return (
        t.sort("start_time")
        .with_columns(trip_id=pl.int_range(1, pl.len() + 1, dtype=pl.Int32))
        .select(
            "trip_id",
            pl.col("start_time").dt.date().alias("date"),
            pl.col("start_time").dt.hour().cast(pl.Int8).alias("hour"),
            *TRIP_COLUMNS,
            *shap,
        )
        .with_columns(pl.col(pl.Float64).round(4))
    )


def metrics(processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS) -> dict:
    m = json.loads((reports_dir / "model.json").read_text(encoding="utf-8"))
    e = json.loads((reports_dir / "electrification.json").read_text(encoding="utf-8"))
    trips = pl.read_parquet(processed_dir / TRIPS_FILE)
    vehicles = pl.read_parquet(processed_dir / VEHICLES_FILE)
    cells = pl.read_parquet(processed_dir / privacy.CELLS_FILE)
    return {
        "data": {
            "vehicles": vehicles.height,
            "by_type": dict(sorted(vehicles["vehicle_type"].value_counts().iter_rows())),
            "trips": trips.height,
            "km": float(trips["distance_km"].sum()),
            "first_day": str(trips["start_time"].min().date()),
            "last_day": str(trips["start_time"].max().date()),
        },
        "model": {k: m[k] for k in ("train_trips", "train_vehicles", "test_trips", "test_vehicles",
                                    "test_from", "cv", "test", "comparisons", "conformal",
                                    "shap_groups", "base_value", "vehicles_ranked",
                                    "vehicles_review")},
        "electrification": e,
        "privacy": {
            "trim_m": privacy.TRIM_M,
            "h3_resolution": privacy.H3_RESOLUTION,
            "min_trips": privacy.MIN_TRIPS,
            "min_vehicles": privacy.MIN_VEHICLES,
            "cells": cells.height,
            "cells_with_fuel": int(cells["fuel_l_100km"].is_not_null().sum()),
        },
        "groups": {g: list(f) for g, f in model.GROUPS.items()},
        "defaults": asdict(electrify.DEFAULT),
    }  # fmt: skip


def run(
    processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS, app_dir: Path = APP_DATA
) -> dict:
    app_dir.mkdir(parents=True, exist_ok=True)
    for stale in app_dir.glob("*.parquet"):
        stale.unlink()
    tables = {
        "cells": cells_table(processed_dir),
        "trips": trips_table(processed_dir),
        "coaching": pl.read_parquet(processed_dir / "vehicle_efficiency.parquet"),
        "vehicle_days": pl.read_parquet(processed_dir / "vehicle_days.parquet"),
        "vehicle_fuel": pl.read_parquet(processed_dir / "vehicle_fuel.parquet"),
    }
    for name, df in tables.items():
        df.write_parquet(app_dir / f"{name}.parquet", compression="zstd", compression_level=19)
    m = metrics(processed_dir, reports_dir)
    (app_dir / "metrics.json").write_text(json.dumps(m, indent=1, default=str) + "\n",
                                          encoding="utf-8", newline="\n")  # fmt: skip
    size = sum(p.stat().st_size for p in app_dir.iterdir()) / 1e6
    if size > MAX_VERSIONED_MB:
        raise ValueError(f"data/app is {size:.1f} MB, over {MAX_VERSIONED_MB} MB")
    log.info("app data: %.2f MB in %s", size, app_dir)
    return {"mb": size, **{k: v.height for k, v in tables.items()}}
