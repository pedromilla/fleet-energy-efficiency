"""Privacy: 300 m trim at both ends, H3 aggregation and suppression of small cells."""

from __future__ import annotations

import h3
import pandera.errors
import polars as pl
import pytest

from energylens import privacy
from energylens.ingest import COLUMNS
from energylens.schemas import cells_schema

NAMES = [name for name, _ in COLUMNS.values()]
TYPES = {name: dtype for name, dtype in COLUMNS.values()}
# Two H3 resolution-9 cells far apart in Ann Arbor.
A = (42.2808, -83.7430)
B = (42.3000, -83.7000)


def _trip(veh: int, trip: int, n: int = 120, speed: float = 36.0, where=A) -> list[dict]:
    """n samples one second apart at a constant speed (10 m/s), all at the same position."""
    return [
        {n_: None for n_ in NAMES}
        | {
            "day_num": 1.5,
            "veh_id": veh,
            "trip": trip,
            "timestamp_ms": 1000 * t,
            "lat": where[0],
            "lon": where[1],
            "speed_kmh": speed,
            "maf_gs": 5.0,
        }
        for t in range(n)
    ]


def _samples(rows: list[dict]) -> pl.LazyFrame:
    return pl.DataFrame(rows, schema=TYPES).lazy()


def test_trim_window_drops_300_m_at_each_end() -> None:
    steps = privacy.speed_steps(_samples(_trip(1, 1, n=121)))  # 1,200 m at 10 m/s
    w = privacy.trim_windows(steps).collect().row(0, named=True)
    assert w["t_from"] == 30_000 and w["t_to"] == 89_000  # 300 m in, 300 m before the end
    short = privacy.speed_steps(_samples(_trip(2, 1, n=50)))  # 490 m: nothing left
    assert privacy.trim_windows(short).collect().height == 0


def test_h3_lookup_matches_the_library() -> None:
    lat = pl.Series([A[0], B[0], A[0]])
    lon = pl.Series([A[1], B[1], A[1]])
    cells = privacy.h3_cells(lat, lon, 9).to_list()
    assert cells == [h3.latlng_to_cell(*A, 9), h3.latlng_to_cell(*B, 9), h3.latlng_to_cell(*A, 9)]


def _features(rows: list[dict]) -> pl.DataFrame:
    keys = pl.DataFrame(rows).select("veh_id", "trip").unique()
    return keys.with_columns(
        pl.col("veh_id").cast(pl.Int32), pl.col("trip").cast(pl.Int32), valid_fuel=pl.lit(True)
    )


def _vehicles(n: int) -> pl.DataFrame:
    return pl.DataFrame(
        {"veh_id": list(range(1, n + 1)), "displacement_l": [2.0] * n},
        schema_overrides={"veh_id": pl.Int32, "displacement_l": pl.Float32},
    )


def test_cells_below_the_minimums_are_suppressed() -> None:
    rows = []
    for veh in range(1, 4):  # cell A: 6 trips from 3 vehicles
        rows += _trip(veh, 1) + _trip(veh, 2)
    rows += _trip(4, 1, where=B) + _trip(4, 2, where=B) + _trip(4, 3, where=B)  # B: 1 vehicle
    rows += _trip(4, 4, where=B) + _trip(4, 5, where=B)
    cells, summary = privacy.cell_table(_samples(rows), _vehicles(4), _features(rows), resolution=9)
    assert cells["cell"].to_list() == [h3.latlng_to_cell(*A, 9)]
    row = cells.row(0, named=True)
    assert (row["trips"], row["vehicles"]) == (6, 3)
    assert row["distance_km"] == pytest.approx(6 * 0.59, rel=0.02)  # 1,190 m minus 2 x 300 m
    assert row["fuel_l_100km"] is not None and not {"lat_sample", "timestamp_ms"} & set(
        cells.columns
    )
    assert summary["cells_total"] == 2 and summary["cells_published"] == 1
    cells_schema(5, 3).validate(cells)


def test_contract_rejects_a_cell_below_the_minimums() -> None:
    rows = []
    for veh in range(1, 4):
        rows += _trip(veh, 1) + _trip(veh, 2)
    cells, _ = privacy.cell_table(_samples(rows), _vehicles(3), _features(rows), resolution=9)
    with pytest.raises(pandera.errors.SchemaError):
        cells_schema(5, 3).validate(cells.with_columns(vehicles=pl.lit(2, pl.Int32)))
    with pytest.raises(pandera.errors.SchemaError):
        cells_schema(5, 3).validate(cells.with_columns(cell=pl.lit("not-a-cell")))
