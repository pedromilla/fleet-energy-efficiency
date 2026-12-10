"""VED ingestion: typed reading, static data, per-trip aggregates and no coordinates downstream."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import polars as pl
import pytest

from energylens import ingest
from energylens.schemas import TRIPS_SCHEMA, VEHICLES_SCHEMA

HEADER = ",".join(ingest.COLUMNS)


def _row(day, veh, trip, ts, speed, **extra) -> str:
    values = {raw: "NaN" for raw in ingest.COLUMNS}
    values |= {
        "DayNum": day,
        "VehId": veh,
        "Trip": trip,
        "Timestamp(ms)": ts,
        "Latitude[deg]": 42.28,
        "Longitude[deg]": -83.74,
        "Vehicle Speed[km/h]": speed,
    }
    values |= extra
    return ",".join(str(values[raw]) for raw in ingest.COLUMNS)


@pytest.fixture()
def csvs(tmp_path):
    """Vehicle 1: 36 km/h for 10 s, a 60 s gap, then 10 s more. Vehicle 2: an EV trip."""
    rows = [_row(1.5, 1, 7, 1000 * t, 36, **{"MAF[g/sec]": 5.0}) for t in range(11)]
    rows += [_row(1.5, 1, 7, 1000 * t, 36) for t in range(70, 81)]
    rows += [
        _row(
            2.25,
            2,
            3,
            1000 * t,
            72,
            **{"HV Battery Current[A]": -20, "HV Battery Voltage[V]": 360, "OAT[DegC]": 5},
        )
        for t in range(6)
    ]
    path = tmp_path / "VED_171101_week.csv"
    path.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return [path]


@pytest.fixture()
def vehicles(tmp_path):
    ice = tmp_path / "ice.xlsx"
    pd.DataFrame(
        {
            "VehId": [1],
            "Vehicle Type": ["ICE"],
            "Vehicle Class": ["Car"],
            "Engine Configuration & Displacement": ["4-FI 2.0L T/C"],
            "Transmission": ["NO DATA"],
            "Drive Wheels": ["FWD"],
            "Generalized_Weight": ["NO DATA"],
        }
    ).to_excel(ice, index=False)
    ev = tmp_path / "ev.xlsx"
    pd.DataFrame(
        {
            "VehId": [2],
            "EngineType": ["EV"],
            "Vehicle Class": ["Car"],
            "Engine Configuration & Displacement": ["ELECTRIC"],
            "Transmission": ["NO DATA"],
            "Drive Wheels": ["FWD"],
            "Generalized_Weight": [3500],
        }
    ).to_excel(ev, index=False)
    return ingest.read_vehicles(ice, ev)


def test_static_data_is_typed_and_cleaned(vehicles) -> None:
    VEHICLES_SCHEMA.validate(vehicles)
    ice, ev = vehicles.row(0, named=True), vehicles.row(1, named=True)
    assert ice["displacement_l"] == pytest.approx(2.0) and ice["weight_lb"] is None
    assert ice["transmission"] is None and ev["vehicle_type"] == "EV"
    assert ev["displacement_l"] is None and ev["weight_lb"] == 3500


def test_samples_are_typed_with_snake_case_columns(csvs) -> None:
    s = ingest.scan_samples(csvs).collect()
    assert s.columns == [name for name, _ in ingest.COLUMNS.values()]
    assert s.schema["veh_id"] == pl.Int32 and s["maf_gs"].null_count() == 11 + 6


def test_trip_table_integrates_speed_and_skips_gaps(csvs, vehicles) -> None:
    trips = TRIPS_SCHEMA.validate(ingest.trip_table(ingest.scan_samples(csvs), vehicles))
    assert not {"lat", "lon"} & set(trips.columns)  # privacy: no coordinates downstream
    t1 = trips.filter(pl.col("veh_id") == 1).row(0, named=True)
    assert t1["distance_km"] == pytest.approx(0.2)  # 2 x 10 s at 36 km/h; the 60 s gap is skipped
    assert t1["gaps"] == 1 and t1["duration_s"] == pytest.approx(80.0)
    assert t1["has_maf"] == pytest.approx(11 / 22) and t1["vehicle_type"] == "ICE"
    assert t1["start_time"] == datetime(2017, 11, 1, 12, 0)  # DayNum 1.5
    t2 = trips.filter(pl.col("veh_id") == 2).row(0, named=True)
    assert t2["has_hv"] == pytest.approx(1.0) and t2["oat_mean_c"] == pytest.approx(5.0)
    assert t2["distance_km"] == pytest.approx(0.1)  # 5 s at 72 km/h


def test_files_are_pinned() -> None:
    assert len(ingest.FILES) == 4 and all(len(s) == 64 for s in ingest.FILES.values())
    assert ingest.COMMIT in ingest.BASE_URL
