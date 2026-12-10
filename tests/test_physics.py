"""Physical features against hand calculations on synthetic samples."""

from __future__ import annotations

import polars as pl
import pytest

from energylens import physics
from energylens.constants import AFR_E10, AIR_DENSITY_KG_M3, FUEL_DENSITY_KG_L, LB_TO_KG
from energylens.ingest import COLUMNS

NAMES = [name for name, _ in COLUMNS.values()]
TYPES = {name: dtype for name, dtype in COLUMNS.values()}


def _samples(rows: list[dict]) -> pl.LazyFrame:
    full = [{n: r.get(n) for n in NAMES} for r in rows]
    return pl.DataFrame(full, schema=TYPES).lazy()


def _vehicles(**overrides) -> pl.DataFrame:
    base = {
        "veh_id": [1],
        "vehicle_type": ["ICE"],
        "vehicle_class": ["Car"],
        "engine": ["4 2.0L"],
        "transmission": [None],
        "drive_wheels": [None],
        "weight_lb": [3000.0],
        "displacement_l": [2.0],
    }
    base |= overrides
    return pl.DataFrame(
        base,
        schema_overrides={
            "veh_id": pl.Int32,
            "weight_lb": pl.Float32,
            "displacement_l": pl.Float32,
        },
    )


def _row(t: int, **signals) -> dict:
    return {"day_num": 1.5, "veh_id": 1, "trip": 1, "timestamp_ms": 1000 * t} | signals


def test_maf_fuel_uses_the_paper_correction_with_trims() -> None:
    rows = [_row(t, maf_gs=10.0, stft_b1=2.0, ltft_b1=-4.0) for t in range(0, 11, 2)]
    out = physics.fuel_metrics(_samples(rows), _vehicles()).collect().row(0, named=True)
    correction = (1 + 2 / 100 - 4 / 100) / AFR_E10
    assert out["fuel_source"] == "maf"
    assert out["fuel_g"] == pytest.approx(10.0 * correction * 10)  # 5 steps of 2 s
    assert out["fuel_time_s"] == pytest.approx(10.0)


def test_engine_rows_are_not_counted_twice_in_a_maf_trip() -> None:
    rows = [_row(t, maf_gs=10.0) for t in range(0, 11, 2)]
    rows += [_row(t, rpm=2000.0, abs_load_pct=50.0) for t in range(1, 11, 2)]
    out = physics.fuel_metrics(_samples(rows), _vehicles()).collect().row(0, named=True)
    assert out["fuel_source"] == "maf"
    assert out["fuel_g"] == pytest.approx(10.0 / AFR_E10 * 10)


def test_load_and_rpm_estimate_air_mass_when_maf_is_missing() -> None:
    rows = [_row(t, rpm=2400.0, abs_load_pct=40.0) for t in range(0, 6)]
    out = physics.fuel_metrics(_samples(rows), _vehicles()).collect().row(0, named=True)
    maf = 40 / 100 * AIR_DENSITY_KG_M3 * 2.0 * 2400 / 120
    assert out["fuel_source"] == "load_rpm"
    assert out["fuel_g"] == pytest.approx(maf / AFR_E10 * 5)


def test_fuel_rate_wins_and_uses_the_density_assumption() -> None:
    rows = [_row(t, fuel_rate_lh=3.6, maf_gs=10.0) for t in range(0, 6)]
    out = physics.fuel_metrics(_samples(rows), _vehicles()).collect().row(0, named=True)
    assert out["fuel_source"] == "fuel_rate"
    assert out["fuel_g"] == pytest.approx(3.6 * FUEL_DENSITY_KG_L * 1000 / 3600 * 5)


def test_battery_energy_sign_and_regeneration() -> None:
    rows = [_row(t, hv_current_a=-100.0, hv_voltage_v=360.0) for t in range(0, 11)]  # discharge
    rows += [_row(t, hv_current_a=50.0) for t in range(11, 16)]  # charging, voltage carried
    out = physics.electric_metrics(_samples(rows)).collect().row(0, named=True)
    assert out["elec_out_kwh"] == pytest.approx(36.0 * 11 / 3600)  # 11 s at 36 kW (incl. 10 -> 11)
    assert out["elec_regen_kwh"] == pytest.approx(18.0 * 4 / 3600)


def test_kinetic_energy_idle_and_stops() -> None:
    speeds = [0, 0, 18, 36, 36, 36, 0, 0, 0, 18, 36]  # km/h, one sample per second
    rows = [_row(t, speed_kmh=float(v)) for t, v in enumerate(speeds)]
    out = physics.driving_metrics(_samples(rows), _vehicles()).collect().row(0, named=True)
    assert out["stops"] == 1  # reached 10 km/h, then stopped
    assert out["idle_time_s"] == pytest.approx(5.0)  # five rows at 0 km/h, each with a next sample
    assert out["moving_time_s"] == pytest.approx(10.0)
    assert out["mass_kg"] == pytest.approx(3000 * LB_TO_KG)
    assert out["pke_m2s2"] > 0 and out["kinetic_j"] == pytest.approx(
        0.5 * out["mass_kg"] * out["pke_m2s2"]
    )


def test_missing_weight_takes_the_class_median() -> None:
    v = pl.DataFrame(
        {
            "veh_id": [1, 2, 3],
            "vehicle_type": ["ICE"] * 3,
            "vehicle_class": ["Car"] * 3,
            "weight_lb": [None, 3000.0, 4000.0],
            "displacement_l": [2.0] * 3,
        },
        schema_overrides={"veh_id": pl.Int32, "weight_lb": pl.Float32},
    )
    rows = [_row(t, speed_kmh=float(10 * t)) for t in range(4)]
    out = physics.driving_metrics(_samples(rows), v).collect().row(0, named=True)
    assert out["weight_imputed"] and out["mass_kg"] == pytest.approx(3500 * LB_TO_KG)
