"""Electric replacement (step 6.5) on small hand-made tables."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime

import numpy as np
import polars as pl
import pytest

from energylens import electrify as E
from energylens.constants import LITERS_PER_GALLON

FLAT = pl.DataFrame({"bin": [0.0, 20.0], "trips": [20, 20], "factor": [1.0, 1.0]})


def _days(km: list[float], oat: float = 20.0, veh: int = 1, kind: str = "ICE") -> pl.DataFrame:
    n = len(km)
    return pl.DataFrame(
        {
            "veh_id": [veh] * n,
            "vehicle_type": [kind] * n,
            "date": [date(2018, 1, 1 + i) for i in range(n)],
            "km": km,
            "trips": [2] * n,
            "oat_c": [oat] * n,
        }
    )


def _fuel(l_100km: float = 10.0, veh: int = 1, kind: str = "ICE") -> pl.DataFrame:
    return pl.DataFrame(
        {
            "veh_id": [veh],
            "vehicle_type": [kind],
            "vehicle_class": ["Car"],
            "fuel_trips": [10],
            "l_100km": [l_100km],
        }
    )


def test_cold_factor_interpolates_and_stays_flat_outside_the_bins() -> None:
    curve = pl.DataFrame({"bin": [-10.0, 20.0], "trips": [20, 20], "factor": [1.6, 1.0]})
    # bin centres are -7.5 and 22.5 degC
    got = E.cold_factor(np.array([-30.0, -7.5, 7.5, 22.5, 40.0]), curve)
    np.testing.assert_allclose(got, [1.6, 1.6, 1.3, 1.0, 1.0])


def test_vehicle_days_sums_trips_per_calendar_day() -> None:
    f = pl.DataFrame(
        {
            "veh_id": [1, 1, 1],
            "vehicle_type": ["ICE"] * 3,
            "start_time": [
                datetime(2018, 1, 1, 8),
                datetime(2018, 1, 1, 18),
                datetime(2018, 1, 2, 9),
            ],
            "distance_km": [10.0, 12.0, 5.0],
            "oat_c": [0.0, 4.0, 10.0],
        }
    )
    d = E.vehicle_days(f)
    assert d["km"].to_list() == [22.0, 5.0]
    assert d["trips"].to_list() == [2, 1]
    assert d["oat_c"].to_list() == [2.0, 10.0]


def test_a_day_longer_than_the_usable_range_is_not_covered() -> None:
    a = replace(E.DEFAULT, ev_range_km=100.0, usable_share=0.8, scaled_distances=False)
    # 20 days: 19 short ones and one of 90 km, beyond 100 x 0.8 = 80 km
    v = E.evaluate(_days([10.0] * 19 + [90.0]), _fuel(), FLAT, {"ICE": 3.0}, a)
    assert v["coverage"].item() == pytest.approx(19 / 20)
    assert v["category"].item() == "suitable"
    # with the paper scale (x3) the 30 km days still fit, the 270 km one does not
    v3 = E.evaluate(
        _days([10.0] * 19 + [90.0]), _fuel(), FLAT, {"ICE": 3.0}, replace(a, scaled_distances=True)
    )
    assert v3["coverage"].item() == pytest.approx(19 / 20)
    assert v3["coverage_published"].item() == pytest.approx(19 / 20)


def test_cold_days_shorten_the_range_and_mild_ones_do_not_stretch_it() -> None:
    a = replace(E.DEFAULT, ev_range_km=100.0, usable_share=1.0, scaled_distances=False)
    cold = pl.DataFrame({"bin": [-10.0, 20.0], "trips": [20, 20], "factor": [2.0, 0.5]})
    v = E.evaluate(_days([60.0] * 20, oat=-7.5), _fuel(), cold, {}, a)
    assert v["coverage"].item() == 0.0  # 100 / 2 = 50 km < 60 km
    v = E.evaluate(_days([120.0] * 20, oat=22.5), _fuel(), cold, {}, a)
    assert v["coverage"].item() == 0.0  # the factor 0.5 does not give 200 km
    assert v["category"].item() == "not_suitable"


def test_savings_and_co2_per_1000_km_follow_the_assumptions() -> None:
    a = replace(
        E.DEFAULT,
        ev_kwh_per_100km=20.0,
        gasoline_usd_per_gal=LITERS_PER_GALLON,  # 1 USD per litre
        electricity_usd_per_kwh=0.10,
        gasoline_co2_g_per_gal=2_000 * LITERS_PER_GALLON,  # 2 kg per litre
        grid_co2_lb_per_mwh=500 * E.LB_PER_KG,  # 0.5 kg per kWh at the plant
        grid_loss=0.0,
        scaled_distances=False,
    )
    v = E.evaluate(_days([20.0] * 20), _fuel(8.0), FLAT, {}, a)
    # 80 L vs 200 kWh per 1,000 km
    assert v["savings_usd_1000km"].item() == pytest.approx(80 - 20)
    assert v["co2_saved_kg_1000km"].item() == pytest.approx(160 - 100)
    # 400 km in 20 days -> 7,300 km a year
    assert v["km_year"].item() == pytest.approx(400 * 365 / 20)
    assert v["savings_usd_year"].item() == pytest.approx(60 * 7.3)
    fixed = E.evaluate(_days([20.0] * 20), _fuel(8.0), FLAT, {}, replace(a, annual_km=10_000))
    assert fixed["savings_usd_year"].item() == pytest.approx(600)


def test_an_efficient_hybrid_can_emit_less_than_an_ev_on_a_dirty_grid() -> None:
    a = replace(E.DEFAULT, grid_co2_lb_per_mwh=2_000.0, scaled_distances=False)
    v = E.evaluate(_days([20.0] * 20, kind="HEV"), _fuel(4.0, kind="HEV"), FLAT, {}, a)
    assert v["co2_saved_kg_1000km"].item() < 0
    assert E.summarize(v)["co2_worse_with_ev"] == 1


def test_vehicles_with_few_days_are_left_out() -> None:
    v = E.evaluate(_days([10.0] * (E.MIN_DAYS - 1)), _fuel(), FLAT, {})
    assert v.height == 0


def test_distance_scale_is_paper_over_published_mileage() -> None:
    trips = pl.DataFrame(
        {"vehicle_type": ["ICE", "ICE", "EV"], "distance_km": [100.0, 100.0, 50.0]}
    )
    s = E.distance_scale(trips)
    assert s["ICE"] == pytest.approx(E.PAPER_MILES["ICE"] * E.KM_PER_MILE / 200)
    assert set(s) == {"ICE", "EV"}
