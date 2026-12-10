"""Quantile model, baselines, metrics, conformal interval and SHAP groups on synthetic trips."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from energylens import model as M


def _trips(n: int = 1500, seed: int = 0) -> pl.DataFrame:
    """Consumption rises with kinetic energy and cold; HEVs consume less."""
    rng = np.random.default_rng(seed)
    hev = rng.random(n) < 0.3
    kinetic = rng.uniform(100, 500, n)
    oat = rng.uniform(-10, 30, n)
    y = (9 + 0.01 * (kinetic - 300) - 0.05 * (oat - 10)) * np.where(hev, 0.55, 1.0)
    y = y + rng.normal(0, 0.4, n)
    start = [datetime(2017, 11, 1) + timedelta(hours=int(h)) for h in rng.integers(0, 24 * 380, n)]
    return pl.DataFrame(
        {
            "veh_id": rng.integers(0, 60, n).astype(np.int32),
            "trip": np.arange(n, dtype=np.int32),
            "start_time": start,
            "vehicle_type": np.where(hev, "HEV", "ICE"),
            "vehicle_class": rng.choice(["Car", "SUV"], n),
            "fuel_source": rng.choice(["maf", "load_rpm"], n),
            "distance_km": rng.uniform(1, 30, n),
            "speed_mean_kmh": rng.uniform(20, 80, n),
            "stops_per_km": rng.uniform(0, 2, n),
            "idle_share": rng.uniform(0, 0.3, n),
            "oat_c": oat.astype(np.float32),
            "hour": rng.integers(0, 24, n).astype(np.int8),
            "weekday": rng.integers(1, 8, n).astype(np.int8),
            "kinetic_kj_per_km": kinetic,
            "pke_per_km": kinetic / 800,
            "speed_max_kmh": rng.uniform(40, 120, n).astype(np.float32),
            "mass_kg": rng.uniform(1300, 2200, n),
            "displacement_l": rng.uniform(1.5, 3.5, n).astype(np.float32),
            M.TARGET: y,
        }
    )


def test_quantile_model_orders_quantiles_and_learns_the_signal() -> None:
    data = _trips()
    train, test = data[:1200], data[1200:]
    p = M.QuantileLGBM(M.ModelConfig(rounds=150)).fit(train).predict(test)
    assert (np.diff(p, axis=1) >= 0).all()
    y = test[M.TARGET].to_numpy()
    lin = M.Linear().fit(train).predict(test)
    assert (
        M.metrics(y, p)["mae"] < M.metrics(y, lin)["mae"]
    )  # kinetic energy is not in the linear model


def test_shap_groups_add_up_to_the_prediction() -> None:
    data = _trips(800)
    m = M.QuantileLGBM(M.ModelConfig(rounds=80)).fit(data)
    contrib = m.contributions(data[:20])
    grouped = M.group_contributions(contrib)
    total = contrib[:, -1] + sum(grouped.values())
    assert np.allclose(total, m.models[0.5].predict(m.codes.matrix(data[:20])), atol=1e-6)
    assert set(grouped) == set(M.GROUPS)


def test_vehicle_average_uses_history_and_falls_back_to_type() -> None:
    data = _trips(600)
    base = M.VehicleAverage().fit(data)
    known = data.filter(pl.col("veh_id") == data["veh_id"][0]).head(1)
    p = base.predict(known)[0]
    veh_mean = data.filter(pl.col("veh_id") == known["veh_id"][0])[M.TARGET].mean()
    assert p[1] == pytest.approx(veh_mean) and p[0] < p[1] < p[2]
    unseen = known.with_columns(veh_id=pl.lit(999, pl.Int32))
    typ = data.filter(pl.col("vehicle_type") == known["vehicle_type"][0])[M.TARGET].mean()
    assert base.predict(unseen)[0, 1] == pytest.approx(typ)


def test_metrics_and_pinball() -> None:
    y = np.array([1.0, 2.0, 3.0])
    p = np.column_stack([y - 1, y, y + 1])
    m = M.metrics(y, p)
    assert m["mae"] == 0 and m["coverage_80"] == 1 and m["width_80"] == 2
    assert M.pinball(np.array([2.0]), np.array([1.0]), 0.9) == pytest.approx(0.9)
    assert M.pinball(np.array([0.0]), np.array([1.0]), 0.9) == pytest.approx(0.1)


def test_widen_keeps_the_median_inside() -> None:
    p = np.array([[4.0, 5.0, 6.0]])
    assert M.widen(p, 0.5).tolist() == [[3.5, 5.0, 6.5]]
    assert M.widen(p, -2.0).tolist() == [[5.0, 5.0, 5.0]]  # a negative margin cannot cross P50


def test_mae_difference_bootstraps_over_vehicles() -> None:
    y = np.zeros(6)
    a, b = np.full(6, 1.0), np.full(6, 2.0)
    d = M.mae_difference(y, a, b, np.array([1, 1, 2, 2, 3, 3]), n_boot=200)
    assert d["difference"] == pytest.approx(-1.0) and d["ci_low"] == pytest.approx(-1.0)
