"""Smoke tests for the Streamlit app with streamlit.testing.v1.AppTest (versioned data/app)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from energylens import charts
from energylens.config import APP_DATA

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture()
def at() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=120).run()


def _text(at: AppTest) -> str:
    return " ".join(md.value for md in at.markdown)


def test_app_renders_every_section_with_the_disclaimer(at: AppTest) -> None:
    assert not at.exception
    text = _text(at)
    assert '<div class="pm-hero"><h1>EnergyLens</h1>' in text
    titles = [
        "Dónde se gasta más",
        "Por qué este viaje consumió lo que consumió",
        "A quién capacitar",
        "Qué autos electrificar",
        "Resultados contra métodos simples",
        "¿Cómo sería en una flota comercial?",
    ]
    positions = [
        text.index(f'<span class="pm-n">{i}</span><h2>{t}</h2>') for i, t in enumerate(titles, 1)
    ]
    assert positions == sorted(positions)
    assert "no una flota comercial" in text and "nunca un recorrido individual" in text
    labels = [e.label for e in at.expander]
    assert labels[0].startswith("Guía rápida") and "Cómo leer y usar este gráfico" not in labels
    assert text.count("**Cómo leerlo**") == 5


def test_hero_figures_come_from_the_metrics(at: AppTest) -> None:
    hero = next(md.value for md in at.markdown if md.value.startswith('<div class="pm-hero"'))
    assert "<b>0,88 L/100 km</b>" in hero and "1,42" in hero and "<b>39 de 158</b>" in hero


def test_map_metric_and_trip_selectors(at: AppTest) -> None:
    at.radio(key="metric").set_value("idle_share").run()
    veh = at.selectbox(key="veh").options[1]
    at.selectbox(key="veh").set_value(int(veh.split()[-1])).run()
    at.radio(key="by").set_value("feature").run()
    assert not at.exception
    assert "El modelo esperaba" in _text(at)


def test_assumptions_change_the_electrification(at: AppTest) -> None:
    before = next(md.value for md in at.markdown if "Con estos supuestos" in md.value)
    at.slider(key="range").set_value(100).run()
    at.slider(key="annual").set_value(15000).run()
    at.radio(key="scaled").set_value(True).run()
    assert not at.exception
    after = next(md.value for md in at.markdown if "Con estos supuestos" in md.value)
    assert after != before and "15.000 km al año" in after


def test_coaching_slider_sets_the_points(at: AppTest) -> None:
    at.slider(key="n").set_value(10).run()
    assert not at.exception
    assert "evidencia clara" in _text(at)


def test_app_tables_hold_no_trip_coordinates() -> None:
    """Only the published cells are spatial, and each meets the privacy minimums."""
    for path in APP_DATA.glob("*.parquet"):
        cols = set(pl.read_parquet_schema(path))
        if path.stem == "cells":
            continue
        assert not cols & {"lat", "lon", "latitude", "longitude", "start_time"}, path.name
    cells = pl.read_parquet(APP_DATA / "cells.parquet")
    assert cells["trips"].min() >= 5 and cells["vehicles"].min() >= 3


def test_waterfall_adds_up_to_the_expected_value() -> None:
    trips = pl.read_parquet(APP_DATA / "trips.parquet")
    row = trips.row(0, named=True)
    groups = sum(row[f"shap_{g}"] for g in charts.GROUP_LABEL)
    assert row["shap_base"] + groups == pytest.approx(row["p50"], abs=1e-2)
    fig = charts.waterfall_figure(row, by="feature")
    assert fig.data[0].y[-1].replace("<br>", " ") == "Esperado para este viaje"
