"""EnergyLens: whom to coach and which cars to electrify, from VED trips (Spanish interface).

Reads the precomputed tables in data/app/ (built by `make evaluate`); it never trains a model.
The electric replacement is recomputed from the stored daily distances with the chosen assumptions.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import replace
from pathlib import Path

import polars as pl
import streamlit as st

from energylens import charts, electrify, fmt, guide, viz

# Streamlit reruns this script after a push but keeps the package's modules in memory (they live
# outside app/, so its watcher skips them): reload them so a redeploy never mixes old and new code.
for _module in (fmt, viz, charts, electrify, guide):
    importlib.reload(_module)
num, pct = fmt.num, fmt.pct

DATA = Path(__file__).resolve().parents[1] / "data" / "app"
PLOTLY_CONFIG = {"displaylogo": False}

st.set_page_config(page_title="EnergyLens", layout="wide")


@st.cache_data(show_spinner=False)
def load() -> dict:
    tables = {p.stem: pl.read_parquet(p) for p in DATA.glob("*.parquet")}
    tables["metrics"] = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    return tables


def how_to_read(text: str) -> None:
    with st.expander("Cómo leer y usar este gráfico"):
        st.markdown(text)


def plot(fig) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)


def quick_guide(m: dict) -> None:
    with st.expander("Guía rápida: para qué sirve, por qué conviene y cómo usarla", expanded=True):
        t1, t2, t3 = st.tabs(["Por qué conviene", "Cómo usarla", "Palabras clave"])
        t1.markdown(guide.why(m))
        t2.markdown(guide.HOW_TO)
        t3.markdown(guide.GLOSSARY)


def section_map(d: dict) -> None:
    st.header("1. Dónde se gasta más")
    how_to_read(guide.MAP)
    cells = d["cells"]
    metric = st.radio(
        "Ver en el mapa",
        list(charts.MAP_METRICS),
        format_func=charts.MAP_METRICS.get,
        horizontal=True,
        key="metric",
    )
    st.pydeck_chart(charts.map_deck(cells, metric), height=520)
    st.markdown(charts.map_legend(cells, metric), unsafe_allow_html=True)
    fuel = cells.filter(pl.col("fuel_l_100km").is_not_null())
    hi = fuel.filter(pl.col("fuel_l_100km") >= fuel["fuel_l_100km"].quantile(0.9))
    lo = fuel.filter(pl.col("fuel_l_100km") <= fuel["fuel_l_100km"].quantile(0.1))
    st.markdown(
        f"**Resumen:** {num(cells.height)} zonas publicadas, con una mediana de "
        f"{num(cells['trips'].median())} viajes cada una. En el 10 % de zonas que más consumen "
        f"(desde {num(hi['fuel_l_100km'].min(), decimals=1)} L/100 km) la velocidad media es "
        f"{num(hi['speed_kmh'].median())} km/h y el ralentí {pct(hi['idle_share'].median())} del "
        f"tiempo; en el 10 % que menos consume, {num(lo['speed_kmh'].median())} km/h y "
        f"{pct(lo['idle_share'].median())}."
    )


def section_trip(d: dict) -> None:
    st.header("2. Por qué este viaje consumió lo que consumió")
    how_to_read(guide.WATERFALL)
    trips, coaching = d["trips"], d["coaching"]
    order = coaching.sort("driving", descending=True)["veh_id"].to_list()
    others = sorted(set(trips["veh_id"].to_list()) - set(order))
    c1, c2, c3 = st.columns([1, 2, 1])
    veh = c1.selectbox(
        "Auto (primero los de la sección 3)",
        order + others,
        format_func=lambda v: f"Auto {v}",
        key="veh",
    )
    own = trips.filter(pl.col("veh_id") == veh).sort("shap_driving", descending=True)
    labels = {
        r[
            "trip_id"
        ]: f"{r['date']:%d-%m-%Y} {r['hour']:02d} h · {num(r['distance_km'], decimals=1)} km"
        f" · {num(r['oat_c'])} °C"
        for r in own.iter_rows(named=True)
    }
    trip_id = c2.selectbox(
        f"Viaje ({num(own.height)} de prueba; primero el de mayor aporte del manejo)",
        list(labels),
        format_func=labels.get,
        key="trip",
    )
    by = c3.radio(
        "Detalle",
        ["group", "feature"],
        format_func={"group": "Por grupo", "feature": "Por variable"}.get,
        key="by",
    )
    trip = own.filter(pl.col("trip_id") == trip_id).row(0, named=True)
    plot(charts.waterfall_figure(trip, by))
    groups = {g: trip[f"shap_{g}"] for g in charts.GROUP_LABEL}
    up = max(groups, key=groups.get)
    inside = trip["p10"] <= trip["fuel_l_100km"] <= trip["p90"]
    st.markdown(
        f"**Resumen:** viaje de {num(trip['distance_km'], decimals=1)} km a "
        f"{num(trip['speed_mean_kmh'])} km/h de media y {num(trip['oat_c'])} °C. "
        "El modelo esperaba "
        f"{num(trip['p50'], decimals=1)} L/100 km (rango probable {num(trip['p10'], decimals=1)} a "
        f"{num(trip['p90'], decimals=1)}) y consumió {num(trip['fuel_l_100km'], decimals=1)}, "
        f"{'dentro' if inside else 'fuera'} del rango. Lo que más subió el consumo esperado: "
        f"{charts.GROUP_LABEL[up].lower()} ({'+' if groups[up] >= 0 else ''}"
        f"{num(groups[up], decimals=1)} L/100 km)."
    )


def section_coaching(d: dict) -> None:
    st.header("3. A quién capacitar")
    how_to_read(guide.COACHING)
    v = d["coaching"]
    n = st.slider("Autos a mostrar", 10, 40, 20, step=5, key="n")
    plot(charts.coaching_figure(v, n))
    flagged = v.filter(pl.col("review")).sort("driving", descending=True)
    table = flagged.select(
        pl.col("veh_id").alias("auto"),
        pl.col("vehicle_type").replace_strict(charts.TYPE_LABEL).alias("tipo"),
        pl.col("trips").alias("viajes de prueba"),
        pl.col("actual").round(1).alias("consumo real (L/100 km)"),
        pl.col("expected").round(1).alias("esperado (L/100 km)"),
        pl.col("driving").round(2).alias("aporte del manejo"),
        (pl.col("driving") - 1.96 * pl.col("driving_se")).round(2).alias("mínimo (95 %)"),
    )
    st.markdown(
        f"**Resumen:** {num(flagged.height)} de {num(v.height)} autos con 5 o más viajes de prueba "
        "tienen evidencia clara de que su manejo sube el consumo; en la mediana de ellos, "
        f"{num(flagged['driving'].median(), decimals=1)} L/100 km sobre un manejo promedio de la "
        "flota. Conviene empezar por los que suman más viajes."
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button(
        "Descargar la lista (CSV)",
        table.write_csv().encode(),
        "energylens_capacitar.csv",
        "text/csv",
    )


def section_ev(d: dict) -> None:
    st.header("4. Qué autos electrificar")
    m = d["metrics"]
    how_to_read(guide.ev_text(m))
    a0 = electrify.Assumptions(**m["defaults"])
    c1, c2, c3 = st.columns(3)
    ev_range = c1.slider(
        "Autonomía del eléctrico (km, EPA)", 100, 500, round(a0.ev_range_km), 10, key="range"
    )
    usable = c1.slider(
        "Autonomía usable (%)", 60, 100, round(a0.usable_share * 100), 5, key="usable"
    )
    gas = c2.slider("Gasolina (USD/galón)", 1.5, 6.0, a0.gasoline_usd_per_gal, 0.05, key="gas")
    power = c2.slider(
        "Electricidad (USD/kWh)", 0.05, 0.50, a0.electricity_usd_per_kwh, 0.01, key="power"
    )
    grid = c3.slider(
        "CO2 de la red (lb/MWh)", 0, 2000, round(a0.grid_co2_lb_per_mwh), 50, key="grid"
    )
    annual = c3.slider("Km por año (0 = lo observado en VED)", 0, 40000, 0, 1000, key="annual")
    c4, c5 = st.columns(2)
    scaled = c4.radio(
        "Distancias",
        [True, False],
        format_func={True: "Escaladas al kilometraje del artículo", False: "Publicadas"}.get,
        horizontal=True,
        key="scaled",
    )
    metric = c5.selectbox(
        "Eje vertical", list(charts.EV_METRICS), format_func=charts.EV_METRICS.get, key="ev_metric"
    )
    a = replace(
        a0,
        ev_range_km=float(ev_range),
        usable_share=usable / 100,
        gasoline_usd_per_gal=float(gas),
        electricity_usd_per_kwh=float(power),
        grid_co2_lb_per_mwh=float(grid),
        annual_km=float(annual) or None,
        scaled_distances=scaled,
    )
    curve = pl.DataFrame(m["electrification"]["ev_curve"])
    v = electrify.evaluate(
        d["vehicle_days"], d["vehicle_fuel"], curve, m["electrification"]["distance_scale"], a
    )
    plot(charts.ev_bubbles(v, a.ev_range_km, metric))
    ok = v.filter(pl.col("category") == "suitable")
    worse = v.filter(pl.col("co2_saved_kg_1000km") < 0)
    km_text = f"{num(annual)} km al año" if annual else "los km observados en VED (un piso)"
    st.markdown(
        f"**Resumen:** con estos supuestos, {num(ok.height)} de {num(v.height)} autos son aptos "
        f"(el eléctrico cubre al menos el {pct(a.suitable_share, decimals=0)} de sus días). Con "
        f"{km_text}, los aptos ahorrarían en conjunto {num(ok['savings_usd_year'].sum())} USD y "
        f"{num(ok['co2_saved_kg_year'].sum() / 1000, decimals=1)} t de CO2 al año. "
        f"En {num(worse.height)} autos el eléctrico emitiría más CO2 que el actual."
    )
    table = v.head(30).select(
        pl.col("veh_id").alias("auto"),
        pl.col("vehicle_type").replace_strict(charts.TYPE_LABEL).alias("tipo"),
        (pl.col("coverage") * 100).round(1).alias("días cubiertos (%)"),
        pl.col("range_needed_km").round(0).alias("autonomía necesaria (km)"),
        pl.col("l_100km").round(1).alias("consumo actual (L/100 km)"),
        pl.col("savings_usd_1000km").round(1).alias("ahorro (USD/1.000 km)"),
        pl.col("km_year").round(0).alias("km/año"),
        pl.col("savings_usd_year").round(0).alias("ahorro (USD/año)"),
        pl.col("co2_saved_kg_year").round(0).alias("CO2 evitado (kg/año)"),
        pl.col("category").replace_strict(charts.CATEGORY_LABEL).alias("categoría"),
    )
    with st.expander("Los 30 autos con más ahorro anual"):
        st.dataframe(table, hide_index=True, width="stretch")
    with st.expander("Supuestos por defecto y sus fuentes"):
        st.markdown(guide.SOURCES)


def section_results(d: dict) -> None:
    st.header("5. Resultados contra métodos simples")
    how_to_read(guide.RESULTS)
    plot(charts.results_figure(d["metrics"]))
    st.markdown("**Resumen:**\n" + guide.results_text(d["metrics"]))


def section_fleet() -> None:
    st.header("6. ¿Cómo sería en una flota comercial?")
    st.markdown(guide.FLEET)


def main() -> None:
    d = load()
    m = d["metrics"]
    st.title("EnergyLens: a quién capacitar y qué autos electrificar")
    st.warning(guide.disclaimer(m))
    st.markdown(guide.INTRO)
    quick_guide(m)
    section_map(d)
    section_trip(d)
    section_coaching(d)
    section_ev(d)
    section_results(d)
    section_fleet()
    st.caption(
        "Datos: Vehicle Energy Dataset (G. S. Oh, D. J. LeBlanc y H. Peng, Universidad de "
        "Michigan; licencia Apache 2.0). Mapa base: © OpenStreetMap, © CARTO. Código: licencia "
        "MIT. La app lee resultados precalculados y no entrena modelos."
    )


main()
