"""EnergyLens: whom to coach and which cars to electrify, from VED trips (Spanish interface).

Reads the precomputed tables in data/app/ (built by `make evaluate`); it never trains a model.
The electric replacement is recomputed from the stored daily distances with the chosen assumptions.

Layout (panel mode, docs/evaluacion-ux.md of the portfolio): a hero band with the result, then
one card per section with its conclusion first, the controls and reading tips on the left and
the chart on the right.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import replace
from pathlib import Path

import polars as pl
import streamlit as st

from energylens import charts, electrify, fmt, guide, ui, viz

# Streamlit reruns this script after a push but keeps the package's modules in memory (they live
# outside app/, so its watcher skips them): reload them so a redeploy never mixes old and new code.
for _module in (fmt, viz, charts, electrify, guide, ui):
    importlib.reload(_module)
num, pct = fmt.num, fmt.pct

DATA = Path(__file__).resolve().parents[1] / "data" / "app"
REPO = "https://github.com/pedromilla/fleet-energy-efficiency"
SECTIONS = [
    ("Dónde se gasta más", "mapa"),
    ("Por qué este viaje", "viaje"),
    ("A quién capacitar", "capacitar"),
    ("Qué autos electrificar", "electrificar"),
    ("Resultados contra métodos simples", "resultados"),
    ("En una flota comercial", "flota"),
]

st.set_page_config(page_title="EnergyLens", layout="wide")


@st.cache_data(show_spinner=False)
def load() -> dict:
    tables = {p.stem: pl.read_parquet(p) for p in DATA.glob("*.parquet")}
    tables["metrics"] = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    return tables


def hero(m: dict) -> None:
    t, mod = m["model"]["test"], m["model"]
    lgbm, avg = t["lightgbm"]["mae"], t["vehicle_average"]["mae"]
    ice = m["electrification"]["scaled"]["by_type"]["ICE"]
    ui.hero(
        "EnergyLens",
        "Separa lo que depende del conductor de lo que no (ruta, tráfico, clima y vehículo) para "
        "decidir a quién capacitar y qué autos conviene reemplazar por eléctricos.",
        [
            (
                f"{num(lgbm, decimals=2)} L/100 km",
                f"error por viaje, frente a {num(avg, decimals=2)} del promedio del propio auto",
            ),
            (
                f"{num(mod['vehicles_review'])} de {num(mod['vehicles_ranked'])}",
                "autos cuyo manejo sube el consumo con evidencia clara",
            ),
            (
                f"{num(ice['savings_median_usd_1000km'])} USD",
                "ahorro por cada 1.000 km al pasar un auto a gasolina a eléctrico (mediana)",
            ),
        ],
    )
    st.caption(
        "Error medido en viajes posteriores al entrenamiento (septiembre a noviembre de 2018)."
    )


def quick_guide(m: dict) -> None:
    with ui.note("aviso"):
        st.markdown(guide.disclaimer(m))
    with st.expander("Guía rápida: para qué sirve, por qué conviene y cómo usarla"):
        t1, t2, t3 = st.tabs(["Por qué conviene", "Cómo usarla", "Palabras clave"])
        t1.markdown(guide.why(m))
        t2.markdown(guide.HOW_TO)
        t3.markdown(guide.GLOSSARY)


def section_map(d: dict) -> None:
    cells = d["cells"]
    fuel = cells.filter(pl.col("fuel_l_100km").is_not_null())
    hi = fuel.filter(pl.col("fuel_l_100km") >= fuel["fuel_l_100km"].quantile(0.9))
    lo = fuel.filter(pl.col("fuel_l_100km") <= fuel["fuel_l_100km"].quantile(0.1))
    with ui.card("map"):
        ui.section_head(
            1,
            "Dónde se gasta más",
            "mapa",
            f"En el 10 % de zonas que más consumen (desde "
            f"{ui.b(num(hi['fuel_l_100km'].min(), decimals=1) + ' L/100 km')}) la velocidad media "
            f"es {num(hi['speed_kmh'].median())} km/h y el ralentí "
            f"{ui.b(pct(hi['idle_share'].median()))} del tiempo; en el 10 % que menos consume, "
            f"{num(lo['speed_kmh'].median())} km/h y {pct(lo['idle_share'].median())}. "
            f"{num(cells.height)} zonas publicadas, con una mediana de "
            f"{num(cells['trips'].median())} viajes cada una.",
        )
        side, main = ui.columns()
        with side, ui.side_panel("map", guide.TIPS["map"], guide.MAP):
            metric = st.radio(
                "Ver en el mapa",
                list(charts.MAP_METRICS),
                format_func=charts.MAP_METRICS.get,
                key="metric",
            )
        with main:
            ui.chart_title(
                f"{charts.MAP_METRICS[metric]} por zona",
                "Zonas H3 de Ann Arbor con 5 o más viajes de 3 o más autos.",
            )
            st.pydeck_chart(charts.map_deck(cells, metric), height=520)
            st.markdown(charts.map_legend(cells, metric), unsafe_allow_html=True)


def section_trip(d: dict) -> None:
    trips, coaching = d["trips"], d["coaching"]
    order = coaching.sort("driving", descending=True)["veh_id"].to_list()
    others = sorted(set(trips["veh_id"].to_list()) - set(order))
    with ui.card("trip"):
        head = st.empty()
        side, main = ui.columns()
        with side, ui.side_panel("trip", guide.TIPS["trip"], guide.WATERFALL):
            veh = st.selectbox(
                "Auto (primero los de la sección 3)",
                order + others,
                format_func=lambda v: f"Auto {v}",
                key="veh",
            )
            own = trips.filter(pl.col("veh_id") == veh).sort("shap_driving", descending=True)
            labels = {
                r["trip_id"]: f"{r['date']:%d-%m-%Y} {r['hour']:02d} h · "
                f"{num(r['distance_km'], decimals=1)} km · {num(r['oat_c'])} °C"
                for r in own.iter_rows(named=True)
            }
            trip_id = st.selectbox(
                f"Viaje ({num(own.height)} de prueba; primero el de mayor aporte del manejo)",
                list(labels),
                format_func=labels.get,
                key="trip",
            )
            by = st.radio(
                "Detalle",
                ["group", "feature"],
                format_func={"group": "Por grupo", "feature": "Por variable"}.get,
                horizontal=True,
                key="by",
            )
        trip = own.filter(pl.col("trip_id") == trip_id).row(0, named=True)
        groups = {g: trip[f"shap_{g}"] for g in charts.GROUP_LABEL}
        up = max(groups, key=groups.get)
        inside = trip["p10"] <= trip["fuel_l_100km"] <= trip["p90"]
        with head.container():
            ui.section_head(
                2,
                "Por qué este viaje consumió lo que consumió",
                "viaje",
                f"Viaje de {num(trip['distance_km'], decimals=1)} km a "
                f"{num(trip['speed_mean_kmh'])} km/h de media y {num(trip['oat_c'])} °C. "
                f"El modelo esperaba {ui.b(num(trip['p50'], decimals=1) + ' L/100 km')} (rango "
                f"probable {num(trip['p10'], decimals=1)} a {num(trip['p90'], decimals=1)}) y "
                f"consumió {ui.b(num(trip['fuel_l_100km'], decimals=1))}, "
                f"{'dentro' if inside else 'fuera'} del rango. Lo que más subió el consumo "
                f"esperado: {charts.GROUP_LABEL[up].lower()} ({'+' if groups[up] >= 0 else ''}"
                f"{num(groups[up], decimals=1)} L/100 km).",
            )
        with main:
            ui.plot(
                charts.waterfall_figure(trip, by),
                "Del promedio de la flota al consumo esperado de este viaje, y el real al final.",
                height=460 if by == "feature" else 400,
            )


def section_coaching(d: dict) -> None:
    v = d["coaching"]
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
    with ui.card("coaching"):
        ui.section_head(
            3,
            "A quién capacitar",
            "capacitar",
            f"{ui.b(num(flagged.height))} de {num(v.height)} autos con 5 o más viajes de prueba "
            "tienen evidencia clara de que su manejo sube el consumo; en la mediana de ellos, "
            f"{ui.b(num(flagged['driving'].median(), decimals=1) + ' L/100 km')} sobre un manejo "
            "promedio de la flota. Conviene empezar por los que suman más viajes.",
        )
        side, main = ui.columns()
        with side, ui.side_panel("coaching", guide.TIPS["coaching"], guide.COACHING):
            n = st.slider("Autos a mostrar", 10, 30, 20, step=5, key="n")
            st.download_button(
                "Descargar la lista (CSV)",
                table.write_csv().encode(),
                "energylens_capacitar.csv",
                "text/csv",
                width="stretch",
            )
        with main:
            tab_chart, tab_table = st.tabs(["Gráfico", "Autos con evidencia clara"])
            with tab_chart:
                ui.plot(
                    charts.coaching_figure(v, n),
                    "Punto: aporte medio del manejo; línea: su intervalo del 95 %.",
                )
            with tab_table:
                st.dataframe(table, hide_index=True, width="stretch")


def section_ev(d: dict) -> None:
    m = d["metrics"]
    a0 = electrify.Assumptions(**m["defaults"])
    with ui.card("ev"):
        head = st.empty()
        side, main = ui.columns()
        with side, ui.side_panel("ev", guide.TIPS["ev"], guide.ev_text(m)):
            ev_range = st.slider(
                "Autonomía del eléctrico (km, EPA)",
                100,
                500,
                round(a0.ev_range_km),
                10,
                key="range",
            )
            gas = st.slider(
                "Gasolina (USD/galón)", 1.5, 6.0, a0.gasoline_usd_per_gal, 0.05, key="gas"
            )
            power = st.slider(
                "Electricidad (USD/kWh)", 0.05, 0.50, a0.electricity_usd_per_kwh, 0.01, key="power"
            )
            metric = st.selectbox(
                "Eje vertical",
                list(charts.EV_METRICS),
                format_func=charts.EV_METRICS.get,
                key="ev_metric",
            )
            with st.popover("Más supuestos", width="stretch"):
                usable = st.slider(
                    "Autonomía usable (%)", 60, 100, round(a0.usable_share * 100), 5, key="usable"
                )
                grid = st.slider(
                    "CO2 de la red (lb/MWh)", 0, 2000, round(a0.grid_co2_lb_per_mwh), 50, key="grid"
                )
                annual = st.slider(
                    "Km por año (0 = lo observado en VED)", 0, 40000, 0, 1000, key="annual"
                )
                scaled = st.radio(
                    "Distancias",
                    [True, False],
                    format_func={
                        True: "Escaladas al kilometraje del artículo",
                        False: "Publicadas",
                    }.get,
                    key="scaled",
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
        ok = v.filter(pl.col("category") == "suitable")
        worse = v.filter(pl.col("co2_saved_kg_1000km") < 0)
        km_text = f"{num(annual)} km al año" if annual else "los km observados en VED (un piso)"
        with head.container():
            ui.section_head(
                4,
                "Qué autos electrificar",
                "electrificar",
                f"Con estos supuestos, {ui.b(num(ok.height))} de {num(v.height)} autos son aptos "
                f"(el eléctrico cubre al menos el {pct(a.suitable_share, decimals=0)} de sus "
                f"días). Con {km_text}, los aptos ahorrarían en conjunto "
                f"{ui.b(num(ok['savings_usd_year'].sum()) + ' USD')} y "
                f"{num(ok['co2_saved_kg_year'].sum() / 1000, decimals=1)} t de CO2 al año. En "
                f"{num(worse.height)} autos el eléctrico emitiría más CO2 que el actual.",
            )
        with main:
            ui.plot(
                charts.ev_bubbles(v, a.ev_range_km, metric),
                "Autonomía que necesitaría cada auto para cubrir el 95 % de sus días; el tamaño "
                "es los km que recorre al año.",
                height=460,
                zoom=True,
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
    m = d["metrics"]
    t = m["model"]["test"]
    lgbm, avg, lin = t["lightgbm"]["mae"], t["vehicle_average"]["mae"], t["linear"]["mae"]
    with ui.card("results"):
        ui.section_head(
            5,
            "Resultados contra métodos simples",
            "resultados",
            f"En viajes futuros el modelo se equivoca {ui.b(num(lgbm, decimals=2) + ' L/100 km')} "
            f"en promedio, frente a {num(avg, decimals=2)} del promedio del propio auto "
            f"({ui.b(pct((avg - lgbm) / avg, decimals=0))} menos) y {num(lin, decimals=2)} del "
            "modelo lineal.",
        )
        side, main = ui.columns()
        with (
            side,
            ui.side_panel(
                "results", guide.TIPS["results"], guide.RESULTS + "\n\n" + guide.results_text(m)
            ),
        ):
            pass
        with main:
            ui.plot(charts.results_figure(m), "Menos es mejor.", height=440)


def section_fleet() -> None:
    with ui.card("fleet"):
        ui.section_head(6, "¿Cómo sería en una flota comercial?", "flota")
        st.markdown(guide.FLEET)


def main() -> None:
    d = load()
    m = d["metrics"]
    ui.page_style()
    ui.sidebar(
        "EnergyLens",
        "A quién capacitar y qué autos electrificar.",
        SECTIONS,
        "**Datos.** Vehicle Energy Dataset (Universidad de Michigan, Apache 2.0): autos "
        "particulares de Ann Arbor. Solo zonas agregadas, nunca un recorrido individual.\n\n"
        f"[Código]({REPO}) · [Portafolio](https://pedromilla.github.io)",
    )
    hero(m)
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
