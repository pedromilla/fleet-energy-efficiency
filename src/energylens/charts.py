"""App charts with Spanish labels, shared by the app, `make figures` and the static report.

Light module (numpy, polars, plotly and pydeck): no model is trained or loaded here.
"""

from __future__ import annotations

import textwrap

import numpy as np
import plotly.graph_objects as go
import polars as pl

from energylens.fmt import num, pct
from energylens.viz import BRASA, CHART, CONTEXT_GRAY, PALETTE, apply_theme, brasa_scale

CENTER = {"lat": 42.273, "lon": -83.735}  # Ann Arbor, mean of the published cell centres
GROUP_LABEL = {
    "route_traffic": "Ruta y tráfico",
    "weather_time": "Clima y hora",
    "driving": "Manejo",
    "vehicle": "Vehículo",
}
FEATURE_LABEL = {
    "distance_km": "Distancia del viaje",
    "speed_mean_kmh": "Velocidad media",
    "stops_per_km": "Paradas por km",
    "idle_share": "Tiempo en ralentí",
    "oat_c": "Temperatura exterior",
    "hour": "Hora del día",
    "weekday": "Día de la semana",
    "kinetic_kj_per_km": "Aceleraciones (energía cinética por km)",
    "pke_per_km": "Aceleraciones (PKE por km)",
    "speed_max_kmh": "Velocidad máxima",
    "vehicle_type": "Tipo (gasolina o híbrido)",
    "vehicle_class": "Clase de vehículo",
    "mass_kg": "Peso",
    "displacement_l": "Cilindrada",
    "fuel_source": "Señal usada para medir el consumo",
}
TYPE_LABEL = {"ICE": "Gasolina", "HEV": "Híbrido", "PHEV": "Híbrido enchufable", "EV": "Eléctrico"}
CATEGORY_LABEL = {
    "suitable": "Apto",
    "occasional_charging": "Apto con carga ocasional fuera de casa",
    "not_suitable": "No apto",
}
MAP_METRICS = {
    "fuel_l_100km": "Consumo (L/100 km)",
    "speed_kmh": "Velocidad media (km/h)",
    "idle_share": "Tiempo en ralentí",
    "trips": "Viajes",
}
EV_METRICS = {
    "savings_usd_year": "Ahorro (USD/año)",
    "savings_usd_1000km": "Ahorro (USD por 1.000 km)",
    "co2_saved_kg_year": "CO2 evitado (kg/año)",
    "co2_saved_kg_1000km": "CO2 evitado (kg por 1.000 km)",
}
# Zone maps use the Brasa heat ramp (sequential: none of these metrics has a meaningful centre),
# with opaque cells so the colour reads over the street map.
MAP_ALPHA = 217  # 0.85


def _rgb(hex_color: str) -> np.ndarray:
    return np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)


def map_value_text(metric: str, value: float | None) -> str:
    if value is None:
        return "sin dato"
    if metric == "idle_share":
        return pct(value)
    if metric == "trips":
        return num(value)
    return num(value, decimals=1)


def scale(values: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Position in [0, 1] between the 5th and 95th percentiles (clipped), and those bounds.

    Clipping keeps a rare value from washing out the rest; the median goes in the legend.
    """
    finite = values[np.isfinite(values)]
    lo, mid, hi = np.percentile(finite, [5, 50, 95])
    return np.clip((values - lo) / max(hi - lo, 1e-9), 0, 1), float(lo), float(mid), float(hi)


def brasa_rgb(t: float) -> np.ndarray:
    """Colour at position t in [0, 1] of the Brasa ramp, interpolated in sRGB between stops."""
    x = t * (len(BRASA) - 1)
    i = min(int(x), len(BRASA) - 2)
    a, b = _rgb(BRASA[i]), _rgb(BRASA[i + 1])
    return a + (b - a) * (x - i)


def map_colors(values: np.ndarray, alpha: int = MAP_ALPHA) -> list[list[int]]:
    t, *_ = scale(values)
    return [
        [*np.round(brasa_rgb(x)).astype(int).tolist(), alpha]
        if np.isfinite(x)
        else [*_rgb(CONTEXT_GRAY).astype(int).tolist(), 90]
        for x in t
    ]


def map_records(cells: pl.DataFrame, metric: str) -> list[dict]:
    """Rows for the pydeck layer: cell, colour and the tooltip text."""
    values = cells[metric].cast(pl.Float64).to_numpy()
    colors = map_colors(values)
    return [
        {
            "cell": c,
            "color": col,
            "value": map_value_text(metric, None if v is None or not np.isfinite(v) else float(v)),
            "trips": num(t),
            "vehicles": num(n),
        }
        for c, col, v, t, n in zip(
            cells["cell"], colors, values, cells["trips"], cells["vehicles"], strict=True
        )
    ]


def map_deck(cells: pl.DataFrame, metric: str = "fuel_l_100km"):
    """V1: published H3 cells over a Carto street map (no token needed)."""
    import pydeck as pdk

    layer = pdk.Layer(
        "H3HexagonLayer",
        data=map_records(cells, metric),
        get_hexagon="cell",
        get_fill_color="color",
        get_line_color=[255, 255, 255, 200],
        line_width_min_pixels=0.5,
        extruded=False,
        pickable=True,
    )
    tooltip = {
        "html": f"<b>{MAP_METRICS[metric]}:</b> {{value}}<br/>{{trips}} viajes de {{vehicles}} autos",
        "style": {
            "backgroundColor": PALETTE["emphasis"],
            "color": PALETTE["on_emphasis"],
            "fontSize": "14px",
        },
    }
    return pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(
            latitude=CENTER["lat"], longitude=CENTER["lon"], zoom=11.9
        ),
        map_provider="carto",
        map_style=pdk.map_styles.CARTO_ROAD,
        tooltip=tooltip,
    )


def map_legend(cells: pl.DataFrame, metric: str) -> str:
    """HTML legend for the pydeck map (pydeck draws none): the ramp and three labelled values."""
    _, lo, mid, hi = scale(cells[metric].cast(pl.Float64).to_numpy())
    ramp = ", ".join(BRASA)
    return (
        "<div style='max-width:420px;font-size:0.95rem'>"
        f"<div style='height:12px;border-radius:3px;background:linear-gradient(90deg, {ramp})'>"
        "</div><div style='display:flex;justify-content:space-between;margin-top:2px'>"
        f"<span>{map_value_text(metric, lo)} o menos</span>"
        f"<span>mediana {map_value_text(metric, mid)}</span>"
        f"<span>{map_value_text(metric, hi)} o más</span></div></div>"
    )


def map_figure(cells: pl.DataFrame, metric: str = "fuel_l_100km") -> go.Figure:
    """V1 as a Plotly map, for the static report and the PNGs."""
    feats = [
        {
            "type": "Feature",
            "id": c,
            "properties": {},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[lo, la] for la, lo in zip(lat, lon, strict=True)]],
            },
        }
        for c, lat, lon in zip(
            cells["cell"], cells["boundary_lat"], cells["boundary_lon"], strict=True
        )
    ]
    d = cells.filter(pl.col(metric).is_not_null())
    _, lo, _, hi = scale(d[metric].cast(pl.Float64).to_numpy())
    fig = go.Figure(
        go.Choroplethmap(
            geojson={"type": "FeatureCollection", "features": feats},
            locations=d["cell"].to_list(),
            z=d[metric].to_list(),
            zmin=lo,
            zmax=hi,
            colorscale=brasa_scale(),
            marker={"opacity": 0.85, "line": {"width": 0.3, "color": "white"}},
            colorbar={"title": {"text": MAP_METRICS[metric]}, "thickness": 14},
            customdata=np.stack([d["trips"].to_numpy(), d["vehicles"].to_numpy()], axis=1),
            hovertemplate="%{z:.1f}<br>%{customdata[0]} viajes de %{customdata[1]} autos<extra></extra>",
        )
    )
    fig.update_layout(
        map={"style": "carto-voyager", "center": CENTER, "zoom": 11.4},
        title=f"{MAP_METRICS[metric]} por zona (celdas H3 con 5+ viajes y 3+ autos)",
        height=680,
    )
    apply_theme(fig)
    fig.update_layout(margin={"l": 0, "r": 0, "t": 56, "b": 0})
    return fig


EXPECTED = "Esperado para este viaje"


def _wrap(label: str, width: int = 22) -> str:
    """Break a category label into short lines so it never rotates on a phone."""
    return "<br>".join(textwrap.wrap(label, width))


def waterfall_figure(trip: dict, by: str = "group", top: int = 6) -> go.Figure:
    """V2: expected (fleet) -> contributions -> expected for this trip, against the actual.

    Horizontal, so the factor names read on one line even on a phone.
    """
    if by == "group":
        parts = [(GROUP_LABEL[g], trip[f"shap_{g}"]) for g in GROUP_LABEL]
    else:
        feats = sorted(
            ((FEATURE_LABEL[k[6:]], v) for k, v in trip.items() if k.startswith("shapf_")),
            key=lambda kv: -abs(kv[1]),
        )
        parts = [*feats[:top], ("Resto de variables", sum(v for _, v in feats[top:]))]
    y = [_wrap(s) for s in ("Promedio de la flota", *[p for p, _ in parts], EXPECTED)]
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            y=y,
            measure=["absolute", *["relative"] * len(parts), "total"],
            x=[trip["shap_base"], *[v for _, v in parts], 0],
            increasing={"marker": {"color": PALETTE["accent"]}},
            decreasing={"marker": {"color": PALETTE["secondary"]}},
            totals={"marker": {"color": CONTEXT_GRAY}},
            connector={"line": {"color": PALETTE["text_muted"], "width": 1}},
            text=[
                num(trip["shap_base"], decimals=1),
                *[_signed(v) for _, v in parts],
                num(trip["p50"], decimals=1),
            ],
            textposition=["inside", *["outside"] * len(parts), "inside"],
            insidetextfont={"color": "white"},
            insidetextanchor="middle",
            hovertemplate="%{text} L/100 km<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_scatter(
        y=[_wrap(EXPECTED)],
        x=[trip["p50"]],
        error_x={
            "type": "data",
            "array": [trip["p90"] - trip["p50"]],
            "arrayminus": [trip["p50"] - trip["p10"]],
            "color": PALETTE["text"],
            "thickness": 2,
            "width": 10,
        },
        mode="markers",
        marker={"color": PALETTE["text"], "size": 1},
        name="Rango probable (P10 a P90)",
        hovertemplate=f"Rango probable: {num(trip['p10'], decimals=1)} a {num(trip['p90'], decimals=1)}<extra></extra>",
    )
    fig.add_bar(
        orientation="h",
        y=["Real"],
        x=[trip["fuel_l_100km"]],
        marker={"color": PALETTE["emphasis"]},
        text=[num(trip["fuel_l_100km"], decimals=1)],
        textposition="outside",
        name="Consumo real",
        hovertemplate="Real: %{x:.1f} L/100 km<extra></extra>",
    )
    gap = trip["fuel_l_100km"] - trip["p50"]
    fig.update_layout(
        title=f"Viaje {trip['trip_id']}: esperado {num(trip['p50'], decimals=1)} L/100 km, "
        f"real {num(trip['fuel_l_100km'], decimals=1)} ({_signed(gap)})",
        xaxis_title="L/100 km",
        height=500,
        legend={"orientation": "h", "y": -0.18},
        bargap=0.3,
    )
    top_x = max(trip["shap_base"], trip["p90"], trip["fuel_l_100km"]) * 1.18
    fig.update_xaxes(range=[0, top_x])
    fig.update_yaxes(autorange="reversed", automargin=True)
    return apply_theme(fig)


def _signed(v: float) -> str:
    return ("+" if v >= 0 else "") + num(v, decimals=1)


def coaching_figure(vehicles: pl.DataFrame, n: int = 20) -> go.Figure:
    """Vehicles whose driving adds the most consumption, with a 95 % interval."""
    d = vehicles.sort("driving", descending=True).head(n).reverse()
    labels = [
        f"Auto {v} · {TYPE_LABEL.get(t, t).lower()}"
        for v, t in zip(d["veh_id"], d["vehicle_type"], strict=True)
    ]
    colors = [PALETTE["accent"] if r else CONTEXT_GRAY for r in d["review"]]
    fig = go.Figure(
        go.Scatter(
            x=d["driving"].to_list(),
            y=labels,
            mode="markers",
            marker={"color": colors, "size": 11},
            error_x={
                "type": "data",
                "array": (1.96 * d["driving_se"]).to_list(),
                "color": CONTEXT_GRAY,
                "thickness": 1.5,
            },
            customdata=np.stack(
                [d["trips"].to_numpy(), d["actual"].to_numpy(), d["expected"].to_numpy()], axis=1
            ),
            hovertemplate="%{y}<br>Aporte del manejo: %{x:+.2f} L/100 km<br>%{customdata[0]} viajes de prueba"
            "<br>Real %{customdata[1]:.1f} · esperado %{customdata[2]:.1f} L/100 km<extra></extra>",
        )
    )
    fig.add_vline(x=0, line={"color": PALETTE["text_muted"], "width": 1})
    k = int(d["review"].sum())
    fig.update_layout(
        title=f"Los {n} autos cuyo manejo más suma al consumo: {k} con evidencia clara (cobre)",
        xaxis_title="Aporte del manejo (L/100 km)",
        height=24 * n + 100,
        showlegend=False,
    )
    apply_theme(fig)
    fig.update_layout(margin={"l": 170})
    fig.update_yaxes(automargin=True)
    return fig


def ev_bubbles(v: pl.DataFrame, ev_range_km: float, metric: str = "savings_usd_year") -> go.Figure:
    """V4: range each car needs against what it would save, one bubble per car."""
    fig = go.Figure()
    size_ref = 2.0 * float(v["km_year"].max()) / 40**2 if v.height else 1
    for kind, color in (("ICE", CHART[0]), ("HEV", CHART[1])):
        d = v.filter(pl.col("vehicle_type") == kind)
        if d.height == 0:
            continue
        fig.add_scatter(
            x=d["range_needed_km"].to_list(),
            y=d[metric].to_list(),
            mode="markers",
            name=TYPE_LABEL[kind],
            marker={
                "size": d["km_year"].to_list(),
                "sizemode": "area",
                "sizeref": size_ref,
                "sizemin": 4,
                "color": color,
                "opacity": 0.7,
                "line": {"color": "white", "width": 0.8},
            },
            customdata=np.stack(
                [
                    d["veh_id"].to_numpy(),
                    d["coverage"].to_numpy() * 100,
                    d["km_year"].to_numpy(),
                    d["category"].replace_strict(CATEGORY_LABEL).to_numpy(),
                ],
                axis=1,
            ),
            hovertemplate="Auto %{customdata[0]} · %{customdata[3]}<br>Días cubiertos: %{customdata[1]:.0f} %"
            "<br>Autonomía necesaria: %{x:.0f} km<br>" + EV_METRICS[metric] + ": %{y:,.0f}"
            "<br>%{customdata[2]:,.0f} km/año<extra></extra>",
        )
    fig.add_vline(
        x=ev_range_km,
        line={"color": PALETTE["text"], "dash": "dash", "width": 1.5},
        annotation_text=f"Autonomía del EV: {num(ev_range_km)} km",
        annotation_position="top right",
    )
    fig.add_hline(y=0, line={"color": PALETTE["text_muted"], "width": 1})
    ok = int((v["range_needed_km"] <= ev_range_km).sum())
    fig.update_layout(
        title=f"{ok} de {v.height} autos caben en la autonomía del EV el 95 % de sus días",
        xaxis_title="Autonomía necesaria (km)",
        yaxis_title=EV_METRICS[metric],
        height=520,
        legend={"orientation": "h", "y": -0.2},
    )
    fig.update_xaxes(rangemode="tozero")
    return apply_theme(fig)


MODEL_LABEL = {
    "lightgbm": "LightGBM cuantílico (este proyecto)",
    "vehicle_average": "Promedio del propio auto",
    "type_average": "Promedio del tipo de auto",
    "linear": "Lineal (distancia, temperatura, tipo)",
}


def results_figure(m: dict) -> go.Figure:
    """Mean absolute error on future trips and on unseen vehicles, the model against baselines."""
    from plotly.subplots import make_subplots

    blocks = (
        (
            "Autos ya vistos: viajes futuros",
            m["model"]["test"],
            ("lightgbm", "vehicle_average", "linear"),
        ),
        (
            "Autos nunca vistos",
            m["model"]["cv"],
            ("lightgbm", "type_average", "linear"),
        ),
    )
    fig = make_subplots(
        rows=2, cols=1, subplot_titles=[b[0] for b in blocks], vertical_spacing=0.22
    )
    for row, (_, block, keys) in enumerate(blocks, start=1):
        keys = keys[::-1]
        fig.add_bar(
            y=[_wrap(MODEL_LABEL[k], 20) for k in keys],
            x=[block[k]["mae"] for k in keys],
            orientation="h",
            marker={
                "color": [PALETTE["accent"] if k == "lightgbm" else CONTEXT_GRAY for k in keys]
            },
            text=[num(block[k]["mae"], decimals=2) for k in keys],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2f} L/100 km<extra></extra>",
            showlegend=False,
            row=row,
            col=1,
        )
    lgbm, avg = m["model"]["test"]["lightgbm"]["mae"], m["model"]["test"]["vehicle_average"]["mae"]
    top = max(max(b[1][k]["mae"] for k in b[2]) for b in blocks) * 1.3
    fig.update_xaxes(range=[0, top])
    fig.update_xaxes(title_text="Error medio (L/100 km)", row=2, col=1)
    fig.update_layout(
        title=f"Error por viaje: {num(lgbm, decimals=2)} L/100 km frente a {num(avg, decimals=2)} "
        "del promedio del propio auto",
        height=480,
    )
    apply_theme(fig)
    fig.update_layout(margin={"l": 250})
    fig.update_yaxes(automargin=True)
    fig.update_annotations(font={"size": 15, "color": PALETTE["text_muted"]}, x=0, xanchor="left")
    return fig
