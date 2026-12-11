"""Static backup of the app: a Quarto page built from data/app/ (no Jupyter needed).

python scripts/build_report.py && quarto render report
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import polars as pl

from energylens import charts, electrify, guide
from energylens.fmt import num, pct

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "app"
OUT = ROOT / "report"
# The app's own font files, copied next to the report: readers see the same type as in the app
# (charts included) without a request to a font service.
FONTS = ROOT / "app" / "static"
FONT_FACES = "".join(
    f'@font-face {{ font-family: "Fira Sans Extra Condensed"; font-weight: {w}; '
    f'font-display: swap;\n  src: url("fonts/fira-sans-extra-condensed-latin-{w}-normal.woff2") '
    'format("woff2"); }\n'
    for w in (400, 500, 600, 700)
)
STYLE = (
    FONT_FACES
    + """/* Palette D (Petrol & Copper), as in the app and the portfolio */
body { font-family: "Fira Sans Extra Condensed", "Roboto Condensed", "Arial Narrow", sans-serif;
       color: #102A2B; background: #F2F5F4; }
h1, h2, h3, .title { font-family: inherit; color: #0E4A4C; }
a { color: #A4521B; }
table { font-size: 0.92rem; }
/* Wide tables scroll sideways inside the page on phones instead of widening it */
@media (max-width: 575.98px) { main table { display: block; max-width: 100%; overflow-x: auto; } }
"""
)


def html(fig, first: bool = False) -> str:
    div = fig.to_html(full_html=False, include_plotlyjs="cdn" if first else False)
    return f"```{{=html}}\n{div}\n```\n"


def build() -> Path:
    tables = {p.stem: pl.read_parquet(p) for p in DATA.glob("*.parquet")}
    m = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    trips, coaching = tables["trips"], tables["coaching"]
    top = int(coaching.sort("driving", descending=True)["veh_id"][0])
    trip = (
        trips.filter(pl.col("veh_id") == top)
        .sort("shap_driving", descending=True)
        .row(0, named=True)
    )
    e = m["electrification"]
    a = electrify.Assumptions(**m["defaults"])
    v = electrify.evaluate(
        tables["vehicle_days"],
        tables["vehicle_fuel"],
        pl.DataFrame(e["ev_curve"]),
        e["distance_scale"],
        a,
    )
    flagged = coaching.filter(pl.col("review")).sort("driving", descending=True)
    table = [
        "| Auto | Tipo | Viajes de prueba | Real (L/100 km) | Esperado (L/100 km) | Aporte del manejo |",
        "|--:|---|--:|--:|--:|--:|",
    ]
    for r in flagged.head(15).iter_rows(named=True):
        table.append(
            f"| {r['veh_id']} | {charts.TYPE_LABEL[r['vehicle_type']]} | {r['trips']} | "
            f"{num(r['actual'], decimals=1)} | {num(r['expected'], decimals=1)} | "
            f"+{num(r['driving'], decimals=2)} |"
        )
    ok = v.filter(pl.col("category") == "suitable")
    parts = [
        "---",
        'title: "EnergyLens: a quién capacitar y qué autos electrificar"',
        'subtitle: "Respaldo estático de la app (sin controles interactivos)"',
        "lang: es",
        "format:",
        "  html:",
        "    theme: cosmo",
        "    css: style.css",
        "    toc: true",
        "    toc-title: Contenido",
        "---",
        "",
        "::: {.callout-warning}",
        guide.disclaimer(m),
        ":::",
        "",
        guide.INTRO,
        "",
        "## En palabras simples",
        "",
        guide.why(m),
        "",
        "## Dónde se gasta más",
        "",
        guide.MAP,
        "",
        html(charts.map_figure(tables["cells"]), first=True),
        f"## Por qué este viaje consumió lo que consumió (auto {top})",
        "",
        guide.WATERFALL,
        "",
        html(charts.waterfall_figure(trip)),
        "## A quién capacitar",
        "",
        guide.COACHING,
        "",
        html(charts.coaching_figure(coaching, 20)),
        f"{num(flagged.height)} de {num(coaching.height)} autos con evidencia clara; los 15 primeros:",
        "",
        *table,
        "",
        "## Qué autos electrificar",
        "",
        guide.ev_text(m),
        "",
        html(charts.ev_bubbles(v, a.ev_range_km)),
        f"Con los supuestos por defecto y las distancias escaladas, {num(ok.height)} de "
        f"{num(v.height)} autos son aptos (el eléctrico cubre al menos el "
        f"{pct(a.suitable_share, decimals=0)} de sus días). La app permite cambiar cada supuesto.",
        "",
        guide.SOURCES,
        "",
        "## Resultados contra métodos simples",
        "",
        guide.RESULTS,
        "",
        html(charts.results_figure(m)),
        guide.results_text(m),
        "",
        "## Cómo sería en una flota comercial",
        "",
        guide.FLEET,
        "",
        "---",
        "",
        "Datos: Vehicle Energy Dataset (G. S. Oh, D. J. LeBlanc y H. Peng, Universidad de Michigan; "
        "licencia Apache 2.0). Mapa base: © OpenStreetMap, © CARTO. Código: licencia MIT.",
        "",
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "style.css").write_text(STYLE, encoding="utf-8", newline="\n")
    (OUT / "fonts").mkdir(exist_ok=True)
    for font in FONTS.glob("*.woff2"):
        shutil.copy2(font, OUT / "fonts" / font.name)
    (OUT / "_quarto.yml").write_text(
        'project:\n  type: website\n  output-dir: _site\n  resources:\n    - "fonts/*.woff2"\n'
        'website:\n  title: "EnergyLens"\n',
        encoding="utf-8",
        newline="\n",
    )
    out = OUT / "index.qmd"
    out.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    print(build())
