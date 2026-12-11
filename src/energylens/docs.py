"""Generated blocks of the READMEs, the model cards and the portfolio case page.

Every figure comes from data/app/metrics.json (built from reports/*.json); blocks sit between
`<!-- results:NAME:start -->` and `<!-- results:NAME:end -->` markers and are replaced in place.

    python -m energylens.docs [--site PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

from energylens.config import APP_DATA, REPORTS, ROOT
from energylens.fmt import num, pct

log = logging.getLogger(__name__)

LABEL = {
    "en": {
        "lightgbm": "LightGBM quantile (P10/P50/P90)",
        "lightgbm_conformal": "LightGBM, interval widened on Jul-Aug (conformal)",
        "vehicle_average": "Baseline: the car's own average",
        "type_average": "Baseline: vehicle-type average",
        "linear": "Baseline: linear (distance, temperature, type)",
        "ICE": "Gasoline (ICE)",
        "HEV": "Hybrid (HEV)",
    },
    "es": {
        "lightgbm": "LightGBM cuantílico (P10/P50/P90)",
        "lightgbm_conformal": "LightGBM, intervalo ensanchado en jul-ago (conformal)",
        "vehicle_average": "Baseline: promedio del propio auto",
        "type_average": "Baseline: promedio del tipo de auto",
        "linear": "Baseline: lineal (distancia, temperatura, tipo)",
        "ICE": "Gasolina (ICE)",
        "HEV": "Híbrido (HEV)",
    },
}


def load(app_dir: Path = APP_DATA) -> dict:
    return json.loads((app_dir / "metrics.json").read_text(encoding="utf-8"))


def _n(v: float, lang: str, d: int = 0) -> str:
    return num(v, lang, decimals=d)


def _p(v: float, lang: str, d: int = 1) -> str:
    return pct(v, lang, decimals=d)


def tldr(m: dict, lang: str) -> str:
    t, va = m["model"]["test"], m["model"]["comparisons"]["vehicle_average"]
    e = m["electrification"]["scaled"]
    ice, hev = e["by_type"]["ICE"], e["by_type"]["HEV"]
    lg, avg = t["lightgbm"]["mae"], t["vehicle_average"]["mae"]
    gain = -va["difference"] / avg
    if lang == "en":
        return f"""- **Pain:** a car's fuel use depends on route, traffic, weather and the vehicle, not only on the driver; raw L/100 km blames whoever drives the hard routes and says nothing about which cars to electrify.
- **Model:** quantile LightGBM of each trip's expected consumption from physical features (VED, {_n(m["data"]["trips"], lang)} trips of {_n(m["data"]["vehicles"], lang)} cars). On later trips (Sep-Nov 2018) it is off by **{_n(lg, lang, 2)} L/100 km**, against {_n(avg, lang, 2)} for the car's own average ({_p(gain, lang, 0)} less; 95% CI of the difference {_n(va["ci_low"], lang, 2)} to {_n(va["ci_high"], lang, 2)}). SHAP splits each trip into route, weather, driving and vehicle.
- **Decision:** coach the {_n(m["model"]["vehicles_review"], lang)} of {_n(m["model"]["vehicles_ranked"], lang)} cars whose driving adds consumption with 95% confidence. Range is not the limit for these personal cars (median rated range needed: {_n(e["range_needed_km_median"], lang)} km); an EV saves {_n(ice["savings_median_usd_1000km"], lang)} USD per 1,000 km against a gasoline car but {_n(hev["savings_median_usd_1000km"], lang, 1)} against a hybrid, and on Michigan's 2018 grid would emit more CO2 than {_n(hev["co2_worse_with_ev"], lang)} of {_n(hev["vehicles"], lang)} hybrids: electrify gasoline cars first."""
    return f"""- **Dolor:** el consumo de un auto depende de la ruta, el tráfico, el clima y el vehículo, no solo de quien maneja; los L/100 km sin normalizar culpan a quien hace las rutas difíciles y no dicen qué autos electrificar.
- **Modelo:** LightGBM cuantílico del consumo esperado de cada viaje a partir de variables físicas (VED, {_n(m["data"]["trips"], lang)} viajes de {_n(m["data"]["vehicles"], lang)} autos). En viajes posteriores (sep-nov 2018) se equivoca **{_n(lg, lang, 2)} L/100 km**, frente a {_n(avg, lang, 2)} del promedio del propio auto ({_p(gain, lang, 0)} menos; IC 95 % de la diferencia {_n(va["ci_low"], lang, 2)} a {_n(va["ci_high"], lang, 2)}). SHAP separa cada viaje en ruta, clima, manejo y vehículo.
- **Decisión:** capacitar a los {_n(m["model"]["vehicles_review"], lang)} de {_n(m["model"]["vehicles_ranked"], lang)} autos cuyo manejo suma consumo con 95 % de confianza. La autonomía no es el límite para estos autos particulares (mediana de autonomía necesaria: {_n(e["range_needed_km_median"], lang)} km); un eléctrico ahorra {_n(ice["savings_median_usd_1000km"], lang)} USD por 1.000 km frente a un auto a gasolina, pero {_n(hev["savings_median_usd_1000km"], lang, 1)} frente a un híbrido, y con la red de Michigan de 2018 emitiría más CO2 que {_n(hev["co2_worse_with_ev"], lang)} de {_n(hev["vehicles"], lang)} híbridos: electrificar primero los de gasolina."""


def results(m: dict, lang: str, level: str = "###") -> str:
    lab = LABEL[lang]
    t, cv = m["model"]["test"], m["model"]["cv"]
    en = lang == "en"
    head = (
        "| Model | MAE (L/100 km) | MAPE | P10-P90 coverage (target 80%) | Interval width |"
        if en
        else "| Modelo | MAE (L/100 km) | MAPE | Cobertura P10-P90 (meta 80 %) | Ancho del intervalo |"
    )

    def rows(block: dict, keys: tuple[str, ...]) -> list[str]:
        out = [head, "|---|--:|--:|--:|--:|"]
        for k in keys:
            r = block[k]
            name = f"**{lab[k]}**" if k == "lightgbm" else lab[k]
            out.append(
                f"| {name} | {_n(r['mae'], lang, 2)} | {_p(r['mape'], lang)} | {_p(r['coverage_80'], lang)} | {_n(r['width_80'], lang, 2)} |"
            )
        return out

    e = m["electrification"]["scaled"]
    ev = [
        "| Type | Cars | Suitable (95% of days) | Saving, USD/1,000 km | CO2 avoided, kg/1,000 km | EV emits more CO2 |"
        if en
        else "| Tipo | Autos | Aptos (95 % de los días) | Ahorro, USD/1.000 km | CO2 evitado, kg/1.000 km | El eléctrico emite más CO2 |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for k in ("ICE", "HEV"):
        r = e["by_type"][k]
        ev.append(
            f"| {lab[k]} | {_n(r['vehicles'], lang)} | {_n(r['suitable'], lang)} | {_n(r['savings_median_usd_1000km'], lang, 1)} | {_n(r['co2_saved_median_kg_1000km'], lang, 1)} | {_n(r['co2_worse_with_ev'], lang)} |"
        )
    mt = m["model"]
    parts = [
        f"{level} {'Later trips of known cars' if en else 'Viajes posteriores de autos conocidos'} ({_n(mt['test_trips'], lang)} {'trips' if en else 'viajes'}, {_n(mt['test_vehicles'], lang)} {'cars, Sep-Nov 2018' if en else 'autos, sep-nov 2018'})",
        "",
        *rows(t, ("lightgbm", "lightgbm_conformal", "vehicle_average", "linear")),
        "",
        f"{level} {'Cars never seen (5-fold GroupKFold by car, training period)' if en else 'Autos nunca vistos (GroupKFold de 5 por auto, período de entrenamiento)'}",
        "",
        *rows(cv, ("lightgbm", "type_average", "linear")),
        "",
        f"{level} {'Electric replacement (medians, default assumptions, scaled distances)' if en else 'Reemplazo eléctrico (medianas, supuestos por defecto, distancias escaladas)'}",
        "",
        *ev,
    ]
    return "\n".join(parts)


def key_result(m: dict, lang: str) -> str:
    t = m["model"]["test"]
    lg, avg = t["lightgbm"]["mae"], t["vehicle_average"]["mae"]
    gain = (avg - lg) / avg
    if lang == "en":
        return f"Expected trip fuel use within {_n(lg, lang, 2)} L/100 km on later trips, {_p(gain, lang, 0)} below each car's own average ({_n(avg, lang, 2)}), separating driving from route, weather and vehicle"
    return f"Consumo esperado por viaje con un error de {_n(lg, lang, 2)} L/100 km en viajes posteriores, {_p(gain, lang, 0)} menos que el promedio de cada auto ({_n(avg, lang, 2)}), separando manejo de ruta, clima y vehículo"


def inject(text: str, name: str, content: str) -> str:
    start, end = f"<!-- results:{name}:start -->", f"<!-- results:{name}:end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if len(pattern.findall(text)) != 1:
        raise ValueError(f"expected one '{name}' results block")
    return pattern.sub(lambda _: f"{start}\n{content}\n{end}", text)


def refresh(path: Path, m: dict, lang: str, level: str = "###") -> bool:
    text = path.read_text(encoding="utf-8")
    if "<!-- results:" not in text:
        return False
    for name, make in (("tldr", tldr), ("key", key_result)):
        if f"results:{name}:" in text:
            text = inject(text, name, make(m, lang))
    if "results:tables:" in text:
        text = inject(text, "tables", results(m, lang, level))
    path.write_text(text, encoding="utf-8", newline="\n")
    return True


def run(root: Path = ROOT, reports_dir: Path = REPORTS, app_dir: Path = APP_DATA) -> None:
    m = load(app_dir)
    key = {lang: key_result(m, lang) for lang in ("en", "es")}
    (reports_dir / "key_result.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    for path, lang in (
        (root / "README.md", "en"),
        (root / "README.es.md", "es"),
        (reports_dir / "model_card.md", "en"),
    ):
        if path.exists() and refresh(path, m, lang):
            log.info("refreshed %s", path.name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", type=Path, help="portfolio case page to fill (Spanish)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.site:
        refresh(args.site, load(), "es")
        log.info("filled %s", args.site)
    else:
        run()


if __name__ == "__main__":
    main()
