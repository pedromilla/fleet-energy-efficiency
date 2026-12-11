"""Static PNG versions of the app charts for the README and the portfolio (`make figures`).

Needs kaleido and a local Chrome or Chromium (and network access for the map tiles).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import polars as pl

from energylens import charts, electrify
from energylens.config import APP_DATA, FIGURES

log = logging.getLogger(__name__)


def build(data_dir: Path = APP_DATA) -> dict:
    tables = {p.stem: pl.read_parquet(p) for p in data_dir.glob("*.parquet")}
    m = json.loads((data_dir / "metrics.json").read_text(encoding="utf-8"))
    trips, coaching = tables["trips"], tables["coaching"]
    top = int(coaching.sort("driving", descending=True)["veh_id"][0])
    trip = (
        trips.filter(pl.col("veh_id") == top)
        .sort("shap_driving", descending=True)
        .row(0, named=True)
    )
    e = m["electrification"]
    v = electrify.evaluate(
        tables["vehicle_days"],
        tables["vehicle_fuel"],
        pl.DataFrame(e["ev_curve"]),
        e["distance_scale"],
        electrify.Assumptions(**m["defaults"]),
    )
    return {
        "f1_mapa": charts.map_figure(tables["cells"]),
        "f2_cascada": charts.waterfall_figure(trip),
        "f3_capacitar": charts.coaching_figure(coaching, 15),
        "f4_electrificar": charts.ev_bubbles(v, electrify.DEFAULT.ev_range_km),
        "f5_resultados": charts.results_figure(m),
    }


def run(out_dir: Path = FIGURES, copy_to: Path | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fig in build().items():
        path = out_dir / f"{name}.png"
        fig.write_image(path, width=1100, height=fig.layout.height or 560, scale=2)
        paths.append(path)
        if copy_to:
            copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy_to / path.name)
    log.info("wrote %s", [p.name for p in paths])
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--copy-to", type=Path, help="also copy the PNGs to this folder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(copy_to=args.copy_to)


if __name__ == "__main__":
    main()
