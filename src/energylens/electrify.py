"""Electric replacement: share of driving days a reference EV covers, and annual savings (6.5).

For each ICE and HEV vehicle: its driving days (sum of trip distances per calendar day), the
day's temperature, its own measured fuel consumption. A day is covered when its distance fits in
the EV's effective range that day: EPA range x usable share x cold factor, the cold factor
measured on VED's own electric vehicles (their consumption at the day's temperature over their
median consumption).

Distances: the published trips are shortened by the authors' de-identification (the paper
reports 3.6 times more mileage than the published trajectories add up to), so two scenarios
bracket the truth: published distances (an upper bound on coverage) and distances scaled per
vehicle type by the paper's mileage over the published one.

Both scenarios still overstate coverage: VED only keeps driving inside Ann Arbor, so the long trips
that would exhaust a battery are missing. Savings are reported per 1,000 km (they depend on each
vehicle's measured consumption) and per year at the observed distance, a lower bound.

Every assumption is in Assumptions with its source; the app can change them and call evaluate().
Light module (numpy and polars): it computes, it never trains.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl

from energylens.config import PROCESSED, REPORTS
from energylens.constants import LITERS_PER_GALLON

log = logging.getLogger(__name__)

KM_PER_MILE = 1.609344
LB_PER_KG = 1 / 0.45359237
# Fleet mileage before de-identification: Oh et al. 2020, Table I (miles).
PAPER_MILES = {"ICE": 199_331 + 14_136, "HEV": 109_840 + 466, "PHEV": 45_470, "EV": 4_721}
TEMP_BIN_C = 5.0
MIN_DAYS = 20
MIN_FUEL_TRIPS = 5


@dataclass(frozen=True)
class Assumptions:
    """Editable; every default has a source (or says ASSUMPTION)."""

    # Reference EV: 2018 Nissan Leaf, EPA range 151 mi and 30 kWh/100 mi from the wall
    # (fueleconomy.gov, 2018 Nissan Leaf).
    ev_range_km: float = 151 * KM_PER_MILE
    ev_kwh_per_100km: float = 30 / KM_PER_MILE
    # ASSUMPTION: share of the rated range planned for daily use (buffer and battery ageing).
    usable_share: float = 0.8
    # Regular gasoline, PADD II Midwest, 2018 annual average (EIA via FRED series GASREGMWA).
    gasoline_usd_per_gal: float = 2.596
    # Electricity, Detroit area, November 2018: 15.0 cents/kWh (U.S. BLS, Average Energy Prices,
    # Detroit, release of 2018-12-21).
    electricity_usd_per_kwh: float = 0.150
    # Tailpipe CO2 of gasoline (U.S. EPA, Greenhouse Gas Emissions from a Typical Passenger Vehicle).
    gasoline_co2_g_per_gal: float = 8_887
    # eGRID2018 subregion RFCM (RFC Michigan) total output CO2 rate and grid gross loss (U.S. EPA).
    grid_co2_lb_per_mwh: float = 1_312.6
    grid_loss: float = 0.0488
    # ASSUMPTION (decision rule): suitable at 95 % of days covered; with occasional charging
    # away from home between 80 % and 95 %.
    suitable_share: float = 0.95
    occasional_share: float = 0.80
    scaled_distances: bool = True
    # Annual distance per vehicle; None = its observed distance per year, a lower bound (VED
    # only records trips inside Ann Arbor, on the days the logger was active).
    annual_km: float | None = None


DEFAULT = Assumptions()


def distance_scale(trips: pl.DataFrame) -> dict[str, float]:
    """Paper mileage over published mileage, per vehicle type."""
    km = dict(trips.group_by("vehicle_type").agg(pl.col("distance_km").sum()).iter_rows())
    return {t: PAPER_MILES[t] * KM_PER_MILE / km[t] for t in PAPER_MILES if km.get(t)}


def ev_temperature_curve(features: pl.DataFrame) -> pl.DataFrame:
    """Median EV consumption per 5 degC bin relative to the overall median (VED's three EVs)."""
    ev = features.filter(pl.col("valid_elec"))
    median = float(ev["elec_kwh_100km"].median())
    curve = (
        ev.with_columns(bin=(pl.col("oat_c") / TEMP_BIN_C).floor() * TEMP_BIN_C)
        .group_by("bin")
        .agg(trips=pl.len(), factor=pl.col("elec_kwh_100km").median() / median)
        .filter(pl.col("trips") >= 15)
        .sort("bin")
    )
    return curve.with_columns(pl.col("bin").cast(pl.Float64))


def cold_factor(oat: np.ndarray, curve: pl.DataFrame) -> np.ndarray:
    """EV consumption factor at each temperature: interpolated, flat beyond the measured bins."""
    centers = curve["bin"].to_numpy() + TEMP_BIN_C / 2
    return np.interp(oat, centers, curve["factor"].to_numpy())


def vehicle_days(features: pl.DataFrame) -> pl.DataFrame:
    """Per vehicle and calendar day: published distance, trips and mean temperature."""
    return (
        features.with_columns(date=pl.col("start_time").dt.date())
        .group_by("veh_id", "vehicle_type", "date")
        .agg(km=pl.col("distance_km").sum(), trips=pl.len(), oat_c=pl.col("oat_c").mean())
        .sort("veh_id", "date")
    )


def vehicle_fuel(features: pl.DataFrame) -> pl.DataFrame:
    """ICE and HEV vehicles with their median L/100 km over valid fuel trips."""
    return (
        features.filter(pl.col("valid_fuel"))
        .group_by("veh_id", "vehicle_type", "vehicle_class")
        .agg(fuel_trips=pl.len(), l_100km=pl.col("fuel_l_100km").median())
        .filter(pl.col("fuel_trips") >= MIN_FUEL_TRIPS)
        .sort("veh_id")
    )


def evaluate(
    days: pl.DataFrame,
    fuel: pl.DataFrame,
    curve: pl.DataFrame,
    scale: dict[str, float],
    a: Assumptions = DEFAULT,
) -> pl.DataFrame:
    """Coverage, annual cost and CO2 of each candidate vehicle under the assumptions."""
    d = days.join(fuel.select("veh_id", "l_100km", "vehicle_class"), on="veh_id")
    factor = cold_factor(d["oat_c"].fill_null(float(d["oat_c"].median())).to_numpy(), curve)
    mult = d["vehicle_type"].replace_strict(scale, default=1.0, return_dtype=pl.Float64).to_numpy()
    km_pub = d["km"].to_numpy()
    km_used = km_pub * mult if a.scaled_distances else km_pub
    # Cold shortens the range; mild days do not stretch it past the rated one.
    reach = a.ev_range_km * a.usable_share / np.maximum(factor, 1.0)
    d = d.with_columns(
        km_used=pl.Series(km_used),
        reach_km=pl.Series(reach),
        covered=pl.Series(km_used <= reach),
        covered_pub=pl.Series(km_pub <= reach),
        ev_kwh=pl.Series(km_used / 100 * a.ev_kwh_per_100km * factor),
        need_km=pl.Series(km_used * np.maximum(factor, 1.0) / a.usable_share),
    )
    usd_per_l = a.gasoline_usd_per_gal / LITERS_PER_GALLON
    co2_g_per_l = a.gasoline_co2_g_per_gal / LITERS_PER_GALLON
    grid_kg_per_kwh = a.grid_co2_lb_per_mwh / LB_PER_KG / 1000 / (1 - a.grid_loss)
    span = (pl.col("date").max() - pl.col("date").min()).dt.total_days() + 1
    v = (
        d.group_by("veh_id", "vehicle_type", "vehicle_class")
        .agg(
            days=pl.len(),
            span_days=span,
            l_100km=pl.col("l_100km").first(),
            km=pl.col("km_used").sum(),
            ev_kwh=pl.col("ev_kwh").sum(),
            coverage=pl.col("covered").mean(),
            coverage_published=pl.col("covered_pub").mean(),
            p95_day_km=pl.col("km_used").quantile(0.95),
            range_needed_km=pl.col("need_km").quantile(a.suitable_share, interpolation="higher"),
        )
        .filter(pl.col("days") >= MIN_DAYS)
    )
    # Per 1,000 km: depends on each vehicle's measured consumption, not on how much VED recorded.
    ev_kwh_per_km = pl.col("ev_kwh") / pl.col("km")
    v = (
        v.with_columns(
            fuel_usd_1000km=pl.col("l_100km") * 10 * usd_per_l,
            ev_usd_1000km=ev_kwh_per_km * 1000 * a.electricity_usd_per_kwh,
            co2_fuel_kg_1000km=pl.col("l_100km") * 10 * co2_g_per_l / 1000,
            co2_ev_kg_1000km=ev_kwh_per_km * 1000 * grid_kg_per_kwh,
            km_year_observed=pl.col("km") * 365.0 / pl.col("span_days"),
        )
        .with_columns(
            savings_usd_1000km=pl.col("fuel_usd_1000km") - pl.col("ev_usd_1000km"),
            co2_saved_kg_1000km=pl.col("co2_fuel_kg_1000km") - pl.col("co2_ev_kg_1000km"),
            km_year=pl.lit(a.annual_km, pl.Float64) if a.annual_km else pl.col("km_year_observed"),
        )
        .with_columns(
            savings_usd_year=pl.col("savings_usd_1000km") * pl.col("km_year") / 1000,
            co2_saved_kg_year=pl.col("co2_saved_kg_1000km") * pl.col("km_year") / 1000,
            category=pl.when(pl.col("coverage") >= a.suitable_share)
            .then(pl.lit("suitable"))
            .when(pl.col("coverage") >= a.occasional_share)
            .then(pl.lit("occasional_charging"))
            .otherwise(pl.lit("not_suitable")),
        )
    )
    return v.sort("savings_usd_year", descending=True)


def summarize(v: pl.DataFrame) -> dict:
    cats = (
        v.group_by("category")
        .agg(
            vehicles=pl.len(),
            savings_usd_year=pl.col("savings_usd_year").sum(),
            co2_saved_t_year=pl.col("co2_saved_kg_year").sum() / 1000,
        )
        .sort("category")
    )
    suitable = v.filter(pl.col("category") == "suitable")
    return {
        "vehicles": v.height,
        "by_category": {
            r["category"]: {k: r[k] for k in ("vehicles", "savings_usd_year", "co2_saved_t_year")}
            for r in cats.iter_rows(named=True)
        },
        "coverage_median": float(v["coverage"].median()),
        "coverage_published_median": float(v["coverage_published"].median()),
        "suitable_savings_median_usd_year": float(suitable["savings_usd_year"].median())
        if suitable.height
        else None,
        "km_year_median": float(v["km_year"].median()),
        "p95_day_km_median": float(v["p95_day_km"].median()),
        "co2_worse_with_ev": int((v["co2_saved_kg_1000km"] < 0).sum()),
        "range_needed_km_median": float(v["range_needed_km"].median()),
        "range_needed_km_p90": float(v["range_needed_km"].quantile(0.9)),
        "savings_median_usd_1000km": float(v["savings_usd_1000km"].median()),
        "co2_saved_median_kg_1000km": float(v["co2_saved_kg_1000km"].median()),
        "by_type": {
            t: {
                "vehicles": p.height,
                "suitable": int((p["category"] == "suitable").sum()),
                "savings_median_usd_year": float(p["savings_usd_year"].median()),
                "savings_median_usd_1000km": float(p["savings_usd_1000km"].median()),
                "co2_saved_median_kg_1000km": float(p["co2_saved_kg_1000km"].median()),
                "co2_worse_with_ev": int((p["co2_saved_kg_1000km"] < 0).sum()),
            }
            for (t,), p in sorted(v.group_by("vehicle_type"), key=lambda g: g[0])
        },
    }


def rounded(x, digits: int = 6):
    """Round floats so the report does not change with the order of parallel sums."""
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, dict):
        return {k: rounded(v, digits) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v, digits) for v in x]
    return x


def run(processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS) -> dict:
    from energylens.ingest import TRIPS_FILE
    from energylens.physics import FEATURES_FILE

    features = pl.read_parquet(processed_dir / FEATURES_FILE)
    trips = pl.read_parquet(processed_dir / TRIPS_FILE)
    scale = distance_scale(trips)
    curve = ev_temperature_curve(features)
    days = vehicle_days(features)
    fuel = vehicle_fuel(features)
    result = evaluate(days, fuel, curve, scale)
    published = evaluate(days, fuel, curve, scale, replace(DEFAULT, scaled_distances=False))
    metrics = {
        "assumptions": asdict(DEFAULT),
        "distance_scale": scale,
        "ev_curve": curve.to_dicts(),
        "scaled": summarize(result),
        "published": summarize(published),
    }
    days.write_parquet(processed_dir / "vehicle_days.parquet")
    fuel.write_parquet(processed_dir / "vehicle_fuel.parquet")
    result.write_parquet(processed_dir / "electrification.parquet")
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "electrification.json").write_text(
        json.dumps(rounded(metrics), indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    (reports_dir / "electrification.md").write_text(report(metrics), encoding="utf-8", newline="\n")
    log.info("electrification: %s", metrics["scaled"])
    return metrics


CATEGORY = {
    "suitable": "Suitable",
    "occasional_charging": "Suitable with occasional charging away from home",
    "not_suitable": "Not suitable",
}


def report(m: dict) -> str:
    a = m["assumptions"]
    lines = [
        "# Electric replacement (step 6.5)",
        "",
        "Generated by `make evaluate` (`src/energylens/electrify.py`). ICE and HEV vehicles with "
        f"{MIN_DAYS}+ driving days and {MIN_FUEL_TRIPS}+ valid fuel trips. A day is covered when "
        "its distance fits in the reference EV's effective range that day: rated range x usable share, shortened by the cold factor when it is above 1.",
        "",
        "## Assumptions",
        "",
        "| Assumption | Value | Source |",
        "|---|--:|---|",
        f"| EV range | {a['ev_range_km']:.0f} km | EPA, 2018 Nissan Leaf (151 mi), fueleconomy.gov |",
        f"| EV consumption from the wall | {a['ev_kwh_per_100km']:.1f} kWh/100 km | EPA, 2018 Nissan Leaf (30 kWh/100 mi) |",
        f"| Usable share of the range | {a['usable_share']:.0%} | ASSUMPTION |",
        f"| Gasoline price | ${a['gasoline_usd_per_gal']:.3f}/gal | EIA, PADD II regular, 2018 average (FRED GASREGMWA) |",
        f"| Electricity price | ${a['electricity_usd_per_kwh']:.3f}/kWh | BLS, Detroit area, November 2018 |",
        f"| Gasoline CO2 | {a['gasoline_co2_g_per_gal']:,.0f} g/gal | EPA, tailpipe |",
        f"| Grid CO2 | {a['grid_co2_lb_per_mwh']:,.1f} lb/MWh, {a['grid_loss']:.2%} losses | EPA eGRID2018, RFCM (Michigan) |",
        f"| Suitable / occasional charging | {a['suitable_share']:.0%} / {a['occasional_share']:.0%} of days | ASSUMPTION (decision rule) |",
        "",
        "Cold factor measured on VED's EVs (median consumption per 5 degC bin over the overall "
        "median): "
        + ", ".join(
            f"{r['bin']:.0f} to {r['bin'] + 5:.0f} degC: {r['factor']:.2f}" for r in m["ev_curve"]
        )
        + ".",
        "",
        "Distance scale (paper mileage / published mileage): "
        + ", ".join(f"{t} x{s:.2f}" for t, s in m["distance_scale"].items())
        + ".",
        "",
        "## Results",
        "",
        "| Category | Vehicles (scaled distances) | Vehicles (published distances) |",
        "|---|--:|--:|",
    ]
    sc, pub = m["scaled"], m["published"]
    for c, label in CATEGORY.items():
        n_sc = sc["by_category"].get(c, {}).get("vehicles", 0)
        n_pub = pub["by_category"].get(c, {}).get("vehicles", 0)
        lines.append(f"| {label} | {n_sc} | {n_pub} |")
    lines += [
        "",
        f"Median share of days covered: {sc['coverage_median']:.1%} with scaled distances, "
        f"{pub['coverage_median']:.1%} with published ones. Rated range that would cover "
        f"{a['suitable_share']:.0%} of days (cold included): median {sc['range_needed_km_median']:.0f} km, "
        f"90th percentile {sc['range_needed_km_p90']:.0f} km across vehicles, against "
        f"{a['ev_range_km']:.0f} km for the reference EV. Range is not what decides for these cars.",
        "",
        "| Type | Vehicles | Savings, USD/1,000 km (median) | CO2 saved, kg/1,000 km (median) | EV emits more CO2 |",
        "|---|--:|--:|--:|--:|",
    ]
    for t in ("ICE", "HEV"):
        r = sc["by_type"].get(t)
        if r:
            lines.append(
                f"| {t} | {r['vehicles']} | {r['savings_median_usd_1000km']:.1f} | "
                f"{r['co2_saved_median_kg_1000km']:.1f} | {r['co2_worse_with_ev']} |"
            )
    lines += [
        "",
        f"At the distance VED observed (median {sc['km_year_median']:,.0f} km/year, a lower bound: "
        "only Ann Arbor, only the days the logger ran) the median vehicle would save "
        f"{sc['by_type']['ICE']['savings_median_usd_year']:,.0f} USD/year (ICE) and "
        f"{sc['by_type']['HEV']['savings_median_usd_year']:,.0f} USD/year (HEV). Annual figures "
        "scale with the distance actually driven; the per-1,000 km ones do not depend on it.",
        "",
        "These are personal cars in Ann Arbor, not a commercial fleet: a delivery or service fleet "
        "drives longer and more regular days. Savings exclude purchase price, maintenance and "
        "charger installation.",
        "",
    ]
    return "\n".join(lines)
