"""Expected fuel consumption of a trip and its explanation (step 6.4).

Target: L/100 km of ICE and HEV trips with a valid fuel target. A quantile LightGBM gives P10,
P50 and P90 of what the trip should consume given its route and traffic, weather and time,
driving dynamics and vehicle. Baselines (each with P10/P50/P90 from its training residuals):
- vehicle average: the vehicle's mean in the training period (its type's mean if unseen);
- linear: least squares on distance, outside temperature and vehicle type (the spec names
  distance and temperature; the type is added so the baseline is not a straw man).

Validation: (1) temporal test: train on trips before 2018-09-01, evaluate on September to
November 2018 (the same fleet, later months); (2) GroupKFold by vehicle on the training period
(new vehicles), where the vehicle average is replaced by the type average.

SHAP (TreeSHAP of the P50 model): expected (fleet average) -> contributions of each group of
features -> prediction; the real consumption shows what is left (residual).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from energylens.config import PROCESSED, REPORTS, SEED
from energylens.physics import FEATURES_FILE

log = logging.getLogger(__name__)

TARGET = "fuel_l_100km"
TEST_FROM = datetime(2018, 9, 1)
CALIBRATION_FROM = datetime(2018, 7, 1)  # July and August calibrate the P10-P90 interval
QUANTILES = (0.1, 0.5, 0.9)
GROUPS = {
    "route_traffic": ("distance_km", "speed_mean_kmh", "stops_per_km", "idle_share"),
    "weather_time": ("oat_c", "hour", "weekday"),
    "driving": ("kinetic_kj_per_km", "pke_per_km", "speed_max_kmh"),
    "vehicle": ("vehicle_type", "vehicle_class", "mass_kg", "displacement_l", "fuel_source"),
}
FEATURES = tuple(f for g in GROUPS.values() for f in g)
CATEGORICAL = ("vehicle_type", "vehicle_class", "fuel_source")


@dataclass(frozen=True)
class ModelConfig:
    """Fixed before the first run."""

    rounds: int = 600
    learning_rate: float = 0.05
    leaves: int = 31
    min_child: int = 50
    folds: int = 5
    min_vehicle_trips: int = 5
    seed: int = SEED


CONFIG = ModelConfig()


def load(processed_dir: Path = PROCESSED) -> pl.DataFrame:
    """Valid ICE/HEV fuel trips with model inputs and a train/test flag."""
    f = pl.read_parquet(processed_dir / FEATURES_FILE).filter(pl.col("valid_fuel"))
    return f.with_columns(
        hour=pl.col("start_time").dt.hour().cast(pl.Int8),
        weekday=pl.col("start_time").dt.weekday().cast(pl.Int8),
        test=pl.col("start_time") >= TEST_FROM,
    ).sort("veh_id", "trip")


class Codes:
    """Integer codes of the categorical inputs, learned on training rows."""

    def __init__(self, frame: pl.DataFrame):
        self.maps = {
            c: {v: i for i, v in enumerate(sorted(frame[c].drop_nulls().unique()))}
            for c in CATEGORICAL
        }

    def matrix(self, frame: pl.DataFrame) -> np.ndarray:
        cols = []
        for f in FEATURES:
            if f in CATEGORICAL:
                cols.append(
                    frame[f].replace_strict(self.maps[f], default=None, return_dtype=pl.Float64)
                )
            else:
                cols.append(frame[f].cast(pl.Float64))
        return np.column_stack([c.to_numpy() for c in cols])


class QuantileLGBM:
    """Three LightGBM quantile models; predictions sorted so P10 <= P50 <= P90."""

    def __init__(self, cfg: ModelConfig = CONFIG):
        self.cfg = cfg

    def fit(self, frame: pl.DataFrame) -> QuantileLGBM:
        import lightgbm as lgb

        self.codes = Codes(frame)
        x, y = self.codes.matrix(frame), frame[TARGET].to_numpy()
        cats = [FEATURES.index(c) for c in CATEGORICAL]
        self.models = {}
        for q in QUANTILES:
            params = {
                "objective": "quantile",
                "alpha": q,
                "learning_rate": self.cfg.learning_rate,
                "num_leaves": self.cfg.leaves,
                "min_child_samples": self.cfg.min_child,
                "feature_fraction": 0.9,
                "bagging_fraction": 0.9,
                "bagging_freq": 1,
                "seed": self.cfg.seed,
                "verbose": -1,
                "num_threads": 4,
            }
            data = lgb.Dataset(x, y, feature_name=list(FEATURES), categorical_feature=cats)
            self.models[q] = lgb.train(params, data, num_boost_round=self.cfg.rounds)
        return self

    def predict(self, frame: pl.DataFrame) -> np.ndarray:
        x = self.codes.matrix(frame)
        p = np.column_stack([self.models[q].predict(x) for q in QUANTILES])
        return np.sort(p, axis=1)

    def contributions(self, frame: pl.DataFrame) -> np.ndarray:
        """TreeSHAP of the P50 model: one column per feature plus the base value (last)."""
        return self.models[0.5].predict(self.codes.matrix(frame), pred_contrib=True)


class VehicleAverage:
    """P50 = the vehicle's training mean (type mean if unseen); P10/P90 from its residuals."""

    def fit(self, frame: pl.DataFrame) -> VehicleAverage:
        cfg = CONFIG
        by_veh = frame.group_by("veh_id").agg(n=pl.len(), m=pl.col(TARGET).mean())
        self.veh = dict(
            by_veh.filter(pl.col("n") >= cfg.min_vehicle_trips).select("veh_id", "m").iter_rows()
        )
        self.typ = dict(frame.group_by("vehicle_type").agg(pl.col(TARGET).mean()).iter_rows())
        r = frame[TARGET].to_numpy() / self._p50(frame)
        self.lo, self.hi = np.quantile(r, QUANTILES[0]), np.quantile(r, QUANTILES[2])
        return self

    def _p50(self, frame: pl.DataFrame) -> np.ndarray:
        return np.array(
            [
                self.veh.get(v, self.typ.get(t))
                for v, t in zip(frame["veh_id"], frame["vehicle_type"], strict=True)
            ],
            dtype=float,
        )

    def predict(self, frame: pl.DataFrame) -> np.ndarray:
        m = self._p50(frame)
        return np.column_stack([m * self.lo, m, m * self.hi])


class TypeAverage(VehicleAverage):
    """The vehicle average without vehicles: for GroupKFold, where every vehicle is unseen."""

    def fit(self, frame: pl.DataFrame) -> TypeAverage:
        super().fit(frame)
        self.veh = {}
        r = frame[TARGET].to_numpy() / self._p50(frame)
        self.lo, self.hi = np.quantile(r, QUANTILES[0]), np.quantile(r, QUANTILES[2])
        return self


class Linear:
    """Least squares on distance, outside temperature and vehicle type; quantiles of residuals."""

    def _x(self, frame: pl.DataFrame) -> np.ndarray:
        return np.column_stack(
            [
                np.ones(frame.height),
                frame["distance_km"].to_numpy(),
                frame["oat_c"].cast(pl.Float64).to_numpy(),
                (frame["vehicle_type"] == "HEV").cast(pl.Float64).to_numpy(),
            ]
        )

    def fit(self, frame: pl.DataFrame) -> Linear:
        x, y = self._x(frame), frame[TARGET].to_numpy()
        self.beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        res = y - x @ self.beta
        self.lo, self.hi = np.quantile(res, QUANTILES[0]), np.quantile(res, QUANTILES[2])
        return self

    def predict(self, frame: pl.DataFrame) -> np.ndarray:
        m = self._x(frame) @ self.beta
        return np.column_stack([m + self.lo, m, m + self.hi])


def pinball(y: np.ndarray, p: np.ndarray, q: float) -> float:
    d = y - p
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """MAE of P50, mean pinball loss over the three quantiles, P10-P90 coverage and width."""
    return {
        "mae": float(np.mean(np.abs(y - p[:, 1]))),
        "mape": float(np.mean(np.abs(y - p[:, 1]) / y)),
        "pinball": float(np.mean([pinball(y, p[:, i], q) for i, q in enumerate(QUANTILES)])),
        "coverage_80": float(np.mean((y >= p[:, 0]) & (y <= p[:, 2]))),
        "width_80": float(np.mean(p[:, 2] - p[:, 0])),
    }


def mae_difference(y, a, b, groups, n_boot: int = 2000, seed: int = SEED) -> dict:
    """Mean absolute error of a minus b, with a 95 % bootstrap interval over vehicles."""
    err = np.abs(y - a) - np.abs(y - b)
    ids, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=err)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"difference": float(err.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def conformal_margin(train: pl.DataFrame, cfg: ModelConfig = CONFIG) -> dict:
    """Conformalized quantile regression: fit on trips before July, score July and August.

    Score = max(P10 - y, y - P90); the margin is its (1 - alpha)(1 + 1/n) quantile, added to both
    ends of the interval of the final model (fitted on the whole training period). Added after
    the raw P10-P90 interval under-covered on test; both are reported.
    """
    core = train.filter(pl.col("start_time") < CALIBRATION_FROM)
    cal = train.filter(pl.col("start_time") >= CALIBRATION_FROM)
    p = QuantileLGBM(cfg).fit(core).predict(cal)
    y = cal[TARGET].to_numpy()
    scores = np.maximum(p[:, 0] - y, y - p[:, 2])
    level = min(1.0, (QUANTILES[2] - QUANTILES[0]) * (1 + 1 / len(y)))
    return {
        "margin": float(np.quantile(scores, level)),
        "calibration_trips": len(y),
        "calibration_coverage_raw": float(np.mean(scores <= 0)),
    }


def widen(p: np.ndarray, margin: float) -> np.ndarray:
    out = p.copy()
    out[:, 0] = np.minimum(p[:, 0] - margin, p[:, 1])
    out[:, 2] = np.maximum(p[:, 2] + margin, p[:, 1])
    return out


def cross_validate(train: pl.DataFrame, cfg: ModelConfig = CONFIG) -> dict:
    """GroupKFold by vehicle on the training period: LightGBM, linear and type average."""
    from sklearn.model_selection import GroupKFold

    y = train[TARGET].to_numpy()
    preds = {m: np.zeros((train.height, 3)) for m in ("lightgbm", "linear", "type_average")}
    groups = train["veh_id"].to_numpy()
    for tr, te in GroupKFold(n_splits=cfg.folds).split(groups, groups=groups):
        a, b = train[tr], train[te]
        preds["lightgbm"][te] = QuantileLGBM(cfg).fit(a).predict(b)
        preds["linear"][te] = Linear().fit(a).predict(b)
        preds["type_average"][te] = TypeAverage().fit(a).predict(b)
    return {m: metrics(y, p) for m, p in preds.items()}


def group_contributions(contrib: np.ndarray) -> dict[str, np.ndarray]:
    """Sum of SHAP values per group of features."""
    return {g: contrib[:, [FEATURES.index(f) for f in fs]].sum(axis=1) for g, fs in GROUPS.items()}


def vehicle_table(test: pl.DataFrame, min_trips: int) -> pl.DataFrame:
    """Per vehicle in the test period: actual vs expected, and the driving-style contribution."""
    return (
        test.group_by("veh_id", "vehicle_type", "vehicle_class")
        .agg(
            trips=pl.len(),
            km=pl.col("distance_km").sum(),
            actual=pl.col(TARGET).mean(),
            expected=pl.col("p50").mean(),
            excess=(pl.col(TARGET) - pl.col("p50")).mean(),
            driving=pl.col("shap_driving").mean(),
            driving_se=pl.col("shap_driving").std() / pl.len().sqrt(),
        )
        .filter(pl.col("trips") >= min_trips)
        .with_columns(review=(pl.col("driving") - 1.96 * pl.col("driving_se")) > 0)
        .sort("driving", descending=True)
    )


def run(processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS, cfg=CONFIG) -> dict:
    data = load(processed_dir)
    train, test = data.filter(~pl.col("test")), data.filter(pl.col("test"))
    cv = cross_validate(train, cfg)
    y = test[TARGET].to_numpy()
    lgbm = QuantileLGBM(cfg).fit(train)
    conformal = conformal_margin(train, cfg)
    raw = lgbm.predict(test)
    preds = {
        "lightgbm": raw,
        "lightgbm_conformal": widen(raw, conformal["margin"]),
        "vehicle_average": VehicleAverage().fit(train).predict(test),
        "linear": Linear().fit(train).predict(test),
    }
    test_metrics = {m: metrics(y, p) for m, p in preds.items()}
    groups = test["veh_id"].to_numpy()
    comparisons = {
        b: mae_difference(y, preds["lightgbm"][:, 1], preds[b][:, 1], groups)
        for b in ("vehicle_average", "linear")
    }
    contrib = lgbm.contributions(test)
    grouped = group_contributions(contrib)
    out = test.select(
        "veh_id",
        "trip",
        "start_time",
        "vehicle_type",
        "vehicle_class",
        "distance_km",
        "oat_c",
        TARGET,
        *[
            f
            for f in FEATURES
            if f not in ("vehicle_type", "vehicle_class", "distance_km", "oat_c")
        ],
    ).with_columns(
        p10=pl.Series(preds["lightgbm_conformal"][:, 0]),
        p50=pl.Series(raw[:, 1]),
        p90=pl.Series(preds["lightgbm_conformal"][:, 2]),
        shap_base=pl.Series(contrib[:, -1]),
        **{f"shap_{g}": pl.Series(v) for g, v in grouped.items()},
        **{f"shapf_{f}": pl.Series(contrib[:, i]) for i, f in enumerate(FEATURES)},
    )
    vehicles = vehicle_table(out, cfg.min_vehicle_trips)
    importance = {g: float(np.abs(v).mean()) for g, v in grouped.items()}
    feat_imp = sorted(
        ((f, float(np.abs(contrib[:, i]).mean())) for i, f in enumerate(FEATURES)),
        key=lambda t: -t[1],
    )
    result = {
        "config": asdict(cfg),
        "train_trips": train.height,
        "train_vehicles": train["veh_id"].n_unique(),
        "test_trips": test.height,
        "test_vehicles": test["veh_id"].n_unique(),
        "test_from": str(TEST_FROM.date()),
        "cv": cv,
        "test": test_metrics,
        "comparisons": comparisons,
        "conformal": conformal,
        "shap_groups": importance,
        "shap_features": [{"feature": f, "mean_abs": v} for f, v in feat_imp],
        "base_value": float(contrib[0, -1]),
        "vehicles_ranked": vehicles.height,
        "vehicles_review": int(vehicles["review"].sum()),
    }
    out.write_parquet(processed_dir / "predictions_test.parquet")
    vehicles.write_parquet(processed_dir / "vehicle_efficiency.parquet")
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "model.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (reports_dir / "model.md").write_text(report(result, vehicles), encoding="utf-8", newline="\n")
    log.info("test: %s", test_metrics)
    return result


LABEL = {
    "lightgbm": "LightGBM quantile (P10/P50/P90)",
    "lightgbm_conformal": "LightGBM with conformal interval (calibrated on Jul-Aug)",
    "vehicle_average": "Baseline: vehicle average",
    "type_average": "Baseline: vehicle-type average (stands in for the vehicle average)",
    "linear": "Baseline: linear (distance, temperature, type)",
}
GROUP_LABEL = {
    "route_traffic": "Route and traffic",
    "weather_time": "Weather and time",
    "driving": "Driving dynamics",
    "vehicle": "Vehicle",
}


def report(r: dict, vehicles: pl.DataFrame) -> str:
    def rows(block: dict) -> list[str]:
        return [
            f"| {LABEL[m]} | {v['mae']:.2f} | {v['mape']:.1%} | {v['pinball']:.3f} | "
            f"{v['coverage_80']:.1%} | {v['width_80']:.2f} |"
            for m, v in block.items()
        ]

    head = [
        "| Model | MAE (L/100 km) | MAPE | Pinball | P10-P90 coverage | P10-P90 width |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    lines = [
        "# Expected fuel consumption (step 6.4)",
        "",
        "Generated by `make train` (`src/energylens/model.py`). Target: L/100 km of valid ICE and "
        "HEV trips (fuel from MAF or engine signals with the paper's method; volume with the "
        "assumed E10 density, which scales every model alike).",
        "",
        f"## Temporal test: trips from {r['test_from']} ({r['test_trips']:,} trips, "
        f"{r['test_vehicles']} vehicles), trained on {r['train_trips']:,} earlier trips",
        "",
        *head,
        *rows(r["test"]),
        "",
        "The conformal interval was added after the raw P10-P90 interval under-covered on test; "
        f"its margin ({r['conformal']['margin']:.2f} L/100 km) comes only from July and August "
        f"({r['conformal']['calibration_trips']:,} training trips, raw coverage there "
        f"{r['conformal']['calibration_coverage_raw']:.1%}). P50 is unchanged.",
        "",
        "Paired difference in MAE, LightGBM minus baseline (95 % bootstrap interval over "
        "vehicles):",
        "",
        *[
            f"- {LABEL[b]}: {c['difference']:+.2f} L/100 km "
            f"({c['ci_low']:+.2f} to {c['ci_high']:+.2f})."
            for b, c in r["comparisons"].items()
        ],
        "",
        f"## New vehicles: {r['config']['folds']}-fold GroupKFold by vehicle on the training "
        "period",
        "",
        *head,
        *rows(r["cv"]),
        "",
        "## What explains a trip's consumption (mean |SHAP| of the P50 model, test trips)",
        "",
        f"Expected value of the fleet (SHAP base): {r['base_value']:.2f} L/100 km.",
        "",
        "| Group | Mean abs contribution (L/100 km) |",
        "|---|--:|",
        *[
            f"| {GROUP_LABEL[g]} | {v:.2f} |"
            for g, v in sorted(r["shap_groups"].items(), key=lambda t: -t[1])
        ],
        "",
        "| Feature | Mean abs SHAP |",
        "|---|--:|",
        *[f"| `{d['feature']}` | {d['mean_abs']:.2f} |" for d in r["shap_features"][:10]],
        "",
        f"## Vehicles ({vehicles.height} with at least {r['config']['min_vehicle_trips']} "
        "test trips)",
        "",
        "`driving` is the mean contribution of driving dynamics (kinetic energy per km, its "
        "mass-free version, top speed): how much more or less the vehicle consumes than the "
        "fleet average because of how it is driven. In VED one vehicle is one household's car, "
        "so it stands in for a driver. Kinetic energy also rises in stop-and-go traffic, so this "
        "mixes driving style with route: a list to review, not a verdict.",
        "",
        f"Vehicles whose driving contribution is above zero with 95 % confidence (mean minus "
        f"1.96 standard errors over their trips): {r['vehicles_review']} of {vehicles.height}.",
        "",
    ]
    return "\n".join(lines)
