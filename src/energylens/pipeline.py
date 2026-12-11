"""Pipeline stages: data (6.1), features and privacy (6.2-6.3), model (6.4), evaluate (6.5-6.6)."""

from __future__ import annotations


def run_data() -> dict[str, object]:
    """Download VED (pinned commit and SHA-256), extract it and write the trip table (6.1)."""
    from energylens import ingest

    return ingest.run()


def run_features() -> dict[str, object]:
    """Physical features per trip: fuel, electricity, kinetic energy, idle, stops (6.2)."""
    from energylens import physics, privacy

    summary = physics.run()
    summary["h3"] = privacy.run()
    return summary


def run_train() -> dict[str, object]:
    """Quantile model of expected consumption, baselines and SHAP (step 6.4)."""
    from energylens import model

    return model.run()


def run_evaluate() -> dict[str, object]:
    """Electric replacement (6.5), then the app tables and the generated docs (6.6)."""
    from energylens import app_data, docs, electrify

    summary = electrify.run()
    summary["app_data"] = app_data.run()
    docs.run()
    return summary
