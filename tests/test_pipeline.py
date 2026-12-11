"""CLI entry point of the pipeline."""

from __future__ import annotations

import pytest

from energylens.__main__ import STAGES, main


def test_cli_offers_the_four_stages() -> None:
    """The CLI exposes exactly the pipeline stages, in order."""
    assert list(STAGES) == ["data", "features", "train", "evaluate"]


def test_cli_rejects_an_unknown_stage() -> None:
    """An unknown stage is an argparse error, not a silent no-op."""
    with pytest.raises(SystemExit):
        main(["deploy"])
