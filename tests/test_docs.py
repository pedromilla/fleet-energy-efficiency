"""Generated README blocks: markers, and figures that come from data/app/metrics.json."""

from __future__ import annotations

import pytest

from energylens import docs


def test_inject_replaces_only_the_named_block() -> None:
    text = "a\n<!-- results:x:start -->\nold\n<!-- results:x:end -->\nb"
    out = docs.inject(text, "x", "new")
    assert out == "a\n<!-- results:x:start -->\nnew\n<!-- results:x:end -->\nb"
    with pytest.raises(ValueError):
        docs.inject(text, "y", "new")


def test_blocks_quote_the_metrics_in_both_languages() -> None:
    m = docs.load()
    mae = m["model"]["test"]["lightgbm"]["mae"]
    assert f"{mae:.2f}" in docs.key_result(m, "en")
    assert f"{mae:.2f}".replace(".", ",") in docs.key_result(m, "es")
    for lang in ("en", "es"):
        tables = docs.results(m, lang)
        assert tables.count("|---|") == 3
        assert "[" not in docs.tldr(m, lang)  # no placeholder left
