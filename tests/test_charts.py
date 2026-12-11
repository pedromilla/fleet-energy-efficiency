"""Chart helpers that carry logic: the diverging map colours."""

from __future__ import annotations

import numpy as np

from energylens import charts


def test_diverging_scale_is_centred_on_the_median_and_clipped() -> None:
    values = np.arange(1.0, 102.0)  # median 51
    t, lo, mid, hi = charts.diverging(values)
    assert mid == 51.0 and lo < mid < hi
    assert t[50] == 0.0
    assert t.min() == -1.0 and t.max() == 1.0


def test_map_colours_use_the_palette_ends_and_gray_for_missing() -> None:
    values = np.array([1.0, 50.0, 100.0, np.nan] + [50.0] * 20)
    colors = charts.map_colors(values)
    assert colors[0][:3] == charts._rgb(charts.LOW).astype(int).tolist()
    assert colors[2][:3] == charts._rgb(charts.HIGH).astype(int).tolist()
    assert colors[3][3] < colors[0][3]  # missing values are fainter
