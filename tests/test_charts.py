"""Chart helpers that carry logic: the sequential map colours."""

from __future__ import annotations

import numpy as np

from energylens import charts
from energylens.viz import BRASA


def test_scale_is_clipped_at_the_5th_and_95th_percentiles() -> None:
    values = np.arange(1.0, 102.0)  # median 51
    t, lo, mid, hi = charts.scale(values)
    assert mid == 51.0 and lo < mid < hi
    assert t.min() == 0.0 and t.max() == 1.0
    assert t[50] == 0.5


def test_map_colours_follow_brasa_and_gray_for_missing() -> None:
    values = np.array([1.0, 50.0, 100.0, np.nan] + [50.0] * 20)
    colors = charts.map_colors(values)
    assert colors[0][:3] == charts._rgb(BRASA[0]).astype(int).tolist()
    assert colors[2][:3] == charts._rgb(BRASA[-1]).astype(int).tolist()
    assert colors[0][3] == charts.MAP_ALPHA and colors[3][3] < charts.MAP_ALPHA
    lightness = [sum(c[:3]) for c in colors[:3]]
    assert lightness == sorted(lightness, reverse=True)  # more is darker
