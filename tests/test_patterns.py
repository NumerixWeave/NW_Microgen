from __future__ import annotations

import numpy as np

from nw_microgen.geometry.patterns import plain_pattern, satin_pattern, twill_pattern


def test_plain_pattern_is_periodic() -> None:
    pattern = plain_pattern()
    assert pattern.repeat == (2, 2)
    np.testing.assert_array_equal(pattern.level([0, 1, 2], [0, 1, 2]), [1, 1, 1])
    np.testing.assert_array_equal(pattern.level([0, 0], [0, 1]), [1, -1])


def test_twill_has_requested_float_count() -> None:
    pattern = twill_pattern(2, 2, step=1)
    assert pattern.repeat == (4, 4)
    assert np.all(np.sum(pattern.values > 0, axis=1) == 2)


def test_satin_has_one_binding_point_per_warp() -> None:
    pattern = satin_pattern(5, 2, warp_face=True)
    assert np.all(np.sum(pattern.values < 0, axis=1) == 1)
    assert np.all(np.sum(pattern.values < 0, axis=0) == 1)
