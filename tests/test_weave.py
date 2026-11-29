from __future__ import annotations

import numpy as np

from nw_microgen.constants import Role
from nw_microgen.geometry.weave import sample_woven_layer
from nw_microgen.models import WovenLayerSpec


def test_plain_crossover_respects_over_under(plain_spec) -> None:
    layer = plain_spec.laminate.layers[0]
    assert isinstance(layer, WovenLayerSpec)
    amplitude = 0.25 * (layer.weave.warp.height + layer.weave.weft.height) + 0.5 * layer.weave.crossover_gap
    sampled = sample_woven_layer(
        layer,
        0,
        np.asarray([0.0, 0.0]),
        np.asarray([0.0, 0.0]),
        np.asarray([amplitude, -amplitude]),
        plain_spec.void_material_id,
    )
    assert sampled.role_id.tolist() == [int(Role.WARP), int(Role.WEFT)]
    assert sampled.material_id.tolist() == [layer.weave.warp_material_id, layer.weave.weft_material_id]


def test_tow_orientation_is_orthonormal(plain_spec) -> None:
    layer = plain_spec.laminate.layers[0]
    assert isinstance(layer, WovenLayerSpec)
    sampled = sample_woven_layer(
        layer,
        0,
        np.linspace(0.0, 2.0, 101),
        np.zeros(101),
        np.zeros(101),
        plain_spec.void_material_id,
    )
    active = np.linalg.norm(sampled.orientation_e1, axis=-1) > 0
    e1 = sampled.orientation_e1[active]
    e2 = sampled.orientation_e2[active]
    np.testing.assert_allclose(np.linalg.norm(e1, axis=-1), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(e2, axis=-1), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.sum(e1 * e2, axis=-1), 0.0, atol=1e-6)
