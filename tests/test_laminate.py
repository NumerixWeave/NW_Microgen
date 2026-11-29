from __future__ import annotations

import numpy as np

from nw_microgen.constants import Role
from nw_microgen.geometry.laminate import LaminateSampler


def test_layer_indices_follow_stack_boundaries(laminate_spec) -> None:
    sampler = LaminateSampler(laminate_spec.laminate, laminate_spec.void_material_id)
    values = np.asarray([-0.01, 0.0, 0.399, 0.4, 0.579, 0.58, 1.219, 1.22])
    assert sampler.layer_indices(values).tolist() == [-1, 0, 0, 1, 1, 2, 4, -1]


def test_ud_and_interlayer_semantics(laminate_spec) -> None:
    sampler = LaminateSampler(laminate_spec.laminate, laminate_spec.void_material_id)
    sampled = sampler.sample(
        np.asarray([0.2, 0.2]),
        np.asarray([0.2, 0.2]),
        np.asarray([0.49, 0.61]),
    )
    assert sampled.material_id.tolist() == [4, 1]
    assert sampled.role_id.tolist() == [int(Role.UD), int(Role.INTERLAYER)]
    assert sampled.ply_id.tolist() == [1, 2]
    np.testing.assert_allclose(sampled.fiber_volume_fraction, [0.48, 0.0])
