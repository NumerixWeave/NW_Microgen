from __future__ import annotations

import numpy as np

from nw_microgen.analysis.checks import check_volume
from nw_microgen.constants import Role


def test_plain_voxel_fields(plain_volume) -> None:
    assert plain_volume.shape == (20, 20, 8)
    assert set(np.unique(plain_volume.fields["role_id"])) >= {
        int(Role.MATRIX),
        int(Role.WARP),
        int(Role.WEFT),
    }
    assert np.all(plain_volume.fields["inside"] == 1)
    assert abs(sum(plain_volume.volume_fractions().values()) - 1.0) < 1e-12
    assert all(result.passed for result in check_volume(plain_volume))


def test_elbow_voxel_has_padding_and_curved_orientation(elbow_volume) -> None:
    inside = np.asarray(elbow_volume.fields["inside"], dtype=bool)
    assert np.any(inside)
    assert np.any(~inside)
    orientation = elbow_volume.fields["orientation_e1"][inside]
    active = orientation[np.linalg.norm(orientation, axis=-1) > 0]
    assert np.ptp(active[:, 2]) > 0.1
