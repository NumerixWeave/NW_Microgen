from __future__ import annotations

import numpy as np

from nw_microgen.analysis.checks import check_mesh
from nw_microgen.backends.mesh import voxel_to_hex_mesh


def test_elbow_structured_mesh_counts_and_quality(elbow_mesh) -> None:
    assert elbow_mesh.cell_count == 30 * 10 * (4 * 2)
    assert elbow_mesh.point_count == 31 * 11 * 9
    assert np.all(elbow_mesh.center_jacobian_determinants() > 0.0)
    assert all(result.passed for result in check_mesh(elbow_mesh))
    assert set(np.unique(elbow_mesh.cell_fields["ply_id"])) == {0, 1, 2, 3}


def test_voxel_to_hex_preserves_cell_fields(plain_volume) -> None:
    mesh = voxel_to_hex_mesh(plain_volume)
    assert mesh.cell_count == plain_volume.grid.cell_count
    np.testing.assert_array_equal(mesh.cell_fields["material_id"], plain_volume.material_id.reshape(-1))
    assert np.all(mesh.center_jacobian_determinants() > 0.0)
