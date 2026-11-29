from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from nw_microgen.io.npz import load_mesh_npz, load_volume_npz, save_mesh_npz, save_volume_npz
from nw_microgen.io.vtk import write_vti, write_vtu


def test_volume_npz_round_trip(tmp_path, plain_volume) -> None:
    path = save_volume_npz(plain_volume, tmp_path / "volume")
    loaded = load_volume_npz(path)
    assert loaded.grid == plain_volume.grid
    np.testing.assert_array_equal(loaded.material_id, plain_volume.material_id)
    np.testing.assert_allclose(loaded.orientation, plain_volume.orientation)


def test_mesh_npz_round_trip(tmp_path, elbow_mesh) -> None:
    path = save_mesh_npz(elbow_mesh, tmp_path / "mesh")
    loaded = load_mesh_npz(path)
    np.testing.assert_allclose(loaded.points, elbow_mesh.points)
    np.testing.assert_array_equal(loaded.cells, elbow_mesh.cells)
    np.testing.assert_array_equal(loaded.cell_fields["ply_id"], elbow_mesh.cell_fields["ply_id"])


def test_vtk_xml_is_well_formed(tmp_path, plain_volume, elbow_mesh) -> None:
    vti = write_vti(plain_volume, tmp_path / "volume.vti")
    vtu = write_vtu(elbow_mesh, tmp_path / "mesh.vtu")
    assert ET.parse(vti).getroot().attrib["type"] == "ImageData"
    assert ET.parse(vtu).getroot().attrib["type"] == "UnstructuredGrid"
