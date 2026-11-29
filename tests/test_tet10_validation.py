"""Tet10 readback fixtures generated directly from simple tetrahedral geometries."""

import json
from itertools import permutations

import numpy as np
import pytest

from nw_microgen.io.tet10_validation import validate_tet10

meshio = pytest.importorskip("meshio")
EDGE_ORDER = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))


def elevate(vertices, tets):
    points = list(vertices)
    mids = {}
    cells = []
    for tet in tets:
        cell = list(tet)
        for i, j in EDGE_ORDER:
            edge = tuple(sorted((tet[i], tet[j])))
            if edge not in mids:
                mids[edge] = len(points)
                points.append(np.mean(vertices[list(edge)], axis=0))
            cell.append(mids[edge])
        cells.append(cell)
    return np.array(points), np.array(cells), mids


def pair():
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]])
    return elevate(points, [(0, 1, 2, 3), (0, 2, 1, 4)])


def cube():
    vertices = np.array(list(np.ndindex(2, 2, 2)), dtype=float)
    lookup = {tuple(point): i for i, point in enumerate(vertices)}
    tets = []
    for perm in permutations(range(3)):
        verts = np.vstack(([0, 0, 0], np.cumsum(np.eye(3)[list(perm)], axis=0)))
        tet = [lookup[tuple(p)] for p in verts]
        if np.linalg.det(verts[1:] - verts[0]) < 0:
            tet[1], tet[2] = tet[2], tet[1]
        tets.append(tet)
    return elevate(vertices, tets)


def write(path, points, cells, field="ply_id", binary=True):
    meshio.write(
        path,
        meshio.Mesh(
            points, [("tetra10", cells)], cell_data={field: [np.arange(len(cells), dtype=np.int32)]}
        ),
        binary=binary,
    )


@pytest.mark.parametrize("binary", [False, True])
def test_straight_edges_shared_quadratic_interface(tmp_path, binary):
    points, cells, _ = pair()
    path = tmp_path / "pair.vtu"
    write(path, points, cells, binary=binary)
    report = validate_tet10(path)
    assert report["vtk_cell_type"] == 24 and report["order"] == 2
    assert report["elements"] == 2 and report["points"] == 14 and report["global_edges"] == 9
    assert report["interface_pairs"] == [{"labels": [0, 1], "faces": 1}]
    assert report["internal_faces"] == report["interface_faces"] == 1
    assert report["curved_edges"] == 0
    assert report["minimum_sampled_jacobian"] == pytest.approx(1)
    assert report["integrated_volume"] == pytest.approx(1 / 3)
    json.dumps(report, allow_nan=False)


def test_curved_shared_edge_and_tetrahedral_jacobian(tmp_path):
    points, cells, mid = pair()
    points[mid[(0, 1)], 2] += 0.045
    path = tmp_path / "curved.vtu"
    write(path, points, cells)
    result = validate_tet10(path)
    assert result["curved_edges"] == 1
    assert result["max_midside_offset"] == pytest.approx(0.045)
    assert 0 < result["minimum_sampled_jacobian"] < 1
    assert result["interface_faces"] == 1


def test_off_center_inversion_in_curved_geometry(tmp_path):
    # A positive linear corner tetrahedron, with a bowed 0--1 edge. Its full
    # quadratic Jacobian at the centroid is 1, while at corner 1 it is -2.
    # At this edge N01=4 L0 L1; adding 0.75 along X yields dX/dr=-2 at L1=1.
    points, cells, mids = elevate(np.vstack(([0.0, 0, 0], np.eye(3))), [(0, 1, 2, 3)])
    points[mids[(0, 1)]] += [0.75, 0.05, -0.05]
    path = tmp_path / "folded.vtu"
    write(path, points, cells)
    with pytest.raises(ValueError, match="Tet10 Jacobian"):
        validate_tet10(path)


def test_midside_in_wrong_vtk_edge_slot(tmp_path):
    points, cells, _ = pair()
    cells[1, [4, 5]] = cells[1, [5, 4]]
    path = tmp_path / "permuted.vtu"
    write(path, points, cells)
    with pytest.raises(ValueError, match="edge.*midside|edge order"):
        validate_tet10(path)


def test_disconnected_quadratic_interface(tmp_path):
    points, cells, _ = pair()
    # The adjacent tetrahedron has the same corners, but has its own node on
    # the edge. Give it a slightly different position to exercise the edge-ID
    # check independently of duplicate coordinate detection.
    points = np.vstack((points, points[cells[1, 4]] + [0, 0, 0.0001]))
    cells[1, 4] = len(points) - 1
    path = tmp_path / "split.vtu"
    write(path, points, cells)
    with pytest.raises(ValueError, match="edge.*midside"):
        validate_tet10(path)


def test_scalar_interface_label_optional(tmp_path):
    points, cells, _ = pair()
    path = tmp_path / "material.vtu"
    write(path, points, cells, field="material_id")
    with pytest.raises(ValueError, match="Missing interface field"):
        validate_tet10(path)
    assert validate_tet10(path, interface_field="material_id")["interface_faces"] == 1
    assert validate_tet10(path, interface_field=None)["interface_faces"] == 0


def test_requires_pure_vtk_type_24(tmp_path):
    points, cells, _ = pair()
    path = tmp_path / "tet4.vtu"
    meshio.write(path, meshio.Mesh(points[:5], [("tetra", cells[:, :4])]))
    with pytest.raises(ValueError, match="type 24"):
        validate_tet10(path)


def test_periodic_node_and_face_maps_include_midsides(tmp_path):
    points, cells, _ = cube()
    path = tmp_path / "periodic.vtu"
    write(path, points, cells)
    report = validate_tet10(path, periodic_axes=("x", "y", "z"))
    assert report["integrated_volume"] == pytest.approx(1.0)
    for i, axis in enumerate("xyz"):
        p = report["periodic"][axis]
        assert p["node_pairs"] == 9
        assert p["triangle6_pairs"] == 2
        np.testing.assert_array_equal(p["repeat_vector"], np.eye(3)[i])
    # Move only a positive-X boundary midside tangentially; corner pairing
    # still holds. A quadratic periodic check must reject this mesh.
    mid = np.flatnonzero((points[:, 0] == 1) & (points[:, 1] == 0.5) & (points[:, 2] == 0.5)).item()
    points[mid, 1] += 0.02
    write(path, points, cells)
    assert validate_tet10(path)["minimum_sampled_jacobian"] > 0
    with pytest.raises(ValueError, match="Periodic quadratic boundary"):
        validate_tet10(path, periodic_axes=("x",))
