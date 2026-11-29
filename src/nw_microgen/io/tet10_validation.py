"""Independent readback checks for homogeneous VTU quadratic tetrahedral volumes."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np

from .meshio_backend import require_meshio


# VTK_QUADRATIC_TETRA: the three edges of the base triangle, then its three apex edges.
_EDGES = np.array([(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)])
# Consistently outward reference faces, corners followed by midsides (01, 12, 20).
_FACES = np.array([[1, 2, 3, 5, 9, 8], [0, 3, 2, 7, 9, 6], [0, 1, 3, 4, 8, 7], [0, 2, 1, 6, 5, 4]])
_D_LAMBDA = np.vstack((-np.ones(3), np.eye(3)))
_VERTICES = np.eye(4)
_CENTRE = np.full((1, 4), 0.25)
# Exact degree-three tetrahedral quadrature for det(J) of a quadratic map.
_QUAD = (_VERTICES * 2 + 1) / 6
_PROBES = np.vstack(
    (
        _CENTRE,
        _QUAD,
        _VERTICES,
        _VERTICES[_EDGES].mean(axis=1),
        _VERTICES[_FACES[:, :3]].mean(axis=1),
    )
)


def _derivatives():
    vertices = (4 * _PROBES[:, :, None] - 1) * _D_LAMBDA
    i, j = _EDGES.T
    edges = 4 * (_PROBES[:, i, None] * _D_LAMBDA[j] + _PROBES[:, j, None] * _D_LAMBDA[i])
    return np.concatenate((vertices, edges), axis=1)


def _geometry(points, cells):
    derivative = _derivatives()
    min_det = np.inf
    total = 0.0
    for start in range(0, len(cells), 2048):
        coords = points[cells[start : start + 2048]]
        # Subtract one vertex for numerical stability on translated meshes.
        jac = np.einsum("cna,pnb->cpab", coords - coords[:, :1], derivative)
        det = np.linalg.det(jac)
        extent = np.max(np.ptp(coords, axis=1), axis=1)
        tol = 64 * np.finfo(float).eps * extent**3
        bad = np.argwhere(~np.isfinite(det) | (det <= tol[:, None]))
        if bad.size:
            i, p = bad[0]
            raise ValueError(
                f"Nonpositive or degenerate Tet10 Jacobian in element {start + i} at {_PROBES[p]}"
            )
        min_det = min(min_det, det.min())
        volume = (-0.8 * det[:, 0] + 0.45 * det[:, 1:5].sum(axis=1)) / 6
        if np.any(volume <= 0):
            raise ValueError("Nonpositive integrated Tet10 element volume")
        total += volume.sum()
    return float(min_det), float(total)


def _edge_nodes(points, cells, tolerance):
    corner_ids = np.unique(cells[:, :4])
    mid_ids = cells[:, 4:].reshape(-1)
    if np.intersect1d(corner_ids, mid_ids).size:
        raise ValueError("A midside node is also used as a corner")
    incidences = np.sort(cells[:, _EDGES].reshape(-1, 2), axis=1)
    edges, first, inverse = np.unique(incidences, axis=0, return_index=True, return_inverse=True)
    mid = mid_ids[first]
    if not np.array_equal(mid[inverse], mid_ids):
        raise ValueError("Shared edge has inconsistent Tet10 midside IDs or local edge order")
    if len(np.unique(mid)) != len(edges):
        raise ValueError("A Tet10 midside node is reused by unrelated edges")
    displacement = points[mid] - points[edges].mean(axis=1)
    chords = points[edges[:, 1]] - points[edges[:, 0]]
    away = np.linalg.norm(np.cross(displacement, chords), axis=1) / np.linalg.norm(chords, axis=1)
    offset = np.linalg.norm(displacement, axis=1)
    return {
        "global_edges": len(edges),
        "curved_edges": int(np.sum(away > tolerance)),
        "non_midpoint_edges": int(np.sum(offset > tolerance)),
        "max_midside_offset": float(offset.max()),
        "max_midside_distance_from_chord": float(away.max()),
        "midside_offset_tolerance": float(tolerance),
    }


def _face_owners(cells, labels):
    faces = cells[:, _FACES].reshape(-1, 6)
    corners = faces[:, :3]
    unique, inv, counts = np.unique(
        np.sort(corners), axis=0, return_inverse=True, return_counts=True
    )
    if np.any(counts > 2):
        raise ValueError("Nonmanifold Tet10 face with more than two owners")
    order = np.argsort(inv, kind="stable")
    start = np.cumsum(counts) - counts
    shared = start[counts == 2]
    left, right = order[shared], order[shared + 1]
    if not np.array_equal(np.sort(faces[left]), np.sort(faces[right])):
        raise ValueError("Tet10 face corners coincide but its six nodes are not shared")
    a, b, c = corners.T
    parity = (a > b) ^ (a > c) ^ (b > c)
    if np.any(parity[left] == parity[right]):
        raise ValueError("Adjacent tetrahedra have the same oriented face winding")
    pair_counts = []
    if labels is not None:
        pairs = np.sort(np.stack((labels[left // 4], labels[right // 4]), axis=1))
        interfaces = pairs[pairs[:, 0] != pairs[:, 1]]
        for pair, count in zip(*np.unique(interfaces, axis=0, return_counts=True)):
            pair_counts.append({"labels": pair.tolist(), "faces": int(count)})
    return faces[order[start[counts == 1]]], len(unique), len(shared), pair_counts


def _translated_node_ids(points, source, target, shift, tol):
    # Spatial bins plus neighboring bins tolerate tiny Gmsh coordinate differences,
    # including values on opposite sides of a rounding boundary.
    origin = points.min(axis=0)
    bins = {}
    for idx in target:
        key = tuple(np.floor((points[idx] - origin) / tol).astype(np.int64))
        bins.setdefault(key, []).append(idx)
    neighbors = list(product((-1, 0, 1), repeat=3))
    mapped = {}
    for idx in source:
        expected = points[idx] + shift
        key = np.floor((expected - origin) / tol).astype(np.int64)
        candidates = [j for delta in neighbors for j in bins.get(tuple(key + delta), ())]
        close = [j for j in candidates if np.max(np.abs(points[j] - expected)) <= tol]
        if len(close) != 1:
            raise ValueError(
                "Periodic quadratic boundary nodes do not have a unique translated image"
            )
        mapped[int(idx)] = int(close[0])
    if set(mapped.values()) != set(target) or len(mapped) != len(target):
        raise ValueError("Periodic Tet10 node map is not bijective")
    return mapped


def _periodic(points, boundary, axes, tol, node_maps=None):
    maps = {}
    for axis in axes:
        dim = "xyz".index(axis)
        coord = points[:, dim]
        lo, hi = coord.min(), coord.max()
        planes = []
        for value in (lo, hi):
            faces = boundary[np.all(np.abs(coord[boundary[:, :3]] - value) <= tol, axis=1)]
            if not len(faces) or np.any(np.abs(coord[faces] - value) > tol):
                raise ValueError(
                    f"Expected planar quadratic boundary triangles on {axis} = {value}"
                )
            planes.append(faces)
        low, high = planes
        shift = np.eye(3)[dim] * (hi - lo)
        mapped = _translated_node_ids(points, np.unique(low), np.unique(high), shift, tol)

        if node_maps is not None:
            node_maps[axis] = mapped

        # Compare three undirected edges plus their midside IDs to preserve the
        # full quadratic triangle, including each midside's association.
        def triangles(faces, index):
            out = set()
            for row in faces:
                a, b, c, ab, bc, ca = (index(int(i)) for i in row)
                out.add(
                    tuple(
                        sorted(
                            (min(i, j), max(i, j), k)
                            for i, j, k in ((a, b, ab), (b, c, bc), (c, a, ca))
                        )
                    )
                )
            return out

        if triangles(low, mapped.__getitem__) != triangles(high, int):
            raise ValueError(f"Periodic Tet10 faces have different triangulations on {axis}")
        maps[axis] = {
            "node_pairs": len(mapped),
            "triangle6_pairs": len(low),
            "repeat_vector": shift.tolist(),
        }
    return maps


def validate_tet10(path, interface_field="ply_id", periodic_axes=()) -> dict:
    """Read a homogeneous type-24 VTU and verify quadratic connectivity and geometry.

    The optional integer field identifies interfaces by changes between adjacent
    elements. Omit it with None for unlabeled volumes. Periodic checks apply to
    translated opposite Cartesian planes of the physical bounding box. Positive
    Jacobians at the listed probes are a diagnostic, not a global positivity proof.
    """
    path = Path(path)
    if path.suffix.lower() != ".vtu":
        raise ValueError("Tet10 validator requires a VTU volume")
    axes = tuple(periodic_axes)
    if len(set(axes)) != len(axes) or any(x not in ("x", "y", "z") for x in axes):
        raise ValueError("Periodic axes must be distinct x, y, z labels")
    mesh = require_meshio().read(path, file_format="vtu")
    if not mesh.cells or any(b.type != "tetra10" for b in mesh.cells):
        raise ValueError("Expected homogeneous VTK_QUADRATIC_TETRA (VTK type 24)")
    cells = np.concatenate([b.data for b in mesh.cells])
    points = np.asarray(mesh.points, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.all(np.isfinite(points))
        or not len(cells)
        or cells.shape[1:] != (10,)
        or cells.min() < 0
        or cells.max() >= len(points)
    ):
        raise ValueError("Invalid Tet10 points or ten-node connectivity")
    if np.any(np.diff(np.sort(cells), axis=1) == 0) or len(np.unique(cells)) != len(points):
        raise ValueError("Repeated local Tet10 node IDs or unused points")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Coincident points have different IDs in a conforming Tet10 mesh")
    labels = None
    if interface_field is not None:
        if interface_field not in mesh.cell_data:
            raise ValueError(f"Missing interface field {interface_field!r}")
        labels = np.concatenate(mesh.cell_data[interface_field]).reshape(-1)
        if len(labels) != len(cells) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Interface labels must be one integer per element")
    scale = float(np.ptp(points, axis=0).max())
    tolerance = max(1e-9 * scale, 32 * np.finfo(float).eps * np.abs(points).max())
    edge_info = _edge_nodes(points, cells, tolerance)
    boundary, face_count, internal, pair_counts = _face_owners(cells, labels)
    jac_min, volume = _geometry(points, cells)
    return {
        "element_type": "VTK_QUADRATIC_TETRA",
        "vtk_cell_type": 24,
        "order": 2,
        "elements": len(cells),
        "points": len(points),
        **edge_info,
        "unique_faces": face_count,
        "internal_faces": internal,
        "boundary_faces": len(boundary),
        "interface_field": interface_field,
        "interface_faces": sum(p["faces"] for p in pair_counts),
        "interface_pairs": pair_counts,
        "minimum_sampled_jacobian": jac_min,
        "jacobian_samples_per_element": len(_PROBES),
        "jacobian_sampling": "corners, midsides, face centroids, centroid and four interior cubic quadrature points",
        "integrated_volume": volume,
        "periodic": _periodic(points, boundary, axes, tolerance),
    }
