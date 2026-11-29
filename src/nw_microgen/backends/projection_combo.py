"""Export the TiFEM HEX8 geometry NPZ v1 and its region-labelled Abaqus mesh."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..io.meshio_backend import require_meshio

_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
)
_METRES = {"m": 1.0, "mm": 0.001, "cm": 0.01, "um": 1e-6, "µm": 1e-6, "nm": 1e-9}
_PAIRS = tuple(combinations(range(4), 2))


def _grid(points, cells):
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite Cartesian point coordinates")
    if cells.ndim != 2 or cells.shape[1] != 8 or not len(cells) or cells.dtype.kind not in "iu":
        raise ValueError("TiFEM composite geometry requires a nonempty VTK Hex8 mesh")
    if cells.min() < 0 or cells.max() >= len(points):
        raise ValueError("Invalid Hex8 connectivity")
    origin = points.min(axis=0)
    spacing = np.ptp(points[cells[0]], axis=0)
    if np.any(spacing <= 0):
        raise ValueError("Degenerate cell spacing")
    lattice = (points - origin) / spacing
    if np.max(np.abs(lattice - np.rint(lattice))) > 1e-8:
        raise ValueError("TiFEM requires a uniform axis-aligned Cartesian grid")
    grid = np.rint(lattice).astype(np.int64)
    shape = grid.max(axis=0)
    if np.prod(shape.astype(object)) != len(cells) or np.prod((shape + 1).astype(object)) != len(
        points
    ):
        raise ValueError("TiFEM requires a complete Cartesian grid")
    if len(np.unique(grid, axis=0)) != len(points):
        raise ValueError("Duplicate grid nodes")
    lower = grid[cells[:, 0]]
    if not np.array_equal(grid[cells], lower[:, None, :] + _CORNERS):
        raise ValueError("Expected positive, axis-aligned VTK Hex8 local order")
    ix, iy, iz = lower.T
    ids = ix + shape[0] * (iy + shape[1] * iz)
    order = np.argsort(ids)
    if not np.array_equal(ids[order], np.arange(len(cells))):
        raise ValueError("Duplicate or missing grid cells")
    return order, grid, shape, spacing


def write_tifem(root, points, cells, materials, fractions, normals, metadata):
    """Input materials are real IDs. A mixed-cell normal points from column 1 into 0.

    Supply exact area_density in reciprocal source lengths; points are converted to
    metres. A unit-cell model requires an explicit scale_to_m. Output row i corresponds
    to source_element[i] in original-order.npz. This adapter supports single cuts.
    """
    units = metadata["mesh_units"]
    scale = float(metadata.get("scale_to_m", _METRES.get(units, np.nan)))
    if not np.isfinite(scale) or scale <= 0 or (units in _METRES and scale != _METRES[units]):
        raise ValueError("A consistent positive physical length scale_to_m is required")
    points = np.asarray(points, dtype=float) * scale
    cells = np.asarray(cells)
    order, grid, shape, spacing = _grid(points, cells)
    n = len(cells)
    materials = np.asarray(materials)
    fractions = np.asarray(fractions, dtype=float)
    normals = np.asarray(normals, dtype=float)
    area = np.asarray(metadata.get("area_density"), dtype=float) / scale
    if materials.shape != (n, 2) or materials.dtype.kind not in "iu":
        raise ValueError("Expected two integer material IDs per element")
    if (
        fractions.shape != (n, 2)
        or not np.all(np.isfinite(fractions))
        or np.any(fractions < 0)
        or np.any(fractions > 1)
        or np.any(abs(fractions.sum(axis=1) - 1) > 1e-12)
    ):
        raise ValueError("Expected normalized two-column phase fractions")
    materials = materials[order]
    fractions = fractions[order]
    mixed = materials[:, 0] != materials[:, 1]
    if np.any(fractions[~mixed, 1] != 0) or np.any(fractions[mixed].min(axis=1) < 1e-3):
        raise ValueError(
            "Pure cells require (1,0); TiFEM mixed cells require each fraction >= 1e-3"
        )
    if (
        area.shape != (n,)
        or normals.shape != (n, 3)
        or not np.all(np.isfinite(normals))
        or not np.all(np.isfinite(area))
    ):
        raise ValueError("Expected finite area_density and global normal for every element")
    area = area[order]
    normals = normals[order]
    if (
        np.any(normals[~mixed] != 0)
        or np.any(area[~mixed] != 0)
        or np.any(area[mixed] <= 0)
        or np.any(abs(np.linalg.norm(normals[mixed], axis=1) - 1) > 1e-10)
    ):
        raise ValueError(
            "Mixed cells require positive cut area and a unit normal; pure cells require zeros"
        )
    native = np.unique(materials)
    if len(native) > 4:
        raise ValueError("TiFEM geometry v1 permits at most four constituent phases")
    runtime = native if np.all((native >= 0) & (native <= 3)) else np.arange(len(native))
    phase = runtime[np.searchsorted(native, materials)]
    f = np.zeros((n, 4))
    rows = np.arange(n)
    f[rows, phase[:, 0]] = fractions[:, 0]
    f[rows[mixed], phase[mixed, 1]] = fractions[mixed, 1]
    cp = np.zeros(n)
    outward = np.zeros((n, 3))
    code = np.full(n, 255, dtype=np.uint8)
    mat_id = phase[:, 0].astype(np.int32)
    plus = np.full(6, -1, np.int32)
    minus = plus.copy()
    for k, (a, b) in enumerate(_PAIRS):
        sel = mixed & (phase.min(axis=1) == a) & (phase.max(axis=1) == b)
        if np.any(sel):
            plus[k], minus[k] = a, b
            code[sel] = k
            mat_id[sel] = 4 + k
            cp[sel] = f[sel, a]
            outward[sel] = normals[sel] * np.where(phase[sel, 0] == a, -1, 1)[:, None]
    root = Path(root)
    destination = root / "tifem"
    if destination.exists():
        raise FileExistsError(destination)
    meshio = require_meshio()
    names = (("left", "right"), ("front", "back"), ("bottom", "top"))
    point_sets = {
        name: np.flatnonzero(grid[:, axis] == side * shape[axis])
        for axis, pair in enumerate(names)
        for side, name in enumerate(pair)
    }
    cell_sets = {str(r): [np.flatnonzero(mat_id == r)] for r in np.unique(mat_id)}
    with TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / "tifem"
        staged.mkdir()
        meshio.write(
            staged / "mesh.inp",
            meshio.Mesh(
                points, [("hexahedron", cells[order])], point_sets=point_sets, cell_sets=cell_sets
            ),
        )
        np.savez_compressed(
            staged / "geometry.npz",
            schema_version=np.int64(1),
            elem_id=rows,
            mat_id=mat_id,
            kind=mixed.astype(np.uint8),
            pair_code=code,
            c_plus=cp,
            normal=outward,
            a_gamma=area,
            phase_fractions=f,
            pair_plus_phase=plus,
            pair_minus_phase=minus,
            shape_xyz=shape,
            element_size_xyz=spacing,
            block_shape=np.ones(3, dtype=np.int64),
            periodic_normals=np.bool_(metadata.get("periodic_normals", False)),
        )
        np.savez_compressed(
            staged / "original-order.npz",
            source_element=order,
            source_material=native,
            tifem_phase=runtime,
        )
        staged.rename(destination)
    return dict(
        mesh="tifem/mesh.inp",
        geometry="tifem/geometry.npz",
        original_order="tifem/original-order.npz",
        schema_version=1,
        shape_xyz=shape.tolist(),
        spacing_m=spacing.tolist(),
        mesh_units=units,
        scale_to_m=scale,
        material_to_phase={str(int(m)): int(p) for m, p in zip(native, runtime, strict=True)},
        pair_cells=int(mixed.sum()),
        normal_convention="out of plus (lower runtime phase)",
        block_shape_meaning="one analytical record per element",
    )
