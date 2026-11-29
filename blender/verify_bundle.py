# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Independent VTK readback for the rectangular blender/smoke.py fixture."""

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import meshio
import numpy as np


def verify(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["schema_version"] == "0.5"
    assert manifest["project"]["units"] == "mm"
    assert all(check["passed"] for checks in manifest["checks"].values() for check in checks)
    image = ET.parse(bundle / "rve-voxels.vti").find("ImageData")
    plain = manifest["project"]["laminate"]["layers"][0]["weave"]["pattern"]["kind"] == "plain"
    shape = (16, 32, 8) if plain else (64, 128, 8)
    assert image.attrib["WholeExtent"] == " ".join(f"0 {n}" for n in shape)
    spacing = np.fromstring(image.attrib["Spacing"], sep=" ")
    np.testing.assert_allclose(spacing, [0.125, 0.125, 0.055] if plain else [0.0625, 0.0625, 0.055])
    np.testing.assert_array_equal(np.fromstring(image.attrib["Origin"], sep=" "), [0, 0, 0])
    mesh = meshio.read(bundle / "rve-mesh.vtu")
    points = mesh.points
    cells = mesh.cells_dict["hexahedron"]
    assert cells.shape == (np.prod(shape), 8)
    assert np.unique(points, axis=0).shape == points.shape == (np.prod(np.array(shape) + 1), 3)
    assert cells.min() == 0 and cells.max() == len(points) - 1
    corners = points[cells]
    jac = corners[:, [1, 3, 4]] - corners[:, :1]
    np.testing.assert_allclose(np.linalg.det(jac), np.prod(spacing))
    offsets = np.array(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    )
    np.testing.assert_allclose(corners, corners[:, :1] + offsets * spacing, atol=1e-12)
    for axis, n in enumerate(shape):
        grid = cells.reshape(*shape, 8)
        left = np.take(grid, range(n - 1), axis=axis)
        right = np.take(grid, range(1, n), axis=axis)
        np.testing.assert_array_equal(
            np.sort(left[..., offsets[:, axis] == 1]), np.sort(right[..., offsets[:, axis] == 0])
        )
    indices = np.rint(corners.mean(axis=1) / spacing - 0.5).astype(int).T
    image_fields = image.findall("Piece/CellData/DataArray")
    assert {a.attrib["Name"] for a in image_fields} == set(mesh.cell_data)
    for array in image_fields:
        name = array.attrib["Name"]
        components = int(array.get("NumberOfComponents", 1))
        raw = np.fromstring(array.text, sep=" ")
        values = raw.reshape(*shape[::-1], components).transpose(2, 1, 0, 3)
        from_grid = values[tuple(indices)].reshape(len(cells), components)
        np.testing.assert_allclose(
            mesh.cell_data[name][0].reshape(from_grid.shape), from_grid, atol=1e-7
        )
    ids = mesh.cell_data["material_id"][0]
    materials, counts = np.unique(ids, return_counts=True)
    np.testing.assert_array_equal(materials, [1, 2])
    if plain:
        np.testing.assert_allclose(counts / len(ids), [0.5, 0.5])
    else:
        fractions = manifest["summaries"]["volume"]["volume_fractions"]["by_material"]
        np.testing.assert_allclose(counts / len(ids), [fractions[str(i)] for i in materials])
    e1, e2 = [mesh.cell_data[name][0] for name in ("orientation_e1", "orientation_e2")]
    for axis_data in (e1, e2):
        assert not axis_data[ids == 1].any()
        np.testing.assert_allclose(np.linalg.norm(axis_data[ids == 2], axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(np.sum(e1 * e2, axis=1), 0, atol=1e-6)
    with np.load(bundle / "rve-mesh.npz", allow_pickle=False) as sidecar:
        meta = json.loads(str(sidecar["metadata_json"]))
        assert meta["periodicity"]["axes"] == ["x", "y"]
        for axis, label in enumerate(("x", "y")):
            vector = np.eye(3)[axis] * shape[axis] * spacing[axis]
            np.testing.assert_allclose(meta["periodicity"]["repeat_vectors"][label], vector)
            for kind in ("node", "cell"):
                prefix = f"periodic__{label}__{kind}_"
                source, target = (sidecar[prefix + key] for key in ("source", "target"))
                if kind == "cell":
                    low = corners[:, offsets[:, axis] == 0].mean(axis=1)
                    high = corners[:, offsets[:, axis] == 1].mean(axis=1)
                else:
                    low = high = points
                np.testing.assert_array_equal(
                    np.sort(source), np.flatnonzero(np.isclose(low[:, axis], 0))
                )
                np.testing.assert_array_equal(
                    np.sort(target), np.flatnonzero(np.isclose(high[:, axis], vector[axis]))
                )
                np.testing.assert_allclose(high[target], low[source] + vector)
    print("Verified both VTK files, all cell fields and X/Y face maps", bundle)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
