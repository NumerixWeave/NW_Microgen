"""Independent file-contract checks for the public unit-cell and SVE CLI operations."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from typer.testing import CliRunner

from nw_microgen.cli import app


GRID_PRESETS = (
    "inclusions.mono.v1",
    "inclusions.poly.v1",
    "fibers.short.v1",
    "grains.periodic.v1",
    "laminate.oblique.v1",
)
runner = CliRunner()


def dispatch(parent, preset, operation, parameters=None):
    request = parent / "request.json"
    request.write_text(
        json.dumps(
            {
                "protocol": "nw-microgen.capabilities/1",
                "preset": preset,
                "parameters": parameters or {},
                "operation": operation,
                "options": {},
            }
        )
    )
    bundle = parent / "bundle"
    result = runner.invoke(app, ["run-preset", str(request), "-o", str(bundle)])
    return result, bundle


def read_image(path: Path):
    image = ET.parse(path).getroot().find("ImageData")
    assert image is not None
    extent = np.fromstring(image.attrib["WholeExtent"], dtype=int, sep=" ").reshape(3, 2)
    shape = extent[:, 1] - extent[:, 0]
    np.testing.assert_array_equal(extent[:, 0], [0, 0, 0])
    spacing = np.fromstring(image.attrib["Spacing"], sep=" ")
    origin = np.fromstring(image.attrib["Origin"], sep=" ")
    fields = {}
    for entry in image.findall("Piece/CellData/DataArray"):
        count = int(entry.get("NumberOfComponents", 1))
        dtype = np.int64 if "Int" in entry.attrib["type"] else np.float64
        values = np.fromstring(entry.text, dtype=dtype, sep=" ")
        field = values.reshape(*shape[::-1], count).transpose(2, 1, 0, 3)
        fields[entry.attrib["Name"]] = field if count != 1 else field[..., 0]
    return tuple(shape), spacing, origin, fields


def check_periodic_maps(sidecar, points, corners):
    """Pair the actual boundary faces, whose centres differ by a whole domain."""
    for axis, axis_name in enumerate("xyz"):
        prefix = f"periodic__{axis_name}__"
        vector = np.eye(3)[axis]
        for kind in ("node", "cell"):
            source = sidecar[prefix + kind + "_source"]
            target = sidecar[prefix + kind + "_target"]
            if kind == "node":
                low = high = points
            else:
                # A Cartesian Hex8 cell's bounding-box centre with the active
                # coordinate replaced by the face coordinate is its face centroid.
                low = corners.mean(axis=1)
                high = low.copy()
                low[:, axis] = corners[:, :, axis].min(axis=1)
                high[:, axis] = corners[:, :, axis].max(axis=1)
            np.testing.assert_array_equal(
                np.sort(source), np.flatnonzero(np.isclose(low[:, axis], 0))
            )
            np.testing.assert_array_equal(
                np.sort(target), np.flatnonzero(np.isclose(high[:, axis], 1))
            )
            np.testing.assert_allclose(high[target], low[source] + vector, atol=1e-7)


def check_grain_rotations(fields):
    grain = fields["grain_id"]
    orientation = fields["orientation_id"]
    phase = fields["material_id"]
    assert grain.shape == orientation.shape == phase.shape
    assert np.unique(grain).size > np.unique(phase).size >= 2
    # Compare the stored axes against columns of the explicit active wxyz matrix.
    q = fields["orientation_quaternion"]
    assert q.shape == (*grain.shape, 4)
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1, atol=5e-6)
    w, x, y, z = np.moveaxis(q, -1, 0)
    e1 = np.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), axis=-1)
    e2 = np.stack((2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)), axis=-1)
    np.testing.assert_allclose(fields["orientation_e1"], e1, atol=5e-6)
    np.testing.assert_allclose(fields["orientation_e2"], e2, atol=5e-6)


@pytest.mark.parametrize("preset", GRID_PRESETS)
def test_grid_bundle_vti_vtu_agree_at_physical_cell_centers(tmp_path, preset):
    meshio = pytest.importorskip("meshio")
    result, bundle = dispatch(tmp_path, preset, "grid-bundle", {"resolution": 16})
    assert result.exit_code == 0, (result.output, result.exception)
    (image_path,) = bundle.glob("*.vti")
    (mesh_path,) = bundle.glob("*.vtu")
    shape, spacing, origin, fields = read_image(image_path)
    assert shape == (16, 16, 16)
    np.testing.assert_allclose(origin, [0, 0, 0])
    np.testing.assert_allclose(np.asarray(shape) * spacing, [1, 1, 1])
    mesh = meshio.read(mesh_path)
    assert len(mesh.cells) == 1 and mesh.cells[0].type == "hexahedron"
    cells = mesh.cells[0].data
    assert cells.shape == (np.prod(shape), 8)
    assert len(np.unique(mesh.points, axis=0)) == len(mesh.points) == np.prod(np.add(shape, 1))
    corners = mesh.points[cells]
    det = np.linalg.det(corners[:, [1, 3, 4]] - corners[:, :1])
    np.testing.assert_allclose(det, np.prod(spacing), rtol=1e-6)
    points = corners.mean(axis=1)
    ijk = np.rint((points - origin) / spacing - 0.5).astype(int)
    assert len(np.unique(ijk, axis=0)) == len(ijk)
    np.testing.assert_allclose(origin + (ijk + 0.5) * spacing, points, atol=1e-7)
    assert set(mesh.cell_data) == set(fields)
    for name, field in fields.items():
        expected = field[tuple(ijk.T)]
        (actual,) = mesh.cell_data[name]
        np.testing.assert_allclose(actual.reshape(expected.shape), expected, atol=1e-6)
    if preset == "grains.periodic.v1":
        check_grain_rotations(fields)
    if preset == "laminate.oblique.v1":
        reference = np.where((points[:, 0] + points[:, 1] + 0.013) % 1 < 0.37, 1, 2)
        np.testing.assert_array_equal(fields["material_id"][tuple(ijk.T)], reference)
        assert abs(np.mean(reference == 1) - 0.37) <= 1 / shape[0]
    (sidecar_path,) = bundle.glob("*-mesh.npz")
    with np.load(sidecar_path, allow_pickle=False) as sidecar:
        check_periodic_maps(sidecar, mesh.points, corners)


@pytest.mark.parametrize("operation", ["sve.combo", "sve.batch"])
@pytest.mark.parametrize("preset", GRID_PRESETS)
def test_grid_materials_cannot_be_dispatched_as_pfmic_roles(tmp_path, preset, operation):
    result, bundle = dispatch(tmp_path, preset, operation)
    assert result.exit_code == 2, (result.output, result.exception)
    assert not bundle.exists()


def test_pfmic_combo_labels_are_roles_even_when_tows_share_material(tmp_path):
    h5py = pytest.importorskip("h5py")
    result, bundle = dispatch(tmp_path, "plain-weave.v1", "sve.combo")
    assert result.exit_code == 0, (result.output, result.exception)
    with h5py.File(bundle / "sve.h5") as f:
        group = f["sve0/combo"]
        labels = json.loads(group.attrs["labels_json"])
        assert [(r["id"], r["name"]) for r in labels] == [(1, "MATRIX"), (2, "WARP"), (3, "WEFT")]
        frac = group["vol_frac"][:]
        pair = group["pair"][:]
        np.testing.assert_array_equal(frac.sum(axis=0), np.ones(frac.shape[1:], dtype=frac.dtype))
        np.testing.assert_array_equal(np.unique(pair), [1, 2, 3])
        assert float(frac[2].mean()) > 0
