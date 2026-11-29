import numpy as np
import pytest

from nw_microgen.backends.projection_combo import write_tifem

meshio = pytest.importorskip("meshio")


def cube_rows():
    # Two unequal edge lengths and a nonzero origin expose axis or length mistakes.
    points = np.array(
        [[i + 3, 2 * j - 5, 3 * k + 7] for k in range(2) for j in range(3) for i in range(3)], float
    )
    corners = np.array([0, 1, 4, 3, 9, 10, 13, 12])
    cells = np.array([corners + i for i in (0, 1, 3, 4)])
    order = [2, 0, 3, 1]
    materials = np.array([[5, 5], [9, 5], [5, 9], [9, 9]])
    fractions = np.array([[1, 0], [0.8, 0.2], [0.55, 0.45], [1, 0]])
    normals = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0]])
    area = np.array([0, 0.5, 1, 0])
    return (
        points,
        cells[order],
        materials[order],
        fractions[order],
        normals[order],
        dict(mesh_units="mm", area_density=area[order]),
    )


def test_tifem_v1_pair_order_normal_and_region_mesh(tmp_path):
    args = cube_rows()
    report = write_tifem(tmp_path, *args)
    assert report["material_to_phase"] == {"5": 0, "9": 1}
    with np.load(tmp_path / report["geometry"]) as g:
        np.testing.assert_equal(g["schema_version"], 1)
        np.testing.assert_equal(g["shape_xyz"], [2, 2, 1])
        np.testing.assert_allclose(g["element_size_xyz"], [0.001, 0.002, 0.003])
        np.testing.assert_equal(g["mat_id"], [0, 4, 4, 1])
        np.testing.assert_equal(g["pair_code"], [255, 0, 0, 255])
        np.testing.assert_allclose(g["c_plus"], [0, 0.2, 0.55, 0])
        np.testing.assert_allclose(g["a_gamma"], [0, 500, 1000, 0])
        np.testing.assert_equal(g["normal"][1:3], [[0, 1, 0], [-1, 0, 0]])
        np.testing.assert_allclose(
            g["phase_fractions"][:, :2], [[1, 0], [0.2, 0.8], [0.55, 0.45], [0, 1]]
        )
        np.testing.assert_equal(g["pair_plus_phase"], [0, -1, -1, -1, -1, -1])
        np.testing.assert_equal(g["pair_minus_phase"], [1, -1, -1, -1, -1, -1])
    mesh = meshio.read(tmp_path / report["mesh"])
    np.testing.assert_equal(mesh.cell_sets["4"][0], [1, 2])
    np.testing.assert_equal(mesh.cell_sets["0"][0], [0])
    np.testing.assert_equal(mesh.cell_sets["1"][0], [3])
    np.testing.assert_allclose(mesh.points, args[0] * 0.001)
    with np.load(tmp_path / report["original_order"]) as mp:
        np.testing.assert_equal(mesh.cells[0].data, args[1][mp["source_element"]])
    with pytest.raises(FileExistsError):
        write_tifem(tmp_path, *args)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("units", "scale"),
        ("normal", "normal"),
        ("sliver", "fraction"),
        ("area", "cut area"),
        ("grid", "grid"),
        ("order", "order"),
    ],
)
def test_tifem_rejects_invalid_coupon(tmp_path, fault, message):
    p, c, m, f, n, meta = cube_rows()
    if fault == "units":
        meta["mesh_units"] = "unit cell"
    if fault == "normal":
        n[0] = [1, 1, 0]
    if fault == "sliver":
        f[0] = [0.99999, 0.00001]
    if fault == "area":
        meta["area_density"][0] = 0
    if fault == "grid":
        p[0, 0] += 0.1
    if fault == "order":
        c[:, [1, 2]] = c[:, [2, 1]]
    with pytest.raises(ValueError, match=message):
        write_tifem(tmp_path, p, c, m, f, n, meta)
    assert not list(tmp_path.iterdir())
