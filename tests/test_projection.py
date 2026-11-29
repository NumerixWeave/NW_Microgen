import json
import numpy as np
import pytest
from nw_microgen.capabilities import PresetRequest, PROTOCOL
from nw_microgen import projection
from nw_microgen.projection_rules import NODES, rule, shape
from nw_microgen.core.grid import VoxelGrid
from nw_microgen.core.volume import LabeledGrid
from nw_microgen.io.npz import save_volume_npz

meshio = pytest.importorskip("meshio")


def fixture(root, preset="project.hex20.v1", op="assign.combo", curve=False, **overrides):
    kind = projection.KINDS[preset]
    ref = NODES[kind]
    scaled = ref if kind == "tetra10" else (1 + ref) / 2
    xyz = [0.1, 0.05, 0.07] + scaled * np.array([0.2, 0.1, 0.13])
    if curve:
        xyz[-1] += [0.009, -0.003, 0.002]
    name = root / "independent.vtu"
    meshio.write(
        name,
        meshio.Mesh(xyz, [(kind, [np.arange(len(ref))])], cell_data={"mesh_id": [np.array([93])]}),
    )
    source = root / "source.json"
    source.write_text(
        json.dumps(
            dict(
                protocol=PROTOCOL,
                preset="laminate.oblique.v1",
                operation="grid-bundle",
                parameters={"offset": 0.0, "phase_fraction": 0.37},
            )
        )
    )
    params = (
        dict(
            mesh_path=name.name,
            source_path=source.name,
            element_id_field="mesh_id",
            material_map='{"1":10,"2":30}',
        )
        | overrides
    )
    return PresetRequest(protocol=PROTOCOL, preset=preset, operation=op, parameters=params)


@pytest.mark.parametrize("preset", ["project.hex8.v1", "project.hex20.v1"])
@pytest.mark.parametrize("shift", [0.0, 1.0])
def test_analytic_combo_triangle_cut_and_replay(tmp_path, preset, shift):
    job = fixture(tmp_path, preset, shift_x=shift, wrap_x=bool(shift))
    projection.export(job, tmp_path, tmp_path / "bundle")
    with np.load(tmp_path / "bundle/assignments.npz") as a:
        # Right triangle cut off the top-right XY corner, extruded through z.
        np.testing.assert_allclose(a["fractions"], [[0.84, 0.16]], atol=2e-14)
        np.testing.assert_allclose(a["area_density"], [0.08 * np.sqrt(2) / 0.02])
        np.testing.assert_allclose(a["cell_volume"], [0.02 * 0.13])
        np.testing.assert_allclose(a["normal"], [[-(2**-0.5), -(2**-0.5), 0.0]])
        assert a["material_pair"].tolist() == [[10, 30]]
        assert a["source_material_pair"].tolist() == [[1, 2]]
        assert a["element_id"].tolist() == [93]
    replay = PresetRequest.model_validate_json((tmp_path / "bundle/request.json").read_bytes())
    projection.export(replay, tmp_path / "bundle", tmp_path / "again")
    assert (tmp_path / "again/assignments.npz").read_bytes() == (
        tmp_path / "bundle/assignments.npz"
    ).read_bytes()
    assert (tmp_path / "bundle/inputs/mesh.vtu").read_bytes() == (
        tmp_path / "independent.vtu"
    ).read_bytes()


@pytest.mark.parametrize(
    "preset,op,q",
    [
        ("project.hex8.v1", "gp8", 8),
        ("project.hex20.v1", "gp8", 8),
        ("project.hex20.v1", "gp27", 27),
        ("project.tet10.v1", "gp4", 4),
    ],
)
def test_shape_rule_and_curved_point_coordinates(tmp_path, preset, op, q):
    kind = projection.KINDS[preset]
    job = fixture(tmp_path, preset, "assign." + op, curve=kind != "hexahedron")
    a = projection.evaluate(job, tmp_path)[-1]
    refs, weights = rule(kind, op)
    assert np.allclose(shape(kind, NODES[kind]), np.eye(len(NODES[kind])))
    assert weights.sum() == pytest.approx(1 / 6 if kind == "tetra10" else 8.0)
    if kind == "tetra10":
        factor = 4 * refs[:, 1] * refs[:, 2]
        base = refs
    else:
        r, s, t = refs.T
        factor = (1 - r) * (1 + s) * (1 - t * t) / 4 if kind == "hexahedron20" else np.zeros(q)
        base = (1 + refs) / 2
    expected = (
        [0.1, 0.05, 0.07] + base * [0.2, 0.1, 0.13] + factor[:, None] * [0.009, -0.003, 0.002]
    )
    np.testing.assert_allclose(a["mesh_coordinates"][0], expected)
    np.testing.assert_equal(
        a["material_id"][0], np.where(expected[:, 0] + expected[:, 1] < 0.37, 10, 30)
    )
    assert a["material_id"].shape == (1, q)


def test_projection_rejects(tmp_path):
    for kwargs, error in [
        ({"curve": True}, "Cartesian"),
        ({"shift_y": 2.0}, "out-of-domain"),
        ({"material_map": '{"1":4}'}, "every declared"),
        ({"op": "assign.gp4"}, "Unsupported"),
        ({"source_units": "mm"}, "units disagree"),
    ]:
        job = fixture(tmp_path, **kwargs)
        with pytest.raises(ValueError, match=error):
            projection.export(job, tmp_path, tmp_path / "bad")
        assert not (tmp_path / "bad").exists()


def test_transformed_saved_field_identities_and_declared_wrap(tmp_path):
    job = fixture(tmp_path, op="assign.center", rotate_z=90.0, shift_x=0.6, shift_y=0.1)
    grid = VoxelGrid((2, 1, 1), (0.5, 1.0, 1.0), (0.0, 0.0, 0.0))
    ids = np.array([1, 2], np.uint16).reshape(grid.shape)
    volume = LabeledGrid(
        grid,
        dict(material_id=ids, orientation_id=ids + 10, grain_id=ids + 20),
        dict(units="unit-cell", periodic_axes=["x"], materials=[{"id": 1}, {"id": 2}]),
    )
    save_volume_npz(volume, tmp_path / "grid.npz")
    job.parameters["source_path"] = "grid.npz"
    a = projection.evaluate(job, tmp_path)[-1]
    np.testing.assert_allclose(a["source_coordinates"][0, 0], [0.5, 0.3, 0.135])
    assert [
        a[k].item() for k in ("source_material_id", "material_id", "grain_id", "orientation_id")
    ] == [2, 30, 22, 12]
    job.parameters.update(wrap_y=True)
    with pytest.raises(ValueError, match="undeclared"):
        projection.evaluate(job, tmp_path)


@pytest.mark.parametrize(
    "source",
    [
        "grains.periodic.v1",
        "inclusions.mono.v1",
        "inclusions.poly.v1",
        "fibers.short.v1",
        "spheres.void.v1",
        "spheres.solid.v1",
    ],
)
def test_native_seeded_membership(tmp_path, source):
    job = fixture(tmp_path, op="assign.center", material_map="{}")
    (tmp_path / "source.json").write_text(
        json.dumps(
            dict(
                protocol=PROTOCOL,
                preset=source,
                parameters={"seed": 7},
                operation="gmsh.spheres.tet10" if source.startswith("spheres.") else "grid-bundle",
            )
        )
    )
    a = projection.evaluate(job, tmp_path)[-1]
    key = "grain_id" if source.startswith("grains.") else "instance_id"
    assert a[key].shape == (1, 1)
    if key == "grain_id":
        assert np.linalg.norm(a["orientation_quaternion"]) == pytest.approx(1)


def test_explicit_void_label_preserves_mesh(tmp_path):
    from nw_microgen.projection_sources import open_source

    job = fixture(tmp_path, op="assign.center", material_map='{"0":90,"1":11}')
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            dict(
                protocol=PROTOCOL,
                preset="spheres.void.v1",
                operation="gmsh.spheres.tet10",
                parameters={"seed": 5},
            )
        )
    )
    sphere = open_source(source)[-1]["source_metadata"]["particles"][0]
    center = np.array([0.2, 0.1, 0.135])
    job.parameters.update(dict(zip(("shift_x", "shift_y", "shift_z"), sphere["center"] - center)))
    arrays = projection.evaluate(job, tmp_path)[-1]
    assert arrays["source_material_id"].item() == 0 and arrays["material_id"].item() == 90
    assert arrays["instance_id"].item() == sphere["instance_id"]
    assert arrays["element_id"].tolist() == [93]


def test_invalid_geometry_and_unknown_grid_label(tmp_path):
    job = fixture(tmp_path, op="assign.gp8")
    mesh = meshio.read(tmp_path / "independent.vtu")
    mesh.points[:, 0] = 1.0 - mesh.points[:, 0]
    meshio.write(tmp_path / "independent.vtu", mesh)
    with pytest.raises(ValueError, match="Jacobian"):
        projection.evaluate(job, tmp_path)
    job = fixture(tmp_path, op="assign.center", material_map="{}")
    grid = VoxelGrid((1, 1, 1), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
    volume = LabeledGrid(
        grid,
        {"material_id": np.full(grid.shape, 49, np.uint16)},
        dict(units="unit-cell", materials=[{"id": 1}]),
    )
    save_volume_npz(volume, tmp_path / "field.npz")
    job.parameters["source_path"] = "field.npz"
    with pytest.raises(ValueError, match="49"):
        projection.evaluate(job, tmp_path)


def test_internal_periodic_seam_and_pure(tmp_path):
    job = fixture(tmp_path, shift_x=0.8, shift_y=0.2, wrap_x=True)
    a = projection.evaluate(job, tmp_path)[-1]
    np.testing.assert_allclose(a["fractions"], [[0.84, 0.16]])
    job.parameters.update(shift_x=-0.1, shift_y=-0.05)
    a = projection.evaluate(job, tmp_path)[-1]
    np.testing.assert_equal(a["material_pair"], [[10, 10]])
    np.testing.assert_equal(a["normal"], [[0, 0, 0]])
