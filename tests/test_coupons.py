import json
import numpy as np
import pytest

from nw_microgen.capabilities import PROTOCOL, PresetRequest
from nw_microgen import specimens

gmsh = pytest.importorskip("gmsh")
meshio = pytest.importorskip("meshio")


def request(recipe, op, **opts):
    return PresetRequest(
        protocol=PROTOCOL, preset=recipe, operation=op, parameters={}, options=opts
    )


@pytest.mark.parametrize("recipe", specimens.RECIPES)
@pytest.mark.parametrize("op", specimens.OPS)
def test_real_coupon_volumes(tmp_path, recipe, op):
    root = tmp_path / "mesh"
    job = request(recipe, op)
    meta = specimens.export(job, root)
    mesh = meshio.read(root / "fitted.vtu")
    assert len(mesh.cells) == 1 and mesh.cells[0].type == specimens.OPS[op][1]
    assert meta["min_det_jac"] > 0 and meta["integration"]["point_count"] == specimens.OPS[op][3]
    assert len(np.unique(mesh.cells[0].data)) == len(mesh.points)
    if recipe.split(".")[1] in ("scs", "ct", "dct", "sent"):
        assert meta["ligament_cells"] > 0
    if op == "coupon.hex8r":
        assert meta["integration"]["projection_operation"] is None
    with np.load(root / "preview.npz") as data:
        assert len(data["faces"]) == len(data["boundary_id"]) <= 24000
    assert json.loads((root / "request.json").read_text())["backend_versions"] == {
        "gmsh": gmsh.__version__
    }


def test_local_root_seed_and_unchanged_bulk_controls(tmp_path):
    for intervals in (3, 5):
        root = tmp_path / str(intervals)
        m = specimens.export(
            request("coupon.sent.v2", "coupon.hex20r", arc_intervals=intervals), root
        )
        side = meshio.read(root / "boundary.vtu")
        count = np.count_nonzero(
            side.cell_data["boundary_id"][0] == m["boundary_ids"]["notch.root"]
        )
        # At least the requested intervals per quarter arc in every swept layer.
        assert count >= 2 * intervals * 4


def test_integrations_and_failures(tmp_path):
    from nw_microgen.projection_rules import rule

    for op in ("coupon.tet10", "coupon.hex8f", "coupon.hex20r"):
        table = specimens.integration(op)
        p, w = rule(specimens.OPS[op][1], "gp4" if op == "coupon.tet10" else "gp8")
        np.testing.assert_array_equal(p, table["points"])
        np.testing.assert_array_equal(w, table["reference_weights"])
    assert specimens.integration("coupon.hex8r")["reference_weights"] == [8.0]
    job = request("coupon.sent.v2", "coupon.hex8f")
    job.backend_versions = {"gmsh": "unavailable-version"}
    with pytest.raises(ValueError, match="version"):
        specimens.export(job, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_changed_root_seed_cannot_bypass_quality_gate(tmp_path):
    with pytest.raises(ValueError, match="Unqualified.*edge_ratio.*worst cell"):
        specimens.export(
            request("coupon.sent.v2", "coupon.hex20r", arc_intervals=7), tmp_path / "bad"
        )
    assert not (tmp_path / "bad").exists()


def test_regular_reference_shapes_have_unit_quality():
    from nw_microgen.specimens.quality import metrics
    from nw_microgen.projection_rules import CORNERS

    regular = np.array(
        [[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0], [0.5, np.sqrt(3) / 6, np.sqrt(2 / 3)]]
    )
    for kind, p in (("tetra", regular), ("hexahedron", CORNERS)):
        q = metrics(p, np.arange(len(p))[None, :], kind)
        for k in ("mean_ratio_shape", "scaled_jacobian", "neighbor_growth", "edge_ratio"):
            assert q[k]["min"] == pytest.approx(1.0)
