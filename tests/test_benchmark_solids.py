"""Exercise the core-only projection contract through actual exported mesh rows."""

import json
import numpy as np
import pytest
from nw_microgen import projection
from nw_microgen.capabilities import PROTOCOL, PresetRequest
from nw_microgen.specimens import mapped
from nw_microgen.core.grid import VoxelGrid
from nw_microgen.core.volume import LabeledGrid
from nw_microgen.io.npz import save_volume_npz
from nw_microgen.io.meshio_backend import require_meshio

pytest.importorskip("gmsh")
pytest.importorskip("meshio")


def test_saved_field_core_and_bulk_metadata(tmp_path):
    job = PresetRequest(
        protocol=PROTOCOL,
        preset="coupon.slit-core.v1",
        operation="coupon.mapped.hex20r",
        parameters=dict(elastic_metadata=True, modulus=3210.0, poisson=0.27),
    )
    bundle = tmp_path / "mesh"
    mapped.export(job, bundle)
    field = LabeledGrid(
        grid=VoxelGrid(shape=(4, 4, 2), spacing=(1, 1, 1), origin=(0, -2, 0)),
        fields={"material_id": np.indices((4, 4, 2))[0].astype("uint16") + 1},
        metadata={"units": "mm", "materials": [{"id": i} for i in range(1, 5)]},
    )
    save_volume_npz(field, tmp_path / "source.npz")
    req = PresetRequest(
        protocol=PROTOCOL,
        preset="assign-core.hex20.v1",
        operation="assign.gp8",
        parameters=dict(
            source_path="source.npz",
            mesh_path="mesh/fitted.vtu",
            source_units="mm",
            mesh_units="mm",
        ),
    )
    a = projection.evaluate(req, tmp_path)[-1]
    assert np.array_equal(a["material_id"], 1 + np.floor(a["mesh_coordinates"][:, :, 0]))
    assert (a["bulk_young_modulus_mpa"] == 3210).all() and (a["bulk_poisson_ratio"] == 0.27).all()
    assert np.intersect1d(a["element_id"], a["outer_element_id"]).size == 0
    with pytest.raises(ValueError, match="preserve"):
        projection.evaluate(req.model_copy(update={"preset": "project.hex20.v1"}), tmp_path)
    io = require_meshio()
    mesh = io.read(bundle / "fitted.vtu")
    mesh.cell_data["bulk_material_id"][0][0] = 2
    io.write(tmp_path / "bad.vtu", mesh)
    with pytest.raises(ValueError, match="homogeneous"):
        projection.evaluate(
            req.model_copy(update={"parameters": req.parameters | {"mesh_path": "bad.vtu"}}),
            tmp_path,
        )


def test_debond_switch_and_invalid_core(tmp_path):
    dcb = PresetRequest(
        protocol=PROTOCOL,
        preset="coupon.forma08.v1",
        operation="coupon.mapped.hex20r",
        parameters=dict(group_interface=False),
    )
    bundle = tmp_path / "beam"
    mapped.export(dcb, bundle)
    assert not (bundle / "interface.vtu").exists()
    assert {"crack_minus", "crack_plus"} <= json.loads((bundle / "mesh.json").read_text())[
        "boundary_ids"
    ].keys()
    with pytest.raises(ValueError, match="perimeter seeds"):
        mapped.export(
            dcb.model_copy(update=dict(preset="coupon.slit-core.v1", parameters=dict(nx=2))),
            tmp_path / "bad",
        )
    assert not (tmp_path / "bad").exists()


def test_curved_laminate_default_is_asymmetric_and_replays_resolved_dimensions(tmp_path):
    preset = "coupon.curved-laminate.v1"
    job = PresetRequest(protocol=PROTOCOL, preset=preset, operation="coupon.mapped.hex20r", parameters={})
    bundle = tmp_path / "beam"
    mapped.export(job, bundle)
    resolved = PresetRequest.model_validate_json((bundle / "request.json").read_bytes())
    p = resolved.parameters
    assert tuple(p[k] for k in ("inner", "width", "thickness", "arm_a", "arm_b", "included")) == (
        18, 32, 4.5, 48, 64, 110,
    )
    replay = tmp_path / "replay"
    mapped.export(resolved, replay)
    assert (bundle / "fitted.vtu").read_bytes() == (replay / "fitted.vtu").read_bytes()
    assert (bundle / "boundary.vtu").read_bytes() == (replay / "boundary.vtu").read_bytes()
