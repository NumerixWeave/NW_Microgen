import json

import numpy as np
import pytest

from nw_microgen.backends.fitted_spheres import OP, SphereInputs, export_spheres
from nw_microgen.capabilities import PROTOCOL, PresetRequest
from nw_microgen.fitted import gmsh_api_status
from nw_microgen.particles import pack_spheres


def job(preset="spheres.void.v1", **options):
    return PresetRequest(
        protocol=PROTOCOL, preset=preset, operation=OP, parameters={}, options=options
    )


def test_family_target_packing_is_same_as_native():
    args = SphereInputs(family_count=3, count_1=2, count_2=1, fraction_3=0.008)
    first, metrics = pack_spheres(args.inclusion_spec(), args.seed)
    original, grid = pack_spheres(args.inclusion_spec(), args.seed, 32)
    assert first == original
    assert metrics["families"] == grid["families"]
    assert metrics["families"][2]["requested"]["target_volume_fraction"] == 0.008


@pytest.mark.skipif(not gmsh_api_status()[0], reason="Optional Gmsh CAD worker absent")
def test_real_strict_cavities_and_replay(tmp_path):
    import meshio

    root = tmp_path / "void"
    export_spheres(job(), root)
    report = json.loads((root / "mesh.json").read_text())
    mesh = meshio.read(root / "fitted.vtu")
    assert report["rve_ready"] and report["pairing_verified"]
    assert report["cad_images"] > len(report["packing"]["particles"])
    assert report["checks"]["periodic"].keys() == set("xyz")
    assert report["adaptive_min_det_jac"] > 0
    assert np.unique(mesh.cell_data_dict["material_id"]["tetra10"]).tolist() == [1]
    replay = tmp_path / "replay"
    export_spheres(PresetRequest.model_validate_json((root / "request.json").read_bytes()), replay)
    second = meshio.read(replay / "fitted.vtu")
    np.testing.assert_array_equal(mesh.cells_dict["tetra10"], second.cells_dict["tetra10"])
    np.testing.assert_allclose(mesh.points, second.points, atol=1e-12, rtol=0)


@pytest.mark.skipif(not gmsh_api_status()[0], reason="Optional Gmsh CAD worker absent")
def test_only_pairing_may_warn(tmp_path, monkeypatch):
    from nw_microgen.backends import fitted_spheres as mod

    def fail_pair(*args):
        raise ValueError("missing translated node")

    monkeypatch.setattr(mod, "_periodic", fail_pair)
    with pytest.raises(ValueError, match="missing translated node"):
        export_spheres(job(), tmp_path / "strict")
    assert not (tmp_path / "strict").exists()
    root = tmp_path / "warn"
    export_spheres(job(pairing="non_rve"), root)
    m = json.loads((root / "mesh.json").read_text())
    assert not m["rve_ready"] and "NOT PERIODIC" in m["warning"]
    assert not (root / "periodic-pairs.npz").exists()

    def fail_geometry(*args):
        raise ValueError("Nonpositive Jacobian")

    monkeypatch.setattr(mod, "validate_tet10", fail_geometry)
    with pytest.raises(ValueError, match="Nonpositive Jacobian"):
        export_spheres(job(pairing="non_rve"), tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.skipif(not gmsh_api_status()[0], reason="Optional Gmsh CAD worker absent")
def test_bad_adaptive_jacobian_cannot_be_downgraded_to_pairing_warning(tmp_path, monkeypatch):
    import gmsh

    monkeypatch.setattr(gmsh.model.mesh, "getElementQualities", lambda *args: np.array([-0.01]))
    monkeypatch.setattr(gmsh.model.mesh, "optimize", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="Invalid adaptive minDetJac"):
        export_spheres(job(pairing="non_rve"), tmp_path / "folded")
    assert not (tmp_path / "folded").exists()
