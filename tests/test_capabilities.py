import json

import numpy as np
import pytest
from typer.testing import CliRunner

from nw_microgen.capabilities import PROTOCOL, PresetRequest, capabilities, resolve_preset
from nw_microgen.cli import app
from nw_microgen.models import ComboVoxelSpec, ProjectSpec

runner = CliRunner()


def job(preset="plain-weave.v1", **changes):
    return dict(protocol=PROTOCOL, preset=preset, parameters={}) | changes


def test_registry_tracks_native_schema_and_entry_points(tmp_path):
    from nw_microgen.grid_recipes import GRID, validate_inputs
    from nw_microgen.native_presets import write_demo_mask

    mask = tmp_path / "mask.npy"
    write_demo_mask(mask)
    reply = runner.invoke(app, ["capabilities", "--json"])
    assert reply.exit_code == 0, reply.output
    catalog = json.loads(reply.stdout)
    schema = catalog["project_schema"]
    assert schema == ProjectSpec.model_json_schema()
    entries = {e["id"]: e for e in catalog["inventory"]}
    assert len(entries) == len(catalog["inventory"])
    for entry in entries.values():
        node = schema
        for segment in entry["schema_ref"].removeprefix("#/").split("/"):
            node = node[segment]
        assert node
    assert {k for k in entries if k.startswith("pattern.")} == {
        "pattern." + k for k in schema["$defs"]["PatternSpec"]["properties"]["kind"]["enum"]
    }
    assert {k for k in entries if k.startswith("layer.")} == {
        "layer.ud",
        "layer.matrix",
        "layer.woven",
    }
    # A new project feature must either enter the inventory or be explicitly classified.
    core = {
        "schema_version",
        "name",
        "units",
        "seed",
        "void_material_id",
        "materials",
        "domain",
        "laminate",
        "validation",
        "output",
        "voxel",
        "mesh",
        "combo_voxel",
    }
    assert set(schema["properties"]) - core == {
        k.split(".")[1] for k in entries if k.startswith("project.")
    }
    ops = {e["id"]: e for e in catalog["operations"]}
    assert set(catalog["cli_parameters"]) == {"generate", "export-sves"}
    assert {p["id"] for p in catalog["cli_parameters"]["export-sves"]} >= {
        "ell",
        "combo",
        "n_sves",
        "out",
    }
    assert (
        ops["sve.combo"]["parameters"]["subsamples_per_axis"]
        == ComboVoxelSpec.model_json_schema()["properties"]["subsamples_per_axis"]
    )
    for entry in catalog["presets"]:
        defaults = {k: v["default"] for k, v in entry["parameters"].items()}
        for op in entry["operations"]:
            assert set(ops[op]["exports"]) <= set(entries)
            if entry["id"] == "imported-defects.v1":
                defaults["mask_path"] = str(mask)
            request = PresetRequest.model_validate(
                job(entry["id"], parameters=defaults, operation=op)
            )
            from nw_microgen.backends.neper_grains import RECIPES

            from nw_microgen.backends import fitted_spheres

            from nw_microgen import projection

            from nw_microgen import specimens

            from nw_microgen.specimens import mapped

            if entry["id"] in mapped.bc.RECIPES:
                assert (
                    entry["parameters"]
                    == mapped.bc.RECIPES[entry["id"]][1].model_json_schema()["properties"]
                )
                assert (
                    entry["operations"] == mapped.operations(entry["id"])
                    and not ops[op]["parameters"]
                )
                continue
            if entry["id"] in specimens.RECIPES:
                assert (
                    entry["parameters"]
                    == specimens.RECIPES[entry["id"]][1].model_json_schema()["properties"]
                )
                assert set(entry["operations"]) == set(specimens.OPS)
                assert ops[op]["parameters"] == specimens.Seeding.model_json_schema()["properties"]
                continue
            if entry["id"] in projection.KINDS:
                assert entry["operations"] == projection.operations(entry["id"])
                assert (
                    entry["parameters"]
                    == projection.ProjectionInputs.model_json_schema()["properties"]
                )
                continue
            if entry["id"] in fitted_spheres.RECIPES:
                assert op == fitted_spheres.OP
                assert (
                    entry["parameters"]
                    == fitted_spheres.SphereInputs.model_json_schema()["properties"]
                )
                assert (
                    ops[op]["parameters"]
                    == fitted_spheres.SphereMeshing.model_json_schema()["properties"]
                )
                continue
            if entry["id"] in RECIPES:
                _, model, operation, options = RECIPES[entry["id"]]
                assert (
                    op == operation
                    and entry["parameters"] == model.model_json_schema()["properties"]
                )
                assert ops[op]["parameters"] == options.model_json_schema()["properties"]
                continue
            if entry["id"] in GRID:
                if op == "gmsh.oblique.tet10":
                    assert entry["id"] == "laminate.oblique.v1"
                    continue
                assert op == "grid-bundle"
                validate_inputs(request)
                continue
            spec = resolve_preset(request)
            assert spec.combo_enabled == (op == "sve.combo")
            expected_axes = [] if entry["id"] == "elbow-laminate.v1" else ["x", "y"]
            assert spec.validation.periodic_axes == expected_axes
            assert spec.voxel.formats == ["npz", "vti"] and spec.mesh.formats == ["npz", "vtu"]


@pytest.mark.parametrize(
    "changes",
    [
        {"protocol": "v99"},
        {"preset": "unknown"},
        {"parameters": {"resolution": 17}},
        {"parameters": {"repeat_y": 0}},
        {"parameters": {"seed": "5"}},
        {"parameters": {"code": "bad"}},
        {"operation": "unknown"},
        {"options": {"ell": 1}},
        {"operation": "sve.combo", "options": {"ell": 0}},
        {"operation": "sve.combo", "options": {"subsamples_per_axis": 9}},
        {"command": "something"},
    ],
)
def test_invalid_request_rejected_before_output(tmp_path, changes):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(job(**changes)))
    dest = tmp_path / "new"
    result = runner.invoke(app, ["run-preset", str(request), "-o", str(dest)])
    assert result.exit_code == 2 and not dest.exists(), result.output


def test_optional_export_unavailable(monkeypatch):
    from nw_microgen.io import hdf5
    from nw_microgen.exceptions import ExportError

    def missing():
        raise ExportError("Install the hdf5 extra")

    monkeypatch.setattr(hdf5, "_require_h5py", missing)
    ops = {op["id"]: op for op in capabilities()["operations"]}
    assert ops["vtk-bundle"]["available"]
    assert not ops["sve.combo"]["available"]
    assert "hdf5" in ops["sve.combo"]["reason"]


@pytest.mark.parametrize("preset", ["plain-weave.v1", "twill-2x2.v1"])
def test_real_export_and_safe_replay(tmp_path, preset):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(job(preset)))
    dest = tmp_path / "bundle"
    args = ["run-preset", str(request), "-o", str(dest)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    manifest = json.loads((dest / "manifest.json").read_text())
    assert manifest["project"]["laminate"]["layers"][0]["weave"]["pattern"]["kind"] in preset
    assert all(c["passed"] for family in manifest["checks"].values() for c in family)
    with np.load(dest / "preview.npz") as preview:
        assert tuple(preview["grid_shape"]) == (16, 16, 8)
    original = (dest / "manifest.json").read_bytes()
    assert runner.invoke(app, args).exit_code == 2
    assert (dest / "manifest.json").read_bytes() == original


def test_failed_pack_writes_achieved_metrics_without_export(tmp_path):
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            job(
                "inclusions.mono.v1",
                operation="grid-bundle",
                parameters={"family_count": 1, "radius_1": 0.25, "count_1": 32},
            )
        )
    )
    destination = tmp_path / "failed"
    result = runner.invoke(app, ["run-preset", str(request), "-o", str(destination)])
    assert result.exit_code == 2
    report = json.loads((destination / "packing-failure.json").read_text())
    assert report["metrics"]["families"][0]["count_shortfall"] == 32
    assert not list(destination.glob("*.vti"))


def test_combo_rejected_for_elbow(tmp_path):
    payload = tmp_path / "request.json"
    payload.write_text(json.dumps(job("elbow-laminate.v1", operation="sve.combo")))
    dest = tmp_path / "bundle"
    assert runner.invoke(app, ["run-preset", str(payload), "-o", str(dest)]).exit_code == 2
    assert not dest.exists()


def test_relative_mask_replays_from_request_directory(tmp_path, monkeypatch):
    from nw_microgen.native_presets import write_demo_mask

    write_demo_mask(tmp_path / "mask.npy")
    payload = tmp_path / "request.json"
    payload.write_text(
        json.dumps(
            job(
                "imported-defects.v1",
                operation="native-bundle",
                parameters={"mask_path": "mask.npy"},
            )
        )
    )
    output = tmp_path / "bundle"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    result = runner.invoke(app, ["run-preset", str(payload), "-o", str(output)])
    assert result.exit_code == 0, result.output
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["defects"]["component_count"] == 2
