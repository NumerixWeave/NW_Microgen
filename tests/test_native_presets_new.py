"""Behavioral checks on the authored native recipes and periodic oblique oracle."""

import numpy as np
import pytest

from nw_microgen import build_generation_plan, generate_structured_mesh, generate_voxels
from nw_microgen.analysis.checks import (
    check_imported_defects,
    check_mesh,
    check_periodicity,
    check_pores,
    check_silicon,
    check_volume,
)
from nw_microgen.constants import Role
from nw_microgen.native_presets import NATIVE, write_demo_mask
from nw_microgen.oblique import ObliqueInputs, build


@pytest.mark.parametrize("key", NATIVE)
def test_native_recipes_run_with_expected_features(key, tmp_path):
    _, inputs, resolve = NATIVE[key]
    params = {}
    if key == "imported-defects.v1":
        mask = tmp_path / "synthetic-mask.npy"
        write_demo_mask(mask)
        params["mask_path"] = str(mask)
    project = resolve(inputs(**params))
    plan = build_generation_plan(project)
    volume = generate_voxels(project, plan=plan)
    mesh = generate_structured_mesh(project, plan=plan)
    checks = [
        *check_volume(volume),
        *check_periodicity(project),
        *check_mesh(mesh),
        *check_pores(volume, plan),
        *check_silicon(volume, plan),
        *check_imported_defects(plan),
    ]
    assert not [c for c in checks if not c.passed]
    assert project.units == "mm"
    assert set(np.unique(volume.material_id)) == (
        {0, 1, 2}
        if key == "elbow-laminate.v1"
        else {1, 2, 3}
        if key == "silicon-pockets.v1"
        else {1, 2}
    )
    if key == "elbow-laminate.v1":
        assert not mesh.periodicity and project.domain.type == "elbow"
    else:
        assert [m.axis for m in mesh.periodicity] == ["x", "y"]
    if key in ("angle-ply.v1", "cross-ply.v1"):
        for layer_id in (0, 2):
            angle = np.deg2rad(project.laminate.layers[layer_id].angle_deg)
            mask = volume.fields["ply_id"] == layer_id
            assert np.all(volume.fields["role_id"][mask] == Role.UD)
            expected = np.array([np.cos(angle), np.sin(angle), 0])
            np.testing.assert_allclose(
                volume.fields["orientation_e1"][mask] @ expected, 1, atol=1e-6
            )
        assert np.all(volume.fields["material_id"][volume.fields["ply_id"] == 1] == 1)
    elif key in ("satin-weave.v1", "custom-weave.v1"):
        assert project.laminate.layers[0].weave.pattern.kind == key.split("-")[0]
        assert set(np.unique(volume.fields["role_id"])) == {Role.MATRIX, Role.WARP, Role.WEFT}
    elif key == "variable-weave.v1":
        assert volume.metadata["seeds"]
        np.testing.assert_array_equal(volume.material_id, generate_voxels(project).material_id)
        next_project = resolve(inputs(seed=project.seed + 1))
        assert np.any(volume.material_id != generate_voxels(next_project).material_id)
    elif key == "pore-families.v1" or key == "imported-defects.v1":
        metadata_key = "defects" if key.startswith("imported") else "pores"
        records = volume.metadata[metadata_key]
        assert len(records) == (2 if key.startswith("imported") else 6)
        assert set(r["source"] for r in records) == (
            {"imported"} if key.startswith("imported") else {"sampled"}
        )
        # The native pore model stores records separately from sampled solid phases.
        baseline = project.model_copy(update={metadata_key: None})
        np.testing.assert_array_equal(volume.material_id, generate_voxels(baseline).material_id)


def test_import_requires_existing_mask():
    _, inputs, resolve = NATIVE["imported-defects.v1"]
    with pytest.raises(ValueError, match="defect mask"):
        resolve(inputs(mask_path=""))


@pytest.mark.parametrize("offset", [0.013, 0.028625])
def test_wrapped_laminate_oracle(offset):
    resolution = 32
    spec = ObliqueInputs(offset=offset)
    sample, metrics = build(spec, resolution, 5)
    assert metrics["analytic_phase_a_fraction"] == 0.37
    for s in (1, 4, 8):
        n = resolution * s
        x, y = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n, indexing="ij")
        points = np.stack((x.ravel(), y.ravel(), np.zeros(n * n)), axis=1)
        ids = sample(points)["material_id"]
        assert set(ids) == {1, 2}
        assert abs(np.mean(ids == 1) - 0.37) <= 1 / n
        for shift in np.eye(3):
            np.testing.assert_array_equal(sample(points + shift)["material_id"], ids)
        # Opposing interior layers are not copies of the same coordinates.
        assert np.any(ids.reshape(n, n)[0] != ids.reshape(n, n)[-1])
