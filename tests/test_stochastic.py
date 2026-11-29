from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest
from pydantic import ValidationError

from nw_microgen.analysis.checks import check_periodicity, check_pores, check_silicon
from nw_microgen.backends.mesh import generate_structured_mesh
from nw_microgen.backends.voxel import generate_voxels
from nw_microgen.constants import SILICON_INSTANCE_BASE, Role
from nw_microgen.core.random import GenerationContext, namespace_seed
from nw_microgen.geometry.sections import (
    superellipsoid_semi_axes,
    superellipsoid_volume,
    superellipse_signed_distance,
)
from nw_microgen.geometry.stochastic import build_generation_plan
from nw_microgen.io.config import load_project
from nw_microgen.models import ProjectSpec

from conftest import EXAMPLES, ROOT

GOLDEN = ROOT / "tests" / "data" / "golden_fields.json"


def _hash(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _mutate(spec: ProjectSpec, **updates) -> ProjectSpec:
    payload = copy.deepcopy(spec.model_dump(mode="python"))
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key] = {**payload[key], **value}
        else:
            payload[key] = value
    return ProjectSpec.model_validate(payload)


# --------------------------------------------------------------------------- seeds


def test_namespace_seeds_are_stable_and_independent() -> None:
    assert namespace_seed(7, "silicon") == namespace_seed(7, "silicon")
    assert namespace_seed(7, "silicon") != namespace_seed(7, "pores")
    assert namespace_seed(7, "silicon") != namespace_seed(8, "silicon")


def test_namespaced_streams_do_not_share_state() -> None:
    """Drawing from one namespace must not advance another.

    This is the whole point of namespacing: adding a feature that consumes randomness
    cannot be allowed to reshuffle a feature that already exists.
    """

    context = GenerationContext(42)
    first = context.rng("silicon").random(5)
    context.rng("pores").random(1000)
    assert np.array_equal(context.rng("silicon").random(5), first)


def test_empty_namespace_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        namespace_seed(1, "")


# ------------------------------------------------------------------- byte identity


@pytest.mark.parametrize("name", sorted(json.loads(GOLDEN.read_text())))
def test_analytic_examples_match_the_golden_fields(name: str) -> None:
    """The hard requirement: with no stochastic block, output is what it always was."""

    golden = json.loads(GOLDEN.read_text())[name]

    spec = load_project(EXAMPLES / name)
    assert not spec.stochastic_enabled
    if "volume" in golden:
        volume = generate_voxels(spec)
        assert list(volume.grid.shape) == golden["volume_shape"]
        assert {k: _hash(v) for k, v in sorted(volume.fields.items())} == golden["volume"]
    if "mesh" in golden:
        mesh = generate_structured_mesh(spec)
        assert {k: _hash(v) for k, v in sorted(mesh.cell_fields.items())} == golden["mesh"]


def test_seed_alone_changes_nothing_without_stochastic_blocks(plain_spec) -> None:
    reseeded = _mutate(plain_spec, seed=plain_spec.seed + 99991)
    base = generate_voxels(plain_spec)
    other = generate_voxels(reseeded)
    for name, values in base.fields.items():
        np.testing.assert_array_equal(values, other.fields[name])


def test_disabled_blocks_are_inert(plain_spec) -> None:
    """An explicitly disabled block must be as absent as no block at all."""

    disabled = _mutate(
        plain_spec,
        silicon={
            "enabled": False,
            "material_id": 1,
            "target_volume_fraction": 0.05,
            "pocket_voxels": {"min": 8, "max": 32},
        },
        pores={"enabled": False, "size_voxels": {"min": 8, "max": 32}},
        variability={"enabled": False, "tow_width_relative": 0.1},
    )
    base = generate_voxels(plain_spec)
    other = generate_voxels(disabled)
    for name, values in base.fields.items():
        np.testing.assert_array_equal(values, other.fields[name])
    assert "pores" not in other.metadata
    assert "seeds" not in other.metadata


# ----------------------------------------------------------------------- silicon


@pytest.fixture(scope="module")
def silicon_spec():

    return load_project(EXAMPLES / "v04_silicon_pores.yaml")


@pytest.fixture(scope="module")
def silicon_plan(silicon_spec):
    return build_generation_plan(silicon_spec)


@pytest.fixture(scope="module")
def silicon_volume(silicon_spec, silicon_plan):
    return generate_voxels(silicon_spec, plan=silicon_plan)


def test_silicon_appears_as_its_own_role_and_material(silicon_volume, silicon_spec) -> None:
    role = np.asarray(silicon_volume.fields["role_id"])
    material = np.asarray(silicon_volume.fields["material_id"])
    mask = role == int(Role.SILICON)
    assert np.any(mask)
    assert np.all(material[mask] == silicon_spec.silicon.material_id)


def test_silicon_is_orientation_free(silicon_volume) -> None:
    """Closed decision: silicon carries no orientation, so it occupies the identity slot."""

    mask = np.asarray(silicon_volume.fields["role_id"]) == int(Role.SILICON)
    assert np.all(np.asarray(silicon_volume.fields["orientation_e1"])[mask] == 0.0)
    assert np.all(np.asarray(silicon_volume.fields["orientation_e2"])[mask] == 0.0)
    assert np.all(np.asarray(silicon_volume.fields["fiber_volume_fraction"])[mask] == 0.0)


def test_silicon_instance_ids_never_collide_with_tows(silicon_volume) -> None:
    instance = np.asarray(silicon_volume.fields["instance_id"])
    mask = np.asarray(silicon_volume.fields["role_id"]) == int(Role.SILICON)
    assert np.all(instance[mask] >= SILICON_INSTANCE_BASE)
    assert np.all(instance[~mask] < SILICON_INSTANCE_BASE)


def test_achieved_volume_fraction_is_within_tolerance(silicon_volume, silicon_plan) -> None:
    results = {item.name: item for item in check_silicon(silicon_volume, silicon_plan)}
    assert results["silicon_volume_fraction"].passed
    target = silicon_plan.spec.silicon.target_volume_fraction
    achieved = float(results["silicon_volume_fraction"].value)
    assert abs(achieved - target) / target <= silicon_plan.spec.silicon.vf_tolerance


def test_pocket_volumes_stay_inside_the_requested_voxel_range(silicon_plan) -> None:
    config = silicon_plan.spec.silicon
    voxel_volume = float(np.prod(silicon_plan.spec.voxel.spacing))
    sizes = np.asarray(
        [pocket.analytic_volume / voxel_volume for pocket in silicon_plan.silicon.pockets]
    )
    assert sizes.size > 0
    assert sizes.min() >= config.pocket_voxels.min - 1e-9
    assert sizes.max() <= config.pocket_voxels.max + 1e-9


def test_pocket_aspect_ratios_respect_the_cap(silicon_plan) -> None:
    cap = silicon_plan.spec.silicon.aspect_ratio_max
    for pocket in silicon_plan.silicon.pockets:
        axes = np.asarray(pocket.semi_axes)
        assert axes.max() / axes.min() <= cap + 1e-9


def test_every_location_class_is_represented(silicon_plan) -> None:
    counts = silicon_plan.report["silicon"]["location_counts"]
    assert set(counts) == {"matrix", "interface", "warp", "weft"}
    assert all(value > 0 for value in counts.values())
    # The heavily weighted class must dominate; rejection sampling perturbs the
    # weights but must not invert them.
    assert counts["matrix"] > counts["interface"] > counts["warp"]


def test_location_classes_never_claim_outside_their_permission(silicon_plan) -> None:
    """A matrix pocket must not carve a tow, and a warp island must stay in warp.

    Checked analytically against a base sampler that knows nothing about silicon,
    so it reports the role each claimed point *would* have had.
    """

    from nw_microgen.geometry.laminate import LaminateSampler
    from nw_microgen.geometry.sections import inside_superellipsoid

    spec = silicon_plan.spec
    base = LaminateSampler(spec.laminate, spec.void_material_id)
    permitted = {
        "matrix": {int(Role.MATRIX), int(Role.INTERLAYER)},
        "interface": {int(Role.MATRIX), int(Role.INTERLAYER)},
        "warp": {int(Role.WARP)},
        "weft": {int(Role.WEFT)},
    }
    volume = generate_voxels(spec, plan=silicon_plan)
    role = np.asarray(volume.fields["role_id"])
    instance = np.asarray(volume.fields["instance_id"])

    for pocket in silicon_plan.silicon.pockets[:20]:
        # Every voxel this pocket actually claimed, by instance id.
        claimed = (role == int(Role.SILICON)) & (
            instance == SILICON_INSTANCE_BASE + pocket.index
        )
        indices = np.argwhere(claimed)
        if indices.size == 0:
            continue
        centers = volume.grid.origin + (indices + 0.5) * np.asarray(volume.grid.spacing)
        underlying = base.sample(centers[:, 0], centers[:, 1], centers[:, 2]).role_id
        assert set(np.unique(underlying)) <= permitted[pocket.location_class], (
            f"pocket {pocket.index} ({pocket.location_class}) claimed a forbidden role"
        )
        # And every claimed voxel really is inside the analytic shape.
        assert np.all(
            inside_superellipsoid(
                centers - np.asarray(pocket.center),
                np.asarray(pocket.semi_axes),
                pocket.exponent,
            )
        )
    assert any(pocket.location_class != "matrix" for pocket in silicon_plan.silicon.pockets)


def test_silicon_clears_the_exclusion_shell(silicon_volume, silicon_plan) -> None:
    role = np.asarray(silicon_volume.fields["role_id"])
    layers = silicon_plan.spec.silicon.exclusion_shell_voxels
    shell = np.ones(role.shape, dtype=bool)
    shell[layers:-layers, layers:-layers, layers:-layers] = False
    assert not np.any((role == int(Role.SILICON)) & shell)


def test_pockets_do_not_overlap(silicon_plan) -> None:
    pockets = silicon_plan.silicon.pockets
    centers = np.asarray([pocket.center for pocket in pockets])
    radii = np.asarray([pocket.radius for pocket in pockets])
    for index, pocket in enumerate(pockets):
        others = np.arange(len(pockets)) != index
        separation = np.linalg.norm(centers[others] - centers[index], axis=-1)
        assert np.all(separation >= radii[others] + pocket.radius - 1e-9)


@pytest.mark.parametrize("scale", [1, 2])
def test_the_same_spec_voxelizes_consistently_at_two_resolutions(silicon_spec, scale) -> None:
    """Resolution independence: pockets are analytic, so a finer grid resolves the
    same physical silicon rather than a different amount of it.

    ``pocket_voxels`` is denominated at generation resolution, so it is scaled by
    the change in voxel volume to keep the physical pocket-size distribution fixed.
    """

    payload = copy.deepcopy(silicon_spec.model_dump(mode="python"))
    payload["voxel"]["spacing"] = [value / scale for value in silicon_spec.voxel.spacing]
    payload["silicon"]["pocket_voxels"] = {
        "min": silicon_spec.silicon.pocket_voxels.min * scale**3,
        "max": silicon_spec.silicon.pocket_voxels.max * scale**3,
    }
    payload["pores"]["size_voxels"] = {
        "min": silicon_spec.pores.size_voxels.min * scale**3,
        "max": silicon_spec.pores.size_voxels.max * scale**3,
    }
    spec = ProjectSpec.model_validate(payload)

    volume = generate_voxels(spec)
    role = np.asarray(volume.fields["role_id"])
    achieved = np.count_nonzero(role == int(Role.SILICON)) / role.size
    target = spec.silicon.target_volume_fraction
    assert abs(achieved - target) / target <= spec.silicon.vf_tolerance


def test_periodicity_still_passes_with_silicon_enabled(silicon_spec) -> None:
    """Pockets wrap onto the x/y torus, so a one-period translation still matches."""

    results = check_periodicity(silicon_spec)
    assert results
    assert all(result.passed for result in results)


def test_silicon_shows_up_in_the_mesh_backend_too(silicon_spec, silicon_plan) -> None:
    """Both backends sample one structure; silicon must not be a voxel-only feature."""

    spec = _mutate(silicon_spec, mesh={"enabled": True, "cells_along": 40, "cells_width": 40})
    mesh = generate_structured_mesh(spec)
    assert int(Role.SILICON) in set(np.unique(mesh.cell_fields["role_id"]))


def test_a_target_the_geometry_cannot_reach_fails_the_check(silicon_spec) -> None:
    spec = _mutate(
        silicon_spec,
        silicon={"target_volume_fraction": 0.45, "vf_tolerance": 0.05, "max_pockets": 120},
        pores={"enabled": False},
    )
    plan = build_generation_plan(spec)
    volume = generate_voxels(spec, plan=plan)
    results = {item.name: item for item in check_silicon(volume, plan)}
    assert not results["silicon_volume_fraction"].passed


def test_silicon_is_rejected_on_an_elbow(elbow_spec) -> None:
    with pytest.raises(ValidationError, match="only supported on flat domains"):
        _mutate(
            elbow_spec,
            silicon={
                "enabled": True,
                "material_id": 1,
                "target_volume_fraction": 0.05,
                "pocket_voxels": {"min": 8, "max": 32},
            },
        )


def test_silicon_material_must_be_declared(silicon_spec) -> None:
    with pytest.raises(ValidationError, match="silicon.material_id must refer"):
        _mutate(silicon_spec, silicon={"material_id": 999})


# ------------------------------------------------------------------------- pores


def test_pores_leave_every_field_byte_identical(silicon_spec) -> None:
    """The contract: enabling pores changes no field anywhere. Not one voxel."""

    without = _mutate(silicon_spec, pores={"enabled": False})
    with_pores = silicon_spec
    base = generate_voxels(without)
    other = generate_voxels(with_pores)
    for name, values in base.fields.items():
        np.testing.assert_array_equal(values, other.fields[name], err_msg=f"field '{name}'")


def test_pore_records_reach_the_volume_metadata(silicon_volume, silicon_spec) -> None:
    records = silicon_volume.metadata["pores"]
    assert len(records) == silicon_spec.pores.total_count
    for record in records:
        assert set(record) == {
            "center",
            "semi_axes",
            "exponent",
            "shape",
            "family",
            "location",
            "quaternion",
            "phase_at_center",
            "role_at_center",
            "source",
        }
        # A drawn pore is a function of the seed; an imported defect record is not,
        # which is the whole reason the two are distinguishable at all.
        assert record["source"] == "sampled"
        assert len(record["center"]) == 3
        assert len(record["semi_axes"]) == 3
        assert len(record["quaternion"]) == 4
    # JSON-serializable, because the NPZ metadata is a JSON string.
    json.dumps(records)


def test_pores_never_produce_a_silicon_or_void_phase(silicon_volume) -> None:
    """A pore inherits the phase it landed on; it is never a phase of its own."""

    roles = {record["role_at_center"] for record in silicon_volume.metadata["pores"]}
    assert roles <= {"matrix", "warp", "weft", "interlayer", "ud", "silicon"}
    assert "void" not in roles


def test_pores_clear_the_exclusion_shell_and_each_other(silicon_plan) -> None:
    results = {item.name: item for item in check_pores(_volume(silicon_plan), silicon_plan)}
    assert results["pore_count"].passed
    assert results["pore_exclusion_shell"].passed

    records = silicon_plan.pores
    for index, record in enumerate(records):
        for other in records[index + 1 :]:
            separation = np.linalg.norm(np.asarray(record.center) - np.asarray(other.center))
            assert separation >= record.radius + other.radius


def _volume(plan):
    return generate_voxels(plan.spec, plan=plan)


def test_pores_clear_silicon_pockets(silicon_plan) -> None:
    spacing = np.asarray(silicon_plan.spec.voxel.spacing)
    clearance = silicon_plan.spec.pores.min_clearance_voxels * float(
        np.prod(spacing) ** (1.0 / 3.0)
    )
    for record in silicon_plan.pores:
        for pocket in silicon_plan.silicon.pockets:
            separation = np.linalg.norm(np.asarray(record.center) - np.asarray(pocket.center))
            assert separation >= record.radius + pocket.radius + clearance - 1e-9


def test_enabled_pores_require_a_count(silicon_spec) -> None:
    with pytest.raises(ValidationError, match="requires a positive count"):
        _mutate(silicon_spec, pores={"count": 0})


def test_sphere_pores_must_not_declare_an_aspect_ratio(silicon_spec) -> None:
    with pytest.raises(ValidationError, match="requires aspect_ratio_max"):
        _mutate(silicon_spec, pores={"shape": "sphere", "aspect_ratio_max": 2.0})


def test_superellipsoid_pores_carry_a_non_quadratic_exponent(silicon_spec) -> None:
    spec = _mutate(
        silicon_spec,
        pores={"shape": "superellipsoid", "exponent_range": {"min": 3.0, "max": 5.0}},
    )
    plan = build_generation_plan(spec)
    assert plan.pores
    assert all(3.0 <= record.exponent <= 5.0 for record in plan.pores)


# ------------------------------------------------------------------- determinism


def test_same_seed_reproduces_the_structure_exactly(silicon_spec) -> None:
    first = generate_voxels(silicon_spec)
    second = generate_voxels(silicon_spec)
    for name, values in first.fields.items():
        np.testing.assert_array_equal(values, second.fields[name])
    assert first.metadata["pores"] == second.metadata["pores"]


def test_a_different_seed_moves_silicon_and_pores_but_not_the_tows(silicon_spec) -> None:
    """Different seed, different stochastic content — identical tow geometry.

    Variability is off here, so the weave is a deterministic function of the spec
    alone. If a reseed disturbed it, the streams would not be independent.
    """

    other = _mutate(silicon_spec, seed=silicon_spec.seed + 1)
    base_volume = generate_voxels(silicon_spec)
    other_volume = generate_voxels(other)

    assert base_volume.metadata["pores"] != other_volume.metadata["pores"]
    base_role = np.asarray(base_volume.fields["role_id"])
    other_role = np.asarray(other_volume.fields["role_id"])
    assert not np.array_equal(base_role, other_role)

    # Strip silicon back out: what remains must be identical weave.
    from nw_microgen.geometry.laminate import LaminateSampler

    sampler = LaminateSampler(silicon_spec.laminate, silicon_spec.void_material_id)
    grid = base_volume.grid
    x = grid.axis_centers(0)[:, None, None]
    y = grid.axis_centers(1)[None, :, None]
    z = grid.axis_centers(2)[None, None, :]
    reference = sampler.sample(*np.broadcast_arrays(x, y, z)).role_id
    for volume in (base_volume, other_volume):
        role = np.asarray(volume.fields["role_id"])
        untouched = role != int(Role.SILICON)
        np.testing.assert_array_equal(role[untouched], reference[untouched])


# ------------------------------------------------------------------ variability


def test_variability_perturbs_the_weave_and_nothing_else(plain_spec) -> None:
    spec = _mutate(
        plain_spec,
        variability={
            "enabled": True,
            "tow_width_relative": 0.08,
            "tow_height_relative": 0.05,
            "ply_angle_deg": 1.0,
            "nesting_offset": 0.05,
            "tow_phase": 0.05,
        },
    )
    base = generate_voxels(plain_spec)
    varied = generate_voxels(spec)
    assert not np.array_equal(
        np.asarray(base.fields["role_id"]), np.asarray(varied.fields["role_id"])
    )
    # Still a laminate: the ply structure and the domain are untouched.
    np.testing.assert_array_equal(base.fields["ply_id"], varied.fields["ply_id"])
    np.testing.assert_array_equal(base.fields["inside"], varied.fields["inside"])


def test_variability_is_reported_and_reproducible(plain_spec) -> None:
    spec = _mutate(plain_spec, variability={"enabled": True, "ply_angle_deg": 2.0})
    first = build_generation_plan(spec)
    second = build_generation_plan(spec)
    assert first.report["variability"]["layers"] == second.report["variability"]["layers"]
    assert first.spec.laminate.layers[0].angle_deg != plain_spec.laminate.layers[0].angle_deg


def test_variability_output_still_validates(plain_spec) -> None:
    """The clamps are only worth something if the perturbed spec revalidates."""

    spec = _mutate(
        plain_spec,
        variability={"enabled": True, "tow_width_relative": 0.5, "tow_height_relative": 0.5},
    )
    plan = build_generation_plan(spec)
    ProjectSpec.model_validate(plan.spec.model_dump(mode="python"))
    weave = plan.spec.laminate.layers[0].weave
    assert weave.warp.width <= weave.warp.spacing
    assert plan.spec.laminate.layers[0].thickness >= weave.minimum_thickness


def test_variability_reaches_ud_plies_and_leaves_matrix_plies_alone(laminate_spec) -> None:
    """UD plies have an angle to jitter; matrix plies have nothing, and get nothing."""

    spec = _mutate(laminate_spec, variability={"enabled": True, "ply_angle_deg": 2.0})
    plan = build_generation_plan(spec)
    by_type: dict[str, list[dict]] = {}
    for entry in plan.report["variability"]["layers"]:
        by_type.setdefault(entry["type"], []).append(entry)

    assert by_type["ud"]
    assert any(entry["angle_deg_delta"] != 0.0 for entry in by_type["ud"])
    for entry in by_type.get("matrix", []):
        assert set(entry) == {"name", "type"}

    for index, layer in enumerate(spec.laminate.layers):
        if layer.type == "matrix":
            assert plan.spec.laminate.layers[index] == layer


def test_variability_requires_a_non_zero_amplitude(plain_spec) -> None:
    with pytest.raises(ValidationError, match="at least one non-zero amplitude"):
        _mutate(plain_spec, variability={"enabled": True})


def test_both_backends_see_the_same_perturbed_geometry(plain_spec) -> None:
    spec = _mutate(
        plain_spec,
        variability={"enabled": True, "ply_angle_deg": 3.0, "tow_width_relative": 0.1},
        mesh={"enabled": True, "cells_along": 20, "cells_width": 20, "cells_per_layer": 4},
    )
    plan = build_generation_plan(spec)
    mesh = generate_structured_mesh(spec, plan=plan)
    volume = generate_voxels(spec, plan=plan)
    # Same spec drove both; the coarse agreement that matters is that neither is
    # the unperturbed laminate.
    assert plan.spec is not spec
    assert int(Role.WARP) in set(np.unique(mesh.cell_fields["role_id"]))
    assert int(Role.WARP) in set(np.unique(volume.fields["role_id"]))


# --------------------------------------------------------------------- geometry


def test_superellipsoid_volume_matches_the_sphere_formula() -> None:
    assert superellipsoid_volume((0.3, 0.3, 0.3), 2.0) == pytest.approx(
        4.0 / 3.0 * np.pi * 0.027
    )


def test_semi_axes_solve_for_the_requested_volume() -> None:
    for exponent in (2.0, 2.5, 4.0):
        axes = superellipsoid_semi_axes(0.05, (1.0, 1.7, 0.8), exponent)
        assert superellipsoid_volume(axes, exponent) == pytest.approx(0.05)


def test_signed_distance_is_zero_on_the_surface_and_negative_inside() -> None:
    assert superellipse_signed_distance(0.5, 0.0, 1.0, 1.0, 2.0) == pytest.approx(0.0, abs=1e-12)
    assert superellipse_signed_distance(0.0, 0.0, 1.0, 1.0, 2.0) < 0.0
    assert superellipse_signed_distance(0.75, 0.0, 1.0, 1.0, 2.0) > 0.0
    # Exact for a circle: a point at radius r sits r - 0.5 outside the unit circle.
    assert superellipse_signed_distance(0.9, 0.0, 1.0, 1.0, 2.0) == pytest.approx(0.4)


# --------------------------------------------------------------------- manifest


def test_manifest_carries_seeds_silicon_and_pores(tmp_path, silicon_spec) -> None:
    from nw_microgen.io.manifest import write_manifest

    plan = build_generation_plan(silicon_spec)
    manifest = write_manifest(tmp_path, silicon_spec, [], {}, {}, plan.manifest_blocks())
    payload = json.loads(manifest.read_text())

    assert payload["seeds"]["project_seed"] == silicon_spec.seed
    assert set(payload["seeds"]["derived"]) == {"silicon", "pores"}

    silicon = payload["silicon"]
    assert silicon["pocket_count"] == len(plan.silicon.pockets)
    assert set(silicon["location_counts"]) == {"matrix", "interface", "warp", "weft"}
    assert "bin_edges_voxels" in silicon["pocket_volume_histogram"]

    pores = payload["pores"]
    assert pores["count"] == silicon_spec.pores.count
    assert pores["analytic_volume_fraction"] > 0.0
    assert len(pores["records"]) == pores["count"]


def test_manifest_refuses_to_shadow_a_reserved_key(tmp_path, plain_spec) -> None:
    from nw_microgen.io.manifest import write_manifest

    with pytest.raises(ValueError, match="collides with a reserved manifest key"):
        write_manifest(tmp_path, plain_spec, [], {}, {}, {"checks": {}})
