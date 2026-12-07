"""Pore families, pore rotations, and exact-count silicon (v0.4.1).

The two features share one requirement that outranks both: nothing here may disturb
what v0.4 already produced. Two pins enforce it — the flat ``pores`` surface still
reproduces its v0.4 records to float64 tolerance (it is one implicit family on the same RNG
stream), and the volume-fraction-driven silicon loop still produces its v0.4 pockets
when ``pocket_count`` is absent.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from nw_microgen.analysis.checks import check_pores, check_silicon
from nw_microgen.backends.voxel import generate_voxels
from nw_microgen.geometry.stochastic import build_generation_plan
from nw_microgen.io import hdf5 as hdf5_mod
from nw_microgen.io.config import load_project
from nw_microgen.models import ProjectSpec

from conftest import EXAMPLES


@pytest.fixture(scope="module")
def v04_records():
    """Reference records verified against the original v0.4.0 digest pins."""
    return json.loads((Path(__file__).parent / "data" / "v04_records.json").read_text())


def _assert_v04_records(actual, expected):
    for record, reference in zip(actual, expected, strict=True):
        for field, reference_field in zip(record, reference, strict=True):
            assert np.shape(field) == np.shape(reference_field)
            if np.asarray(reference_field).dtype.kind in "iu":
                np.testing.assert_array_equal(field, reference_field)
            else:
                np.testing.assert_allclose(field, reference_field, rtol=1e-12, atol=0)


def _mutate(spec: ProjectSpec, **updates) -> ProjectSpec:
    payload = copy.deepcopy(spec.model_dump(mode="python"))
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key] = {**payload[key], **value}
        else:
            payload[key] = value
    return ProjectSpec.model_validate(payload)


@pytest.fixture(scope="module")
def base_spec():
    """The v04 cell: small (40 x 40 x 16) and already exercising both features."""

    return load_project(EXAMPLES / "v04_silicon_pores.yaml")


@pytest.fixture(scope="module")
def pores_only(base_spec):
    """Same cell with silicon off, so the pore process has the whole cell to itself."""

    return _mutate(base_spec, silicon={"enabled": False})


FOUR_FAMILIES = [
    {
        "name": "penny_interface",
        "count": 2,
        "shape": "penny",
        "location": "interface",
        "size_voxels": {"min": 14, "max": 22},
        "thickness_voxels": 1.0,
    },
    {
        "name": "ellipsoid_matrix",
        "count": 2,
        "shape": "ellipsoid",
        "location": "matrix",
        "size_voxels": {"min": 13, "max": 19},
        "aspect_ratio_max": 2.0,
        "orientation": "random",
    },
    {
        "name": "sphere_weft",
        "count": 2,
        "shape": "sphere",
        "location": "weft",
        "size_voxels": {"min": 10, "max": 14},
    },
    {
        "name": "powerellipse_warp",
        "count": 3,
        "shape": "superellipsoid",
        "location": "warp",
        "size_voxels": {"min": 10, "max": 14},
        "aspect_ratio_max": 2.0,
        "exponent_range": {"min": 2.5, "max": 3.0},
    },
]


def _with_families(spec, families=None, **pores) -> ProjectSpec:
    payload = copy.deepcopy(spec.model_dump(mode="python"))
    block = {
        "enabled": True,
        "families": copy.deepcopy(FOUR_FAMILIES if families is None else families),
        "min_clearance_voxels": 1,
        "exclusion_shell_voxels": 1,
        "interface_shell_voxels": 2,
    }
    block.update(pores)
    payload["pores"] = block
    return ProjectSpec.model_validate(payload)


@pytest.fixture(scope="module")
def family_plan(pores_only):
    return build_generation_plan(_with_families(pores_only))


# ------------------------------------------------------ v0.4 compatibility pins


def test_the_flat_pore_surface_still_reproduces_its_v04_records(base_spec, v04_records) -> None:
    """The deprecated flat block is one implicit family on the *same* RNG stream."""

    plan = build_generation_plan(base_spec)
    records = [[list(r.center), list(r.semi_axes), r.exponent] for r in plan.pores]
    _assert_v04_records(records, v04_records["pores"])
    assert all(record.family == "default" for record in plan.pores)
    assert all(record.location == "any" for record in plan.pores)
    assert all(record.quaternion == (1.0, 0.0, 0.0, 0.0) for record in plan.pores)


def test_the_volume_fraction_driven_silicon_loop_is_untouched(base_spec, v04_records) -> None:
    plan = build_generation_plan(base_spec)
    pockets = [[list(p.center), list(p.semi_axes)] for p in plan.silicon.pockets]
    _assert_v04_records(pockets, v04_records["pockets"])
    assert plan.report["silicon"]["mode"] == "volume_fraction"
    assert plan.report["silicon"]["requested_pocket_count"] is None


def test_families_do_not_disturb_the_voxel_fields(pores_only) -> None:
    """The pore contract, unchanged: enabling them changes no field anywhere."""

    without = _mutate(pores_only, pores={"enabled": False})
    base = generate_voxels(without)
    other = generate_voxels(_with_families(pores_only))
    for name, values in base.fields.items():
        np.testing.assert_array_equal(values, other.fields[name], err_msg=f"field '{name}'")


# ------------------------------------------------------------------- families


def test_every_family_places_its_requested_count(family_plan) -> None:
    assert len(family_plan.pores) == 9
    placed = {entry["name"]: entry["placed"] for entry in family_plan.report["pores"]["families"]}
    assert placed == {
        "penny_interface": 2,
        "ellipsoid_matrix": 2,
        "sphere_weft": 2,
        "powerellipse_warp": 3,
    }
    results = {item.name: item for item in check_pores(_volume(family_plan), family_plan)}
    assert results["pore_count"].passed
    assert results["pore_family_counts"].passed


def _volume(plan):
    return generate_voxels(plan.spec, plan=plan)


def test_records_carry_their_family_shape_and_location(family_plan) -> None:
    by_family = {}
    for record in family_plan.pores:
        by_family.setdefault(record.family, []).append(record)
    assert set(by_family) == {
        "penny_interface",
        "ellipsoid_matrix",
        "sphere_weft",
        "powerellipse_warp",
    }
    assert {r.shape for r in by_family["penny_interface"]} == {"penny"}
    assert {r.shape for r in by_family["sphere_weft"]} == {"sphere"}
    assert {r.location for r in by_family["powerellipse_warp"]} == {"warp"}


def test_location_classes_put_the_centre_where_they_promised(family_plan) -> None:
    """The pore location predicate is the silicon one: a role test on the centre."""

    expected = {"sphere_weft": "weft", "powerellipse_warp": "warp"}
    for record in family_plan.pores:
        if record.family in expected:
            assert record.role_at_center == expected[record.family]
        elif record.family in ("ellipsoid_matrix", "penny_interface"):
            # Matrix-side, which is where residual silicon (and these pores) sit.
            assert record.role_at_center in ("matrix", "interlayer")


def test_interface_pores_sit_within_the_shell_of_a_tow_surface(family_plan) -> None:
    from nw_microgen.geometry.stochastic import _nearest_tow_distance, _voxel_length

    spec = family_plan.spec
    shell = spec.pores.interface_shell_voxels * _voxel_length(spec)
    centers = np.asarray(
        [r.center for r in family_plan.pores if r.family == "penny_interface"]
    )
    distance = _nearest_tow_distance(spec, family_plan.sampler, centers)
    assert np.all(distance <= shell + 1e-12)


def test_penny_records_are_oblate_discs_of_the_requested_thickness(family_plan) -> None:
    from nw_microgen.geometry.stochastic import _voxel_length

    voxel_length = _voxel_length(family_plan.spec)
    for record in family_plan.pores:
        if record.shape != "penny":
            continue
        a, b, c = record.semi_axes
        assert a == pytest.approx(b)               # a = b = R
        assert 2.0 * c == pytest.approx(1.0 * voxel_length)  # thickness_voxels = 1
        assert a > 2.0 * c                          # a disc, not a blob
        assert record.exponent == 2.0               # exported as an oblate ellipsoid


def test_random_orientation_produces_unit_non_identity_rotations(family_plan) -> None:
    rotated = [r for r in family_plan.pores if r.family == "ellipsoid_matrix"]
    assert rotated
    for record in rotated:
        quaternion = np.asarray(record.quaternion)
        assert np.linalg.norm(quaternion) == pytest.approx(1.0)
        assert not np.allclose(quaternion, [1.0, 0.0, 0.0, 0.0])
    for record in family_plan.pores:
        if record.family != "ellipsoid_matrix":
            assert record.quaternion == (1.0, 0.0, 0.0, 0.0)


def test_fixed_semi_axis_ratios_shape_every_record(pores_only) -> None:
    """A family with semi_axis_ratios commits to one shape; only the volume varies."""

    families = [
        {
            "name": "warp_aligned",
            "count": 3,
            "shape": "ellipsoid",
            "location": "warp",
            "size_voxels": {"min": 10, "max": 14},
            "semi_axis_ratios": [4.0, 2.0, 1.0],
        }
    ]
    plan = build_generation_plan(_with_families(pores_only, families=families))
    records = [r for r in plan.pores if r.family == "warp_aligned"]
    assert records
    voxel_volume = float(np.prod(plan.spec.voxel.spacing))
    for record in records:
        a, b, c = record.semi_axes
        assert a / b == pytest.approx(2.0)
        assert b / c == pytest.approx(2.0)
        assert record.quaternion == (1.0, 0.0, 0.0, 0.0)
        assert 10.0 * voxel_volume <= record.volume <= 14.0 * voxel_volume


def test_a_family_is_unaffected_by_a_family_declared_after_it(pores_only) -> None:
    """Per-family RNG streams: editing one family cannot reshuffle its neighbours."""

    first = build_generation_plan(_with_families(pores_only)).pores
    tweaked = copy.deepcopy(FOUR_FAMILIES)
    tweaked[-1]["size_voxels"] = {"min": 6, "max": 8}
    tweaked[-1]["count"] = 1
    second = build_generation_plan(_with_families(pores_only, families=tweaked)).pores

    def head(records):
        return [
            (r.family, tuple(r.center), tuple(r.semi_axes))
            for r in records
            if r.family != "powerellipse_warp"
        ]

    assert head(first) == head(second)


def test_family_names_must_be_unique(pores_only) -> None:
    duplicated = [dict(FOUR_FAMILIES[0]), dict(FOUR_FAMILIES[0])]
    with pytest.raises(ValidationError, match="family names must be unique"):
        _with_families(pores_only, families=duplicated)


def test_families_and_the_flat_count_are_mutually_exclusive(pores_only) -> None:
    with pytest.raises(ValidationError, match="replaces the flat count/size_voxels"):
        _with_families(pores_only, count=3, size_voxels={"min": 8, "max": 12})


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"shape": "sphere", "aspect_ratio_max": 2.0}, "requires aspect_ratio_max = 1.0"),
        ({"shape": "penny"}, "requires thickness_voxels"),
        ({"thickness_voxels": 2.0}, "only valid for shape 'penny'"),
        ({"exponent": 3.0}, "only valid for shape 'superellipsoid'"),
        (
            {"shape": "superellipsoid", "exponent": 3.0, "exponent_range": {"min": 2.0, "max": 3.0}},
            "mutually exclusive",
        ),
        (
            {"shape": "sphere", "semi_axis_ratios": [4.0, 2.0, 1.0]},
            "only valid for shapes 'ellipsoid' and 'superellipsoid'",
        ),
        (
            {"semi_axis_ratios": [4.0, 2.0, 1.0], "aspect_ratio_max": 2.0},
            "semi_axis_ratios and aspect_ratio_max are mutually exclusive",
        ),
        ({"semi_axis_ratios": [4.0, 0.0, 1.0]}, "must all be positive"),
    ],
)
def test_family_shape_fields_are_validated(pores_only, override, message) -> None:
    family = {
        "name": "probe",
        "count": 1,
        "shape": "ellipsoid",
        "size_voxels": {"min": 10, "max": 14},
    }
    family.update(override)
    with pytest.raises(ValidationError, match=message):
        _with_families(pores_only, families=[family])


# --------------------------------------------------- pore volume-fraction check


def test_the_pore_target_is_a_check_not_a_sizing_driver(pores_only) -> None:
    """Changing the target must not move a single pore: it is a verdict, not a knob."""

    loose = build_generation_plan(_with_families(pores_only, target_volume_fraction=0.005))
    absurd = build_generation_plan(_with_families(pores_only, target_volume_fraction=0.02))
    assert [r.as_dict() for r in loose.pores] == [r.as_dict() for r in absurd.pores]

    passing = {item.name: item for item in check_pores(_volume(loose), loose)}
    failing = {item.name: item for item in check_pores(_volume(absurd), absurd)}
    assert passing["pore_volume_fraction"].passed
    assert not failing["pore_volume_fraction"].passed
    # And the reported value is the summed analytic volume over the cell volume.
    assert passing["pore_volume_fraction"].value == pytest.approx(
        loose.report["pores"]["analytic_volume_fraction"]
    )


def test_no_volume_fraction_check_without_a_target(family_plan) -> None:
    names = {item.name for item in check_pores(_volume(family_plan), family_plan)}
    assert "pore_volume_fraction" not in names


def test_a_family_that_cannot_place_fails_its_check_loudly(pores_only) -> None:
    """A weft-locked pore too large for any weft tow: unplaced, and reported."""

    greedy = [
        {
            "name": "impossible",
            "count": 2,
            "shape": "sphere",
            "location": "weft",
            "size_voxels": {"min": 40000, "max": 40001},
        }
    ]
    spec = _with_families(pores_only, families=greedy, max_attempts_per_pore=20)
    plan = build_generation_plan(spec)
    results = {item.name: item for item in check_pores(_volume(plan), plan)}
    assert not results["pore_count"].passed
    assert not results["pore_family_counts"].passed
    assert "impossible" in results["pore_family_counts"].message


# ------------------------------------------------------- exact-count silicon


def _exact_silicon(spec, **silicon) -> ProjectSpec:
    block = {
        "enabled": True,
        "pocket_count": 24,
        "target_volume_fraction": 0.03,
        "pocket_voxels": {"min": 6, "max": 60},
    }
    block.update(silicon)
    return _mutate(spec, silicon=block, pores={"enabled": False})


def test_exact_count_places_exactly_that_many_pockets(base_spec) -> None:
    spec = _exact_silicon(base_spec)
    plan = build_generation_plan(spec)
    assert len(plan.silicon.pockets) == 24
    report = plan.report["silicon"]
    assert report["mode"] == "exact_count"
    assert report["requested_pocket_count"] == 24
    results = {item.name: item for item in check_silicon(_volume(plan), plan)}
    assert results["silicon_pocket_count"].passed
    assert results["silicon_pocket_volumes"].passed


def test_exact_count_volumes_stay_inside_the_bounds(base_spec) -> None:
    spec = _exact_silicon(base_spec)
    plan = build_generation_plan(spec)
    voxel_volume = float(np.prod(spec.voxel.spacing))
    sizes = np.asarray([p.analytic_volume / voxel_volume for p in plan.silicon.pockets])
    assert sizes.min() >= spec.silicon.pocket_voxels.min - 1e-9
    assert sizes.max() <= spec.silicon.pocket_voxels.max + 1e-9
    # Not all the same size either: the allocation jitters within the bounds.
    assert sizes.std() > 0.0


def test_exact_count_hits_the_target_fraction(base_spec) -> None:
    spec = _exact_silicon(base_spec, vf_tolerance=0.15)
    plan = build_generation_plan(spec)
    results = {item.name: item for item in check_silicon(_volume(plan), plan)}
    assert results["silicon_volume_fraction"].passed


def test_a_shortfall_fails_the_pocket_count_check(base_spec) -> None:
    """Ask for more pockets than the cell can hold and the count check says so."""

    spec = _exact_silicon(
        base_spec,
        pocket_count=200,
        target_volume_fraction=0.30,
        pocket_voxels={"min": 6, "max": 60},
        min_clearance_voxels=4,
        max_center_attempts=8,
    )
    plan = build_generation_plan(spec)
    results = {item.name: item for item in check_silicon(_volume(plan), plan)}
    assert not results["silicon_pocket_count"].passed
    assert plan.report["silicon"]["rejected"]["unplaced"] > 0


@pytest.mark.parametrize(
    "silicon",
    [
        {"pocket_count": 4, "target_volume_fraction": 0.30, "pocket_voxels": {"min": 6, "max": 60}},
        {"pocket_count": 400, "target_volume_fraction": 0.01, "pocket_voxels": {"min": 60, "max": 80}},
    ],
)
def test_infeasible_bounds_fail_before_any_geometry(base_spec, silicon) -> None:
    spec = _exact_silicon(base_spec, **silicon)
    with pytest.raises(ValueError, match="cannot reach target_volume_fraction"):
        build_generation_plan(spec)


def test_pocket_count_cannot_exceed_max_pockets(base_spec) -> None:
    with pytest.raises(ValidationError, match="must not exceed silicon.max_pockets"):
        _exact_silicon(base_spec, pocket_count=50, max_pockets=10)


# ---------------------------------------------------------------- export seam


def test_the_widened_pore_seeds_carry_real_family_rotations(family_plan) -> None:
    """The real generator's metadata, through the real exporter helper."""

    volume = _volume(family_plan)
    array, phases, shapes, sources = hdf5_mod._pore_seeds(volume.metadata)
    assert set(sources) == {"sampled"}
    assert array.shape == (9, hdf5_mod.PORE_SEED_COLUMNS_COUNT) == (9, 11)
    assert hdf5_mod.PORE_SEED_COLUMNS == "cx,cy,cz,a,b,c,exponent,qw,qx,qy,qz"
    assert sorted(shapes) == sorted(
        ["penny"] * 2 + ["ellipsoid"] * 2 + ["sphere"] * 2 + ["superellipsoid"] * 3
    )
    assert len(phases) == 9
    np.testing.assert_allclose(np.linalg.norm(array[:, 7:11], axis=1), 1.0)
    # The two random-orientation pores are the only non-identity rotations.
    assert int(np.count_nonzero(np.abs(array[:, 7] - 1.0) > 1e-12)) == 2
