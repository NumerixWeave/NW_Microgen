"""Tests for analytic combo-voxel sampling and export.

The contract includes dataset
names, shapes, dtypes, ``[x, y, z]`` axis order, the pair/normal sign convention,
and the ``kind`` semantics — plus the three properties that make the numbers
trustworthy: fractions that agree with a brute-force fine voxelization, normals that
are the exact analytic surface normals wherever one surface separates the pair, and
output that is deterministic, periodic, and inert when the feature is off.

``test_combo_matches_combonormal_oracle`` cross-validates against an optional
ComBoNormal torch implementation selected with NW_MICROGEN_COMBO_ORACLE. It
skips cleanly when torch or that file is unavailable, which is the normal case in
this package's own venv.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import os

import h5py
import numpy as np
import pytest

from nw_microgen.backends.combo import (
    KIND_MULTI,
    KIND_PURE,
    KIND_TWO_PHASE,
    ComboField,
    _pair_and_kind,
    sample_combo_field,
    subsample_offsets,
)
from nw_microgen.backends.voxel import build_voxel_grid, generate_voxels
from nw_microgen.constants import Role
from nw_microgen.core.grid import VoxelGrid
from nw_microgen.geometry.laminate import LaminateSampler
from nw_microgen.geometry.stochastic import (
    GenerationPlan,
    SiliconField,
    build_generation_plan,
)
from nw_microgen.io.config import load_project
from nw_microgen.io.hdf5 import NORMAL_CONVENTION, export_sve_batch
from nw_microgen.models import ProjectSpec

from conftest import EXAMPLES

ORACLE_PATH = os.getenv("NW_MICROGEN_COMBO_ORACLE")


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _mutate(spec: ProjectSpec, **updates) -> ProjectSpec:
    payload = copy.deepcopy(spec.model_dump(mode="python"))
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key] = {**payload[key], **value}
        else:
            payload[key] = value
    return ProjectSpec.model_validate(payload)


@pytest.fixture(scope="module")
def combo_spec():
    """The plain-weave example with combo sampling on: 20 x 20 x 8 coarse voxels."""

    spec = load_project(EXAMPLES / "v01_plain_weave.yaml")
    return _mutate(spec, combo_voxel={"enabled": True, "subsamples_per_axis": 4})


@pytest.fixture(scope="module")
def combo_field(combo_spec) -> ComboField:
    return sample_combo_field(combo_spec)


def _matrix_only_spec(*, thicknesses: tuple[float, float], spacing, length=0.2, width=0.2):
    """A two-matrix-layer stack: a single, exactly flat interface at a known height."""

    payload = {
        "schema_version": "0.5",
        "name": "flat-interface",
        "void_material_id": 0,
        "materials": [
            {"id": 0, "name": "void"},
            {"id": 1, "name": "lower matrix"},
            {"id": 2, "name": "upper matrix"},
        ],
        "domain": {"type": "flat", "length": length, "width": width},
        "laminate": {
            "layers": [
                {
                    "type": "matrix",
                    "name": "lower",
                    "thickness": thicknesses[0],
                    "material_id": 1,
                    "interlayer": False,
                },
                {
                    "type": "matrix",
                    "name": "upper",
                    "thickness": thicknesses[1],
                    "material_id": 2,
                    "interlayer": True,
                },
            ]
        },
        "voxel": {"enabled": True, "spacing": list(spacing), "formats": ["npz"]},
        "combo_voxel": {"enabled": True, "subsamples_per_axis": 4},
    }
    return ProjectSpec.model_validate(payload)


def _sphere_plan(spec: ProjectSpec, center, radius: float) -> GenerationPlan:
    """A hand-built plan carrying exactly one spherical silicon pocket.

    The pocket process is seeded, so asking it for "one sphere at the centre" is not
    something a config can express. Building the ``SiliconField`` directly is what
    makes the radial-normal assertion exact instead of approximate — and it goes
    through the same ``LaminateSampler`` the voxelizer uses, so the classifier under
    test is still the real one.
    """

    permissions = np.zeros((1, 16), dtype=bool)
    permissions[0, int(Role.MATRIX)] = True
    permissions[0, int(Role.INTERLAYER)] = True
    silicon = SiliconField(
        material_id=2,
        period=(spec.domain.length, spec.domain.width),
        centers=np.asarray([center], dtype=np.float64),
        semi_axes=np.full((1, 3), radius, dtype=np.float64),
        exponents=np.asarray([2.0], dtype=np.float64),
        permissions=permissions,
    )
    sampler = LaminateSampler(spec.laminate, spec.void_material_id, silicon)
    return GenerationPlan(spec=spec, sampler=sampler, silicon=silicon, pores=(), report={})


# ---------------------------------------------------------------------------
# Sub-sample lattice
# ---------------------------------------------------------------------------


def test_subsample_offsets_are_the_refined_grid_centers() -> None:
    offsets = subsample_offsets(2, (0.1, 0.1, 0.1))
    assert offsets.shape == (8, 3)
    assert np.allclose(np.sort(np.unique(offsets[:, 0])), [-0.025, 0.025])
    # Symmetric about the voxel centre: every first moment vanishes.
    assert np.allclose(offsets.sum(axis=0), 0.0)


def test_subsample_offsets_reject_degenerate_counts() -> None:
    with pytest.raises(ValueError):
        subsample_offsets(0, (0.1, 0.1, 0.1))


# ---------------------------------------------------------------------------
# Fractions
# ---------------------------------------------------------------------------


def test_fractions_sum_to_exactly_one_for_every_supported_s() -> None:
    """Bit-exact, not "to a tolerance", and for non-power-of-two s as well.

    The quantized apportionment is what buys this; ``max_fraction_residual`` records
    what a naive ``count / s**3`` would have left behind.
    """

    spec = load_project(EXAMPLES / "v01_plain_weave.yaml")
    for subsamples in (2, 3, 5, 8):
        field = sample_combo_field(
            _mutate(
                spec,
                combo_voxel={"enabled": True, "subsamples_per_axis": subsamples},
                voxel={"spacing": [0.25, 0.25, 0.11]},
            )
        )
        total = field.vol_frac.sum(axis=0)
        assert total.dtype == np.float32
        assert np.all(total == np.float32(1.0)), subsamples
        if subsamples in (2, 8):
            assert field.max_fraction_residual == 0.0
        else:
            assert field.max_fraction_residual < 1e-6


def test_pure_matrix_voxel_is_exactly_one_hot(combo_field: ComboField) -> None:
    pure = combo_field.kind == KIND_PURE
    assert np.any(pure)
    columns = combo_field.vol_frac[:, pure]
    assert np.all(np.count_nonzero(columns, axis=0) == 1)
    assert np.all(columns.max(axis=0) == np.float32(1.0))


def test_z_face_layers_are_pure_matrix() -> None:
    """The 1-voxel matrix layers the z-periodicity decision rests on show as kind 0.

    z spacing is chosen so a face voxel lies wholly inside the 0.025 mm of pure
    matrix the 0.39 mm tow stack leaves inside the 0.44 mm ply.
    """

    spec = _mutate(
        load_project(EXAMPLES / "v01_plain_weave.yaml"),
        voxel={"spacing": [0.2, 0.2, 0.011]},
        combo_voxel={"enabled": True, "subsamples_per_axis": 4},
    )
    field = sample_combo_field(spec)
    matrix_row = field.labels.index(int(Role.MATRIX))
    for face in (0, -1):
        assert np.all(field.kind[:, :, face] == KIND_PURE)
        assert np.all(field.vol_frac[matrix_row, :, :, face] == np.float32(1.0))
        assert np.all(field.pair[0, :, :, face] == int(Role.MATRIX))
        assert np.all(field.pair[1, :, :, face] == int(Role.MATRIX))
        assert np.all(field.normal[:, :, :, face] == 0.0)


def test_fractions_match_a_brute_force_fine_voxelization() -> None:
    """Block-consistency: combo fractions equal the block mean of a 2x-fine phase map.

    The two are the same point set by construction — the midpoint sub-sample lattice
    at ``s`` coincides with the cell centres of a grid refined by ``s`` — so the only
    admissible difference is a sub-sample that lands within an ulp of a phase
    boundary and rounds the other way. The assertion is therefore exact for the mean
    and allows at most one flipped sub-sample per voxel (``1 / s**3 = 0.125``) at the
    extreme, which no voxel in this cell actually reaches.
    """

    base = load_project(EXAMPLES / "v01_plain_weave.yaml")
    coarse = _mutate(base, combo_voxel={"enabled": True, "subsamples_per_axis": 2})
    field = sample_combo_field(coarse)

    fine = _mutate(base, voxel={"spacing": [0.05, 0.05, 0.0275]})
    fine_roles = np.asarray(generate_voxels(fine).fields["role_id"], dtype=np.int64)
    nx, ny, nz = field.shape
    assert fine_roles.shape == (2 * nx, 2 * ny, 2 * nz)

    blocks = fine_roles.reshape(nx, 2, ny, 2, nz, 2)
    for row, label in enumerate(field.labels):
        expected = (blocks == label).sum(axis=(1, 3, 5)) / 8.0
        difference = np.abs(expected - field.vol_frac[row].astype(np.float64))
        assert difference.max() <= 0.125
        assert difference.mean() < 1e-9


# ---------------------------------------------------------------------------
# pair / kind semantics
# ---------------------------------------------------------------------------


def test_pure_voxels_repeat_their_label_in_pair(combo_field: ComboField) -> None:
    pure = combo_field.kind == KIND_PURE
    assert np.array_equal(combo_field.pair[0][pure], combo_field.pair[1][pure])
    composite = ~pure
    assert np.all(combo_field.pair[0][composite] != combo_field.pair[1][composite])


def test_pair_zero_is_the_volumetric_majority(combo_field: ComboField) -> None:
    rows = {label: row for row, label in enumerate(combo_field.labels)}
    index = np.indices(combo_field.shape)
    majority = np.vectorize(rows.get)(combo_field.pair[0])
    minority = np.vectorize(rows.get)(combo_field.pair[1])
    take = (majority, index[0], index[1], index[2])
    give = (minority, index[0], index[1], index[2])
    assert np.all(combo_field.vol_frac[take] >= combo_field.vol_frac[give])


def test_multi_epsilon_boundary_is_strict() -> None:
    """kind 2 requires the third fraction to be STRICTLY above multi_epsilon."""

    fractions = np.zeros((3, 1, 1, 1), dtype=np.float32)
    fractions[:, 0, 0, 0] = (0.5, 0.25, 0.25)
    labels = np.asarray([1, 2, 3], dtype=np.uint8)

    _, on_boundary = _pair_and_kind(fractions, labels, 0.25)
    assert on_boundary[0, 0, 0] == KIND_TWO_PHASE
    _, just_below = _pair_and_kind(fractions, labels, 0.2)
    assert just_below[0, 0, 0] == KIND_MULTI


def test_multi_count_falls_as_multi_epsilon_rises(combo_spec) -> None:
    counts = []
    for epsilon in (0.0, 0.02, 0.2):
        field = sample_combo_field(_mutate(combo_spec, combo_voxel={"multi_epsilon": epsilon}))
        counts.append(field.kind_histogram()["multi"])
    assert counts[0] >= counts[1] >= counts[2]
    assert counts[0] > counts[2]


def test_ties_resolve_to_the_lower_label_id() -> None:
    fractions = np.zeros((2, 1, 1, 1), dtype=np.float32)
    fractions[:, 0, 0, 0] = (0.5, 0.5)
    pair, kind = _pair_and_kind(fractions, np.asarray([3, 1], dtype=np.uint8), 0.02)
    # Rows are ascending label id, and the sort is stable, so row 0 wins the tie.
    assert pair[0, 0, 0, 0] == 3
    assert kind[0, 0, 0] == KIND_TWO_PHASE


# ---------------------------------------------------------------------------
# Normals
# ---------------------------------------------------------------------------


def test_flat_ply_interface_normal_is_plus_z_out_of_the_minority() -> None:
    """A plane at a known height: exactly +z, and pointing out of the minority.

    The interface sits at 0.3125 inside the voxel spanning [0.30, 0.35), which puts
    one of the four sub-sample planes below it and three above. The upper (thinner)
    ply is therefore the volumetric majority in that voxel, so the staked convention
    — out of pair[1], into pair[0] — demands +z.
    """

    spec = _matrix_only_spec(thicknesses=(0.3125, 0.0875), spacing=(0.1, 0.1, 0.05))
    field = sample_combo_field(spec)
    composite = field.kind != KIND_PURE
    assert np.count_nonzero(composite) == 4  # one z layer of the 2 x 2 x 8 grid
    assert np.all(np.flatnonzero(composite.any(axis=(0, 1))) == 6)

    normals = field.normal[:, composite]
    assert np.all(np.abs(normals[0]) < 1e-12)
    assert np.all(np.abs(normals[1]) < 1e-12)
    assert np.all(np.abs(normals[2] - 1.0) < 1e-12)
    assert np.all(field.pair[0][composite] == int(Role.INTERLAYER))  # upper ply, 3/4
    assert np.all(field.pair[1][composite] == int(Role.MATRIX))  # lower ply, 1/4


def test_flat_ply_interface_normal_flips_with_the_majority() -> None:
    """Same plane, sub-samples split the other way: the normal must flip to -z."""

    spec = _matrix_only_spec(thicknesses=(0.3375, 0.0625), spacing=(0.1, 0.1, 0.05))
    field = sample_combo_field(spec)
    composite = field.kind != KIND_PURE
    normals = field.normal[:, composite]
    assert np.all(field.pair[0][composite] == int(Role.MATRIX))  # lower ply, 3/4
    assert np.all(field.pair[1][composite] == int(Role.INTERLAYER))
    assert np.all(np.abs(normals[2] + 1.0) < 1e-12)


def test_silicon_sphere_normal_is_radial() -> None:
    """A sphere in matrix: the normal is the radial direction, out of the minority."""

    spec = _matrix_only_spec(
        thicknesses=(0.2, 0.2), spacing=(0.05, 0.05, 0.05), length=1.0, width=1.0
    )
    center = np.asarray([0.5, 0.5, 0.2])
    plan = _sphere_plan(spec, center, 0.15)
    field = sample_combo_field(spec, plan=plan)

    silicon = int(Role.SILICON)
    composite = np.flatnonzero((field.kind != KIND_PURE).ravel())
    assert composite.size > 100
    minority = field.pair[1].ravel()[composite]
    majority = field.pair[0].ravel()[composite]
    assert np.all((minority == silicon) | (majority == silicon))

    grid = field.grid
    ix, iy, iz = np.unravel_index(composite, field.shape)
    centers = np.stack(
        [grid.axis_centers(0)[ix], grid.axis_centers(1)[iy], grid.axis_centers(2)[iz]], axis=-1
    )
    radial = centers - center
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
    # Out of the minority: away from the pocket when silicon is the minority phase,
    # toward it when silicon is the bulk of the voxel.
    expected = radial * np.where(minority == silicon, 1.0, -1.0)[:, None]

    exported = field.normal.reshape(3, -1)[:, composite].T
    assert np.allclose(np.linalg.norm(exported, axis=-1), 1.0, atol=1e-6)
    assert np.min(np.sum(exported * expected, axis=-1)) > 0.999
    assert field.normal_source_counts["silicon_sdf"] == composite.size
    assert field.normal_source_counts["plane_fit"] == 0


def test_crossover_voxels_use_the_plane_fit_fallback(combo_field: ComboField) -> None:
    """Warp against weft has no single separating implicit; the fit must still deliver."""

    warp, weft = int(Role.WARP), int(Role.WEFT)
    crossover = (
        ((combo_field.pair[0] == warp) & (combo_field.pair[1] == weft))
        | ((combo_field.pair[0] == weft) & (combo_field.pair[1] == warp))
    ) & (combo_field.kind != KIND_PURE)
    assert np.count_nonzero(crossover) > 0
    assert combo_field.normal_source_counts["plane_fit"] >= np.count_nonzero(crossover)

    normals = combo_field.normal[:, crossover]
    assert np.all(np.isfinite(normals))
    assert np.allclose(np.linalg.norm(normals, axis=0), 1.0, atol=1e-6)


def test_all_composite_normals_are_unit_and_pure_ones_are_zero(combo_field: ComboField) -> None:
    norms = np.linalg.norm(combo_field.normal, axis=0)
    composite = combo_field.kind != KIND_PURE
    assert np.allclose(norms[composite], 1.0, atol=1e-6)
    assert np.all(norms[~composite] == 0.0)


def test_normal_source_counts_cover_every_composite_voxel(combo_field: ComboField) -> None:
    assert sum(combo_field.normal_source_counts.values()) == int(
        np.count_nonzero(combo_field.kind != KIND_PURE)
    )


# ---------------------------------------------------------------------------
# Periodicity, determinism, inertness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1])
def test_combo_fields_are_periodic_in_x_and_y(combo_spec, combo_field: ComboField, axis) -> None:
    """Compared by *sampling* one period away, never by comparing edge voxel layers.

    Cell ``i``'s periodic image is cell ``i + N``, which is outside the domain; the
    edge-layer shortcut measures mirror symmetry and produces false failures. So the
    same grid is re-sampled with its origin translated by exactly one period, which
    is what ``analysis.periodicity_mismatch`` does for the fine fields.
    """

    grid = build_voxel_grid(combo_spec)
    period = [combo_spec.domain.length, combo_spec.domain.width][axis]
    origin = list(grid.origin)
    origin[axis] += period
    shift = [0.0, 0.0]
    shift[axis] = period
    shifted = sample_combo_field(
        combo_spec,
        grid=VoxelGrid(shape=grid.shape, spacing=grid.spacing, origin=tuple(origin)),
        domain_shift=tuple(shift),
    )

    assert shifted.labels == combo_field.labels
    assert np.array_equal(shifted.vol_frac, combo_field.vol_frac)
    assert np.array_equal(shifted.pair, combo_field.pair)
    assert np.array_equal(shifted.kind, combo_field.kind)
    assert np.max(np.abs(shifted.normal - combo_field.normal)) < 1e-6


def test_subsamples_per_axis_comes_from_the_passed_spec_not_the_plan(combo_spec) -> None:
    """Regression: a supplied plan must not override the caller's combo settings.

    ``sample_combo_field`` takes its structure from ``plan.spec``, and an early cut
    took the whole spec from there — so passing a plan while asking for a different
    ``subsamples_per_axis`` silently sampled at the plan's instead. The two are
    indistinguishable in normal use (variability never touches ``combo_voxel``) and
    exactly wrong when someone is benchmarking s.
    """

    plan = build_generation_plan(combo_spec)
    coarse = sample_combo_field(
        _mutate(combo_spec, combo_voxel={"subsamples_per_axis": 2}), plan=plan
    )
    assert coarse.subsamples_per_axis == 2
    # 1/8 quantum vs 1/64: the fraction sets are genuinely different.
    assert set(np.unique(coarse.vol_frac)) <= {np.float32(k / 8) for k in range(9)}


def test_combo_sampling_is_deterministic(combo_spec) -> None:
    first = sample_combo_field(combo_spec)
    second = sample_combo_field(combo_spec)
    assert first.vol_frac.tobytes() == second.vol_frac.tobytes()
    assert first.pair.tobytes() == second.pair.tobytes()
    assert first.normal.tobytes() == second.normal.tobytes()
    assert first.kind.tobytes() == second.kind.tobytes()


def test_enabling_combo_does_not_move_a_single_voxel(combo_spec) -> None:
    """The pin: combo is additive, so the fine fields must be byte-identical."""

    without = generate_voxels(load_project(EXAMPLES / "v01_plain_weave.yaml"))
    with_combo = generate_voxels(combo_spec)
    for name, values in without.fields.items():
        assert values.tobytes() == with_combo.fields[name].tobytes(), name


def test_combo_is_only_valid_on_flat_domains() -> None:
    spec = load_project(EXAMPLES / "v03_elbow.yaml")
    with pytest.raises(ValueError, match="flat domains"):
        _mutate(spec, combo_voxel={"enabled": True})


def test_combo_requires_voxel_generation() -> None:
    spec = load_project(EXAMPLES / "v02_mixed_laminate.yaml")
    with pytest.raises(ValueError, match="requires voxel.enabled"):
        _mutate(
            spec,
            voxel={"enabled": False},
            mesh={"enabled": True},
            combo_voxel={"enabled": True},
        )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_export_spec():
    spec = load_project(EXAMPLES / "v01_plain_weave.yaml")
    return _mutate(
        spec,
        voxel={"spacing": [0.25, 0.25, 0.11]},
        combo_voxel={"enabled": True, "subsamples_per_axis": 2},
    )


def _export(spec, tmp_path, name="batch.h5", **kwargs):
    return export_sve_batch(
        spec, n_sves=1, seed=7, out_path=tmp_path / name, ell=0.05, **kwargs
    )


def test_export_writes_the_staked_combo_contract(small_export_spec, tmp_path) -> None:
    result = _export(small_export_spec, tmp_path, combo=True)
    assert result.combo is True
    with h5py.File(result.out_path, "r") as h5:
        group = h5["sve0/combo"]
        n_labels = len(json.loads(group.attrs["labels_json"]))
        nx, ny, nz = h5["sve0/phase_id"].shape

        assert group["vol_frac"].shape == (n_labels, nx, ny, nz)
        assert group["vol_frac"].dtype == np.float32
        assert group["pair"].shape == (2, nx, ny, nz)
        assert group["pair"].dtype == np.uint8
        assert group["normal"].shape == (3, nx, ny, nz)
        assert group["normal"].dtype == np.float32
        assert group["kind"].shape == (nx, ny, nz)
        assert group["kind"].dtype == np.uint8

        for name in ("vol_frac", "pair", "normal", "kind"):
            assert group[name].compression == "gzip"

        assert group.attrs["normal_convention"] == NORMAL_CONVENTION
        assert group.attrs["subsamples_per_axis"] == 2
        assert group.attrs["multi_epsilon"] == pytest.approx(0.02)
        assert group.attrs["axis_order"] == "x,y,z"
        assert tuple(group.attrs["voxel_spacing_zyx"]) == pytest.approx((0.11, 0.25, 0.25))
        assert group.attrs["ell"] == pytest.approx(0.05)
        assert int(group.attrs["seed"]) == result.sves[0].seed
        assert group.attrs["generator"] == "nw_microgen"

        labels = json.loads(group.attrs["labels_json"])
        assert [entry["row"] for entry in labels] == list(range(n_labels))
        assert [entry["id"] for entry in labels] == sorted(entry["id"] for entry in labels)
        assert list(group["vol_frac"].attrs["label_ids"]) == [
            entry["id"] for entry in labels
        ]

        fractions = group["vol_frac"][...]
        assert np.all(fractions.sum(axis=0) == np.float32(1.0))
        assert h5.attrs["combo"]
        assert not h5.attrs["combo_only"]


def test_export_defaults_to_the_config_and_honours_no_combo(small_export_spec, tmp_path) -> None:
    from_config = _export(small_export_spec, tmp_path, name="a.h5")
    assert from_config.combo is True

    off = _export(small_export_spec, tmp_path, name="b.h5", combo=False)
    assert off.combo is False
    with h5py.File(off.out_path, "r") as h5:
        assert "combo" not in h5["sve0"]
    assert off.sves[0].combo is None

    plain = load_project(EXAMPLES / "v01_plain_weave.yaml")
    plain = _mutate(plain, voxel={"spacing": [0.25, 0.25, 0.11]})
    default_off = _export(plain, tmp_path, name="c.h5")
    assert default_off.combo is False


def test_combo_only_drops_voxel_datasets_but_keeps_pore_seeds(
    small_export_spec, tmp_path
) -> None:
    result = _export(small_export_spec, tmp_path, combo_only=True)
    assert result.combo is True and result.combo_only is True
    with h5py.File(result.out_path, "r") as h5:
        group = h5["sve0"]
        assert "phase_id" not in group
        assert "residual_silicon" not in group
        assert "pore_seeds" in group
        assert set(group.keys()) == {"combo", "pore_seeds"}
        # Attributes survive: without them the file is not ingestible at all.
        assert group.attrs["ell"] == pytest.approx(0.05)
        assert tuple(group.attrs["voxel_spacing_zyx"]) == pytest.approx((0.11, 0.25, 0.25))
        assert group.attrs["generator"] == "nw_microgen"
        assert not group.attrs["voxel_datasets_written"]
        assert h5.attrs["combo_only"]
        assert group["combo/vol_frac"].shape[1:] == (8, 8, 4)


def test_combo_only_rejects_no_combo(small_export_spec, tmp_path) -> None:
    from nw_microgen.exceptions import ExportError

    with pytest.raises(ExportError, match="combo-only"):
        _export(small_export_spec, tmp_path, combo=False, combo_only=True)


def test_manifest_carries_the_combo_block(small_export_spec, tmp_path) -> None:
    result = _export(small_export_spec, tmp_path, combo=True)
    payload = json.loads(result.manifest_path.read_text())

    block = payload["combo"]
    assert block["enabled"] is True
    assert block["combo_only"] is False
    assert block["subsamples_per_axis"] == 2
    assert block["normal_convention"] == NORMAL_CONVENTION
    assert block["composite_voxel_count"] > 0
    assert set(block["kind_histogram"]) == {"pure", "two_phase", "multi"}
    assert block["max_fraction_residual"] == 0.0

    per_sve = payload["sves"][0]["combo"]
    assert per_sve["composite_voxel_count"] == block["composite_voxel_count"]
    assert sum(per_sve["kind_histogram"].values()) == int(np.prod(per_sve["shape_xyz"]))
    assert sum(per_sve["pair_counts"].values()) == per_sve["composite_voxel_count"]
    assert per_sve["max_fraction_residual"] == 0.0
    assert set(per_sve["normal_source_counts"]) == {
        "tow_implicit",
        "silicon_sdf",
        "plane_fit",
    }


def test_combo_export_leaves_the_fine_datasets_byte_identical(
    small_export_spec, tmp_path
) -> None:
    with_combo = _export(small_export_spec, tmp_path, name="on.h5", combo=True)
    without = _export(small_export_spec, tmp_path, name="off.h5", combo=False)
    for left, right in zip(with_combo.sves, without.sves):
        assert left.phase_id_sha256 == right.phase_id_sha256
        assert left.residual_silicon_sha256 == right.residual_silicon_sha256
        assert left.pore_seeds_sha256 == right.pore_seeds_sha256


def test_combo_export_is_reproducible(small_export_spec, tmp_path) -> None:
    first = _export(small_export_spec, tmp_path, name="one.h5", combo=True)
    second = _export(small_export_spec, tmp_path, name="two.h5", combo=True)
    for left, right in zip(first.sves, second.sves):
        assert left.combo is not None and right.combo is not None
        for key in ("vol_frac_sha256", "pair_sha256", "normal_sha256", "kind_sha256"):
            assert left.combo[key] == right.combo[key]


# ---------------------------------------------------------------------------
# Optional cross-validation against the ComBoNormal torch port
# ---------------------------------------------------------------------------


def _load_oracle():
    pytest.importorskip("torch", reason="the ComBoNormal oracle needs the optional torch")
    if not ORACLE_PATH or not Path(ORACLE_PATH).is_file():
        pytest.skip(f"ComBoNormal oracle not present at {ORACLE_PATH}")
    spec = importlib.util.spec_from_file_location("combo_normal_torch", ORACLE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_combo_matches_combonormal_oracle() -> None:
    """Cross-validate fractions (tight) and normals (angular) against ComBoNormal.

    The oracle is fed the *identical* point set: a brute-force voxelization at
    ``spacing / s`` has its cell centres exactly on this module's sub-sample lattice,
    so the two fraction fields must agree to the bit. Normals are a different story
    by design — the oracle estimates one from an eigen-decomposition of an
    FFT-detected interface band, this package differentiates the analytic surface —
    so they are compared as an angle, and the analytic side is the reference if they
    ever disagree materially.

    Restricted to voxels carrying a single tow family, because the binarization
    (tow vs matrix) can only describe one surface at a time; a warp/weft crossover is
    two surfaces and the comparison would be meaningless there.
    """

    oracle = _load_oracle()
    import torch

    base = load_project(EXAMPLES / "v01_plain_weave.yaml")
    subsamples = 4
    coarse = _mutate(
        base,
        voxel={"spacing": [0.2, 0.2, 0.11]},
        combo_voxel={"enabled": True, "subsamples_per_axis": subsamples},
    )
    field = sample_combo_field(coarse)
    nx, ny, nz = field.shape

    fine = _mutate(base, voxel={"spacing": [0.2 / subsamples, 0.2 / subsamples, 0.11 / subsamples]})
    fine_roles = np.asarray(generate_voxels(fine).fields["role_id"])
    assert fine_roles.shape == (nx * subsamples, ny * subsamples, nz * subsamples)

    tow = np.isin(fine_roles, (int(Role.WARP), int(Role.WEFT))).astype(np.uint8)
    image = torch.from_numpy(np.ascontiguousarray(tow.transpose(2, 1, 0)))
    lengths = (
        nz * subsamples * (0.11 / subsamples),
        ny * subsamples * (0.2 / subsamples),
        nx * subsamples * (0.2 / subsamples),
    )
    result = oracle.supervoxelize_image_torch(
        image, L=lengths, voxel_size=(subsamples,) * 3, dtype=torch.float64
    )

    oracle_fraction = result.vol_frac.numpy().transpose(2, 1, 0)
    warp_row = field.labels.index(int(Role.WARP))
    weft_row = field.labels.index(int(Role.WEFT))
    ours = (field.vol_frac[warp_row] + field.vol_frac[weft_row]).astype(np.float64)
    assert np.max(np.abs(ours - oracle_fraction)) < 1e-9

    oracle_normal = result.normal.numpy().transpose(2, 1, 0, 3)
    warp, weft = int(Role.WARP), int(Role.WEFT)
    single_family = (field.vol_frac[weft_row] == 0.0) | (field.vol_frac[warp_row] == 0.0)
    tow_matrix = (
        np.isin(field.pair[0], (warp, weft)) & (field.pair[1] == int(Role.MATRIX))
    ) | (np.isin(field.pair[1], (warp, weft)) & (field.pair[0] == int(Role.MATRIX)))
    selected = (field.kind != KIND_PURE) & tow_matrix & single_family
    selected &= np.linalg.norm(oracle_normal, axis=-1) > 0.5
    assert np.count_nonzero(selected) > 50

    ours_vectors = np.moveaxis(field.normal, 0, -1)[selected].astype(np.float64)
    theirs = oracle_normal[selected]
    # The oracle points out of phase 1 (tow) into phase 0 (matrix); this package
    # points out of the minority into the majority. They coincide exactly when the
    # tow is the minority phase, and are opposed otherwise.
    tow_is_minority = np.isin(field.pair[1], (warp, weft))[selected]
    theirs = theirs * np.where(tow_is_minority, 1.0, -1.0)[:, None]

    dots = np.clip(np.sum(ours_vectors * theirs, axis=-1), -1.0, 1.0)
    angles = np.degrees(np.arccos(dots))
    # Measured on this cell: median 4.4 deg, max 7.9 deg, 100% sign agreement. The
    # thresholds carry headroom because the oracle's estimator is discretization
    # dependent; a real regression would blow through them, not creep past them.
    assert float(np.min(np.sum(ours_vectors * theirs, axis=-1))) > 0.0
    assert float(np.median(angles)) < 10.0
    assert float(np.mean(angles < 25.0)) > 0.95
