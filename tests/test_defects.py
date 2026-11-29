"""Imported defect masks: mask -> connected components -> records -> manifest.

The interpretation under test is the one the design settled on: an imported mask
contributes *records*, never a voxel overlay. That is not an implementation detail
to be traded away for convenience — it is the same rule the whole package is built
on (``sample(point) -> fields``, never ``voxels = randomly_edit(generate())``), and
the first two tests here are the ones that would catch a "just paint it in" rewrite.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nw_microgen.analysis.checks import check_imported_defects
from nw_microgen.backends.voxel import generate_voxels
from nw_microgen.exceptions import ConfigurationError
from nw_microgen.geometry.defects import (
    label_connected_components,
    load_defect_mask,
)
from nw_microgen.geometry.stochastic import build_generation_plan
from nw_microgen.io.config import load_project
from nw_microgen.io.manifest import write_manifest
from nw_microgen.models import ProjectSpec

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

#: The v01 cell is 2.0 x 2.0 x 0.44 mm. A 40 x 40 x 8 mask at 0.05 mm is a
#: 2.0 x 2.0 x 0.40 footprint, so it fits along every axis with room for the shell.
MASK_SHAPE = (40, 40, 8)
MASK_SPACING = 0.05


def _write_mask(path: Path, blocks, shape=MASK_SHAPE, key: str = "mask") -> Path:
    mask = np.zeros(shape, dtype=np.uint8)
    for block in blocks:
        mask[block] = 1
    np.savez_compressed(path, **{key: mask})
    return path.with_suffix(".npz") if path.suffix != ".npz" else path


def _spec_with_mask(base: ProjectSpec, **imported) -> ProjectSpec:
    payload = base.model_dump()
    payload["defects"] = {"imported": {"enabled": True, "spacing": MASK_SPACING, **imported}}
    return ProjectSpec.model_validate(payload)


@pytest.fixture(scope="module")
def plain(plain_spec):
    return plain_spec


@pytest.fixture
def three_body_spec(tmp_path, plain):
    """A box, a small cube, and a single speckle voxel, centred in the cell."""

    path = _write_mask(
        tmp_path / "mask.npz",
        [
            (slice(8, 14), slice(8, 12), slice(3, 5)),
            (slice(25, 27), slice(25, 27), slice(4, 6)),
            (20, 5, 2),
        ],
    )
    return _spec_with_mask(plain, path=str(path), placement="center", min_voxels=1)


# ------------------------------------------------------------------ the invariants


def test_importing_a_mask_moves_no_voxel(plain, three_body_spec) -> None:
    """The load-bearing one: a mask contributes records, so no field may change.

    If this ever fails, someone has turned the mask into a voxel overlay — and the
    voxel and mesh backends have stopped describing the same structure.
    """

    base = generate_voxels(plain)
    with_defects = generate_voxels(three_body_spec)
    for name, values in base.fields.items():
        np.testing.assert_array_equal(values, with_defects.fields[name], err_msg=name)


def test_extraction_touches_no_rng_stream(three_body_spec) -> None:
    """A mask is measured data, so the seed must not change a single record."""

    reseeded = three_body_spec.model_copy(update={"seed": three_body_spec.seed + 104_729})
    first = build_generation_plan(three_body_spec).defects
    second = build_generation_plan(reseeded).defects
    assert [record.as_dict() for record in first] == [record.as_dict() for record in second]


def test_records_are_marked_imported_and_carry_their_voxel_count(three_body_spec) -> None:
    plan = build_generation_plan(three_body_spec)
    assert len(plan.defects) == 3
    # Held apart from the drawn pores: a shortfall in one is a failed draw, a count
    # in the other is however many components the file happened to contain.
    assert plan.pores == ()
    counts = sorted(record.voxel_count for record in plan.defects)
    assert counts == [1, 8, 48]
    for record in plan.defects:
        assert record.source == "imported"
        assert record.family == "imported"
        assert record.location == "imported"


# ------------------------------------------------------- component labelling


def test_labelling_is_six_connected_not_twenty_six() -> None:
    """Two voxels touching only at a corner are two defects, not one."""

    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1, 1, 1] = True
    mask[2, 2, 2] = True
    _, count = label_connected_components(mask)
    assert count == 2

    mask[2, 1, 1] = True  # face-adjacent to (1,1,1) but not to (2,2,2)
    _, count = label_connected_components(mask)
    assert count == 2

    mask[2, 2, 1] = True  # now the chain closes
    _, count = label_connected_components(mask)
    assert count == 1


def test_labelling_handles_a_long_snake_and_an_empty_mask() -> None:
    """Pointer jumping has to converge for a component wider than its diameter step."""

    mask = np.zeros((1, 1, 64), dtype=bool)
    mask[0, 0, :] = True
    labels, count = label_connected_components(mask)
    assert count == 1
    assert np.all(labels == 0)

    labels, count = label_connected_components(np.zeros((3, 3, 3), dtype=bool))
    assert count == 0
    assert np.all(labels == -1)


# ------------------------------------------------- the equivalent-body reduction


def test_equivalent_body_matches_the_component_volume_exactly(tmp_path, plain) -> None:
    """Volume is matched, not approximated: the record replaces the voxels it came from."""

    path = _write_mask(tmp_path / "one.npz", [(slice(10, 20), slice(10, 16), slice(2, 6))])
    spec = _spec_with_mask(plain, path=str(path))
    (record,) = build_generation_plan(spec).defects

    voxel_count = 10 * 6 * 4
    expected = voxel_count * MASK_SPACING**3
    assert record.volume == pytest.approx(expected, rel=1e-12)
    assert record.voxel_count == voxel_count


def test_principal_axes_recover_an_elongated_body(tmp_path, plain) -> None:
    """A 3:1 box comes back as a 3:1 body, longest semi-axis first."""

    path = _write_mask(tmp_path / "rod.npz", [(slice(8, 26), slice(18, 24), slice(3, 6))])
    spec = _spec_with_mask(plain, path=str(path))
    (record,) = build_generation_plan(spec).defects

    a, b, c = record.semi_axes
    assert a > b > c
    assert a / b == pytest.approx(18 / 6, rel=0.05)
    assert b / c == pytest.approx(6 / 3, rel=0.10)
    # Axis-aligned in the mask, so the recorded rotation is the identity.
    np.testing.assert_allclose(record.quaternion, (1.0, 0.0, 0.0, 0.0), atol=1e-12)


def test_a_single_voxel_becomes_a_sphere_of_that_voxel(tmp_path, plain) -> None:
    """Sheppard's correction is what makes the degenerate case an answer, not a crash."""

    path = _write_mask(tmp_path / "speck.npz", [(20, 20, 4)])
    spec = _spec_with_mask(plain, path=str(path), min_voxels=1)
    (record,) = build_generation_plan(spec).defects

    a, b, c = record.semi_axes
    assert a == pytest.approx(b, rel=1e-12) == pytest.approx(c, rel=1e-12)
    assert record.volume == pytest.approx(MASK_SPACING**3, rel=1e-12)


def test_axis_aligned_orientation_does_not_reorder_the_semi_axes(tmp_path, plain) -> None:
    """With orientation='axis_aligned', semi_axes are indexed by the global axes."""

    path = _write_mask(tmp_path / "flat.npz", [(slice(18, 22), slice(10, 28), slice(3, 5))])
    spec = _spec_with_mask(plain, path=str(path), orientation="axis_aligned")
    (record,) = build_generation_plan(spec).defects

    a, b, c = record.semi_axes
    assert b > a > c  # y is the long axis in the mask and stays the y semi-axis
    np.testing.assert_allclose(record.quaternion, (1.0, 0.0, 0.0, 0.0), atol=1e-12)


def test_min_voxels_drops_speckle_and_says_so(tmp_path, plain) -> None:
    path = _write_mask(
        tmp_path / "speckly.npz",
        [(slice(10, 16), slice(10, 16), slice(3, 5)), (30, 30, 4), (32, 32, 4)],
    )
    spec = _spec_with_mask(plain, path=str(path), min_voxels=4)
    plan = build_generation_plan(spec)
    assert len(plan.defects) == 1
    assert plan.report["defects"]["dropped_below_min_voxels"] == 2
    assert plan.report["defects"]["component_count"] == 3


# ------------------------------------------------------------------- placement


def test_tiling_replicates_the_record_set(tmp_path, plain) -> None:
    """A 1.0 mm footprint tiles the 2.0 mm cell four times, so one body becomes four."""

    path = _write_mask(
        tmp_path / "tile.npz",
        [(slice(8, 12), slice(8, 12), slice(3, 5))],
        shape=(20, 20, 8),
    )
    spec = _spec_with_mask(plain, path=str(path), placement="tile")
    plan = build_generation_plan(spec)

    assert len(plan.defects) == 4
    assert plan.report["defects"]["copies"] == 4
    centers = sorted(tuple(round(v, 9) for v in r.center) for r in plan.defects)
    # The four images differ by exactly the tile period along x and y.
    for axis, period in ((0, 1.0), (1, 1.0)):
        offsets = sorted({center[axis] for center in centers})
        assert len(offsets) == 2
        assert offsets[1] - offsets[0] == pytest.approx(period, abs=1e-12)


def test_a_footprint_that_does_not_tile_is_refused(tmp_path, plain) -> None:
    path = _write_mask(
        tmp_path / "odd.npz", [(slice(4, 8), slice(4, 8), slice(2, 4))], shape=(30, 30, 8)
    )
    spec = _spec_with_mask(plain, path=str(path), placement="tile")
    with pytest.raises(ConfigurationError, match="does not tile"):
        build_generation_plan(spec)


def test_a_mask_larger_than_the_cell_is_refused(tmp_path, plain) -> None:
    path = _write_mask(
        tmp_path / "big.npz", [(slice(4, 8), slice(4, 8), slice(2, 4))], shape=(80, 40, 8)
    )
    spec = _spec_with_mask(plain, path=str(path), placement="center")
    with pytest.raises(ConfigurationError, match="does not fit the cell extents"):
        build_generation_plan(spec)


def test_origin_placement_honours_the_offset(tmp_path, plain) -> None:
    path = _write_mask(
        tmp_path / "corner.npz", [(slice(2, 6), slice(2, 6), slice(2, 5))], shape=(20, 20, 8)
    )
    at_origin = _spec_with_mask(plain, path=str(path), placement="origin")
    shifted = _spec_with_mask(
        plain, path=str(path), placement="origin", origin=(0.5, 0.25, 0.0)
    )
    (a,) = build_generation_plan(at_origin).defects
    (b,) = build_generation_plan(shifted).defects
    assert b.center[0] - a.center[0] == pytest.approx(0.5, abs=1e-12)
    assert b.center[1] - a.center[1] == pytest.approx(0.25, abs=1e-12)


# -------------------------------------------------------------- the exclusion shell


def test_a_boundary_touching_defect_fails_the_shell_check_loudly(tmp_path, plain) -> None:
    """Not trimmed, not dropped, not nudged: named, counted, and failed."""

    path = _write_mask(
        tmp_path / "edge.npz", [(slice(0, 4), slice(18, 22), slice(3, 5))]
    )
    spec = _spec_with_mask(plain, path=str(path), placement="origin")
    plan = build_generation_plan(spec)

    results = {item.name: item for item in check_imported_defects(plan)}
    shell = results["imported_defect_exclusion_shell"]
    assert not shell.passed
    assert shell.value == 1
    assert "intrude into the" in shell.message
    assert "first offender: record 0 centred at" in shell.message
    # The record itself survives untouched — the run fails, the geometry is not edited.
    assert len(plan.defects) == 1


def test_a_clear_mask_passes_the_shell_check(three_body_spec) -> None:
    plan = build_generation_plan(three_body_spec)
    results = {item.name: item for item in check_imported_defects(plan)}
    assert results["imported_defect_exclusion_shell"].passed
    assert results["imported_defect_records"].value == 3


# ------------------------------------------------------------------ file handling


def test_missing_array_names_what_the_file_actually_holds(tmp_path, plain) -> None:
    np.savez_compressed(tmp_path / "wrong.npz", volume=np.ones((4, 4, 4), dtype=np.uint8))
    spec = _spec_with_mask(plain, path=str(tmp_path / "wrong.npz"), dataset="mask")
    with pytest.raises(ConfigurationError, match=r"no array 'mask'.*\['volume'\]"):
        build_generation_plan(spec)


def test_a_two_dimensional_mask_is_refused(tmp_path, plain) -> None:
    np.savez_compressed(tmp_path / "flat.npz", mask=np.ones((8, 8), dtype=np.uint8))
    spec = _spec_with_mask(plain, path=str(tmp_path / "flat.npz"))
    with pytest.raises(ConfigurationError, match="must be three-dimensional"):
        build_generation_plan(spec)


def test_a_float_mask_is_refused(tmp_path, plain) -> None:
    np.savez_compressed(tmp_path / "float.npz", mask=np.ones((4, 4, 4), dtype=np.float32))
    spec = _spec_with_mask(plain, path=str(tmp_path / "float.npz"))
    with pytest.raises(ConfigurationError, match="boolean or integer"):
        build_generation_plan(spec)


def test_an_unknown_suffix_lists_the_supported_ones(tmp_path, plain) -> None:
    (tmp_path / "mask.tif").write_bytes(b"not a mask")
    spec = _spec_with_mask(plain, path=str(tmp_path / "mask.tif"))
    with pytest.raises(ConfigurationError, match="unsupported defect mask format"):
        build_generation_plan(spec)


def test_a_missing_file_is_reported_before_anything_else(tmp_path, plain) -> None:
    spec = _spec_with_mask(plain, path=str(tmp_path / "absent.npz"))
    with pytest.raises(ConfigurationError, match="does not exist"):
        build_generation_plan(spec)


def test_threshold_selects_the_defect_label(tmp_path, plain) -> None:
    """A multi-label mask: only labels at or above the threshold are defects."""

    mask = np.zeros(MASK_SHAPE, dtype=np.uint8)
    mask[8:12, 8:12, 3:5] = 1
    mask[20:24, 20:24, 3:5] = 2
    np.savez_compressed(tmp_path / "labelled.npz", mask=mask)

    both = _spec_with_mask(plain, path=str(tmp_path / "labelled.npz"), threshold=1)
    only_two = _spec_with_mask(plain, path=str(tmp_path / "labelled.npz"), threshold=2)
    assert len(build_generation_plan(both).defects) == 2
    assert len(build_generation_plan(only_two).defects) == 1


def test_max_components_refuses_rather_than_truncates(tmp_path, plain) -> None:
    mask = np.zeros(MASK_SHAPE, dtype=np.uint8)
    mask[::4, ::4, 4] = 1
    np.savez_compressed(tmp_path / "many.npz", mask=mask)
    spec = _spec_with_mask(plain, path=str(tmp_path / "many.npz"), max_components=4)
    with pytest.raises(ConfigurationError, match="above the max_components ceiling"):
        build_generation_plan(spec)


def test_hdf5_masks_load_through_the_optional_extra(tmp_path, plain) -> None:
    h5py = pytest.importorskip("h5py")
    mask = np.zeros(MASK_SHAPE, dtype=np.uint8)
    mask[10:16, 10:16, 3:5] = 1
    with h5py.File(tmp_path / "mask.h5", "w") as handle:
        handle.create_group("ct").create_dataset("defects", data=mask)

    spec = _spec_with_mask(plain, path=str(tmp_path / "mask.h5"), dataset="ct/defects")
    (record,) = build_generation_plan(spec).defects
    assert record.voxel_count == 6 * 6 * 2

    missing = _spec_with_mask(plain, path=str(tmp_path / "mask.h5"), dataset="ct/absent")
    with pytest.raises(ConfigurationError, match="no dataset 'ct/absent'"):
        build_generation_plan(missing)


def test_npy_masks_need_no_dataset_key(tmp_path, plain) -> None:
    mask = np.zeros(MASK_SHAPE, dtype=bool)
    mask[10:16, 10:16, 3:5] = True
    np.save(tmp_path / "mask.npy", mask)
    spec = _spec_with_mask(plain, path=str(tmp_path / "mask.npy"))
    assert len(build_generation_plan(spec).defects) == 1


def test_load_defect_mask_thresholds_to_bool(tmp_path, plain) -> None:
    np.savez_compressed(tmp_path / "m.npz", mask=np.arange(27, dtype=np.uint8).reshape(3, 3, 3))
    spec = _spec_with_mask(plain, path=str(tmp_path / "m.npz"), threshold=20)
    mask = load_defect_mask(spec.defects.imported)
    assert mask.dtype == np.bool_
    assert int(np.count_nonzero(mask)) == 7


# ------------------------------------------------------------- config surface


def test_a_relative_mask_path_resolves_against_the_yaml(tmp_path) -> None:
    mask = np.zeros(MASK_SHAPE, dtype=np.uint8)
    mask[10:16, 10:16, 3:5] = 1
    (tmp_path / "masks").mkdir()
    np.savez_compressed(tmp_path / "masks" / "ct.npz", mask=mask)

    source = (EXAMPLES / "v01_plain_weave.yaml").read_text()
    source += (
        "defects:\n"
        "  imported:\n"
        "    enabled: true\n"
        "    path: masks/ct.npz\n"
        "    spacing: 0.05\n"
    )
    config = tmp_path / "project.yaml"
    config.write_text(source)

    spec = load_project(config)
    assert spec.defects.imported.path == (tmp_path / "masks" / "ct.npz").resolve()
    assert len(build_generation_plan(spec).defects) == 1


def test_imported_defects_are_refused_on_an_elbow(elbow_spec, tmp_path) -> None:
    payload = elbow_spec.model_dump()
    payload["defects"] = {
        "imported": {"enabled": True, "path": str(tmp_path / "m.npz"), "spacing": 0.05}
    }
    with pytest.raises(ValueError, match="only supported on flat domains"):
        ProjectSpec.model_validate(payload)


def test_contributes_is_pinned_to_records(plain, tmp_path) -> None:
    """The one-value literal is the design decision, spelled out in the config."""

    payload = plain.model_dump()
    payload["defects"] = {
        "imported": {
            "enabled": True,
            "path": str(tmp_path / "m.npz"),
            "spacing": 0.05,
            "contributes": "voxel_overlay",
        }
    }
    with pytest.raises(ValueError):
        ProjectSpec.model_validate(payload)


# ------------------------------------------------------- the round trip to manifest


def test_mask_round_trips_into_records_and_the_manifest(tmp_path, three_body_spec) -> None:
    """The end-to-end contract: synthetic mask -> records -> manifest.json."""

    plan = build_generation_plan(three_body_spec)
    volume = generate_voxels(three_body_spec, plan=plan)

    # Metadata rides on the artifact, so a run is reproducible from the artifact alone.
    assert len(volume.metadata["defects"]) == 3

    manifest = write_manifest(
        tmp_path / "out",
        three_body_spec,
        [],
        {"volume": volume.summary()},
        {"volume": [item.as_dict() for item in check_imported_defects(plan)]},
        plan.manifest_blocks(),
    )
    payload = json.loads(manifest.read_text())
    block = payload["defects"]
    assert block["enabled"] is True
    assert block["contributes"] == "pore_records"
    assert block["record_count"] == 3
    assert block["component_count"] == 3
    assert block["mask_shape"] == list(MASK_SHAPE)
    assert block["placement"] == "center"
    assert len(block["records"]) == 3
    assert {record["source"] for record in block["records"]} == {"imported"}
    # The equivalent bodies reproduce the mask's own volume, component by component.
    assert block["analytic_volume_fraction"] == pytest.approx(
        block["mask_volume_fraction_of_cell"], rel=1e-12
    )
    assert all(
        item["passed"] for item in payload["checks"]["volume"]
    ), payload["checks"]["volume"]


def test_imported_records_reach_the_hdf5_pore_seeds_table(tmp_path, three_body_spec) -> None:
    """Same kind of object as a drawn pore, so the same table — with provenance."""

    h5py = pytest.importorskip("h5py")
    from nw_microgen.io.hdf5 import export_sve_batch

    result = export_sve_batch(
        three_body_spec,
        n_sves=1,
        seed=7,
        out_path=tmp_path / "batch.h5",
        ell=0.02,
        overwrite=True,
    )
    record = result.sves[0]
    assert record.imported_defect_count == 3
    assert record.pore_count == 0  # nothing was drawn; all three came from the mask

    with h5py.File(tmp_path / "batch.h5", "r") as handle:
        seeds = handle["sve0/pore_seeds"]
        assert seeds.shape == (3, 11)
        assert int(seeds.attrs["imported_defect_count"]) == 3
        assert json.loads(seeds.attrs["sources_json"]) == ["imported"] * 3

