"""Periodic node/cell maps and explicit repeat-vector validation on the flat hex mesh.

The point of these maps is that a solver can be written against them, so the tests
are about the two things a solver would be broken by: pairs that are not actually
images under the repeat vector, and a correspondence that is not a bijection. Both
are checked here directly against the geometry rather than against the summary the
mesh reports about itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nw_microgen.analysis.checks import check_mesh, check_periodic_maps
from nw_microgen.backends.mesh import StructuredHexMesh, generate_structured_mesh
from nw_microgen.backends.periodic import (
    RELATIVE_TOLERANCE,
    PeriodicAxisMap,
    build_periodic_maps,
)
from nw_microgen.io.config import load_project
from nw_microgen.io.npz import load_mesh_npz, save_mesh_npz
from nw_microgen.models import ProjectSpec

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@pytest.fixture(scope="module")
def periodic_spec():
    """A small flat mesh with both in-plane axes declared periodic."""

    spec = load_project(EXAMPLES / "v05_flat_periodic_mesh.yaml")
    payload = spec.model_dump()
    payload["mesh"].update({"cells_along": 6, "cells_width": 4, "cells_per_layer": 2})
    payload["mesh"]["vtk_encoding"] = "ascii"
    payload["mesh"]["vtk_compression"] = "none"
    return ProjectSpec.model_validate(payload)


@pytest.fixture(scope="module")
def periodic_mesh(periodic_spec):
    return generate_structured_mesh(periodic_spec)


def _axis(mesh, name: str) -> PeriodicAxisMap:
    return next(item for item in mesh.periodicity if item.axis == name)


# ------------------------------------------------------------------ the maps


def test_both_declared_axes_get_a_map(periodic_mesh) -> None:
    assert [item.axis for item in periodic_mesh.periodicity] == ["x", "y"]


def test_repeat_vectors_are_the_cell_extents(periodic_spec, periodic_mesh) -> None:
    assert _axis(periodic_mesh, "x").repeat_vector == (periodic_spec.domain.length, 0.0, 0.0)
    assert _axis(periodic_mesh, "y").repeat_vector == (0.0, periodic_spec.domain.width, 0.0)


def test_paired_nodes_differ_by_exactly_the_repeat_vector(periodic_mesh) -> None:
    """Checked against the coordinates, not against the mesh's own residual claim."""

    for item in periodic_mesh.periodicity:
        source = periodic_mesh.points[item.node_source]
        target = periodic_mesh.points[item.node_target]
        expected = np.broadcast_to(np.asarray(item.repeat_vector), source.shape)
        np.testing.assert_allclose(target - source, expected, atol=item.tolerance, rtol=0.0)
        assert item.node_residual <= item.tolerance


def test_paired_cell_faces_differ_by_exactly_the_repeat_vector(periodic_mesh) -> None:
    """Cell *faces* are the images; cell centres are not, and would fail this."""

    face_nodes = {"x": ((0, 3, 7, 4), (1, 2, 6, 5)), "y": ((0, 1, 5, 4), (3, 2, 6, 7))}
    for item in periodic_mesh.periodicity:
        low, high = face_nodes[item.axis]
        source = periodic_mesh.points[
            periodic_mesh.cells[item.cell_source][:, list(low)]
        ].mean(axis=1)
        target = periodic_mesh.points[
            periodic_mesh.cells[item.cell_target][:, list(high)]
        ].mean(axis=1)
        expected = np.broadcast_to(np.asarray(item.repeat_vector), source.shape)
        np.testing.assert_allclose(target - source, expected, atol=item.tolerance, rtol=0.0)
        assert item.cell_residual <= item.tolerance


def test_cell_centres_are_not_images_which_is_why_faces_are_used(periodic_mesh) -> None:
    """Guards the reasoning: validating a cell map on centres would fail a correct map."""

    item = _axis(periodic_mesh, "x")
    centres = periodic_mesh.points[periodic_mesh.cells].mean(axis=1)
    delta = centres[item.cell_target] - centres[item.cell_source]
    assert not np.allclose(delta, np.asarray(item.repeat_vector), atol=item.tolerance)


def test_the_maps_are_bijections_on_each_face(periodic_mesh) -> None:
    for item in periodic_mesh.periodicity:
        for source, target in (
            (item.node_source, item.node_target),
            (item.cell_source, item.cell_target),
        ):
            assert source.size == target.size > 0
            assert np.unique(source).size == source.size
            assert np.unique(target).size == target.size
            assert np.intersect1d(source, target).size == 0
        assert item.bijective


def test_map_sizes_follow_the_topology(periodic_spec, periodic_mesh) -> None:
    nq = periodic_spec.mesh.cells_along
    nu = periodic_spec.mesh.cells_width
    nw = len(periodic_spec.laminate.layers) * periodic_spec.mesh.cells_per_layer

    x = _axis(periodic_mesh, "x")
    assert x.node_pair_count == (nu + 1) * (nw + 1)
    assert x.cell_pair_count == nu * nw

    y = _axis(periodic_mesh, "y")
    assert y.node_pair_count == (nq + 1) * (nw + 1)
    assert y.cell_pair_count == nq * nw


def test_the_tolerance_is_stated_relative_to_the_cell(periodic_spec, periodic_mesh) -> None:
    extents = max(
        periodic_spec.domain.length,
        periodic_spec.domain.width,
        periodic_spec.laminate.total_thickness,
    )
    for item in periodic_mesh.periodicity:
        assert item.tolerance == pytest.approx(RELATIVE_TOLERANCE * extents)


# ---------------------------------------------------------------- opting out


def test_no_declared_axes_means_no_maps(periodic_spec) -> None:
    payload = periodic_spec.model_dump()
    payload["validation"]["periodic_axes"] = []
    mesh = generate_structured_mesh(ProjectSpec.model_validate(payload))
    assert mesh.periodicity == ()
    assert "periodicity" not in mesh.metadata
    assert [item.name for item in check_mesh(mesh)] == [
        "nonempty_mesh",
        "positive_center_jacobian",
    ]


def test_one_axis_can_be_declared_alone(periodic_spec) -> None:
    payload = periodic_spec.model_dump()
    payload["validation"]["periodic_axes"] = ["y"]
    mesh = generate_structured_mesh(ProjectSpec.model_validate(payload))
    assert [item.axis for item in mesh.periodicity] == ["y"]


def test_an_elbow_is_excluded_with_a_clear_error(elbow_spec, elbow_mesh) -> None:
    """On a curved domain a translation along x is not a repeat of the structure."""

    with pytest.raises(ValueError, match="only defined for flat domains"):
        build_periodic_maps(elbow_spec, elbow_mesh.points, (2, 2, 2), axes=("x",))
    # And the elbow mesh never carried maps in the first place.
    assert elbow_mesh.periodicity == ()


def test_declaring_periodic_axes_on_an_elbow_is_refused_at_config_time(elbow_spec) -> None:
    payload = elbow_spec.model_dump()
    payload["validation"]["periodic_axes"] = ["x"]
    with pytest.raises(ValueError, match="only meaningful for flat domains"):
        ProjectSpec.model_validate(payload)


# ------------------------------------------------------------------- reporting


def test_the_checks_report_both_verdicts_per_axis(periodic_mesh) -> None:
    names = [item.name for item in check_periodic_maps(periodic_mesh)]
    assert names == [
        "periodic_mesh_x_repeat_vector",
        "periodic_mesh_x_bijection",
        "periodic_mesh_y_repeat_vector",
        "periodic_mesh_y_bijection",
    ]
    assert all(item.passed for item in check_periodic_maps(periodic_mesh))


def test_a_broken_map_is_reported_rather_than_hidden(periodic_mesh) -> None:
    """The verdicts are what make the maps worth shipping, so they must be able to fail."""

    broken = PeriodicAxisMap(
        axis="x",
        repeat_vector=(2.0, 0.0, 0.0),
        node_source=np.asarray([0, 1], dtype=np.int64),
        node_target=np.asarray([1, 2], dtype=np.int64),  # overlaps the source face
        cell_source=np.asarray([0], dtype=np.int64),
        cell_target=np.asarray([1], dtype=np.int64),
        node_residual=1.0,
        cell_residual=0.0,
        tolerance=1e-12,
        bijective=False,
    )
    mesh = StructuredHexMesh(
        points=periodic_mesh.points,
        cells=periodic_mesh.cells,
        cell_fields=periodic_mesh.cell_fields,
        periodicity=(broken,),
    )
    results = {item.name: item for item in check_periodic_maps(mesh)}
    assert not results["periodic_mesh_x_repeat_vector"].passed
    assert not results["periodic_mesh_x_bijection"].passed
    # And check_mesh surfaces them, so a bad map fails `generate` with exit code 3.
    assert not all(item.passed for item in check_mesh(mesh))


def test_the_sidecar_carries_the_repeat_vectors_and_the_arrays_carry_the_pairs(
    tmp_path, periodic_mesh
) -> None:
    """Description in metadata, bulk indices as arrays — and both survive a round trip."""

    block = periodic_mesh.metadata["periodicity"]
    assert block["axes"] == ["x", "y"]
    assert block["repeat_vectors"]["x"] == [2.0, 0.0, 0.0]
    # JSON-safe: the sidecar is serialized into the NPZ as a JSON string.
    json.dumps(block)
    for entry in block["maps"]:
        assert entry["node_arrays"] == [
            f"periodic__{entry['axis']}__node_source",
            f"periodic__{entry['axis']}__node_target",
        ]

    path = save_mesh_npz(periodic_mesh, tmp_path / "mesh.npz")
    with np.load(path, allow_pickle=False) as data:
        assert "periodic__x__node_source" in data.files
        assert "periodic__y__cell_target" in data.files

    restored = load_mesh_npz(path)
    assert [item.axis for item in restored.periodicity] == ["x", "y"]
    for original, other in zip(periodic_mesh.periodicity, restored.periodicity, strict=True):
        np.testing.assert_array_equal(original.node_source, other.node_source)
        np.testing.assert_array_equal(original.node_target, other.node_target)
        np.testing.assert_array_equal(original.cell_source, other.cell_source)
        np.testing.assert_array_equal(original.cell_target, other.cell_target)
        assert original.repeat_vector == other.repeat_vector
        assert original.bijective == other.bijective


def test_a_mesh_without_maps_still_round_trips(tmp_path, elbow_mesh) -> None:
    restored = load_mesh_npz(save_mesh_npz(elbow_mesh, tmp_path / "elbow.npz"))
    assert restored.periodicity == ()
