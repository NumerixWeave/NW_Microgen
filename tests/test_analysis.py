from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from nw_microgen.analysis.checks import check_periodicity, periodicity_mismatch
from nw_microgen.analysis.metrics import named_role_fractions, role_fractions
from nw_microgen.constants import Role
from nw_microgen.models import ProjectSpec


def _with_periodic_axes(spec: ProjectSpec, axes: list[str]) -> ProjectSpec:
    payload = spec.model_dump(mode="python")
    payload["validation"] = {"periodic_axes": axes}
    return ProjectSpec.model_validate(payload)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("field", ["material_id", "role_id", "orientation_e1"])
def test_plain_weave_is_periodic_in_plane(plain_spec, axis: str, field: str) -> None:
    assert periodicity_mismatch(plain_spec, axis, field) == 0.0


@pytest.mark.parametrize("axis", ["x", "y"])
def test_satin_is_periodic_despite_not_being_even_about_the_origin(satin_spec, axis: str) -> None:
    """Regression: comparing first/last voxel layers wrongly failed this configuration.

    The 5-harness satin repeat is exactly the 5.0 domain length, but the pattern is
    not mirror-symmetric about x = 0, so a boundary-layer comparison reported a
    spurious 1.25% mismatch. A one-period translation is the honest test.
    """

    assert periodicity_mismatch(satin_spec, axis, "material_id") == 0.0


def test_detects_a_domain_that_is_not_a_whole_number_of_repeats(laminate_spec) -> None:
    # Width 2.0 against a 2/2 twill repeat of 4 x 0.75 = 3.0 cannot tile.
    assert periodicity_mismatch(laminate_spec, "y", "material_id") > 0.1
    # Length 3.0 is exactly one repeat.
    assert periodicity_mismatch(laminate_spec, "x", "material_id") == 0.0


def test_orientation_periodicity_ignores_fibre_sign(plain_spec) -> None:
    """A fibre axis equals its own negation, so antipodal vectors must not count as errors."""

    mismatch = periodicity_mismatch(plain_spec, "x", "orientation_e1")
    assert mismatch == 0.0


def test_instance_id_is_refused_as_a_periodicity_field(plain_spec) -> None:
    with pytest.raises(ValueError, match="not periodic by construction"):
        periodicity_mismatch(plain_spec, "x", "instance_id")


def test_unknown_axis_is_rejected(plain_spec) -> None:
    with pytest.raises(ValueError, match="must be 'x' or 'y'"):
        periodicity_mismatch(plain_spec, "z", "material_id")


def test_periodicity_is_undefined_on_an_elbow(elbow_spec) -> None:
    with pytest.raises(ValueError, match="flat domains"):
        periodicity_mismatch(elbow_spec, "x", "material_id")


def test_periodic_axes_rejected_for_elbow_domains(elbow_spec) -> None:
    with pytest.raises(ValidationError, match="only meaningful for flat domains"):
        _with_periodic_axes(elbow_spec, ["x"])


def test_check_periodicity_reports_per_axis_results(plain_spec) -> None:
    spec = _with_periodic_axes(plain_spec, ["x", "y"])
    results = check_periodicity(spec)
    assert len(results) == 6
    assert all(result.passed for result in results)
    assert {result.name for result in results} == {
        f"periodic_{axis}_{field}"
        for axis in ("x", "y")
        for field in ("material_id", "role_id", "orientation_e1")
    }


def test_check_periodicity_fails_a_non_tiling_domain(laminate_spec) -> None:
    spec = _with_periodic_axes(laminate_spec, ["y"])
    results = check_periodicity(spec)
    assert not any(result.passed for result in results)


def test_check_periodicity_is_silent_when_nothing_is_declared(plain_spec) -> None:
    assert check_periodicity(plain_spec) == []


def test_tolerance_admits_a_small_mismatch(laminate_spec) -> None:
    payload = laminate_spec.model_dump(mode="python")
    payload["validation"] = {"periodic_axes": ["y"], "periodicity_tolerance": 1.0}
    spec = ProjectSpec.model_validate(payload)
    assert all(result.passed for result in check_periodicity(spec))


def test_role_fractions_cover_the_domain(laminate_volume) -> None:
    fractions = role_fractions(laminate_volume)
    assert abs(sum(fractions.values()) - 1.0) < 1e-12
    assert set(fractions) >= {
        int(Role.MATRIX),
        int(Role.WARP),
        int(Role.WEFT),
        int(Role.UD),
        int(Role.INTERLAYER),
    }


def test_named_role_fractions_are_human_readable(laminate_volume) -> None:
    named = named_role_fractions(laminate_volume)
    assert "warp" in named and "interlayer" in named
    assert abs(sum(named.values()) - 1.0) < 1e-12


def test_summary_reports_fractions_by_material_role_and_ply(laminate_volume) -> None:
    fractions = laminate_volume.summary()["volume_fractions"]
    assert set(fractions) == {"by_material", "by_role", "by_ply"}
    for grouping in fractions.values():
        assert abs(sum(grouping.values()) - 1.0) < 1e-12
    assert set(fractions["by_ply"]) == {0, 1, 2, 3, 4}


def test_outside_cells_are_excluded_from_fractions(elbow_volume) -> None:
    inside_only = elbow_volume.role_fractions()
    everywhere = elbow_volume.role_fractions(inside_only=False)
    assert everywhere[int(Role.VOID)] > inside_only.get(int(Role.VOID), 0.0)
    assert np.isclose(sum(inside_only.values()), 1.0)
