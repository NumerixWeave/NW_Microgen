from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from nw_microgen.constants import PACKAGE_VERSION, SCHEMA_VERSION
from nw_microgen.io.config import load_project
from nw_microgen.models import ProjectSpec

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "filename",
    [
        "v01_plain_weave.yaml",
        "v01_five_harness_satin.yaml",
        "v02_mixed_laminate.yaml",
        "v03_elbow.yaml",
        "v05_flat_periodic_mesh.yaml",
    ],
)
def test_examples_validate(filename: str) -> None:
    root = Path(__file__).resolve().parents[1]
    spec = load_project(root / "examples" / filename)
    assert spec.schema_version == SCHEMA_VERSION
    assert spec.laminate.total_thickness > 0.0


def test_material_references_are_checked(plain_spec) -> None:
    payload = plain_spec.model_dump(mode="python")
    payload["materials"] = [material for material in payload["materials"] if material["id"] != 3]
    with pytest.raises(ValidationError, match="undeclared material IDs"):
        ProjectSpec.model_validate(payload)


def test_woven_envelope_is_checked(plain_spec) -> None:
    payload = plain_spec.model_dump(mode="python")
    payload["laminate"]["layers"][0]["thickness"] = 0.1
    with pytest.raises(ValidationError, match="non-overlap minimum"):
        ProjectSpec.model_validate(payload)


def test_at_least_one_backend_is_required(plain_spec) -> None:
    payload = plain_spec.model_dump(mode="python")
    payload["voxel"]["enabled"] = False
    payload["mesh"]["enabled"] = False
    with pytest.raises(ValidationError, match="at least one"):
        ProjectSpec.model_validate(payload)


def test_citation_version_tracks_the_package() -> None:
    """CITATION.cff has no other reader, which is how it sat two releases behind.

    Nothing imports it and nothing renders it in CI, so drift there is invisible
    until someone cites the wrong version. This is the cheapest possible tripwire:
    one line of YAML compared against the constant the release actually ships.
    """

    import yaml

    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert citation["version"] == PACKAGE_VERSION, (
        f"CITATION.cff says {citation['version']!r} but the package is "
        f"{PACKAGE_VERSION!r}; see the release checklist at the top of CHANGELOG.md"
    )


def test_pyproject_version_tracks_the_package() -> None:
    """The same tripwire for the other half of the version pair."""

    import tomllib

    with (ROOT / "pyproject.toml").open("rb") as stream:
        pyproject = tomllib.load(stream)
    assert pyproject["project"]["version"] == PACKAGE_VERSION
