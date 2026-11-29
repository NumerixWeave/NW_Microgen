from __future__ import annotations

from pathlib import Path

import pytest

from nw_microgen.backends.mesh import generate_structured_mesh
from nw_microgen.backends.voxel import generate_voxels
from nw_microgen.io.config import load_project

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@pytest.fixture(scope="session")
def plain_spec():
    return load_project(EXAMPLES / "v01_plain_weave.yaml")


@pytest.fixture(scope="session")
def laminate_spec():
    return load_project(EXAMPLES / "v02_mixed_laminate.yaml")


@pytest.fixture(scope="session")
def satin_spec():
    return load_project(EXAMPLES / "v01_five_harness_satin.yaml")


@pytest.fixture(scope="session")
def elbow_spec():
    return load_project(EXAMPLES / "v03_elbow.yaml")


@pytest.fixture(scope="session")
def plain_volume(plain_spec):
    return generate_voxels(plain_spec)


@pytest.fixture(scope="session")
def laminate_volume(laminate_spec):
    return generate_voxels(laminate_spec)


@pytest.fixture(scope="session")
def elbow_volume(elbow_spec):
    return generate_voxels(elbow_spec)


@pytest.fixture(scope="session")
def elbow_mesh(elbow_spec):
    return generate_structured_mesh(elbow_spec)
