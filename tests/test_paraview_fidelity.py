"""Independent regression probes used in the ParaView fitted-mesh readback."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / "blender/verify_fitted_paraview.py"
spec = importlib.util.spec_from_file_location("fitted_verification", SCRIPT)
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)


def test_native_seed_and_passive_rodrigues_reference(tmp_path):
    path = tmp_path / "grains.tess"
    template = """***tess
 **cell
 2
 *seed
 1 0.25 0.2 0.5 0.0
 2 0.75 0.8 0.5 0.0
 *crysym
 cubic
 *ori
 rodrigues:passive
 0.1 0.2 0.3
 0 0.2 0
***end
"""
    path.write_text(template)
    seeds, orientations, symmetry = qa.read_tess(path)
    assert symmetry == "cubic" and orientations.shape == (2, 3)
    points = np.array([seeds[0], seeds.mean(axis=0), seeds[1]])
    assert qa.grain_agreement(points, np.array([1, 2, 2]), seeds) == (2, 1)
    with pytest.raises(AssertionError):
        qa.grain_agreement(points, np.array([2, 2, 1]), seeds)
    path.write_text(template.replace("rodrigues:passive", "rodrigues:active"))
    with pytest.raises(ValueError, match="passive"):
        qa.read_tess(path)


def test_helical_probe_oracle_on_curve_and_toward_bore():
    radius, height = 0.5, 1.0
    t = np.linspace(0, 1, 39)
    angle = 2 * np.pi * t
    for inset in (0, 0.07):
        r = radius - inset
        q = np.column_stack((radius + r * np.cos(angle), radius + r * np.sin(angle), height * t))
        error = qa.helix_distance(q, radius, height) - inset
        assert np.abs(error).max() <= radius * (1 - np.cos((np.pi + 0.45) / 512)) + 1e-12


@pytest.mark.parametrize("solid_bore", [False, True])
def test_missing_groove_or_missing_bore_fails_geometry_probes(solid_bore):
    args = dict(outer_radius=0.5, inner_radius=0.25, height=1, notch_radius=0.07)

    def locator(points):
        radii = np.linalg.norm(points[:, :2] - 0.5, axis=1)
        inside = (radii < 0.5) & (points[:, 2] > 0) & (points[:, 2] < 1)
        if not solid_bore:
            inside &= radii > 0.25
        return np.where(inside, 0, -1)

    with pytest.raises(ValueError, match="bore_empty" if solid_bore else "helical_groove_empty"):
        qa.check_tube(locator, args)
