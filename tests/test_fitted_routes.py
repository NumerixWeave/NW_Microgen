import json
import nw_microgen.fitted as fitted

import numpy as np
import pytest
from typer.testing import CliRunner

from nw_microgen.capabilities import PROTOCOL
from nw_microgen.cli import app
from nw_microgen.fitted import gmsh_status


@pytest.mark.parametrize(
    ("preset", "op", "params", "opts"),
    [
        ("plain-weave.v1", "gmsh.tet10", {}, {}),
        ("tube.neper.v1", "neper.tet10", {}, {}),
        ("grains.neper.v1", "neper-gmsh.tet10", {}, {}),
        ("angle-ply.v1", "gmsh.tet10", {}, {"edge_segments": 3}),
        ("cross-ply.v1", "gmsh.tet10", {}, {"script": "arbitrary"}),
        ("tube.neper.v1", "neper-gmsh.tet10", {"outer_radius": 0.45, "inner_radius": 0.4}, {}),
    ],
)
def test_invalid_fitted_pair_or_bounds(tmp_path, preset, op, params, opts):
    source = tmp_path / "request.json"
    source.write_text(
        json.dumps(
            dict(protocol=PROTOCOL, preset=preset, operation=op, parameters=params, options=opts)
        )
    )
    out = tmp_path / "result"
    result = CliRunner().invoke(app, ["run-preset", str(source), "-o", str(out)])
    assert result.exit_code == 2 and not out.exists(), result.output


def test_missing_gmsh_diagnostic(monkeypatch):
    monkeypatch.setattr(fitted, "gmsh_executable", lambda: None)
    ready, reason = gmsh_status()
    assert not ready and "Gmsh" in reason


def test_oblique_sections_cover_native_fraction():
    from nw_microgen.backends.fitted_oblique import polygon_sections

    for offset in [0.0, 0.013, 0.9]:
        areas = [0.0, 0.0]
        for poly in polygon_sections(offset, 0.37):
            xy = poly.mean(axis=0)
            area = 0.5 * np.sum(
                poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1)
            )
            areas[int((xy.sum() + offset) % 1 >= 0.37)] += area
        np.testing.assert_allclose(areas, [0.37, 0.63])
