# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Drive the installed worker from Blender using the independent assignment examples."""

import json
import os
from pathlib import Path
import subprocess
import sys

import addon_utils
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
addon = addon_utils.enable("nw_microgen_rve", default_set=True)
cli = os.environ["MICROGEN_CLI"]
bpy.context.preferences.addons[addon.__name__].preferences.cli = cli
s = bpy.context.scene.nw_microgen_rve
root = Path(os.environ["MICROGEN_SMOKE_DIR"]).resolve()
assert bpy.ops.nw_microgen.refresh() == {"FINISHED"}
coverage = []
for config in sorted((root / "cases").glob("*/input.json")):
    job = json.loads(config.read_text())
    s.destination = str(config.parent / "blender")
    assert bpy.ops.nw_microgen.select_preset(preset=job["preset"]) == {"FINISHED"}
    preset = addon.CATALOGS[cli]["presets"][s.preset_id]
    for k, field in preset["parameters"].items():
        value = job["parameters"].get(k, field["default"])
        if k in ("mesh_path", "source_path"):
            value = str(config.parent / value)
        s[addon.key_for(s.preset_id, k)] = value
    assert bpy.ops.nw_microgen.check_projection() == {"FINISHED"}
    availability = addon.CHECKS[addon.check_key(cli, s, preset)]
    assert availability[job["operation"]] == "", availability
    if "curved-hex20" in str(config):
        assert "Cartesian" in availability["assign.combo"]
    assert bpy.ops.nw_microgen.generate(operation=job["operation"]) == {"FINISHED"}
    bundle = Path(s.last_assignment)
    assert len(s.preview.objects) == 1
    count = len(s.preview.objects[0].data.vertices) // 4
    assert 0 < count <= 512
    replay = bundle.parent / "replayed"
    subprocess.run([cli, "run-preset", str(bundle / "request.json"), "-o", str(replay)], check=True)
    with np.load(bundle / "assignments.npz") as a, np.load(replay / "assignments.npz") as b:
        assert set(a.files) == set(b.files)
        for k in a:
            np.testing.assert_equal(a[k], b[k])
    coverage.append(
        dict(
            case=config.parent.name,
            operation=job["operation"],
            available=availability,
            preview_samples=count,
            replay_arrays_equal=True,
            bundle=str(bundle.relative_to(root)),
        )
    )
(root / "blender-smoke.json").write_text(
    json.dumps(dict(version=bpy.app.version_string, cases=coverage), indent=2)
)
addon_utils.disable(addon.__name__, default_set=True)
