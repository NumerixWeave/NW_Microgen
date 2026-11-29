# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise fitted discovery, typed controls, dispatch and version-pinned replay in Blender."""

import json
import os
from pathlib import Path
import sys
import subprocess

import bpy
import addon_utils

sys.path.insert(0, str(Path(__file__).resolve().parent))
addon = addon_utils.enable("nw_microgen_rve", default_set=True)
prefs = bpy.context.preferences.addons[addon.__name__].preferences
prefs.cli = os.environ["MICROGEN_CLI"]
settings = bpy.context.scene.nw_microgen_rve
root = Path(os.environ["MICROGEN_SMOKE_DIR"])
settings.destination = str(root)
assert bpy.ops.nw_microgen.refresh() == {"FINISHED"}
catalog = addon.CATALOGS[prefs.cli]
for name, op in (
    ("cross-ply.v1", "gmsh.tet10"),
    ("laminate.oblique.v1", "gmsh.oblique.tet10"),
    ("angle-ply.v1", "gmsh.tet10"),
    ("tube.neper.v1", "neper-gmsh.tet10"),
    ("grains.neper.v1", "neper.tet10"),
):
    assert bpy.ops.nw_microgen.select_preset(preset=name) == {"FINISHED"}
    recipe = catalog["presets"][name]
    assert set(recipe["operations"]) & addon.FITTED_OPERATIONS == {op}
    assert not addon.operation_issue(recipe, catalog["operations"][op])
    assert (
        addon.operation_issue(
            recipe, dict(catalog["operations"][op], available=False, reason="Missing worker mesher")
        )
        == "Missing worker mesher"
    )
    if name == "angle-ply.v1":
        settings[addon.key_for(name, "angle_deg")] = 32.0
        settings[addon.key_for(op, "edge_segments")] = 10
    assert bpy.ops.nw_microgen.generate(operation=op) == {"FINISHED"}
    bundle = Path(settings.last_fitted).parent
    replay = json.loads((bundle / "request.json").read_text())
    assert replay["backend_versions"] and replay["preset"] == name
    if name == "angle-ply.v1":
        assert replay["parameters"]["angle_deg"] == 32 and replay["options"]["edge_segments"] == 10
        subprocess.run(
            [prefs.cli, "run-preset", str(bundle / "request.json"), "-o", str(root / "replay")],
            check=True,
        )
        assert (root / "replay/fitted.vtu").read_bytes() == (bundle / "fitted.vtu").read_bytes()
    print("FITTED_SMOKE", name, bundle, flush=True)
assert bpy.ops.nw_microgen.select_preset(preset="plain-weave.v1") == {"FINISHED"}
assert not set(catalog["presets"][settings.preset_id]["operations"]) & addon.FITTED_OPERATIONS
addon_utils.disable(addon.__name__, default_set=True)
